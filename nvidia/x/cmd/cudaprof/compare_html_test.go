package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCompareHTMLDualTimelineBarrierArcsAndAutoFusions(t *testing.T) {
	base := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "model.layers.7#1", name: "rmsnorm", duration: 300_000},
		{module: "model.layers.7#1", name: "quant", duration: 200_000},
		{module: "model.layers.7#1", name: "gemm", duration: 1_000_000},
		{module: "model.layers.7#1", name: "ncclDevKernel_AllReduce_Sum", duration: 400_000},
		{module: "model.layers.8#1", name: "attention", duration: 800_000},
	}, 1)
	target := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "model.layers.7#1", name: "fused_rmsnorm_quant_gemm", duration: 1_050_000},
		{module: "model.layers.7#1", name: "ncclDevKernel_AllReduce_Sum", duration: 350_000},
		{module: "model.layers.8#1", name: "attention", duration: 800_000},
	}, 1)

	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	targetPath := filepath.Join(dir, "target.pprof")
	htmlPath := filepath.Join(dir, "compare.html")
	if err := writeCaptureFile(basePath, base); err != nil {
		t.Fatalf("write base: %v", err)
	}
	if err := writeCaptureFile(targetPath, target); err != nil {
		t.Fatalf("write target: %v", err)
	}

	var stdout bytes.Buffer
	if err := runCompareCommand([]string{"-html", htmlPath, basePath, targetPath}, &stdout); err != nil {
		t.Fatalf("runCompareCommand(-html): %v", err)
	}

	raw, err := os.ReadFile(htmlPath)
	if err != nil {
		t.Fatalf("read html: %v", err)
	}
	html := string(raw)

	for _, want := range []string{
		"<!doctype html>",
		"A vs B Comparison Workbench",
		"Synchronized Dual-Timeline Workbench",
		`id="canvas-base"`,
		`id="canvas-target"`,
		`id="barrier-arcs-svg"`,
		`id="theme-toggle"`,
		`id="fusion-table"`,
		`id="ops-table"`,
		"model.layers.7#1",
		"[rmsnorm &#43; quant &#43; gemm &#43; ncclDevKernel_AllReduce_Sum] -&gt; [fused_rmsnorm_quant_gemm &#43; ncclDevKernel_AllReduce_Sum]",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("compare HTML missing %q", want)
		}
	}

	// Extract embedded JSON payload and verify dual-timeline lanes and barrier arcs.
	const marker = `<script id="compare-timeline-data" type="application/json">`
	startIdx := strings.Index(html, marker)
	if startIdx < 0 {
		t.Fatalf("missing embedded JSON payload script tag")
	}
	rest := html[startIdx+len(marker):]
	endIdx := strings.Index(rest, "</script>")
	if endIdx < 0 {
		t.Fatalf("missing closing script tag for JSON payload")
	}
	var payload compareHTMLPayload
	if err := json.Unmarshal([]byte(rest[:endIdx]), &payload); err != nil {
		t.Fatalf("unmarshal embedded JSON payload: %v", err)
	}
	if len(payload.Base.Lanes) == 0 || len(payload.Target.Lanes) == 0 {
		t.Fatalf("expected non-empty lanes on both sides: base=%d target=%d", len(payload.Base.Lanes), len(payload.Target.Lanes))
	}
	if len(payload.BarrierArcs) != 1 {
		t.Fatalf("len(BarrierArcs) = %d, want 1: %+v", len(payload.BarrierArcs), payload.BarrierArcs)
	}
	arc := payload.BarrierArcs[0]
	if arc.Op != "AllReduce" {
		t.Errorf("arc.Op = %q, want AllReduce", arc.Op)
	}
	// Target fused 1.50ms -> 1.05ms before AllReduce, so AllReduce shifts 450us earlier (-450000 ns).
	if arc.ShiftNs != -450_000 {
		t.Errorf("arc.ShiftNs = %d, want -450000", arc.ShiftNs)
	}
}

func TestCompareHTMLEscapingPreventsXSS(t *testing.T) {
	xss := `</script><img src=x onerror=alert(1)>`
	base := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "scope_" + xss, name: "rmsnorm_" + xss, duration: 200_000},
		{module: "scope_" + xss, name: "quant_" + xss, duration: 100_000},
	}, 1)
	target := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "scope_" + xss, name: "fused_" + xss, duration: 220_000},
	}, 1)

	c, err := compareCaptures(base, target, nil, nil, compareOptions{phase: -1, autoOps: true})
	if err != nil {
		t.Fatalf("compareCaptures: %v", err)
	}
	c.Base.Capture = "base_" + xss + ".pprof"
	c.Target.Capture = "target_" + xss + ".pprof"

	var buf bytes.Buffer
	if err := writeCompareHTML(&buf, base, target, c, compareOptions{phase: -1, autoOps: true}); err != nil {
		t.Fatalf("writeCompareHTML: %v", err)
	}
	out := buf.String()
	if strings.Contains(out, "<img src=x onerror=alert(1)>") {
		t.Fatalf("unescaped HTML injection found in compare HTML output")
	}
	if !strings.Contains(out, "&lt;/script&gt;&lt;img") {
		t.Fatalf("expected HTML-escaped payload in rendered tables/banner")
	}
	// Verify the JSON script tag wasn't broken out of.
	if strings.Count(out, "</script>") != 2 {
		t.Fatalf("expected exactly 2 </script> tags (JSON + main script), got %d", strings.Count(out, "</script>"))
	}
}
