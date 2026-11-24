package main

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func makeFeatureTestCapture(t *testing.T) *cudaprof.Capture {
	t.Helper()
	j := newCaseJournal()
	j.moduleNode("tile_gemm", 7, 5, 1, 11, 1000*us, 800*us)
	j.moduleNode("bias_add", 7, 5, 1, 12, 1800*us, 100*us)
	cap := j.capture(completeStatus())
	cap.SystemInfo = &cudaprof.SystemInfo{SMArch: "sm_103"}

	var b strings.Builder
	b.WriteString("\t.target sm_103\n.text.tile_gemm:\n")
	pc := 0
	for range 16 {
		fmt.Fprintf(&b, "        /*%04x*/                   LDG.E.128 R0, [R2] ;\n", pc)
		pc += 16
	}
	for range 12 {
		fmt.Fprintf(&b, "        /*%04x*/                   STS.128 [R4], R0 ;\n", pc)
		pc += 16
	}
	for range 32 {
		fmt.Fprintf(&b, "        /*%04x*/                   FFMA R6, R0, R1, R6 ;\n", pc)
		pc += 16
	}
	fmt.Fprintf(&b, "        /*%04x*/                   EXIT ;\n", pc)
	b.WriteString(".text.bias_add:\n")
	b.WriteString("        /*0000*/                   LDG.E.128 R0, [R2] ;\n")
	b.WriteString("        /*0010*/                   FADD R0, R0, R1 ;\n")
	b.WriteString("        /*0020*/                   STG.E.128 [R4], R0 ;\n")
	b.WriteString("        /*0030*/                   EXIT ;\n")

	cap.Files["kernel.sass"] = []byte(b.String())
	cap.Code.SASS = "kernel.sass"
	return cap
}

func TestOverviewArchFeaturesHTML(t *testing.T) {
	cap := makeFeatureTestCapture(t)
	rows := buildKernelFeatureRows(cap)
	if len(rows) != 2 {
		t.Fatalf("buildKernelFeatureRows = %d, want 2", len(rows))
	}
	res := overviewResult{
		Version:      1,
		Capture:      "test.pprof",
		Completeness: "complete",
		Overview: cudaprof.OverviewReport{
			Hierarchy: &cudaprof.OverviewNode{Kind: "root", Label: "all"},
		},
		KernelFeatures: rows,
	}
	var htmlBuf bytes.Buffer
	if err := writeOverviewHTML(&htmlBuf, res); err != nil {
		t.Fatalf("writeOverviewHTML: %v", err)
	}
	html := htmlBuf.String()
	for _, want := range []string{
		"overview-arch-features",
		"tile_gemm",
		"bias_add",
		"feat-used",
		"feat-avail",
		"feat-unused",
		"TMA",
		"tcgen05",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("overview HTML missing %q", want)
		}
	}
}

func TestShareReportArchFeaturesHTML(t *testing.T) {
	cap := makeFeatureTestCapture(t)
	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "rank0", Capture: cap}},
	})
	if err != nil {
		t.Fatalf("buildShareReport: %v", err)
	}
	if len(rep.KernelFeatures) != 2 {
		t.Fatalf("KernelFeatures = %d, want 2: %+v", len(rep.KernelFeatures), rep.KernelFeatures)
	}
	var htmlBuf bytes.Buffer
	if err := writeShareReportHTML(&htmlBuf, rep); err != nil {
		t.Fatalf("writeShareReportHTML: %v", err)
	}
	html := htmlBuf.String()
	for _, want := range []string{
		"section-arch-features",
		"tile_gemm",
		"bias_add",
		"feat-used",
		"feat-avail",
		"feat-unused",
		"TMA",
		"tcgen05",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("share report HTML missing %q", want)
		}
	}
}
