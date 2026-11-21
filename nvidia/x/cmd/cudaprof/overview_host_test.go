package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestOverviewHostLanguageNeutralWhenNoGoData(t *testing.T) {
	records := timeline.Records{
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 0, Subtype: "kernel", Name: "cpp_gemm", Start: 100, End: 500},
		},
	}
	host := resolveOverviewHost(&cudaprof.Capture{Files: map[string][]byte{}}, records, "")
	if host != nil {
		t.Fatalf("expected nil host data for non-Go capture without -src, got %+v", host)
	}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimelineWithHost(records, report, nil, host)
	if tl.HostLabel != "" || tl.GoBuild != nil || len(tl.HostSpans) != 0 || len(tl.Sources) != 0 {
		t.Fatalf("expected language-neutral timeline, got %+v", tl)
	}
	res := overviewResult{Capture: "cpp.pprof", Completeness: "passed", Overview: report, Raw: overviewRaw(records, report), timeline: &tl}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()
	if strings.Contains(html, `id="tl-src-drawer"`) || strings.Contains(html, `class="tl-pill tl-pill-go"`) {
		t.Fatal("non-Go capture should not render Go pill or source drawer")
	}
}

func TestOverviewHostGoBuildAndStaticSourceScan(t *testing.T) {
	srcDir := t.TempDir()
	goSrc := `package demo

type runner struct{}

func (r *runner) launchMatvec() error {
	// comment line above
	fn, err := r.mod.Function("ds4_q8_0_matvec")
	if err != nil {
		return err
	}
	_ = fn
	return nil
}

func (r *runner) runBatch() {
	nvtxPush("nvtx:batch")
}
`
	if err := os.WriteFile(filepath.Join(srcDir, "runner.go"), []byte(goSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	// Ensure _test.go files are ignored by static scan.
	if err := os.WriteFile(filepath.Join(srcDir, "runner_test.go"), []byte(`package demo
func TestX() { _ = "ds4_q8_0_matvec" }
`), 0o600); err != nil {
		t.Fatal(err)
	}

	statusJSON, _ := json.Marshal(map[string]any{
		"status": map[string]any{
			"target_environment": map[string]any{
				"executable": map[string]any{
					"go": map[string]any{
						"go_version":   "go1.27.0",
						"main_module":  "github.com/tmc/lib/examples/ds4-min",
						"vcs_revision": "abcdef1234",
					},
				},
			},
		},
	})
	cap := &cudaprof.Capture{Files: map[string][]byte{"capture-status.json": statusJSON}}
	const ms = int64(1_000_000)
	records := timeline.Records{
		Ranges: []timeline.Range{
			{Journal: "j0", Name: "nvtx:batch", Process: 1, Thread: 1, Start: 10 * ms, End: 80 * ms},
		},
		Calls: []timeline.Call{
			{Journal: "j0", Domain: "driver", CallbackID: 1, Process: 1, Thread: 1, Start: 15 * ms, End: 20 * ms},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "ds4_q8_0_matvec", Start: 20 * ms, End: 50 * ms},
		},
	}

	host := resolveOverviewHost(cap, records, srcDir)
	if host == nil || host.GoBuild == nil {
		t.Fatalf("expected Go build identity, got %+v", host)
	}
	if host.GoBuild.GoVersion != "go1.27.0" || host.GoBuild.MainModule != "github.com/tmc/lib/examples/ds4-min" {
		t.Fatalf("unexpected GoBuild: %+v", host.GoBuild)
	}
	sid := host.KernelSites["ds4_q8_0_matvec"]
	if sid == "" {
		t.Fatalf("expected static source site for ds4_q8_0_matvec, got %+v", host.KernelSites)
	}
	site := host.Sources[sid]
	if site.File != "runner.go" || site.Line != 7 || site.Func != "(*runner).launchMatvec" || site.Provenance != "static_source" {
		t.Fatalf("unexpected site: %+v", site)
	}
	if site.Snippet == nil || site.Snippet.FocusLine != 7 || len(site.Snippet.Lines) == 0 {
		t.Fatalf("expected ±10-line snippet around line 7, got %+v", site.Snippet)
	}

	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimelineWithHost(records, report, nil, host)
	if tl.HostLabel != "Host · Go" || len(tl.HostSpans) == 0 {
		t.Fatalf("expected Host · Go track spans, got label=%q spans=%d", tl.HostLabel, len(tl.HostSpans))
	}
	if tl.Streams[0].Kernels[0].SiteID != sid {
		t.Fatalf("kernel site_id = %q, want %q", tl.Streams[0].Kernels[0].SiteID, sid)
	}

	res := overviewResult{Capture: "go.pprof", Completeness: "passed", Overview: report, Raw: overviewRaw(records, report), timeline: &tl}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()
	for _, want := range []string{`tl-pill-go`, "go1.27.0", "ds4-min", `id="tl-src-drawer"`, "runner.go"} {
		if !strings.Contains(html, want) {
			t.Errorf("HTML missing %q", want)
		}
	}
	if strings.Contains(html, "<script>") {
		t.Fatal("found bare <script> tag in HTML")
	}
}
