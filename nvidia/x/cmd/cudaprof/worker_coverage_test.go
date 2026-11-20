package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestWorkerCoverageScopes(t *testing.T) {
	cap := &cudaprof.Capture{Profile: &profile.Profile{Sample: []*profile.Sample{
		{Label: map[string][]string{"pid": {"17"}, "subtype": {"kernel"}, "nvtx": {"step/7", "step/7"}, "graph_node_id": {"4"}}},
		{Label: map[string][]string{"pid": {"17"}, "subtype": {"graph_trace"}, "nvtx": {"step/7"}}},
		{Label: map[string][]string{"pid": {"18"}, "subtype": {"kernel"}, "nvtx": {"step/7"}}},
	}}}
	g := coverageGraph(cap)
	workers := g.Coverage([]string{"19"})
	if len(workers) != 3 || workers[0].KernelSamples != 1 || workers[0].GraphNodeSamples != 1 || workers[2].Observed {
		t.Fatalf("worker coverage: %+v", workers)
	}
	got := g.CountScopes([]cudacallgraph.Scope{{Process: "17", Range: "step/7"}, {Process: "19", Range: "step/7"}})
	if got[0].KernelSamples != 1 || got[1].KernelSamples != 0 {
		t.Fatalf("scope coverage: %+v", got)
	}
}

func TestCoverageCommandSGLang(t *testing.T) {
	paths := materializeTrimmedFixtures(t, t.TempDir())
	var out bytes.Buffer
	err := runCoverageCommand([]string{"-expect-process", "1", paths["sglang-c1"]}, &out)
	if err != nil {
		t.Fatal(err)
	}
	var report workerCoverageReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatal(err)
	}
	foundKernel, foundMissing := false, false
	for _, w := range report.Workers {
		foundKernel = foundKernel || w.KernelSamples > 0
		foundMissing = foundMissing || w.Process == "1" && !w.Observed
	}
	if !foundKernel || !foundMissing {
		t.Fatalf("workers: %+v", report.Workers)
	}
}

func TestCoverageReadLimits(t *testing.T) {
	path := materializeTrimmedFixtures(t, t.TempDir())["sglang-c1"]
	for _, flag := range []string{"--capture-file-bytes=1", "--capture-total-bytes=1"} {
		var limitErr *cudaprof.LimitError
		if err := runCoverageCommand([]string{flag, path}, &bytes.Buffer{}); !errors.As(err, &limitErr) {
			t.Errorf("%s: got %v, want capture limit error", flag, err)
		}
	}
}

func TestJoinStepScopes(t *testing.T) {
	spans := []otlp.Span{
		{TraceID: "trace", Attrs: map[string]any{"span_kind": "step", "step_id": "first"}},
		{TraceID: "trace", Attrs: map[string]any{"span_kind": "step", "step_id": "second"}},
	}
	scope := cudacallgraph.Scope{Process: "17", Range: "step"}
	first := stepScopeCoverage{stepScope: stepScope{Scope: scope, TraceID: "trace", StepID: "first"}, KernelSamples: 1}
	second := stepScopeCoverage{stepScope: stepScope{Scope: scope, TraceID: "trace", StepID: "second"}}
	got, err := joinStepScopes(spans, []stepScopeCoverage{first})
	if err != nil || *got != (stepCoverageSummary{Observed: 2, Mapped: 1, WithKernelSamples: 1}) {
		t.Fatalf("step coverage: %+v, %v", got, err)
	}
	if _, err := joinStepScopes(spans, []stepScopeCoverage{first, second}); err == nil {
		t.Fatal("ambiguous scope accepted")
	}
	second.StepID = "unknown"
	if _, err := joinStepScopes(spans, []stepScopeCoverage{second}); err == nil {
		t.Fatal("unknown step accepted")
	}
}
