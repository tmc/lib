package advise

import (
	"encoding/json"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestFleetSampleRunIdentityAndProfilerModeComparability(t *testing.T) {
	status, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"run_identity": map[string]any{
				"run_id":         "run-123",
				"harness_commit": "abcdef12",
				"pod_uid":        "pod-uid-a",
				"profiler_mode":  "node",
				"generation_id":  "2",
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var sample FleetSample
	applyFleetStatusMeta(&sample, []Rank{
		{Name: "tp0", Capture: &cudaprof.Capture{Files: map[string][]byte{"capture-status.json": status}}},
	})
	if sample.RunID != "run-123" ||
		sample.HarnessCommit != "abcdef12" ||
		sample.PodUID != "pod-uid-a" ||
		sample.ProfilerMode != "node" ||
		sample.GenerationID != "2" {
		t.Fatalf("applyFleetStatusMeta = %+v", sample)
	}

	base := FleetSample{
		Name:                  "tray0",
		Ranks:                 2,
		Collectives:           10,
		Steps:                 5,
		WindowNanos:           10_000_000,
		MeanRankComputeNanos:  5_000_000,
		TotalLaunchRatePerSec: 1000,
		ProfilerMode:          "node",
		GenerationID:          "0",
	}

	// Same profiler_mode across distinct in-Pod restarts stays comparable.
	gen1 := base
	gen1.Name = "tray1"
	gen1.GenerationID = "1"
	rep := AnalyzeReplicas([]FleetSample{base, gen1})
	if !rep.Comparable {
		t.Fatalf("expected comparable replicas with same profiler_mode, got issues: %+v", rep.ComparabilityIssues)
	}

	// Mixing profiled (node) and unprofiled (off) in replicas flags profiler_mode.
	off := base
	off.Name = "tray-off"
	off.ProfilerMode = "off"
	mixed := AnalyzeReplicas([]FleetSample{base, off})
	if mixed.Comparable {
		t.Fatal("expected mixed profiler_mode replicas to be non-comparable")
	}
	found := false
	for _, iss := range mixed.ComparabilityIssues {
		if iss.Kind == "profiler_mode" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected profiler_mode comparability issue, got %+v", mixed.ComparabilityIssues)
	}

	// Mixing profiled (node) vs unprofiled (off) across A vs B flags profiler_mode.
	off2 := off
	off2.Name = "tray-off-2"
	cmp := CompareFleets([]FleetSample{base, gen1}, []FleetSample{off, off2})
	if cmp.Comparable {
		t.Fatal("expected A/B with different profiler_mode to be non-comparable")
	}
	found = false
	for _, iss := range cmp.ComparabilityIssues {
		if iss.Kind == "profiler_mode" && iss.Scope == "A vs B" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected A vs B profiler_mode issue, got %+v", cmp.ComparabilityIssues)
	}
}
