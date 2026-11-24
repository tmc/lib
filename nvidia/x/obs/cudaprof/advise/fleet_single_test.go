package advise

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func buildSingleProcessFleetCapture(t *testing.T, kernelNS uint64, eagerCount, graphCount int, throttled bool, annotateGraphs bool) *obsprofcore.Capture {
	t.Helper()
	b := obsjournaltest.NewProcess(2001, 1)
	const base = uint64(10_000_000)
	cur := base

	// Prefill NVTX range (with batch M=128)
	b.Marker("sglang:prefill batch_size=128", 1, timeline.MarkerStart, cur)
	for i := 0; i < eagerCount; i++ {
		b.Call("driver", uint32(cupti.DriverCBIDCuLaunchKernel), 1, cur, cur+2_000, uint32(10+i))
		b.Named("kernel", "cutlass_gemm_prefill", cur+5_000, cur+5_000+kernelNS, uint32(10+i))
		cur += kernelNS + 10_000
	}
	b.Marker("", 1, timeline.MarkerEnd, cur)

	// Decode NVTX range (with batch M=16) and graphed kernels
	b.Marker("sglang:decode batch_size=16", 2, timeline.MarkerStart, cur)
	for i := 0; i < graphCount; i++ {
		b.Call("driver", uint32(cupti.DriverCBIDCuGraphLaunch), 1, cur, cur+1_000, uint32(100+i))
		b.GraphNode(0, 1, cur+2_000, cur+2_000+kernelNS, uint32(100+i), 42)
		cur += kernelNS + 5_000
	}
	b.Marker("", 2, timeline.MarkerEnd, cur)

	reasons := []string{}
	if throttled {
		reasons = []string{"hw_thermal_slowdown"}
	}
	status := obsjournaltest.CompleteStatus()
	status["annotate_graphs"] = map[string]any{"active": annotateGraphs}
	status["gpu_telemetry"] = map[string]any{
		"sample_count":     4,
		"throttled":        throttled,
		"throttle_reasons": reasons,
		"devices": []map[string]any{
			{
				"index":              0,
				"min_sm_clock_mhz":   1800,
				"max_sm_clock_mhz":   2400,
				"max_mem_clock_mhz":  1200,
				"peak_temperature_c": 62,
				"peak_power_mw":      25000,
				"throttled":          throttled,
				"throttle_reasons":   reasons,
			},
		},
	}
	return obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, status)
}

func TestSummarizeFleetCaptureSingleProcess(t *testing.T) {
	cap := buildSingleProcessFleetCapture(t, 100_000, 2, 4, false, false)
	s, err := SummarizeFleetCapture("single_run1.pprof", []Rank{{Name: "pid2001", Capture: cap}}, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture(1 rank): %v", err)
	}
	if s.Ranks != 1 {
		t.Fatalf("Ranks = %d, want 1", s.Ranks)
	}
	if s.WindowNanos <= 0 || s.MeanRankComputeNanos <= 0 || s.MaxRankComputeNanos != s.MeanRankComputeNanos {
		t.Fatalf("unexpected window/compute: window=%d mean=%d max=%d", s.WindowNanos, s.MeanRankComputeNanos, s.MaxRankComputeNanos)
	}
	if !s.HasGPUActive || s.GPUActivePct <= 0 || s.GPUActivePct > 100 {
		t.Fatalf("expected valid GPUActivePct, got has=%v pct=%.2f", s.HasGPUActive, s.GPUActivePct)
	}
	if s.EagerKernels != 2 || s.GraphedKernels != 4 {
		t.Fatalf("eager=%d graphed=%d, want 2 and 4", s.EagerKernels, s.GraphedKernels)
	}
	if s.EagerKernelRatio < 0.33 || s.EagerKernelRatio > 0.34 {
		t.Fatalf("EagerKernelRatio = %.4f, want ~0.3333", s.EagerKernelRatio)
	}
	if !s.HasPhaseSplit || s.PrefillNanos <= 0 || s.DecodeNanos <= 0 {
		t.Fatalf("expected prefill/decode split, got has=%v prefill=%d decode=%d", s.HasPhaseSplit, s.PrefillNanos, s.DecodeNanos)
	}
	if s.GPUTelemetry == nil || s.GPUTelemetry.Throttled || s.GPUTelemetry.SMClockMaxMHz != 2400 || s.SMClockMHz != 2400 {
		t.Fatalf("unexpected GPUTelemetry: %+v (SMClockMHz=%.1f)", s.GPUTelemetry, s.SMClockMHz)
	}
	if s.Collectives != 0 || s.HasStepSkew || s.Straggler != "" {
		t.Fatalf("single-process sample should omit cross-rank fields: coll=%d skew=%v straggler=%q", s.Collectives, s.HasStepSkew, s.Straggler)
	}

	rep := AnalyzeReplicas([]FleetSample{s})
	if !rep.Comparable {
		t.Fatalf("expected comparable single-process replica report, got %+v", rep.ComparabilityIssues)
	}
	if len(rep.Stragglers) != 0 {
		t.Fatalf("expected no stragglers for single-process report, got %+v", rep.Stragglers)
	}
	tbl := rep.Table()
	for _, want := range []string{"window (ms)", "GPU active (%)", "prefill share (%)", "decode share (%)", "eager kernel ratio (ratio)"} {
		if !strings.Contains(tbl, want) {
			t.Errorf("single-process replica table missing %q:\n%s", want, tbl)
		}
	}
	for _, forbid := range []string{"mean coll wait", "rank skew p50", "Straggler distribution"} {
		if strings.Contains(tbl, forbid) {
			t.Errorf("single-process replica table should omit %q:\n%s", forbid, tbl)
		}
	}
}
