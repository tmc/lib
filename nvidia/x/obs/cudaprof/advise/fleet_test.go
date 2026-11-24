package advise

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func makeSyntheticFleetSamples(prefix string, baseWindowMs, baseComputeMs, baseWaitMs, jitterPct float64, stragglers []string) []FleetSample {
	// Symmetric 5-tray offsets: -1.0, -0.5, 0, +0.5, +1.0 times jitterPct.
	offsets := []float64{-1.0, -0.5, 0.0, 0.5, 1.0}
	out := make([]FleetSample, len(offsets))
	for i, off := range offsets {
		scale := 1.0 + off*jitterPct/100.0
		straggler := ""
		if i < len(stragglers) {
			straggler = stragglers[i]
		}
		out[i] = FleetSample{
			Name:                    prefix + string(rune('0'+i)),
			Ranks:                   4,
			Collectives:             20,
			Steps:                   10,
			WindowNanos:             int64(math.Round(baseWindowMs * scale * 1e6)),
			MeanRankComputeNanos:    int64(math.Round(baseComputeMs * scale * 1e6)),
			MaxRankComputeNanos:     int64(math.Round(baseComputeMs * 1.05 * scale * 1e6)),
			MeanCollectiveWaitNanos: int64(math.Round(baseWaitMs * scale * 1e6)),
			MaxCollectiveWaitNanos:  int64(math.Round(baseWaitMs * 1.4 * scale * 1e6)),
			ExposedCommPct:          12.0 * scale,
			HasStepSkew:             true,
			SkewP50Nanos:            int64(math.Round(40.0 * scale * 1e3)),
			SkewP95Nanos:            int64(math.Round(80.0 * scale * 1e3)),
			SkewP99Nanos:            int64(math.Round(95.0 * scale * 1e3)),
			TotalLaunchRatePerSec:   12000.0 * scale,
			EagerKernels:            20,
			GraphedKernels:          80,
			EagerKernelRatio:        0.20 * scale,
			Straggler:               straggler,
		}
	}
	return out
}

func findReplicaMetric(t *testing.T, r FleetReport, key string) FleetMetricStats {
	t.Helper()
	for _, m := range r.Metrics {
		if m.Metric == key {
			return m
		}
	}
	t.Fatalf("metric %q not found in FleetReport", key)
	return FleetMetricStats{}
}

func findCompareMetric(t *testing.T, r FleetCompareReport, key string) FleetMetricComparison {
	t.Helper()
	for _, m := range r.Metrics {
		if m.Metric == key {
			return m
		}
	}
	t.Fatalf("metric %q not found in FleetCompareReport", key)
	return FleetMetricComparison{}
}

func TestAnalyzeReplicasNoiseFloor(t *testing.T) {
	samples := makeSyntheticFleetSamples("tray", 100.0, 70.0, 8.0, 1.0, []string{"TP2", "TP2", "TP2", "TP1", ""})
	rep := AnalyzeReplicas(samples)

	if rep.Replicas != 5 {
		t.Fatalf("Replicas = %d, want 5", rep.Replicas)
	}
	win := findReplicaMetric(t, rep, "window_ms")
	if win.Count != 5 {
		t.Fatalf("window count = %d, want 5", win.Count)
	}
	if math.Abs(win.Median-100.0) > 1e-6 || math.Abs(win.Mean-100.0) > 1e-6 {
		t.Errorf("window median/mean = %.4f/%.4f, want 100.0", win.Median, win.Mean)
	}
	if math.Abs(win.Min-99.0) > 1e-6 || math.Abs(win.Max-101.0) > 1e-6 {
		t.Errorf("window min/max = %.4f/%.4f, want 99.0/101.0", win.Min, win.Max)
	}
	if math.Abs(win.HalfRange-1.0) > 1e-6 {
		t.Errorf("window half_range = %.4f, want 1.0", win.HalfRange)
	}
	if math.Abs(win.IQR-1.0) > 1e-6 {
		t.Errorf("window IQR = %.4f, want 1.0", win.IQR)
	}
	wantStd := math.Sqrt((1.0 + 0.25 + 0 + 0.25 + 1.0) / 4.0)
	if math.Abs(win.StdDev-wantStd) > 1e-6 {
		t.Errorf("window stddev = %.6f, want %.6f", win.StdDev, wantStd)
	}
	if math.Abs(win.NoiseFloor-1.0) > 1e-6 {
		t.Errorf("window noise_floor = %.6f, want 1.0", win.NoiseFloor)
	}
	if math.Abs(win.CVPct-wantStd) > 1e-5 {
		t.Errorf("window cv_pct = %.6f, want %.6f", win.CVPct, wantStd)
	}

	// Straggler distribution: TP2 (3), (none) (1), TP1 (1).
	if len(rep.Stragglers) != 3 {
		t.Fatalf("stragglers = %+v, want 3 entries", rep.Stragglers)
	}
	if rep.Stragglers[0].Rank != "TP2" || rep.Stragglers[0].Count != 3 || math.Abs(rep.Stragglers[0].Share-0.6) > 1e-6 {
		t.Errorf("top straggler = %+v, want TP2 count=3 share=0.6", rep.Stragglers[0])
	}

	table := rep.Table()
	for _, want := range []string{"Fleet replica noise floor (5 capture(s))", "window (ms)", "Straggler distribution:", "TP2 3 (60%)"} {
		if !strings.Contains(table, want) {
			t.Errorf("table missing %q:\n%s", want, table)
		}
	}
}

func TestCompareFleetsSignalAndNoise(t *testing.T) {
	// Config A: 5 trays, ±1% jitter around 100ms window, 70ms compute, 8ms wait.
	a := makeSyntheticFleetSamples("a-tray", 100.0, 70.0, 8.0, 1.0, []string{"TP2", "TP2", "TP2", "TP2", "TP2"})
	// Config B: 5 trays, ±1% jitter.
	// - window drops 6% (94ms) -> clear SIGNAL (6x noise)
	// - compute moves only +0.4% (70.28ms) -> NOISE (0.4x noise)
	// - wait drops 25% (6ms) -> clear SIGNAL
	b := makeSyntheticFleetSamples("b-tray", 94.0, 70.28, 6.0, 1.0, []string{"TP0", "TP1", "TP2", "", ""})

	cmp := CompareFleets(a, b)

	win := findCompareMetric(t, cmp, "window_ms")
	if win.Verdict != FleetVerdictSignal {
		t.Errorf("window verdict = %s (delta=%.3f noise=%.3f ratio=%.2f), want SIGNAL",
			win.Verdict, win.Delta, win.PooledNoiseFloor, win.EffectNoiseRatio)
	}
	if win.Delta >= 0 || math.Abs(win.DeltaPct-(-6.0)) > 0.1 {
		t.Errorf("window delta = %.3f (%.2f%%), want -6.0ms (-6.0%%)", win.Delta, win.DeltaPct)
	}

	comp := findCompareMetric(t, cmp, "mean_rank_compute_ms")
	if comp.Verdict != FleetVerdictNoise {
		t.Errorf("compute verdict = %s (delta=%.3f noise=%.3f ratio=%.2f), want NOISE",
			comp.Verdict, comp.Delta, comp.PooledNoiseFloor, comp.EffectNoiseRatio)
	}

	wait := findCompareMetric(t, cmp, "mean_coll_wait_ms")
	if wait.Verdict != FleetVerdictSignal {
		t.Errorf("wait verdict = %s, want SIGNAL", wait.Verdict)
	}

	// Ensure JSON marshaling succeeds (no Inf/NaN).
	raw, err := json.Marshal(cmp)
	if err != nil {
		t.Fatalf("json.Marshal(FleetCompareReport): %v", err)
	}
	if !strings.Contains(string(raw), `"SIGNAL"`) || !strings.Contains(string(raw), `"NOISE"`) {
		t.Errorf("JSON missing verdicts: %s", raw)
	}

	table := cmp.Table()
	for _, want := range []string{"Fleet A/B comparison", "SIGNAL", "NOISE", "Stragglers A:", "Stragglers B:"} {
		if !strings.Contains(table, want) {
			t.Errorf("table missing %q:\n%s", want, table)
		}
	}
}

func TestCompareFleetsInsufficientReplicasAndZeroNoise(t *testing.T) {
	a := makeSyntheticFleetSamples("a", 100.0, 70.0, 8.0, 0.0, nil)
	b := makeSyntheticFleetSamples("b", 105.0, 70.0, 8.0, 0.0, nil)

	// Zero-noise replicas: moved metric is SIGNAL, unchanged metric is NOISE, JSON stays valid.
	cmp := CompareFleets(a, b)
	win := findCompareMetric(t, cmp, "window_ms")
	if win.Verdict != FleetVerdictSignal {
		t.Errorf("zero-noise moved metric verdict = %s, want SIGNAL", win.Verdict)
	}
	comp := findCompareMetric(t, cmp, "mean_rank_compute_ms")
	if comp.Verdict != FleetVerdictNoise {
		t.Errorf("zero-noise unchanged metric verdict = %s, want NOISE", comp.Verdict)
	}
	if _, err := json.Marshal(cmp); err != nil {
		t.Fatalf("json.Marshal zero-noise: %v", err)
	}
	if !strings.Contains(cmp.Table(), "inf") {
		t.Errorf("expected 'inf' in zero-noise moved table:\n%s", cmp.Table())
	}

	// Single capture on arm A -> INSUFFICIENT_REPLICAS.
	ins := CompareFleets(a[:1], b)
	if got := findCompareMetric(t, ins, "window_ms").Verdict; got != FleetVerdictInsufficientReplicas {
		t.Errorf("single-replica verdict = %s, want INSUFFICIENT_REPLICAS", got)
	}
}

func TestSummarizeFleetCaptureAndWindow(t *testing.T) {
	// Two ranks on one clock, 3 steps; rank1 is late by 50us in step 0..2.
	// Step 0: [1000us..1500us], Step 1: [2000us..2500us], Step 2: [3000us..3500us].
	buildRank := func(extra uint64) *obsprofcore.Capture {
		var samples []*profile.Sample
		for step := uint64(0); step < 3; step++ {
			base := (step + 1) * 1_000_000
			gemmEnd := base + 300_000 + extra
			// One eager kernel + one graphed collective kernel.
			eager := microKernelSample("gemm_bf16", 7, base, gemmEnd, int(2*step+1))
			graphed := microKernelSample("ncclDevKernel_AllReduce_Sum", 7, gemmEnd+10_000, base+500_000, int(2*step+2))
			graphed.NumLabel["graph_id"] = []int64{1}
			samples = append(samples, eager, graphed)
		}
		return &obsprofcore.Capture{Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		}}
	}

	ranks := []Rank{
		{Name: "TP0", Capture: buildRank(0)},
		{Name: "TP1", Capture: buildRank(50_000)},
	}

	sample, err := SummarizeFleetCapture("tray0.pprof", ranks, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture: %v", err)
	}
	if sample.Ranks != 2 || sample.Collectives != 3 {
		t.Fatalf("ranks=%d collectives=%d, want 2 and 3", sample.Ranks, sample.Collectives)
	}
	if sample.Straggler != "TP1" {
		t.Errorf("straggler = %q, want TP1", sample.Straggler)
	}
	if sample.EagerKernels != 6 || sample.GraphedKernels != 6 || math.Abs(sample.EagerKernelRatio-0.5) > 1e-6 {
		t.Errorf("eager=%d graphed=%d ratio=%.3f, want 6, 6, 0.5", sample.EagerKernels, sample.GraphedKernels, sample.EagerKernelRatio)
	}
	if sample.MeanCollectiveWaitNanos <= 0 || sample.ExposedCommPct <= 0 {
		t.Errorf("expected positive wait (%d) and exposed comm (%.2f%%)", sample.MeanCollectiveWaitNanos, sample.ExposedCommPct)
	}

	// Window filter keeping only step 2 ([2900us..3600us]).
	keep := func(start, end uint64) bool {
		return start >= 2_900_000 && end <= 3_600_000
	}
	ranks[0].Keep = keep
	ranks[1].Keep = keep
	winSample, err := SummarizeFleetCapture("tray0-win.pprof", ranks, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture(window): %v", err)
	}
	if winSample.Collectives != 1 {
		t.Errorf("windowed collectives = %d, want 1", winSample.Collectives)
	}
	if winSample.WindowNanos != 500_000 {
		t.Errorf("windowed WindowNanos = %d, want 500000", winSample.WindowNanos)
	}
}
