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
	if got := sample.CollectiveByKernel["ncclDevKernel_AllReduce_Sum"]; got != 3 {
		t.Errorf("CollectiveByKernel[ncclDevKernel_AllReduce_Sum] = %d, want 3 (map=%v)", got, sample.CollectiveByKernel)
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
	if got := winSample.CollectiveByKernel["ncclDevKernel_AllReduce_Sum"]; got != 1 {
		t.Errorf("windowed CollectiveByKernel[ncclDevKernel_AllReduce_Sum] = %d, want 1", got)
	}
	if winSample.WindowNanos != 500_000 {
		t.Errorf("windowed WindowNanos = %d, want 500000", winSample.WindowNanos)
	}
}

func TestFleetReplicaComparability(t *testing.T) {
	cloneWithKernels := func(base []FleetSample) []FleetSample {
		out := make([]FleetSample, len(base))
		for i, s := range base {
			s.Collectives = 6720
			s.Steps = 128
			s.CollectiveByKernel = map[string]int{
				"all_reduce_1shot_push_kernel": 4480,
				"all_reduce_2shot_kernel":      2240,
			}
			out[i] = s
		}
		return out
	}

	tests := []struct {
		name           string
		build          func() []FleetSample
		wantComparable bool
		wantKinds      []string
		wantSubstrings []string
	}{
		{
			name: "comparable 5-tray replicas",
			build: func() []FleetSample {
				return cloneWithKernels(makeSyntheticFleetSamples("tray", 100.0, 70.0, 8.0, 1.0, nil))
			},
			wantComparable: true,
		},
		{
			name: "comparable 5-tray within 5% launch-rate spread",
			build: func() []FleetSample {
				// ±2% jitter gives 4% total spread (<= 5%).
				return cloneWithKernels(makeSyntheticFleetSamples("tray", 100.0, 70.0, 8.0, 2.0, nil))
			},
			wantComparable: true,
		},
		{
			name: "split-batch outlier 11508 vs 6720 collectives",
			build: func() []FleetSample {
				s := cloneWithKernels(makeSyntheticFleetSamples("tray", 100.0, 70.0, 8.0, 1.0, nil))
				s[4].Collectives = 11508
				s[4].CollectiveByKernel = map[string]int{
					"all_reduce_1shot_push_kernel": 7672,
					"all_reduce_2shot_kernel":      3836,
				}
				return s
			},
			wantComparable: false,
			wantKinds:      []string{"collectives", "collective_kernel", "collective_kernel"},
			wantSubstrings: []string{
				"INCOMPARABLE",
				"6720",
				"11508",
				"all_reduce_1shot_push_kernel",
				"4480",
				"7672",
				"all_reduce_2shot_kernel",
				"2240",
				"3836",
				"tray4",
			},
		},
		{
			name: "decode-step mismatch within replicas",
			build: func() []FleetSample {
				s := cloneWithKernels(makeSyntheticFleetSamples("tray", 100.0, 70.0, 8.0, 1.0, nil))
				s[2].Steps = 64
				return s
			},
			wantComparable: false,
			wantKinds:      []string{"steps"},
			wantSubstrings: []string{"INCOMPARABLE", "steps", "128", "64", "tray2"},
		},
		{
			name: "launch-rate drift > 5% on 5-tray outlier",
			build: func() []FleetSample {
				s := cloneWithKernels(makeSyntheticFleetSamples("tray", 100.0, 70.0, 8.0, 0.5, nil))
				s[3].TotalLaunchRatePerSec = 12840 // +7% vs 12000 median
				return s
			},
			wantComparable: false,
			wantKinds:      []string{"launch_rate"},
			wantSubstrings: []string{"INCOMPARABLE", "launch_rate", "tray3"},
		},
		{
			name: "launch-rate drift > 5% between 2 replicas",
			build: func() []FleetSample {
				s := cloneWithKernels(makeSyntheticFleetSamples("tray", 100.0, 70.0, 8.0, 0.0, nil))[:2]
				s[0].TotalLaunchRatePerSec = 10000
				s[1].TotalLaunchRatePerSec = 10600 // 5.8% spread
				return s
			},
			wantComparable: false,
			wantKinds:      []string{"launch_rate"},
			wantSubstrings: []string{"INCOMPARABLE", "launch_rate"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep := AnalyzeReplicas(tt.build())
			if rep.Comparable != tt.wantComparable {
				t.Fatalf("Comparable = %v, want %v (issues: %+v)", rep.Comparable, tt.wantComparable, rep.ComparabilityIssues)
			}
			if len(rep.ComparabilityIssues) != len(tt.wantKinds) {
				t.Fatalf("len(ComparabilityIssues) = %d, want %d: %+v", len(rep.ComparabilityIssues), len(tt.wantKinds), rep.ComparabilityIssues)
			}
			for i, kind := range tt.wantKinds {
				if rep.ComparabilityIssues[i].Kind != kind {
					t.Errorf("issue[%d].Kind = %q, want %q", i, rep.ComparabilityIssues[i].Kind, kind)
				}
			}
			table := rep.Table()
			if tt.wantComparable && strings.Contains(table, "INCOMPARABLE") {
				t.Errorf("comparable table should not contain INCOMPARABLE:\n%s", table)
			}
			for _, sub := range tt.wantSubstrings {
				if !strings.Contains(table, sub) {
					t.Errorf("table missing %q:\n%s", sub, table)
				}
			}
		})
	}
}

func TestFleetABComparability(t *testing.T) {
	makeArm := func(prefix string, steps, collectives int, kernels map[string]int, launchRate float64) []FleetSample {
		s := makeSyntheticFleetSamples(prefix, 100.0, 70.0, 8.0, 1.0, nil)
		for i := range s {
			s[i].Steps = steps
			s[i].Collectives = collectives
			s[i].TotalLaunchRatePerSec = launchRate * (1.0 + float64(i-2)*0.005)
			if kernels != nil {
				km := make(map[string]int, len(kernels))
				for k, v := range kernels {
					km[k] = v
				}
				s[i].CollectiveByKernel = km
			}
		}
		return s
	}

	baseKernels := map[string]int{
		"all_reduce_1shot_push_kernel": 4480,
		"all_reduce_2shot_kernel":      2240,
	}

	tests := []struct {
		name           string
		a, b           []FleetSample
		wantComparable bool
		wantScopes     []string
		wantKinds      []string
		wantSubstrings []string
	}{
		{
			name:           "comparable A vs B even with different launch rate",
			a:              makeArm("a", 128, 6720, baseKernels, 12000),
			b:              makeArm("b", 128, 6720, baseKernels, 14500),
			wantComparable: true,
		},
		{
			name:           "decode-step mismatch across A vs B",
			a:              makeArm("a", 128, 6720, baseKernels, 12000),
			b:              makeArm("b", 96, 6720, baseKernels, 12000),
			wantComparable: false,
			wantScopes:     []string{"A vs B"},
			wantKinds:      []string{"steps"},
			wantSubstrings: []string{"INCOMPARABLE", "A vs B", "128", "96"},
		},
		{
			name: "split-batch outlier in arm B",
			a:    makeArm("a", 128, 6720, baseKernels, 12000),
			b: func() []FleetSample {
				b := makeArm("b", 128, 6720, baseKernels, 12000)
				b[4].Collectives = 11508
				b[4].CollectiveByKernel["all_reduce_1shot_push_kernel"] = 7672
				b[4].CollectiveByKernel["all_reduce_2shot_kernel"] = 3836
				return b
			}(),
			wantComparable: false,
			wantScopes:     []string{"B", "B", "B"},
			wantKinds:      []string{"collectives", "collective_kernel", "collective_kernel"},
			wantSubstrings: []string{"INCOMPARABLE", "11508", "all_reduce_1shot_push_kernel", "b4"},
		},
		{
			name: "collective kernel shift across A vs B",
			a:    makeArm("a", 128, 6720, baseKernels, 12000),
			b: makeArm("b", 128, 6720, map[string]int{
				"all_reduce_1shot_push_kernel": 6720,
			}, 12000),
			wantComparable: false,
			wantScopes:     []string{"A vs B", "A vs B"},
			wantKinds:      []string{"collective_kernel", "collective_kernel"},
			wantSubstrings: []string{"INCOMPARABLE", "all_reduce_1shot_push_kernel", "all_reduce_2shot_kernel"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cmp := CompareFleets(tt.a, tt.b)
			if cmp.Comparable != tt.wantComparable {
				t.Fatalf("Comparable = %v, want %v (issues: %+v)", cmp.Comparable, tt.wantComparable, cmp.ComparabilityIssues)
			}
			if len(cmp.ComparabilityIssues) != len(tt.wantKinds) {
				t.Fatalf("len(ComparabilityIssues) = %d, want %d: %+v", len(cmp.ComparabilityIssues), len(tt.wantKinds), cmp.ComparabilityIssues)
			}
			for i, kind := range tt.wantKinds {
				if cmp.ComparabilityIssues[i].Kind != kind {
					t.Errorf("issue[%d].Kind = %q, want %q", i, cmp.ComparabilityIssues[i].Kind, kind)
				}
				if cmp.ComparabilityIssues[i].Scope != tt.wantScopes[i] {
					t.Errorf("issue[%d].Scope = %q, want %q", i, cmp.ComparabilityIssues[i].Scope, tt.wantScopes[i])
				}
			}
			table := cmp.Table()
			for _, sub := range tt.wantSubstrings {
				if !strings.Contains(table, sub) {
					t.Errorf("table missing %q:\n%s", sub, table)
				}
			}
			raw, err := json.Marshal(cmp)
			if err != nil {
				t.Fatalf("json.Marshal: %v", err)
			}
			if tt.wantComparable && !strings.Contains(string(raw), `"comparable":true`) {
				t.Errorf("JSON missing comparable:true: %s", raw)
			}
			if !tt.wantComparable && !strings.Contains(string(raw), `"comparable":false`) {
				t.Errorf("JSON missing comparable:false: %s", raw)
			}
		})
	}
}

func TestSummarizeFleetCaptureEagerWindowSkew(t *testing.T) {
	// Two ranks on one clock:
	// - Eager window [1ms..4ms): 3 eager steps (graph_id=0) with collective
	//   arrival skews of 40us, 60us, 100us on TP1.
	// - Graph window [10ms..13ms): 2 graphed steps (graph_id=1) with 20us skew.
	// Selecting only the eager window must still populate HasStepSkew and
	// SkewP50/P95/P99 from the matched eager collectives rather than N=0.
	buildRank := func(eagerExtras []uint64, graphExtra uint64) *obsprofcore.Capture {
		var samples []*profile.Sample
		corr := 1
		for i, extra := range eagerExtras {
			base := uint64(i+1) * 1_000_000
			gemmEnd := base + 200_000 + extra
			samples = append(samples,
				microKernelSample("gemm_bf16", 7, base, gemmEnd, corr),
				microKernelSample("custom_all_reduce_bf16", 7, gemmEnd+10_000, base+500_000, corr+1),
			)
			corr += 2
		}
		for i := range 2 {
			base := uint64(10+i) * 1_000_000
			gemmEnd := base + 200_000 + graphExtra
			g1 := microKernelSample("gemm_bf16", 7, base, gemmEnd, corr)
			g1.NumLabel["graph_id"] = []int64{1}
			g2 := microKernelSample("custom_all_reduce_bf16", 7, gemmEnd+10_000, base+500_000, corr+1)
			g2.NumLabel["graph_id"] = []int64{1}
			samples = append(samples, g1, g2)
			corr += 2
		}
		return &obsprofcore.Capture{Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		}}
	}

	eagerWindow := func(start, end uint64) bool {
		return start >= 900_000 && end <= 4_000_000
	}
	ranks := []Rank{
		{Name: "TP0", Capture: buildRank([]uint64{0, 0, 0}, 0), Keep: eagerWindow},
		{Name: "TP1", Capture: buildRank([]uint64{40_000, 60_000, 100_000}, 20_000), Keep: eagerWindow},
	}

	sample, err := SummarizeFleetCapture("eager-win.pprof", ranks, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture(eager window): %v", err)
	}
	if sample.Collectives != 3 {
		t.Fatalf("collectives = %d, want 3", sample.Collectives)
	}
	if !sample.HasStepSkew {
		t.Fatalf("HasStepSkew = false, want true for eager-only window with matched collectives")
	}
	if sample.SkewP50Nanos != 60_000 || sample.SkewP95Nanos != 100_000 || sample.SkewP99Nanos != 100_000 {
		t.Errorf("eager skew p50/p95/p99 = %d/%d/%d, want 60000/100000/100000",
			sample.SkewP50Nanos, sample.SkewP95Nanos, sample.SkewP99Nanos)
	}
	if sample.EagerKernels != 12 || sample.GraphedKernels != 0 || math.Abs(sample.EagerKernelRatio-1.0) > 1e-6 {
		t.Errorf("eager=%d graphed=%d ratio=%.3f, want 12, 0, 1.0", sample.EagerKernels, sample.GraphedKernels, sample.EagerKernelRatio)
	}
	if sample.Straggler != "TP1" {
		t.Errorf("straggler = %q, want TP1", sample.Straggler)
	}

	rep := AnalyzeReplicas([]FleetSample{sample, sample})
	for _, key := range []string{"skew_p50_us", "skew_p95_us", "skew_p99_us"} {
		m := findReplicaMetric(t, rep, key)
		if m.Count != 2 || m.Median <= 0 {
			t.Errorf("replica metric %s = count %d median %.1f, want count 2 and median > 0", key, m.Count, m.Median)
		}
	}
}

func TestFleetComparabilityBuildWindowAnnotateGraphsAndTolerance(t *testing.T) {
	makeArm := func(prefix string, steps, collectives int, buildVer, windowName string, annotate bool) []FleetSample {
		s := makeSyntheticFleetSamples(prefix, 100.0, 70.0, 8.0, 1.0, nil)
		for i := range s {
			s[i].Steps = steps
			s[i].Collectives = collectives
			s[i].CollectiveByKernel = map[string]int{
				"all_reduce_1shot_push_kernel": collectives,
			}
			s[i].BuildVersion = buildVer
			s[i].WindowName = windowName
			s[i].AnnotateGraphs = annotate
		}
		return s
	}

	t.Run("pair-relative tolerance allows <=5% step and collective jitter", func(t *testing.T) {
		a := makeArm("a", 128, 6720, "rev-aaa", "steady", false)
		b := makeArm("b", 126, 6650, "rev-aaa", "steady", false) // 1.6% step diff, 1.0% collective diff
		a[0].Steps = 127                                          // 0.8% replica jitter
		a[0].Collectives = 6700
		a[0].CollectiveByKernel["all_reduce_1shot_push_kernel"] = 6700

		cmp := CompareFleets(a, b)
		if !cmp.Comparable {
			t.Fatalf("expected Comparable=true within 5%% tolerance, got issues: %+v", cmp.ComparabilityIssues)
		}
	})

	t.Run("refuses annotated vs unannotated across A vs B", func(t *testing.T) {
		a := makeArm("a", 128, 6720, "rev-aaa", "steady", true)
		b := makeArm("b", 128, 6720, "rev-aaa", "steady", false)
		cmp := CompareFleets(a, b)
		if cmp.Comparable {
			t.Fatal("expected Comparable=false for annotated vs unannotated captures")
		}
		if len(cmp.ComparabilityIssues) != 1 || cmp.ComparabilityIssues[0].Kind != "annotate_graphs" || cmp.ComparabilityIssues[0].Scope != "A vs B" {
			t.Fatalf("unexpected issues: %+v", cmp.ComparabilityIssues)
		}
		if !strings.Contains(cmp.Table(), "annotate_graphs") {
			t.Errorf("table missing annotate_graphs warning:\n%s", cmp.Table())
		}
	})

	t.Run("refuses mixed annotate_graphs within replicas", func(t *testing.T) {
		r := makeArm("r", 128, 6720, "rev-aaa", "steady", false)
		r[4].AnnotateGraphs = true
		rep := AnalyzeReplicas(r)
		if rep.Comparable {
			t.Fatal("expected Comparable=false for mixed annotate_graphs in replicas")
		}
		if len(rep.ComparabilityIssues) != 1 || rep.ComparabilityIssues[0].Kind != "annotate_graphs" {
			t.Fatalf("unexpected issues: %+v", rep.ComparabilityIssues)
		}
	})

	t.Run("warns explicitly when build_version or window_name differs", func(t *testing.T) {
		a := makeArm("a", 128, 6720, "rev-old", "prefill", false)
		b := makeArm("b", 128, 6720, "rev-new", "decode", false)
		cmp := CompareFleets(a, b)
		if cmp.Comparable {
			t.Fatal("expected Comparable=false for differing build_version and window_name")
		}
		if len(cmp.ComparabilityIssues) != 2 {
			t.Fatalf("len(issues) = %d, want 2: %+v", len(cmp.ComparabilityIssues), cmp.ComparabilityIssues)
		}
		if cmp.ComparabilityIssues[0].Kind != "build_version" || cmp.ComparabilityIssues[1].Kind != "window_name" {
			t.Fatalf("issue kinds = (%s, %s), want (build_version, window_name)", cmp.ComparabilityIssues[0].Kind, cmp.ComparabilityIssues[1].Kind)
		}
		table := cmp.Table()
		for _, want := range []string{"build_version", "rev-old", "rev-new", "window_name", "prefill", "decode"} {
			if !strings.Contains(table, want) {
				t.Errorf("table missing %q:\n%s", want, table)
			}
		}
	})

	t.Run("SummarizeFleetCapture extracts build_version and annotate_graphs from capture-status.json", func(t *testing.T) {
		status := []byte(`{"status":{"cudaprof":{"revision":"983b9e784a"},"annotate_graphs":{"mode":"on","active":true}}}`)
		buildRank := func() *obsprofcore.Capture {
			s0 := microKernelSample("gemm_bf16", 7, 1_000_000, 1_300_000, 1)
			s1 := microKernelSample("ncclDevKernel_AllReduce_Sum", 7, 1_310_000, 1_500_000, 2)
			s1.NumLabel["graph_id"] = []int64{1}
			return &obsprofcore.Capture{
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
					Sample:     []*profile.Sample{s0, s1},
				},
				Files: map[string][]byte{"capture-status.json": status},
			}
		}
		sample, err := SummarizeFleetCapture("tray0", []Rank{{Name: "TP0", Capture: buildRank()}, {Name: "TP1", Capture: buildRank()}}, AlignClock)
		if err != nil {
			t.Fatalf("SummarizeFleetCapture: %v", err)
		}
		if sample.BuildVersion != "983b9e784a" || !sample.AnnotateGraphs {
			t.Errorf("metadata = (BuildVersion=%q, AnnotateGraphs=%v), want (983b9e784a, true)", sample.BuildVersion, sample.AnnotateGraphs)
		}
	})
}
