package advise

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestFleetKernelClass(t *testing.T) {
	tests := []struct {
		name string
		want string
	}{
		{"all_reduce_1shot_push_kernel", "collective"},
		{"ncclDevKernel_AllReduce_Sum", "collective"},
		{"allreduce_residual_rmsnorm", "collective"},
		{"fused_moe_kernel_bf16", "moe"},
		{"ds4_moe_expert_dispatch", "moe"},
		{"flash_fwd_bf16_hd128", "attention"},
		{"decode_mla_kernel", "attention"},
		{"nvjet_tst_128x128_bf16", "gemm"},
		{"cutlass::gemm::device::GemmUniversal", "gemm"},
		{"gemm_bf16_tn", "gemm"},
		{"swiglu_act_kernel", "elementwise"},
		{"rms_norm_bf16", "elementwise"},
		{"rotary_embedding_kernel", "elementwise"},
		{"custom_misc_dispatch", "other"},
	}
	for _, tt := range tests {
		got := fleetKernelClass(timeline.Event{Subtype: "kernel", Name: tt.name})
		if got != tt.want {
			t.Errorf("fleetKernelClass(%q) = %q, want %q", tt.name, got, tt.want)
		}
	}
}

func makeHealthyTraySample(name string, jitter float64) FleetSample {
	s := 1.0 + jitter
	mkRankClasses := func(scale float64) map[string]float64 {
		return map[string]float64{
			"gemm":        30.0 * scale,
			"attention":   15.0 * scale,
			"moe":         10.0 * scale,
			"elementwise": 4.0 * scale,
			"collective":  8.0 * scale,
			"other":       2.0 * scale,
		}
	}
	return FleetSample{
		Name:        name,
		Ranks:       4,
		Steps:       128,
		Collectives: 6720,
		CollectiveByKernel: map[string]int{
			"all_reduce_1shot_push_kernel": 6720,
		},
		WindowNanos:             int64(math.Round(100.0 * s * 1e6)),
		MeanRankComputeNanos:    int64(math.Round(61.0 * s * 1e6)),
		MaxRankComputeNanos:     int64(math.Round(62.0 * s * 1e6)),
		MeanCollectiveWaitNanos: int64(math.Round(3.0 * s * 1e6)),
		MaxCollectiveWaitNanos:  int64(math.Round(4.0 * s * 1e6)),
		ExposedCommPct:          10.0 * s,
		HasIKET:                 true,
		IKETTransferMS:          2.0 * s,
		IKETSpinMS:              1.5 * s,
		RankIKETTransferMS: map[string]float64{
			"TP0": 2.0 * s, "TP1": 2.0 * s, "TP2": 2.0 * s, "TP3": 2.0 * s,
		},
		RankIKETSpinMS: map[string]float64{
			"TP0": 1.5 * s, "TP1": 1.5 * s, "TP2": 1.5 * s, "TP3": 1.5 * s,
		},
		ComputeByClass: mkRankClasses(s),
		RankComputeByClass: map[string]map[string]float64{
			"TP0": mkRankClasses(s),
			"TP1": mkRankClasses(s),
			"TP2": mkRankClasses(s),
			"TP3": mkRankClasses(s),
		},
		SMClockMHz:  1980,
		MemClockMHz: 8000,
		RankSMClockMHz: map[string]float64{
			"TP0": 1980, "TP1": 1980, "TP2": 1980, "TP3": 1980,
		},
		RankMemClockMHz: map[string]float64{
			"TP0": 8000, "TP1": 8000, "TP2": 8000, "TP3": 8000,
		},
	}
}

func TestDiagnoseFleetHardwareAllBuckets(t *testing.T) {
	// 3 healthy trays forming the clean fleet baseline.
	dpm01 := makeHealthyTraySample("dpm-01", -0.005)
	dpm02 := makeHealthyTraySample("dpm-02", 0.000)
	dpm03 := makeHealthyTraySample("dpm-03", 0.005)

	// dpm-16: exact split-batch false-alarm case (11508 vs 6720 collectives).
	// Compute and window look much larger because it ran more batches, NOT because GPUs were slow.
	dpm16 := makeHealthyTraySample("dpm-16", 0.0)
	dpm16.Collectives = 11508
	dpm16.CollectiveByKernel["all_reduce_1shot_push_kernel"] = 11508
	dpm16.WindowNanos = 165_000_000
	dpm16.ComputeByClass["gemm"] = 51.0
	dpm16.ComputeByClass["collective"] = 14.0

	// dpm-05: TP1 clock-capped (SM clock dropped from 1980 -> 1420 MHz, gemm +40% slower on TP1).
	dpm05 := makeHealthyTraySample("dpm-05", 0.0)
	dpm05.Straggler = "TP1"
	dpm05.RankSMClockMHz["TP1"] = 1420
	dpm05.RankComputeByClass["TP1"]["gemm"] = 42.0
	dpm05.RankComputeByClass["TP1"]["attention"] = 20.5
	dpm05.ComputeByClass["gemm"] = (30 + 42 + 30 + 30) / 4.0

	// dpm-08: NVLink lane suspect on TP2 (IKET active transfer time elevated, distinct from spin).
	dpm08 := makeHealthyTraySample("dpm-08", 0.0)
	dpm08.IKETTransferMS = 3.2
	dpm08.RankIKETTransferMS["TP2"] = 4.8
	dpm08.ComputeByClass["collective"] = 11.0
	dpm08.RankComputeByClass["TP2"]["collective"] = 13.5

	// dpm-09: host-or-other slowdown (gemm/attention match fleet median, clocks 1980MHz,
	// IKET transfer is normal 2.0ms, but IKET spin is high and window is +18% slower).
	dpm09 := makeHealthyTraySample("dpm-09", 0.0)
	dpm09.Straggler = "TP1"
	dpm09.WindowNanos = 118_000_000
	dpm09.MeanCollectiveWaitNanos = 9_000_000
	dpm09.IKETSpinMS = 4.5
	dpm09.RankIKETSpinMS["TP0"] = 5.0
	dpm09.RankIKETSpinMS["TP2"] = 5.0
	dpm09.RankIKETSpinMS["TP3"] = 5.0
	dpm09.ComputeByClass["collective"] = 11.5 // slower collective, but IKET shows transfer normal & spin high!

	diag := DiagnoseFleetHardware([]FleetSample{dpm01, dpm02, dpm03, dpm16, dpm05, dpm08, dpm09})

	if diag.Trays != 7 {
		t.Fatalf("Trays = %d, want 7", diag.Trays)
	}
	if diag.BaselineTrays != 6 {
		t.Fatalf("BaselineTrays = %d, want 6 (dpm-16 excluded)", diag.BaselineTrays)
	}
	if len(diag.ExcludedTrays) != 1 || diag.ExcludedTrays[0] != "dpm-16" {
		t.Fatalf("ExcludedTrays = %v, want [dpm-16]", diag.ExcludedTrays)
	}

	byTray := make(map[string]TrayHardwareDiagnosis, len(diag.Findings))
	for _, f := range diag.Findings {
		byTray[f.Tray] = f
	}

	wantTray := map[string]HardwareDiagnosisKind{
		"dpm-01": HardwareDiagnosisHealthy,
		"dpm-02": HardwareDiagnosisHealthy,
		"dpm-03": HardwareDiagnosisHealthy,
		"dpm-16": HardwareDiagnosisWorkloadSplitBatch,
		"dpm-05": HardwareDiagnosisClockCap,
		"dpm-08": HardwareDiagnosisNVLinkLaneSuspect,
		"dpm-09": HardwareDiagnosisHostOrOther,
	}
	for tray, want := range wantTray {
		got := byTray[tray]
		if got.Diagnosis != want {
			t.Errorf("tray %s: diagnosis = %q, want %q (detail: %s)", tray, got.Diagnosis, want, got.Detail)
		}
	}

	// Verify per-rank granularity on dpm-05 (only TP1 is clock-cap; TP0/2/3 healthy).
	for _, rk := range byTray["dpm-05"].Ranks {
		want := HardwareDiagnosisHealthy
		if rk.Rank == "TP1" {
			want = HardwareDiagnosisClockCap
		}
		if rk.Diagnosis != want {
			t.Errorf("dpm-05 rank %s: diagnosis = %q, want %q (detail: %s)", rk.Rank, rk.Diagnosis, want, rk.Detail)
		}
	}

	// Verify per-rank granularity on dpm-08 (TP2 is nvlink-lane-suspect).
	foundTP2NVLink := false
	for _, rk := range byTray["dpm-08"].Ranks {
		if rk.Rank == "TP2" && rk.Diagnosis == HardwareDiagnosisNVLinkLaneSuspect {
			foundTP2NVLink = true
		}
	}
	if !foundTP2NVLink {
		t.Errorf("dpm-08 expected TP2 rank diagnosis = nvlink-lane-suspect, got %+v", byTray["dpm-08"].Ranks)
	}

	// Verify Table() renders all 5 diagnosis labels and per-rank outliers.
	tbl := diag.Table()
	for _, want := range []string{
		"Fleet hardware diagnosis (7 tray(s); 6 in baseline, 1 excluded: dpm-16)",
		"workload-split-batch",
		"clock-cap",
		"nvlink-lane-suspect",
		"host-or-other-slowdown",
		"healthy",
		"Per-rank outlier diagnoses:",
		"dpm-05",
		"TP1",
		"dpm-08",
		"TP2",
	} {
		if !strings.Contains(tbl, want) {
			t.Errorf("Table() missing %q:\n%s", want, tbl)
		}
	}

	// Verify JSON round-trip.
	raw, err := json.Marshal(diag)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var roundTrip FleetHardwareDiagnosis
	if err := json.Unmarshal(raw, &roundTrip); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if roundTrip.BaselineTrays != 6 || len(roundTrip.Findings) != 7 {
		t.Errorf("round-trip mismatch: %+v", roundTrip)
	}
}

func TestDiagnoseFleetHardwareMemClockCapAndNoIKETCollective(t *testing.T) {
	t0 := makeHealthyTraySample("tray-0", 0)
	t1 := makeHealthyTraySample("tray-1", 0)
	t2 := makeHealthyTraySample("tray-2", 0)
	for _, s := range []*FleetSample{&t0, &t1, &t2} {
		s.HasIKET = false
		s.IKETTransferMS = 0
		s.IKETSpinMS = 0
		s.RankIKETTransferMS = nil
		s.RankIKETSpinMS = nil
		s.RankComputeByClass = nil
		s.RankSMClockMHz = nil
		s.RankMemClockMHz = nil
	}

	// tray-mem: memory clock dropped 8000 -> 5200 MHz, attention slowed +25%.
	tMem := t0
	tMem.Name = "tray-mem"
	tMem.MemClockMHz = 5200
	tMem.ComputeByClass = map[string]float64{
		"gemm": 30, "attention": 18.75, "moe": 10, "elementwise": 4, "collective": 8, "other": 2,
	}

	// tray-coll: collective class +35% slower without IKET -> nvlink-lane-suspect.
	tColl := t0
	tColl.Name = "tray-coll"
	tColl.ComputeByClass = map[string]float64{
		"gemm": 30, "attention": 15, "moe": 10, "elementwise": 4, "collective": 10.8, "other": 2,
	}

	diag := DiagnoseFleetHardware([]FleetSample{t0, t1, t2, tMem, tColl})
	byTray := make(map[string]TrayHardwareDiagnosis)
	for _, f := range diag.Findings {
		byTray[f.Tray] = f
	}
	if byTray["tray-mem"].Diagnosis != HardwareDiagnosisClockCap {
		t.Errorf("tray-mem diagnosis = %q, want clock-cap (detail: %s)", byTray["tray-mem"].Diagnosis, byTray["tray-mem"].Detail)
	}
	if byTray["tray-coll"].Diagnosis != HardwareDiagnosisNVLinkLaneSuspect {
		t.Errorf("tray-coll diagnosis = %q, want nvlink-lane-suspect (detail: %s)", byTray["tray-coll"].Diagnosis, byTray["tray-coll"].Detail)
	}
}

func TestSummarizeFleetCaptureExtractsClassesAndClocks(t *testing.T) {
	statusJSON, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"phase_receipt": map[string]any{
				"edges": []any{
					map[string]any{
						"gpu": map[string]any{
							"devices": []any{
								map[string]any{"index": 0, "sm_clock_mhz": 1980, "mem_clock_mhz": 8000},
								map[string]any{"index": 1, "sm_clock_mhz": 1440, "mem_clock_mhz": 7900},
							},
						},
					},
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	makeRankCapture := func(dev int64, gemmNs uint64) *obsprofcore.Capture {
		s1 := microKernelSample("gemm_bf16_tn", 7, 1_000_000, 1_000_000+gemmNs, 1)
		s1.NumLabel["device"] = []int64{dev}
		s2 := microKernelSample("flash_fwd_attention", 7, 2_000_000, 2_500_000, 2)
		s2.NumLabel["device"] = []int64{dev}
		s3 := microKernelSample("fused_moe_kernel", 7, 3_000_000, 3_200_000, 3)
		s3.NumLabel["device"] = []int64{dev}
		s4 := microKernelSample("rms_norm_bf16", 7, 4_000_000, 4_100_000, 4)
		s4.NumLabel["device"] = []int64{dev}
		s5 := microKernelSample("all_reduce_1shot_push_kernel", 7, 5_000_000, 5_300_000, 5)
		s5.NumLabel["device"] = []int64{dev}
		return &obsprofcore.Capture{
			Profile: &profile.Profile{
				Sample: []*profile.Sample{s1, s2, s3, s4, s5},
			},
			Files: map[string][]byte{
				"capture-status.json": statusJSON,
			},
		}
	}

	ranks := []Rank{
		{Name: "TP0", Capture: makeRankCapture(0, 400_000)},
		{Name: "TP1", Capture: makeRankCapture(1, 600_000)},
	}
	sample, err := SummarizeFleetCapture("dpm-05", ranks, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture: %v", err)
	}

	if math.Abs(sample.ComputeByClass["gemm"]-0.5) > 1e-6 {
		t.Errorf("ComputeByClass[gemm] = %v, want 0.5", sample.ComputeByClass["gemm"])
	}
	if math.Abs(sample.ComputeByClass["attention"]-0.5) > 1e-6 {
		t.Errorf("ComputeByClass[attention] = %v, want 0.5", sample.ComputeByClass["attention"])
	}
	if math.Abs(sample.ComputeByClass["moe"]-0.2) > 1e-6 {
		t.Errorf("ComputeByClass[moe] = %v, want 0.2", sample.ComputeByClass["moe"])
	}
	if math.Abs(sample.ComputeByClass["elementwise"]-0.1) > 1e-6 {
		t.Errorf("ComputeByClass[elementwise] = %v, want 0.1", sample.ComputeByClass["elementwise"])
	}
	if math.Abs(sample.ComputeByClass["collective"]-0.3) > 1e-6 {
		t.Errorf("ComputeByClass[collective] = %v, want 0.3", sample.ComputeByClass["collective"])
	}
	if math.Abs(sample.RankComputeByClass["TP1"]["gemm"]-0.6) > 1e-6 {
		t.Errorf("RankComputeByClass[TP1][gemm] = %v, want 0.6", sample.RankComputeByClass["TP1"]["gemm"])
	}
	if sample.RankSMClockMHz["TP0"] != 1980 || sample.RankSMClockMHz["TP1"] != 1440 {
		t.Errorf("RankSMClockMHz = %v, want TP0=1980 TP1=1440", sample.RankSMClockMHz)
	}
	if sample.RankMemClockMHz["TP0"] != 8000 || sample.RankMemClockMHz["TP1"] != 7900 {
		t.Errorf("RankMemClockMHz = %v, want TP0=8000 TP1=7900", sample.RankMemClockMHz)
	}
	if math.Abs(sample.SMClockMHz-1710) > 1e-6 {
		t.Errorf("SMClockMHz = %v, want 1710 (median of 1440, 1980)", sample.SMClockMHz)
	}
}
