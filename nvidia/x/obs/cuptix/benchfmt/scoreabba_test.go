package benchfmt

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestOccupancyRooflineCanonicalOrderAndValues(t *testing.T) {
	// Deliberately insert measurements out of canonical order to verify
	// Write emits them in deterministic canonical column order.
	r := Run{
		Version: 1,
		Config: map[string]string{
			"arch":   "sm_103",
			"goarch": "arm64",
			"goos":   "linux",
			"gpu":    "NVIDIA GB300 Max-Q",
			"pkg":    "example.com/tileir",
		},
		Samples: []Sample{
			{
				Name:       "BenchmarkTileIR/slot=slot1_bf16_gemm/shape=bf16_prefill_m2048_n1920_k960/arm=cand",
				ID:         "slot1/m2048/cand",
				Source:     "tileir_benchmark_meta.json",
				Operations: 1,
				Scope:      "isolated",
				Measurements: []Measurement{
					SpeedupPct(-2276.64),
					L2HitPct(78.5),
					SmemBytes(65536),
					TFLOPS(40.0),
					DeviceNS(188762, BasisPerOperation),
					TMEMCols(256),
					DRAMPct(21.4),
					OccupancyPct(50.0),
					MaxErr(1.621246337890625e-05),
					GBPerSec(1420.5),
					RegsPerThread(128),
					SMBusyPct(64.2),
					BlocksPerSM(4),
					PctRoofline(4.1),
					WaveEffPct(87.5),
					HostNS(195000, BasisPerOperation),
					KernelSumNS(188500, BasisPerOperation),
				},
			},
		},
	}

	var out bytes.Buffer
	if err := Write(&out, r); err != nil {
		t.Fatalf("Write failed: %v", err)
	}
	got := out.String()
	wantRow := "BenchmarkTileIR/slot=slot1_bf16_gemm/shape=bf16_prefill_m2048_n1920_k960/arm=cand 1 " +
		"195000 ns/op 188762 gpu-ns/op 188500 kernel-sum-ns/op " +
		"40 tflops 1420.5 gb/s 4.1 pct-roofline " +
		"4 blk/sm 50 occ-pct 87.5 wave-eff-pct 128 regs/thr 65536 smem-B 256 tmem-cols " +
		"64.2 sm-busy-pct 21.4 dram-pct 78.5 l2-hit-pct " +
		"1.621246337890625e-05 max-err -2276.64 speedup-pct"
	if !strings.Contains(got, "\n"+wantRow+"\n") {
		t.Fatalf("unexpected emitted row:\ngot:\n%s\nwant substring:\n%s", got, wantRow)
	}

	// Verify Write did not mutate caller's input slice order.
	if r.Samples[0].Measurements[0].Unit != UnitSpeedupPct {
		t.Fatalf("Write mutated caller's Measurements slice")
	}

	// Round-trip the embedded JSON sample comment back through Decode and Write.
	var commentLine string
	for _, line := range strings.Split(got, "\n") {
		if strings.HasPrefix(line, "# cuptibench.sample ") {
			commentLine = strings.TrimPrefix(line, "# cuptibench.sample ")
			break
		}
	}
	if commentLine == "" {
		t.Fatalf("missing embedded sample comment in:\n%s", got)
	}
	var roundTrippedSample Sample
	if err := json.Unmarshal([]byte(commentLine), &roundTrippedSample); err != nil {
		t.Fatalf("unmarshal comment: %v", err)
	}
	var roundTripped bytes.Buffer
	if err := Write(&roundTripped, Run{Version: 1, Config: r.Config, Samples: []Sample{roundTrippedSample}}); err != nil {
		t.Fatalf("round-trip Write failed: %v", err)
	}
	if roundTripped.String() != got {
		t.Fatalf("round-trip mismatch:\ngot:\n%s\nwant:\n%s", roundTripped.String(), got)
	}
}

func TestKernelMetricsOmitsNilPointers(t *testing.T) {
	km := KernelMetrics{
		BlocksPerSM:   Float64(2),
		RegsPerThread: Float64(168),
		SmemBytes:     Float64(0), // Explicitly measured zero is kept.
	}
	ms := km.Measurements()
	if len(ms) != 3 {
		t.Fatalf("got %d measurements (%+v), want 3", len(ms), ms)
	}
	wantUnits := []string{UnitBlocksPerSM, UnitRegsPerThread, UnitSmemBytes}
	for i, want := range wantUnits {
		if ms[i].Unit != want {
			t.Fatalf("ms[%d].Unit = %q, want %q", i, ms[i].Unit, want)
		}
	}
	if !(KernelMetrics{}).IsEmpty() {
		t.Fatal("zero-value KernelMetrics should be empty")
	}
}

func TestWriteRejectsInvalidOccupancyAndRooflineData(t *testing.T) {
	for _, tc := range []struct {
		name string
		m    Measurement
	}{
		{"nan-tflops", TFLOPS(math.NaN())},
		{"pos-inf-gbs", GBPerSec(math.Inf(1))},
		{"neg-inf-speedup", SpeedupPct(math.Inf(-1))},
		{"nan-speedup", SpeedupPct(math.NaN())},
		{"neg-tflops", TFLOPS(-0.1)},
		{"neg-blk-sm", BlocksPerSM(-1)},
		{"neg-regs", RegsPerThread(-32)},
		{"neg-smem", SmemBytes(-1024)},
		{"neg-tmem", TMEMCols(-64)},
		{"neg-occ", OccupancyPct(-1)},
		{"occ-over-100", OccupancyPct(100.1)},
		{"wave-over-100", WaveEffPct(101)},
		{"sm-busy-over-100", SMBusyPct(120)},
		{"dram-over-100", DRAMPct(150)},
		{"l2-over-100", L2HitPct(100.5)},
		{"neg-max-err", MaxErr(-1e-6)},
		{"tflops-wrong-kind", Measurement{Unit: UnitTFLOPS, Value: Float64(10), Basis: BasisRaw, Kind: KindCounter}},
		{"tflops-wrong-basis", Measurement{Unit: UnitTFLOPS, Value: Float64(10), Basis: BasisTotal, Kind: KindRate}},
		{"occ-wrong-kind", Measurement{Unit: UnitOccupancyPct, Value: Float64(50), Basis: BasisRaw, Kind: KindCounter}},
		{"smem-wrong-kind", Measurement{Unit: UnitSmemBytes, Value: Float64(4096), Basis: BasisRaw, Kind: KindRatio}},
		{"speedup-wrong-kind", Measurement{Unit: UnitSpeedupPct, Value: Float64(-5), Basis: BasisRaw, Kind: KindRatio}},
		{"speedup-total-basis", Measurement{Unit: UnitSpeedupPct, Value: Float64(5), Basis: BasisTotal, Kind: KindDelta}},
		{"delta-with-per-op", Measurement{Unit: "delta/op", Value: Float64(5), Basis: BasisRaw, Kind: KindDelta}},
		{"nonadditive-occ-per-op", Measurement{Unit: "occ-pct/op", Value: Float64(50), Basis: BasisTotal, Kind: KindCounter}},
		{"nonadditive-tflops-per-op", Measurement{Unit: "tflops/op", Value: Float64(10), Basis: BasisTotal, Kind: KindCounter}},
		{"nonadditive-blk-sm-per-op", Measurement{Unit: "blk/sm/op", Value: Float64(2), Basis: BasisTotal, Kind: KindCounter}},
		{"unit-starts-with-digit", Measurement{Unit: "1tflops", Value: Float64(10), Basis: BasisRaw, Kind: KindRate}},
		{"unit-starts-with-dash", Measurement{Unit: "-bad", Value: Float64(10), Basis: BasisRaw, Kind: KindCounter}},
		{"unit-contains-equals", Measurement{Unit: "bad=unit", Value: Float64(10), Basis: BasisRaw, Kind: KindCounter}},
		{"unit-contains-colon", Measurement{Unit: "bad:unit", Value: Float64(10), Basis: BasisRaw, Kind: KindCounter}},
		{"nil-value", Measurement{Unit: UnitTFLOPS, Value: nil, Basis: BasisRaw, Kind: KindRate}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := fixture()
			r.Samples[0].Measurements = []Measurement{tc.m}
			var out bytes.Buffer
			if err := Write(&out, r); err == nil {
				t.Fatalf("accepted invalid measurement %+v", tc.m)
			}
			if out.Len() != 0 {
				t.Fatalf("invalid input wrote partial output: %s", out.String())
			}
		})
	}
}

// Representative fixtures modeled directly on real GB300 TileIR ScoreABBA receipts
// (tileir_benchmark_meta.json and slot1_tile_bf16_gemm_verdict.json).
const testScoreABBAMetaJSON = `{
  "device_name": "NVIDIA GB300 Max-Q",
  "arch": "sm_103",
  "torch_version": "2.13.0+cu130",
  "nvrtc_version": "13.5",
  "gpu_lock_held": "6657",
  "nvml": {
    "available": true,
    "driver_version": "580.178.04",
    "device_name": "NVIDIA GB300 Max-Q",
    "samples": 1680,
    "sm_clock_mhz_min": 2070,
    "sm_clock_mhz_max": 2070,
    "max_power_w": 447.62,
    "throttle_hits": 0
  },
  "slot1_bf16_gemm_stats": [
    {
      "shape_name": "bf16_tp4_m32_n240_k960",
      "held_out": false,
      "parity_passed": true,
      "max_err": 1.049041748046875e-05,
      "med_a_us": 2.379,
      "med_b_us": 56.87,
      "delta_us": 54.492,
      "speedup_ratio": 0.0418,
      "speedup_pct": -2290.87,
      "a_tflops": 6.2,
      "b_tflops": 0.26
    },
    {
      "shape_name": "bf16_prefill_m2048_n1920_k960",
      "held_out": false,
      "parity_passed": true,
      "max_err": 1.621246337890625e-05,
      "med_a_us": 7.942,
      "med_b_us": 188.762,
      "delta_us": 180.82,
      "speedup_ratio": 0.0421,
      "speedup_pct": -2276.64,
      "a_tflops": 950.56,
      "b_tflops": 40.0
    }
  ],
  "slot3_grouped_moe_stats": [
    {
      "shape_name": "moe_e144_bs4_act12",
      "held_out": false,
      "parity_passed": true,
      "max_err": 0.0,
      "med_a_us": 24.696,
      "med_b_us": 555.761,
      "delta_us": 531.065,
      "speedup_ratio": 0.0444,
      "speedup_pct": -2150.41,
      "E": 144,
      "bs": 4,
      "active_exp": 12
    }
  ]
}`

const testScoreABBAVerdictJSON = `{
  "os_scorer_uid": 1001,
  "os_euid": 1001,
  "worker_uid": 1002,
  "gpu_lock_held": "6657",
  "nvml_driver": "580.178.04",
  "nvml_device": "NVIDIA GB300 Max-Q",
  "foreign_apps": 0,
  "scorer_binary_sha256": "313d1cef59205acb9f198d5496d45f618c8f4d8d0bee63e373651f43e072ffc7",
  "result": {
    "verdict": "significant_regression",
    "outcome": "hurt",
    "parity_passed": true,
    "held_out_passed": false,
    "mean_speedup_pct": -2563.378245556735,
    "median_speedup_pct": -2295.668475403226,
    "mean_delta_ns": 13681104.767857144,
    "median_delta_ns": 11338608,
    "std_err_ns": 411217.4377904392,
    "t_stat": -49.75178482206638,
    "valid_blocks": 84,
    "rejected_blocks": 0,
    "throttled_samples": 0,
    "scorer_digest": "fbbe551562e8549fa053748fcdee1a6ff4d8ce7409bb6efc320e334a6ae0680d",
    "probe_digest": "801a44dd41beadc1214c9d01c8b5b2eaff662504948cec2c96f77f374c1a6e67",
    "reference_digest": "dca658fb3cf0e91880494898175955020a9608ee102126cf2376ee427589e702",
    "device_arch": "sm_103",
    "reason": "significant regression -2563.38% (median -2295.67%, t=-49.75, n=84)"
  },
  "all_uid_checks_ok": true
}`

func TestScoreABBAConversionWithVerdictAndJoinedResources(t *testing.T) {
	rec, err := DecodeScoreABBA(strings.NewReader(testScoreABBAMetaJSON))
	if err != nil {
		t.Fatalf("DecodeScoreABBA: %v", err)
	}
	verdict, err := DecodeScoreABBAVerdict(strings.NewReader(testScoreABBAVerdictJSON))
	if err != nil {
		t.Fatalf("DecodeScoreABBAVerdict: %v", err)
	}
	resJSON := `{
		"bf16_tp4_m32_n240_k960:base": {
			"pct_roofline": 0.62,
			"blocks_per_sm": 4,
			"occ_pct": 50,
			"regs_per_thread": 96,
			"smem_bytes": 32768
		},
		"bf16_tp4_m32_n240_k960:cand": {
			"pct_roofline": 0.03,
			"blocks_per_sm": 2,
			"occ_pct": 25,
			"wave_eff_pct": 62.5,
			"regs_per_thread": 168,
			"smem_bytes": 65536,
			"tmem_cols": 256
		}
	}`
	resources, err := DecodeKernelResources(strings.NewReader(resJSON), 0)
	if err != nil {
		t.Fatalf("DecodeKernelResources: %v", err)
	}

	run, err := ConvertScoreABBA(rec, ScoreABBAOptions{
		Source:    "tileir_benchmark_meta.json",
		Package:   "example.com/tileir",
		Verdict:   &verdict,
		Resources: resources,
	})
	if err != nil {
		t.Fatalf("ConvertScoreABBA: %v", err)
	}

	var out bytes.Buffer
	if err := Write(&out, run); err != nil {
		t.Fatalf("Write: %v", err)
	}
	got := out.String()

	for _, want := range []string{
		"arch: sm_103\n",
		"driver: 580.178.04\n",
		"gpu: NVIDIA GB300 Max-Q\n",
		"pkg: example.com/tileir\n",
		"BenchmarkScoreABBA/slot=slot1_bf16_gemm/shape=bf16_tp4_m32_n240_k960/arm=base 1 2379 gpu-ns/op 6.2 tflops 0.62 pct-roofline 4 blk/sm 50 occ-pct 96 regs/thr 32768 smem-B\n",
		"BenchmarkScoreABBA/slot=slot1_bf16_gemm/shape=bf16_tp4_m32_n240_k960/arm=cand 1 56870 gpu-ns/op 0.26 tflops 0.03 pct-roofline 2 blk/sm 25 occ-pct 62.5 wave-eff-pct 168 regs/thr 65536 smem-B 256 tmem-cols 1.049041748046875e-05 max-err -2290.87 speedup-pct\n",
		"BenchmarkScoreABBA/slot=slot1_bf16_gemm/shape=bf16_prefill_m2048_n1920_k960/arm=base 1 7942 gpu-ns/op 950.56 tflops\n",
		"BenchmarkScoreABBA/slot=slot1_bf16_gemm/shape=bf16_prefill_m2048_n1920_k960/arm=cand 1 188762 gpu-ns/op 40 tflops 1.621246337890625e-05 max-err -2276.64 speedup-pct\n",
		"BenchmarkScoreABBA/slot=slot3_grouped_moe/shape=moe_e144_bs4_act12/arm=base 1 24696 gpu-ns/op\n",
		"BenchmarkScoreABBA/slot=slot3_grouped_moe/shape=moe_e144_bs4_act12/arm=cand 1 555761 gpu-ns/op 0 max-err -2150.41 speedup-pct\n",
		`"verdict":"significant_regression"`,
		`"scorer_digest":"fbbe551562e8549fa053748fcdee1a6ff4d8ce7409bb6efc320e334a6ae0680d"`,
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing expected line/fragment %q in:\n%s", want, got)
		}
	}

	// Ensure MoE rows did NOT fabricate tflops or occupancy fields.
	for _, line := range strings.Split(got, "\n") {
		if strings.HasPrefix(line, "BenchmarkScoreABBA/slot=slot3_grouped_moe/") {
			if strings.Contains(line, "tflops") || strings.Contains(line, "blk/sm") || strings.Contains(line, "occ-pct") {
				t.Fatalf("fabricated missing metric on MoE row: %s", line)
			}
		}
	}
}

func TestDecodeKernelResourcesCudaprofKernelsJSON(t *testing.T) {
	kernelsJSON := `{
		"arch": "sm_103",
		"kernels": [
			{
				"kernel": "bf16_tp4_m32_n240_k960",
				"launches": 120,
				"resources": {
					"registers_per_thread": {"value": 128, "known": true, "varies": false},
					"static_shared_bytes": {"value": 16384, "known": true, "varies": false},
					"dynamic_shared_bytes": {"value": 49152, "known": true, "varies": false},
					"threads_per_block": {"value": 256, "known": true, "varies": false},
					"blocks_per_sm": 4
				}
			},
			{
				"kernel": "varying_kernel",
				"launches": 10,
				"resources": {
					"registers_per_thread": {"value": 64, "known": true, "varies": true},
					"static_shared_bytes": {"value": 0, "known": false, "varies": false},
					"dynamic_shared_bytes": {"value": 0, "known": true, "varies": false},
					"threads_per_block": {"value": 256, "known": true, "varies": false},
					"blocks_per_sm": null
				}
			}
		]
	}`

	res, err := DecodeKernelResources(strings.NewReader(kernelsJSON), 2048)
	if err != nil {
		t.Fatalf("DecodeKernelResources: %v", err)
	}
	km, ok := res["bf16_tp4_m32_n240_k960"]
	if !ok {
		t.Fatalf("missing expected kernel in %+v", res)
	}
	if km.BlocksPerSM == nil || *km.BlocksPerSM != 4 {
		t.Fatalf("BlocksPerSM = %v, want 4", km.BlocksPerSM)
	}
	if km.OccupancyPct == nil || *km.OccupancyPct != 50 {
		t.Fatalf("OccupancyPct = %v, want 50", km.OccupancyPct)
	}
	if km.RegsPerThread == nil || *km.RegsPerThread != 128 {
		t.Fatalf("RegsPerThread = %v, want 128", km.RegsPerThread)
	}
	if km.SmemBytes == nil || *km.SmemBytes != 65536 {
		t.Fatalf("SmemBytes = %v, want 65536", km.SmemBytes)
	}
	// Varying or unknown resources must NOT be emitted as fabricated zeros.
	if _, exists := res["varying_kernel"]; exists {
		t.Fatalf("varying/unknown kernel should have been omitted, got %+v", res["varying_kernel"])
	}
}

func TestScoreABBAStandaloneVerdictAndErrors(t *testing.T) {
	rec, err := DecodeScoreABBA(strings.NewReader(testScoreABBAVerdictJSON))
	if err != nil {
		t.Fatalf("DecodeScoreABBA verdict: %v", err)
	}
	run, err := ConvertScoreABBA(rec, ScoreABBAOptions{Source: "slot1_verdict.json"})
	if err != nil {
		t.Fatalf("ConvertScoreABBA verdict: %v", err)
	}
	var out bytes.Buffer
	if err := Write(&out, run); err != nil {
		t.Fatalf("Write verdict: %v", err)
	}
	if !strings.Contains(out.String(), "BenchmarkScoreABBA/verdict=significant_regression/arm=cand 84 -2295.668475403226 speedup-pct\n") {
		t.Fatalf("unexpected standalone verdict output:\n%s", out.String())
	}

	// Reject invalid inputs.
	for _, tc := range []struct {
		name  string
		input string
	}{
		{"empty-object", `{}`},
		{"unknown-keys", `{"foo": 123}`},
		{"trailing-json", testScoreABBAVerdictJSON + ` {}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := DecodeScoreABBA(strings.NewReader(tc.input)); err == nil {
				t.Fatalf("accepted invalid input %s", tc.name)
			}
		})
	}

	// Reject negative or zero timing in shape stats.
	badTiming := `{"slot1_stats":[{"shape_name":"s1","med_a_us":0,"med_b_us":5}]}`
	badRec, err := DecodeScoreABBA(strings.NewReader(badTiming))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ConvertScoreABBA(badRec, ScoreABBAOptions{}); err == nil {
		t.Fatal("accepted zero timing in ScoreABBA shape stat")
	}

	// Reject unknown slot filter.
	metaRec, err := DecodeScoreABBA(strings.NewReader(testScoreABBAMetaJSON))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ConvertScoreABBA(metaRec, ScoreABBAOptions{SlotFilter: "nonexistent"}); err == nil {
		t.Fatal("accepted unknown slot filter")
	}
}

func TestLookupKernelMetricsPrecedence(t *testing.T) {
	f := func(v float64) *float64 { return &v }
	res := map[string]KernelMetrics{
		"slot1/s1":   {RegsPerThread: f(32)},
		"s1:base":    {RegsPerThread: f(64), SmemBytes: f(1024)},
		"slot1:base": {BlocksPerSM: f(4)},
		"slot1":      {BlocksPerSM: f(2), OccupancyPct: f(75)},
		"base":       {WaveEffPct: f(50)},
	}
	got := lookupKernelMetrics(res, "slot1", "s1", "base")
	// <slot>/<shape> must win over <shape>:<arm> for overlapping fields.
	if got.RegsPerThread == nil || *got.RegsPerThread != 32 {
		t.Errorf("RegsPerThread = %v, want 32 (from slot1/s1)", got.RegsPerThread)
	}
	// <shape>:<arm> fills remaining unset fields.
	if got.SmemBytes == nil || *got.SmemBytes != 1024 {
		t.Errorf("SmemBytes = %v, want 1024 (from s1:base)", got.SmemBytes)
	}
	// <slot>:<arm> wins over <slot>.
	if got.BlocksPerSM == nil || *got.BlocksPerSM != 4 {
		t.Errorf("BlocksPerSM = %v, want 4 (from slot1:base)", got.BlocksPerSM)
	}
	if got.OccupancyPct == nil || *got.OccupancyPct != 75 {
		t.Errorf("OccupancyPct = %v, want 75 (from slot1)", got.OccupancyPct)
	}
	if got.WaveEffPct == nil || *got.WaveEffPct != 50 {
		t.Errorf("WaveEffPct = %v, want 50 (from base)", got.WaveEffPct)
	}
}
