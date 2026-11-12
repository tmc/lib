package cudaroofline

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func TestColdRingPlan(t *testing.T) {
	tests := []struct {
		name       string
		elemBytes  int64
		minWS      int64
		wantSlots  int
		wantTotal  int64
		wantErrSub string
	}{
		{
			name:      "exact_32_slots_of_16MiB",
			elemBytes: 16 << 20,
			minWS:     DefaultMinWorkingSetBytes,
			wantSlots: 32,
			wantTotal: 512 << 20,
		},
		{
			name:      "non_multiple_rounds_up",
			elemBytes: 15 << 20,
			minWS:     DefaultMinWorkingSetBytes,
			wantSlots: 35,
			wantTotal: 35 * (15 << 20),
		},
		{
			name:      "large_buffer_still_requires_at_least_2_slots",
			elemBytes: 512 << 20,
			minWS:     DefaultMinWorkingSetBytes,
			wantSlots: 2,
			wantTotal: 1024 << 20,
		},
		{
			name:       "zero_elem_bytes_rejected",
			elemBytes:  0,
			minWS:      DefaultMinWorkingSetBytes,
			wantErrSub: "elemBytes must be positive",
		},
		{
			name:       "negative_elem_bytes_rejected",
			elemBytes:  -16,
			minWS:      DefaultMinWorkingSetBytes,
			wantErrSub: "elemBytes must be positive",
		},
		{
			name:       "zero_min_ws_rejected",
			elemBytes:  16 << 20,
			minWS:      0,
			wantErrSub: "minWorkingSetBytes must be positive",
		},
		{
			name:       "negative_min_ws_rejected",
			elemBytes:  16 << 20,
			minWS:      -1,
			wantErrSub: "minWorkingSetBytes must be positive",
		},
		{
			name:       "overflow_rejected",
			elemBytes:  math.MaxInt64,
			minWS:      math.MaxInt64,
			wantErrSub: "overflows",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			slots, total, err := ColdRingPlan(tc.elemBytes, tc.minWS)
			if tc.wantErrSub != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErrSub) {
					t.Fatalf("ColdRingPlan(%d, %d) err = %v, want substring %q", tc.elemBytes, tc.minWS, err, tc.wantErrSub)
				}
				return
			}
			if err != nil {
				t.Fatalf("ColdRingPlan(%d, %d): unexpected error: %v", tc.elemBytes, tc.minWS, err)
			}
			if slots != tc.wantSlots || total != tc.wantTotal {
				t.Errorf("ColdRingPlan(%d, %d) = (%d, %d), want (%d, %d)",
					tc.elemBytes, tc.minWS, slots, total, tc.wantSlots, tc.wantTotal)
			}
			if slots < 2 || total < tc.minWS || int64(slots)*tc.elemBytes != total {
				t.Errorf("ColdRingPlan invariants violated: slots=%d total=%d minWS=%d", slots, total, tc.minWS)
			}
		})
	}
}

func TestEvaluatePrecision(t *testing.T) {
	l4, err := LookupDeviceCeiling("NVIDIA L4", DeviceResident)
	if err != nil {
		t.Fatalf("LookupDeviceCeiling(NVIDIA L4): %v", err)
	}
	m := NewModelWithCeiling(l4)

	// High-intensity BF16 GEMM (4096^3 = 137.44 GFLOPs, ~100 MB -> ~1374 FLOP/B).
	// At 68 TFLOPS (2.021 ms = 2,021,160 ns):
	// Against FP32 (30.29 TFLOPS) this would be ClassAboveCeiling (2.25x),
	// but against sustained BF16Tensor (80.08 TFLOPS Measured) it is ClassComputeBound (84.9%).
	ptBF16, err := m.EvaluatePrecision("gemm_bf16_4096", BF16Tensor, 137_438_953_472, 100_663_296, 2_021_160)
	if err != nil {
		t.Fatalf("EvaluatePrecision(BF16Tensor): %v", err)
	}
	if ptBF16.Classification != ClassComputeBound || ptBF16.LimitingAxis != ComputeLimited || ptBF16.CeilingProvenance != Measured {
		t.Errorf("EvaluatePrecision(BF16Tensor) = %+v, want compute_bound/compute/measured", ptBF16)
	}
	if ptBF16.Efficiency <= 0.80 || ptBF16.Efficiency >= 0.90 {
		t.Errorf("EvaluatePrecision(BF16Tensor) Efficiency = %v, want ~0.85", ptBF16.Efficiency)
	}

	// A 26 ms short-burst BF16 GEMM at 105.85 TFLOPS (1.298 ms = 1,298,430 ns)
	// before L4's 72 W SwPowerCap engages exceeds the 80.08 TFLOPS sustained ceiling.
	ptBurst, err := m.EvaluatePrecision("gemm_bf16_4096_burst", BF16Tensor, 137_438_953_472, 100_663_296, 1_298_430)
	if err != nil {
		t.Fatalf("EvaluatePrecision(BF16Tensor burst): %v", err)
	}
	if ptBurst.Classification != ClassAboveCeiling {
		t.Errorf("EvaluatePrecision(BF16Tensor burst) Classification = %q, want %q", ptBurst.Classification, ClassAboveCeiling)
	}

	// Missing precision on L4 (e.g. FP16Tensor not populated) must fail closed.
	if _, err := m.EvaluatePrecision("gemm_fp16", FP16Tensor, 1000, 1000, 100); err == nil {
		t.Fatal("EvaluatePrecision(FP16Tensor) succeeded without FP16Tensor entry")
	}
}

func TestCheckColdBenchmark(t *testing.T) {
	l4Ceiling, err := LookupDeviceCeiling("NVIDIA L4", DeviceResident)
	if err != nil {
		t.Fatalf("LookupDeviceCeiling(NVIDIA L4): %v", err)
	}
	l4 := NewModelWithCeiling(l4Ceiling)

	t.Run("valid_cold_rotation_passes_and_formats", func(t *testing.T) {
		const elemBytes = 16 << 20 // 16,777,216 B = 16.78 MB
		slots, totalBytes, err := ColdRingPlan(elemBytes, DefaultMinWorkingSetBytes)
		if err != nil {
			t.Fatalf("ColdRingPlan: %v", err)
		}
		res, err := l4.CheckColdBenchmark(ColdCheckInput{
			Name:              "qkv_m16",
			BytesPerIter:      elemBytes,
			FLOPsPerIter:      elemBytes * 16, // 16 FLOP/B -> memory-bound on L4
			Precision:         BF16Tensor,
			DistinctBuffers:   slots,
			WorkingSetBytes:   totalBytes,
			DurationPerIterNs: 83180, // 83.2 us -> 201.7 GB/s (77.1% of 261.6 GB/s)
		})
		if err != nil {
			t.Fatalf("CheckColdBenchmark unexpected error: %v", err)
		}
		const wantFormat = "qkv_m16: 16.78 MB / 83.2 us = 201.7 GB/s (77.1% of 261.6 GB/s ceiling, 32 cold buffers = 536.9 MB)"
		if res.Format != wantFormat {
			t.Errorf("Format =\n  %q\nwant\n  %q", res.Format, wantFormat)
		}
		if res.Point.Classification != ClassMemoryBound || res.Point.LimitingAxis != MemoryLimited || res.Point.CeilingProvenance != Measured {
			t.Errorf("Point = %+v, want memory_bound / memory / measured", res.Point)
		}
		if math.Abs(res.BandwidthFraction-(res.AchievedGBps/261.6)) > 1e-9 {
			t.Errorf("BandwidthFraction = %v, want %v", res.BandwidthFraction, res.AchievedGBps/261.6)
		}
	})

	t.Run("control_single_buffer_warm_L2_fails_both_sentinels", func(t *testing.T) {
		// Control test (Slide 2 & Slide 14): a single 16 MiB weight buffer reused
		// across timed iterations stays in L4's 48 MiB L2 cache and reads at 750 GB/s
		// (~2.87x the 261.6 GB/s DRAM ceiling). Must fail with both ErrWarmBufferReuse
		// and ErrAboveCeiling.
		const elemBytes = 16 << 20
		durNs := float64(elemBytes) / 750.0 // 750 GB/s
		res, err := l4.CheckColdBenchmark(ColdCheckInput{
			Name:              "qkv_m16_warm_single_buf",
			BytesPerIter:      elemBytes,
			FLOPsPerIter:      elemBytes * 16,
			Precision:         BF16Tensor,
			DistinctBuffers:   1,
			WorkingSetBytes:   elemBytes,
			DurationPerIterNs: durNs,
		})
		if err == nil {
			t.Fatal("CheckColdBenchmark succeeded on warm single-buffer L2 reuse; want error")
		}
		if !errors.Is(err, ErrWarmBufferReuse) {
			t.Errorf("error %v does not wrap ErrWarmBufferReuse", err)
		}
		if !errors.Is(err, ErrAboveCeiling) {
			t.Errorf("error %v does not wrap ErrAboveCeiling", err)
		}
		if res.Point.Classification != ClassAboveCeiling {
			t.Errorf("Point.Classification = %q, want %q", res.Point.Classification, ClassAboveCeiling)
		}
		if math.Abs(res.AchievedGBps-750.0) > 1e-6 {
			t.Errorf("AchievedGBps = %v, want 750.0", res.AchievedGBps)
		}
	})

	t.Run("control_warm_working_set_below_ceiling_still_fails_warm_check", func(t *testing.T) {
		const elemBytes = 16 << 20
		durNs := float64(elemBytes) / 200.0 // 200 GB/s < 261.6 GB/s ceiling, but only 1 buffer
		_, err := l4.CheckColdBenchmark(ColdCheckInput{
			Name:              "single_buf_200gbps",
			BytesPerIter:      elemBytes,
			DistinctBuffers:   1,
			WorkingSetBytes:   elemBytes,
			DurationPerIterNs: durNs,
		})
		if !errors.Is(err, ErrWarmBufferReuse) {
			t.Fatalf("CheckColdBenchmark err = %v, want ErrWarmBufferReuse", err)
		}
		if errors.Is(err, ErrAboveCeiling) {
			t.Fatalf("CheckColdBenchmark err = %v, unexpectedly matched ErrAboveCeiling at 200 GB/s", err)
		}
	})

	t.Run("control_dishonest_cold_count_caught_by_above_ceiling", func(t *testing.T) {
		// Even if a caller claims 32 buffers / 512 MiB working set, a kernel that
		// actually reads from L2 at 720 GB/s is caught by ErrAboveCeiling.
		const elemBytes = 16 << 20
		durNs := float64(elemBytes) / 720.0 // 720 GB/s > 261.6 GB/s
		res, err := l4.CheckColdBenchmark(ColdCheckInput{
			Name:              "dishonest_warm_read",
			BytesPerIter:      elemBytes,
			DistinctBuffers:   32,
			WorkingSetBytes:   512 << 20,
			DurationPerIterNs: durNs,
		})
		if !errors.Is(err, ErrAboveCeiling) {
			t.Fatalf("CheckColdBenchmark err = %v, want ErrAboveCeiling", err)
		}
		if errors.Is(err, ErrWarmBufferReuse) {
			t.Fatalf("CheckColdBenchmark err = %v, unexpectedly matched ErrWarmBufferReuse", err)
		}
		if res.Point.Classification != ClassAboveCeiling {
			t.Errorf("Point.Classification = %q, want %q", res.Point.Classification, ClassAboveCeiling)
		}
	})

	t.Run("control_compute_above_ceiling_rejected", func(t *testing.T) {
		// 150 TFLOPS BF16 against 105.85 TFLOPS L4 BF16Tensor ceiling.
		const bytesPerIter = 32 << 20
		const flopsPerIter = 150_000_000_000 // 150 GFLOP
		_, err := l4.CheckColdBenchmark(ColdCheckInput{
			Name:              "impossible_gemm",
			BytesPerIter:      bytesPerIter,
			FLOPsPerIter:      flopsPerIter,
			Precision:         BF16Tensor,
			DistinctBuffers:   16,
			WorkingSetBytes:   512 << 20,
			DurationPerIterNs: 1_000_000, // 1 ms -> 150 TFLOPS, 33.55 GB/s
		})
		if !errors.Is(err, ErrAboveCeiling) {
			t.Fatalf("CheckColdBenchmark err = %v, want ErrAboveCeiling", err)
		}
	})

	t.Run("invalid_inputs_rejected", func(t *testing.T) {
		var nilModel *Model
		if _, err := nilModel.CheckColdBenchmark(ColdCheckInput{}); err == nil {
			t.Error("nil model accepted")
		}
		for _, tc := range []struct {
			name string
			in   ColdCheckInput
		}{
			{"zero_bytes", ColdCheckInput{BytesPerIter: 0, DistinctBuffers: 32, WorkingSetBytes: 512 << 20, DurationPerIterNs: 1000}},
			{"negative_flops", ColdCheckInput{BytesPerIter: 1024, FLOPsPerIter: -1, DistinctBuffers: 32, WorkingSetBytes: 512 << 20, DurationPerIterNs: 1000}},
			{"zero_duration", ColdCheckInput{BytesPerIter: 1024, DistinctBuffers: 32, WorkingSetBytes: 512 << 20, DurationPerIterNs: 0}},
			{"zero_buffers", ColdCheckInput{BytesPerIter: 1024, DistinctBuffers: 0, WorkingSetBytes: 512 << 20, DurationPerIterNs: 1000}},
			{"ws_smaller_than_iter", ColdCheckInput{BytesPerIter: 2048, DistinctBuffers: 2, WorkingSetBytes: 1024, DurationPerIterNs: 1000}},
			{"negative_min_ws", ColdCheckInput{BytesPerIter: 1024, DistinctBuffers: 2, WorkingSetBytes: 2048, MinWorkingSetBytes: -1, DurationPerIterNs: 1000}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := l4.CheckColdBenchmark(tc.in); err == nil {
					t.Errorf("CheckColdBenchmark(%+v) succeeded; want error", tc.in)
				}
			})
		}
	})
}
