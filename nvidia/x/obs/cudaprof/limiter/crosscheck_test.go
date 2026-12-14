package limiter

import (
	"math"
	"slices"
	"testing"
)

func TestCrossCheckGB10L2MissProxyAndMutations(t *testing.T) {
	// Streaming 128 MiB copy kernel on GB10 (no dram__ unit; only L2-miss proxy).
	const algBytes = 128.0 * (1 << 20) // 134,217,728 B
	const sectors = algBytes / 32.0    // 4,194,304 sectors
	base := CrossCheckInput{
		Kernel:              "copy_float4",
		AlgBytes:            algBytes,
		AlgFLOPs:            0,
		DurationNs:          600_000, // 0.60 ms -> 223.7 GB/s
		PeakTFLOPS:          88.46,
		ByteUndershootRatio: 0.90,
		Metrics: map[string]float64{
			"lts__t_sectors_srcunit_tex_lookup_miss.sum":                     sectors * 1.02, // +2% overhead
			"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active": 0.0,
		},
	}

	rep, err := CrossCheck(base)
	if err != nil {
		t.Fatalf("CrossCheck: %v", err)
	}
	if !rep.Pass() {
		t.Fatalf("expected GREEN pass, got flags=%v", rep.Flags)
	}
	if rep.ByteSource != ByteSourceL2MissProxy {
		t.Errorf("ByteSource = %q, want %q", rep.ByteSource, ByteSourceL2MissProxy)
	}
	if !rep.ByteUpperBound {
		t.Errorf("ByteUpperBound = false, want true for l2_miss_proxy")
	}
	if math.Abs(rep.BytesRatio-1.02) > 1e-6 {
		t.Errorf("BytesRatio = %.6f, want 1.02", rep.BytesRatio)
	}
	if rep.TensorMetricName != "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active" {
		t.Errorf("TensorMetricName = %q, unexpected", rep.TensorMetricName)
	}

	// RED Mutation 1: halve declared alg_bytes -> measured_bytes / alg_bytes ~ 2.04 > 1.10.
	t.Run("RED_mutant_halved_alg_bytes", func(t *testing.T) {
		m := base
		m.AlgBytes = algBytes / 2
		r, err := CrossCheck(m)
		if err != nil {
			t.Fatalf("CrossCheck: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagBytesExceedAlg) {
			t.Fatalf("halved alg_bytes mutant did not trigger %s: flags=%v ratio=%.3f", FlagBytesExceedAlg, r.Flags, r.BytesRatio)
		}
		t.Logf("RED_CONFIRMED halved alg_bytes: ratio=%.3f flags=%v", r.BytesRatio, r.Flags)
	})

	// RED Mutation 2: inflated counter bytes (+50% unmodeled traffic).
	t.Run("RED_mutant_inflated_counter_bytes", func(t *testing.T) {
		m := base
		m.Metrics = map[string]float64{
			"lts__t_sectors_srcunit_tex_lookup_miss.sum": sectors * 1.50,
		}
		r, err := CrossCheck(m)
		if err != nil {
			t.Fatalf("CrossCheck: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagBytesExceedAlg) {
			t.Fatalf("inflated counter bytes mutant did not trigger %s: flags=%v", FlagBytesExceedAlg, r.Flags)
		}
		t.Logf("RED_CONFIRMED inflated counter bytes: ratio=%.3f flags=%v", r.BytesRatio, r.Flags)
	})

	// RED Mutation 3: over-ceiling FLOP/s (achieved_TFLOPS > peak_TFLOPS).
	t.Run("RED_mutant_over_ceiling_tflops", func(t *testing.T) {
		m := base
		m.AlgFLOPs = 100e12 * (base.DurationNs * 1e-9) // 100 TFLOP/s > 88.46 TFLOP/s peak
		r, err := CrossCheck(m)
		if err != nil {
			t.Fatalf("CrossCheck: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagOverCeilingTFLOPS) {
			t.Fatalf("over-ceiling TFLOP/s mutant did not trigger %s: achieved=%.2f peak=%.2f flags=%v",
				FlagOverCeilingTFLOPS, r.AchievedTFLOPS, r.PeakTFLOPS, r.Flags)
		}
		t.Logf("RED_CONFIRMED over-ceiling TFLOP/s: achieved=%.2f > peak=%.2f flags=%v",
			r.AchievedTFLOPS, r.PeakTFLOPS, r.Flags)
	})

	// RED Mutation 4: missing byte counter.
	t.Run("RED_mutant_missing_byte_counter", func(t *testing.T) {
		m := base
		m.Metrics = map[string]float64{}
		r, err := CrossCheck(m)
		if err != nil {
			t.Fatalf("CrossCheck: %v", err)
		}
		if r.Pass() || !slices.Contains(r.Flags, FlagNoByteCounter) {
			t.Fatalf("missing byte counter did not trigger %s: flags=%v", FlagNoByteCounter, r.Flags)
		}
	})
}

func TestCrossCheckPrefersDRAMOverL2MissProxy(t *testing.T) {
	rep, err := CrossCheck(CrossCheckInput{
		Kernel:   "gemm_bf16",
		AlgBytes: 1e6,
		AlgFLOPs: 40e9,
		Metrics: map[string]float64{
			"gpu__time_duration.sum":                     1_000_000, // 1 ms -> 40 TFLOP/s
			"dram__bytes.sum":                            1.01e6,
			"lts__t_sectors_srcunit_tex_lookup_miss.sum": 1e6, // ignored because dram__bytes is present
		},
		PeakTFLOPS: 88.46,
	})
	if err != nil {
		t.Fatalf("CrossCheck: %v", err)
	}
	if !rep.Pass() {
		t.Fatalf("expected pass, got flags=%v", rep.Flags)
	}
	if rep.ByteSource != ByteSourceDRAM || rep.ByteUpperBound {
		t.Errorf("got source=%q upperBound=%v, want dram__bytes/false", rep.ByteSource, rep.ByteUpperBound)
	}
	if math.Abs(rep.AchievedTFLOPS-40.0) > 1e-6 {
		t.Errorf("AchievedTFLOPS = %.6f, want 40.0", rep.AchievedTFLOPS)
	}
}
