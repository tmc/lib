package kernelfuzz

import (
	"context"
	"math"
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestDTypeMetadata(t *testing.T) {
	t.Parallel()
	tests := []struct {
		dtype     DType
		wantName  string
		wantBytes int
		wantInf   bool
		wantMax   float64
		wantMinN  float64
		wantSub   float64
	}{
		{DTypeF32, "f32", 4, true, math.MaxFloat32, float64(math.Float32frombits(0x00800000)), math.SmallestNonzeroFloat32},
		{DTypeF16, "f16", 2, true, 65504.0, math.Ldexp(1, -14), math.Ldexp(1, -24)},
		{DTypeBF16, "bf16", 2, true, float64(math.Float32frombits(0x7f7f0000)), float64(math.Float32frombits(0x00800000)), float64(math.Float32frombits(0x00010000))},
		{DTypeFP8E4M3, "fp8_e4m3", 1, false, 448.0, math.Ldexp(1, -6), math.Ldexp(1, -9)},
		{DTypeFP8E5M2, "fp8_e5m2", 1, true, 57344.0, math.Ldexp(1, -14), math.Ldexp(1, -16)},
	}
	for _, tc := range tests {
		t.Run(tc.wantName, func(t *testing.T) {
			if got := tc.dtype.String(); got != tc.wantName {
				t.Errorf("String() = %q, want %q", got, tc.wantName)
			}
			if got := tc.dtype.ElemBytes(); got != tc.wantBytes {
				t.Errorf("ElemBytes() = %d, want %d", got, tc.wantBytes)
			}
			if got := tc.dtype.HasInf(); got != tc.wantInf {
				t.Errorf("HasInf() = %v, want %v", got, tc.wantInf)
			}
			if got := tc.dtype.MaxFinite(); got != tc.wantMax {
				t.Errorf("MaxFinite() = %g, want %g", got, tc.wantMax)
			}
			if got := tc.dtype.MinNormal(); got != tc.wantMinN {
				t.Errorf("MinNormal() = %g, want %g", got, tc.wantMinN)
			}
			if got := tc.dtype.SmallestSubnormal(); got != tc.wantSub {
				t.Errorf("SmallestSubnormal() = %g, want %g", got, tc.wantSub)
			}
		})
	}
}

func TestExhaustiveRoundTripF16BF16FP8(t *testing.T) {
	t.Parallel()

	// Exhaustive 65,536-value F16 round-trip.
	for i := range 65536 {
		h := uint16(i)
		f := F16ToFloat32(h)
		got := Float32ToF16(f)
		if math.IsNaN(float64(f)) {
			if got&0x7c00 != 0x7c00 || got&0x03ff == 0 {
				t.Fatalf("F16 NaN %#04x -> %g -> %#04x (not NaN)", h, f, got)
			}
			continue
		}
		if got != h {
			t.Fatalf("F16 round-trip %#04x -> %g -> %#04x", h, f, got)
		}
	}

	// Exhaustive 65,536-value BF16 round-trip.
	for i := range 65536 {
		h := uint16(i)
		f := BF16ToFloat32(h)
		got := Float32ToBF16(f)
		if math.IsNaN(float64(f)) {
			if got&0x7f80 != 0x7f80 || got&0x007f == 0 {
				t.Fatalf("BF16 NaN %#04x -> %g -> %#04x (not NaN)", h, f, got)
			}
			continue
		}
		if got != h {
			t.Fatalf("BF16 round-trip %#04x -> %g -> %#04x", h, f, got)
		}
	}

	// Exhaustive 256-value OCP FP8 E4M3FN round-trip (only 0x7f and 0xff are NaN; no Inf).
	for i := range 256 {
		v := uint8(i)
		f := FP8E4M3ToFloat32(v)
		got := Float32ToFP8E4M3(f)
		if v == 0x7f || v == 0xff {
			if !math.IsNaN(float64(f)) || got != v {
				t.Fatalf("E4M3 NaN %#02x -> %g -> %#02x", v, f, got)
			}
			continue
		}
		if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
			t.Fatalf("E4M3 %#02x decoded to non-finite %g", v, f)
		}
		if got != v {
			t.Fatalf("E4M3 round-trip %#02x -> %g -> %#02x", v, f, got)
		}
	}

	// Exhaustive 256-value OCP FP8 E5M2 round-trip.
	for i := range 256 {
		v := uint8(i)
		f := FP8E5M2ToFloat32(v)
		got := Float32ToFP8E5M2(f)
		if math.IsNaN(float64(f)) {
			if got&0x7c != 0x7c || got&0x03 == 0 {
				t.Fatalf("E5M2 NaN %#02x -> %g -> %#02x (not NaN)", v, f, got)
			}
			continue
		}
		if got != v {
			t.Fatalf("E5M2 round-trip %#02x -> %g -> %#02x", v, f, got)
		}
	}
}

func TestRNERoundingAndOverflowBoundaries(t *testing.T) {
	t.Parallel()

	// F16 RNE, subnormal boundary, and overflow.
	f16Cases := []struct {
		name string
		in   float32
		want uint16
	}{
		{"+0", 0, 0x0000},
		{"-0", math.Float32frombits(0x80000000), 0x8000},
		{"+Inf", float32(math.Inf(1)), 0x7c00},
		{"-Inf", float32(math.Inf(-1)), 0xfc00},
		{"max_finite", 65504, 0x7bff},
		{"below_overflow_tie", 65519.0, 0x7bff},
		{"overflow_tie_to_even_inf", 65520.0, 0x7c00},
		{"neg_overflow", -70000.0, 0xfc00},
		{"min_normal", float32(math.Ldexp(1, -14)), 0x0400},
		{"smallest_subnormal", float32(math.Ldexp(1, -24)), 0x0001},
		{"half_smallest_ties_to_zero", float32(math.Ldexp(1, -25)), 0x0000},
		{"above_half_smallest", math.Nextafter32(float32(math.Ldexp(1, -25)), 1), 0x0001},
		{"tie_to_even_down", 1.0 + float32(math.Ldexp(1, -11)), 0x3c00},
		{"tie_to_even_up", 1.0 + float32(math.Ldexp(3, -11)), 0x3c02},
	}
	for _, tc := range f16Cases {
		if got := Float32ToF16(tc.in); got != tc.want {
			t.Errorf("Float32ToF16(%s=%g) = %#04x, want %#04x", tc.name, tc.in, got, tc.want)
		}
	}

	// BF16 RNE and overflow.
	bf16Cases := []struct {
		name string
		in   float32
		want uint16
	}{
		{"+0", 0, 0x0000},
		{"-0", math.Float32frombits(0x80000000), 0x8000},
		{"+Inf", float32(math.Inf(1)), 0x7f80},
		{"tie_to_even_down", math.Float32frombits(0x3f808000), 0x3f80},
		{"tie_to_even_up", math.Float32frombits(0x3f818000), 0x3f82},
		{"max_finite_below_tie", math.Float32frombits(0x7f7f7fff), 0x7f7f},
		{"max_finite_tie_overflow", math.Float32frombits(0x7f7f8000), 0x7f80},
		{"sNaN_low_bits_only", math.Float32frombits(0x7f800001), 0x7fc0},
	}
	for _, tc := range bf16Cases {
		if got := Float32ToBF16(tc.in); got != tc.want {
			t.Errorf("Float32ToBF16(%s) = %#04x, want %#04x", tc.name, got, tc.want)
		}
	}

	// OCP FP8 E4M3FN RNE, saturation, no-Inf, and subnormal boundaries.
	e4m3Cases := []struct {
		name string
		in   float32
		want uint8
	}{
		{"+0", 0, 0x00},
		{"-0", math.Float32frombits(0x80000000), 0x80},
		{"+Inf_to_NaN", float32(math.Inf(1)), 0x7f},
		{"-Inf_to_NaN", float32(math.Inf(-1)), 0xff},
		{"+NaN", float32(math.NaN()), 0x7f},
		{"max_448", 448.0, 0x7e},
		{"neg_max_448", -448.0, 0xfe},
		{"saturate_464", 464.0, 0x7e},
		{"saturate_1000", 1000.0, 0x7e},
		{"saturate_neg_1000", -1000.0, 0xfe},
		{"tie_432_to_448", 432.0, 0x7e}, // halfway between 416 (odd 0x7d) and 448 (even 0x7e)
		{"min_normal", float32(math.Ldexp(1, -6)), 0x08},
		{"max_subnormal_round_to_min_normal", float32(math.Ldexp(15, -10)), 0x08},
		{"smallest_subnormal", float32(math.Ldexp(1, -9)), 0x01},
		{"half_smallest_ties_to_zero", float32(math.Ldexp(1, -10)), 0x00},
		{"above_half_smallest", math.Nextafter32(float32(math.Ldexp(1, -10)), 1), 0x01},
	}
	for _, tc := range e4m3Cases {
		if got := Float32ToFP8E4M3(tc.in); got != tc.want {
			t.Errorf("Float32ToFP8E4M3(%s=%g) = %#02x, want %#02x", tc.name, tc.in, got, tc.want)
		}
	}

	// OCP FP8 E5M2 RNE, overflow to Inf, and subnormal boundaries.
	e5m2Cases := []struct {
		name string
		in   float32
		want uint8
	}{
		{"+0", 0, 0x00},
		{"-0", math.Float32frombits(0x80000000), 0x80},
		{"+Inf", float32(math.Inf(1)), 0x7c},
		{"-Inf", float32(math.Inf(-1)), 0xfc},
		{"max_57344", 57344.0, 0x7b},
		{"below_overflow_tie", 61439.0, 0x7b},
		{"overflow_tie_to_inf", 61440.0, 0x7c},
		{"min_normal", float32(math.Ldexp(1, -14)), 0x04},
		{"smallest_subnormal", float32(math.Ldexp(1, -16)), 0x01},
		{"half_smallest_ties_to_zero", float32(math.Ldexp(1, -17)), 0x00},
		{"above_half_smallest", math.Nextafter32(float32(math.Ldexp(1, -17)), 1), 0x01},
	}
	for _, tc := range e5m2Cases {
		if got := Float32ToFP8E5M2(tc.in); got != tc.want {
			t.Errorf("Float32ToFP8E5M2(%s=%g) = %#02x, want %#02x", tc.name, tc.in, got, tc.want)
		}
	}
}

func TestDecodeTensorBoundariesAllDTypes(t *testing.T) {
	t.Parallel()
	for _, dtype := range AllDTypes() {
		t.Run(dtype.String(), func(t *testing.T) {
			var sawNaN, sawInf, sawNegZero, sawSubnorm, sawMaxFin, sawOutlier bool
			minN := dtype.MinNormal()
			maxF := dtype.MaxFinite()

			for b0 := range 16 {
				for b1 := range 16 {
					buf := make([]byte, 160)
					buf[0] = byte(b0)
					buf[1] = byte(b1)
					for i := 2; i < len(buf); i++ {
						buf[i] = byte(b0*19 + b1*13 + i*7)
					}
					tp := fuzztape.New(buf)
					raw, f64, prof := DecodeTensor(tp, dtype, 32, 8, true)
					if len(raw) != 32*dtype.ElemBytes() || len(f64) != 32 {
						t.Fatalf("lengths raw=%d f64=%d", len(raw), len(f64))
					}
					decoded, err := DecodeTensorBytes(dtype, raw)
					if err != nil {
						t.Fatalf("DecodeTensorBytes: %v", err)
					}
					if len(decoded) != len(f64) {
						t.Fatalf("decoded len %d != %d", len(decoded), len(f64))
					}
					if prof == ValuesOutlierChannel || prof == ValuesMixed {
						sawOutlier = true
					}
					for i, v := range f64 {
						switch {
						case math.IsNaN(v):
							if !math.IsNaN(decoded[i]) {
								t.Fatalf("idx %d NaN mismatch", i)
							}
							sawNaN = true
						case math.IsInf(v, 0):
							if decoded[i] != v {
								t.Fatalf("idx %d Inf mismatch", i)
							}
							sawInf = true
						case v == 0 && math.Signbit(v):
							sawNegZero = true
						default:
							av := math.Abs(v)
							if av > 0 && av < minN {
								sawSubnorm = true
							}
							if av == maxF {
								sawMaxFin = true
							}
						}
					}
				}
			}

			checks := map[string]bool{
				"NaN":       sawNaN,
				"-0.0":      sawNegZero,
				"subnormal": sawSubnorm,
				"MaxFinite": sawMaxFin,
				"outlier":   sawOutlier,
			}
			if dtype.HasInf() {
				checks["Inf"] = sawInf
			} else if sawInf {
				t.Errorf("%s produced Inf despite HasInf()==false", dtype)
			}
			for name, ok := range checks {
				if !ok {
					t.Errorf("%s: DecodeTensor sweep never produced %s", dtype, name)
				}
			}

			// Finite-only mode must never produce NaN or Inf while still exercising finite boundaries.
			for b0 := range 16 {
				buf := make([]byte, 160)
				buf[0] = byte(b0)
				for i := 1; i < len(buf); i++ {
					buf[i] = byte(b0*17 + i*11)
				}
				_, f64, _ := DecodeTensor(fuzztape.New(buf), dtype, 32, 8, false)
				for i, v := range f64 {
					if math.IsNaN(v) || math.IsInf(v, 0) {
						t.Fatalf("%s allowNonFinite=false produced %g at idx %d", dtype, v, i)
					}
				}
			}
		})
	}
}

// TestCalibK8FP8E4M3BoundaryHandling verifies end-to-end dtype-aware
// generation on detsched: nominal FP32-range inputs pass the buggy E4M3FN
// kernel, DecodeTensor(DTypeFP8E4M3) catches its missing subnormal/0x7f-NaN
// handling with 100/100 deterministic replay, and the fixed kernel passes all
// tapes with 0 mismatches and 0 race hazards.
func TestCalibK8FP8E4M3BoundaryHandling(t *testing.T) {
	t.Parallel()
	wBug := compileOrSkip(t, K8DetKernel(false, 4096, true))
	wFix := compileOrSkip(t, K8DetKernel(true, 4096, true))
	ctx := context.Background()

	// 1. Nominal zero tape (mode=ValuesNominal, finite normal E4M3 values) passes buggy kernel.
	nomOut, err := EvalK8FP8E4M3(ctx, wBug, nil)
	if err != nil {
		t.Fatalf("EvalK8FP8E4M3(bug, nil): %v", err)
	}
	if nomOut.Status != hostemu.DetOK || nomOut.FP64Err != nil || len(nomOut.Hazards) != 0 {
		t.Fatalf("buggy K8 failed on nominal zero tape (expected pass): status=%v fp64=%v hazards=%d",
			nomOut.Status, nomOut.FP64Err, len(nomOut.Hazards))
	}

	// 2. Sweep dtype-aware DecodeTensor(DTypeFP8E4M3) tapes to catch both
	// subnormal flush-to-zero (allowNonFinite=false) and 0x7f/0xff NaN misdecode.
	var caughtTape []byte
	var caughtOut *EvalOutcome
	for b0 := range 32 {
		tp := make([]byte, 160)
		tp[0] = byte(ValuesSpecial) // exercise E4M3FN boundary values
		tp[1] = byte(b0)
		for i := 2; i < len(tp); i++ {
			tp[i] = byte(b0*13 + i*7)
		}
		out, err := EvalK8FP8E4M3(ctx, wBug, tp)
		if err != nil {
			t.Fatalf("EvalK8FP8E4M3(bug, b0=%d): %v", b0, err)
		}
		if out.FP64Err != nil {
			caughtTape = tp
			caughtOut = out
			break
		}
	}
	if caughtTape == nil {
		t.Fatal("DecodeTensor(DTypeFP8E4M3) did not catch buggy E4M3FN kernel")
	}

	// 100/100 deterministic replay of the caught FP8 failing tape.
	for i := range 100 {
		rep, err := EvalK8FP8E4M3(ctx, wBug, caughtTape)
		if err != nil || rep.FP64Err == nil || rep.FP64Err.Error() != caughtOut.FP64Err.Error() || rep.ScheduleHash != caughtOut.ScheduleHash {
			t.Fatalf("K8 replay %d diverged: err=%v fp64=%v hash=%#x", i, err, rep.FP64Err, rep.ScheduleHash)
		}
	}

	// 3. Fixed K8 passes nominal, caught, and boundary-rich tapes with 0 mismatches & 0 hazards.
	for b0 := range 16 {
		tp := make([]byte, 160)
		tp[0] = byte(b0 % 4)
		tp[1] = byte(b0)
		for i := 2; i < len(tp); i++ {
			tp[i] = byte(b0*19 + i*5)
		}
		out, err := EvalK8FP8E4M3(ctx, wFix, tp)
		if err != nil || out.Status != hostemu.DetOK || out.FP64Err != nil || len(out.Hazards) != 0 {
			t.Fatalf("fixed K8 failed on b0=%d: err=%v status=%v fp64=%v hazards=%d",
				b0, err, out.Status, out.FP64Err, len(out.Hazards))
		}
	}
	fixCaught, err := EvalK8FP8E4M3(ctx, wFix, caughtTape)
	if err != nil || fixCaught.Status != hostemu.DetOK || fixCaught.FP64Err != nil || len(fixCaught.Hazards) != 0 {
		t.Fatalf("fixed K8 failed on caught tape: err=%v status=%v fp64=%v hazards=%d",
			err, fixCaught.Status, fixCaught.FP64Err, len(fixCaught.Hazards))
	}
	t.Logf("K8_FP8_E4M3_CALIB caught_hash=%#x caught_err=%q replay=100/100 fixed=pass",
		caughtOut.ScheduleHash, caughtOut.FP64Err.Error())
}
