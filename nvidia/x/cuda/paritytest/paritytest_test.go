package paritytest

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

func TestCompareOutputsAndRepeatability(t *testing.T) {
	srcSHA := strings.Repeat("a", 64)
	inSHA := strings.Repeat("b", 64)
	capSHA := strings.Repeat("c", 64)

	t.Run("ulp_and_strict_receipt", func(t *testing.T) {
		// Verify IEEE ULP oracle: +0.0 vs -0.0 has 0 ULP numerically, and
		// math.Nextafter32(1.0, 2.0) has exact 1 ULP distance from 1.0.
		negZero32 := float32(math.Copysign(0, -1))
		ref := []float32{0.0, 1.0, -2.5, 8.0}
		cand := []float32{negZero32, math.Nextafter32(1.0, 2.0), -2.5, 8.0}
		repeats := [][]float32{slices.Clone(cand), slices.Clone(cand), slices.Clone(cand)}

		res, rec := CompareOutputs(ref, cand, repeats, CompareOpts{
			MaxULP:        1,
			MaxAbsDiff:    1e-6,
			CosineMin:     0.999999,
			SourceSHA256:  srcSHA,
			InputSHA256:   inSHA,
			CaptureSHA256: capSHA,
		})
		if !res.Passed || !res.RepeatBitIdentical || res.MaxULP != 1 || res.UniqueRunHashes != 1 {
			t.Fatalf("unexpected CompareResult: %+v", res)
		}
		pi := cudaprofparity.ValidateReceipt(rec, srcSHA, inSHA, capSHA, true)
		if !pi.Passed || pi.Status != diff.StatusMeasured {
			t.Fatalf("strict receipt validation failed: %+v", pi)
		}

		// Tightening MaxULP=0 (exact mode) must fail at element 1 (1 ULP diff).
		resExact, _ := CompareOutputs(ref, cand, repeats, CompareOpts{})
		if resExact.Passed || resExact.FirstDiffPos != 1 {
			t.Fatalf("exact mode accepted 1-ULP difference: %+v", resExact)
		}
	})

	t.Run("repeat_bit_identity_catches_minus_zero", func(t *testing.T) {
		// Crucial determinism check: +0.0 == -0.0 under float32 ==, so a naive
		// float comparison would miss a sign-of-zero race across repeat runs.
		// Byte-hash repeatability MUST catch it!
		negZero32 := float32(math.Copysign(0, -1))
		ref := []float32{0.0, 1.0, 2.0, 3.0}
		cand := []float32{0.0, 1.0, 2.0, 3.0}
		driftRepeat := []float32{negZero32, 1.0, 2.0, 3.0}

		res, rec := CompareOutputs(ref, cand, [][]float32{slices.Clone(cand), driftRepeat}, CompareOpts{
			MaxAbsDiff:    1e-5,
			SourceSHA256:  srcSHA,
			InputSHA256:   inSHA,
			CaptureSHA256: capSHA,
		})
		if res.Passed || res.RepeatBitIdentical || res.UniqueRunHashes != 2 {
			t.Fatalf("repeatability check missed +0.0 vs -0.0 bit drift: %+v", res)
		}
		pi := cudaprofparity.ValidateReceipt(rec, srcSHA, inSHA, capSHA, true)
		if pi.Passed {
			t.Fatal("receipt Passed=true despite RepeatBitIdentical=false")
		}
	})

	t.Run("uint16_f16_and_bf16_and_nan", func(t *testing.T) {
		refBF16 := []uint16{cuda.BF16bits(1.0), cuda.BF16bits(-4.0)}
		candBF16 := []uint16{cuda.BF16bits(1.0) + 1, cuda.BF16bits(-4.0)}
		resBF16, _ := CompareOutputs(refBF16, candBF16, [][]uint16{candBF16}, CompareOpts{
			DType:      cuda.BF16,
			MaxULP:     1,
			MaxAbsDiff: 1e-2,
		})
		if !resBF16.Passed || resBF16.MaxULP != 1 {
			t.Fatalf("BF16 1-ULP compare failed: %+v", resBF16)
		}

		// Inject F16 NaN (0x7e00): must fail closed with AllFinite=false.
		refF16 := []uint16{cuda.F16bits(2.0), cuda.F16bits(3.0)}
		nanF16 := []uint16{cuda.F16bits(2.0), 0x7e00}
		resNaN, _ := CompareOutputs(refF16, nanF16, [][]uint16{nanF16}, CompareOpts{MaxAbsDiff: 1.0})
		if resNaN.Passed || resNaN.AllFinite || resNaN.FirstDiffPos != 1 {
			t.Fatalf("NaN output did not fail closed: %+v", resNaN)
		}
	})
}

func TestSingleBufferProtocol(t *testing.T) {
	// Verify that runSingleBufferProtocol resets the shared buffer before ref,
	// before cand, and before every repeat run (catching kernels that accumulate
	// into stale unzeroed output).
	sharedBuf := make([]float64, 4)
	resets := 0
	candCalls := 0

	res, _, err := runSingleBufferProtocol(
		len(sharedBuf),
		func() error {
			resets++
			for i := range sharedBuf {
				sharedBuf[i] = 0
			}
			return nil
		},
		func() error {
			for i := range sharedBuf {
				sharedBuf[i] += float64(i + 1)
			}
			return nil
		},
		func() error {
			candCalls++
			for i := range sharedBuf {
				sharedBuf[i] += float64(i + 1)
			}
			return nil
		},
		func(dst []float64) error {
			copy(dst, sharedBuf)
			return nil
		},
		CompareOpts{RepeatRuns: 3},
	)
	if err != nil {
		t.Fatalf("runSingleBufferProtocol: %v", err)
	}
	// 1 reset for ref + 1 reset for cand + 3 resets for repeats = 5 resets, 4 cand runs.
	if !res.Passed || !res.RepeatBitIdentical || resets != 5 || candCalls != 4 || res.RepeatRuns != 3 {
		t.Fatalf("protocol counts: passed=%v resets=%d candCalls=%d res=%+v", res.Passed, resets, candCalls, res)
	}

	// Planted nondeterminism on repeat #2 must be caught.
	trial := 0
	resFlaky, _, err := runSingleBufferProtocol(
		len(sharedBuf),
		func() error {
			for i := range sharedBuf {
				sharedBuf[i] = 0
			}
			return nil
		},
		func() error {
			sharedBuf[0] = 42.0
			return nil
		},
		func() error {
			trial++
			sharedBuf[0] = 42.0
			if trial == 3 {
				sharedBuf[0] = 42.0 + 1e-12
			}
			return nil
		},
		func(dst []float64) error {
			copy(dst, sharedBuf)
			return nil
		},
		CompareOpts{MaxAbsDiff: 1e-6, RepeatRuns: 3},
	)
	if err != nil {
		t.Fatal(err)
	}
	if resFlaky.Passed || resFlaky.RepeatBitIdentical || resFlaky.UniqueRunHashes != 2 {
		t.Fatalf("flaky repeat not caught: %+v", resFlaky)
	}
}

func TestTailSlackCanaryAndAlignment(t *testing.T) {
	const rows, stride = 16, 32
	const logical = rows * stride
	const tail = DefaultTailRows * stride // 128 * 32 = 4096 tail canary elements

	buf := make([]float32, logical+tail)
	if err := FillTailCanary(buf, logical, tail); err != nil {
		t.Fatalf("FillTailCanary: %v", err)
	}
	// Adjacent control: writing every logical element [0 .. logical-1] must NOT trip canary.
	for i := 0; i < logical; i++ {
		buf[i] = float32(i) * 0.25
	}
	if err := VerifyTailCanary(buf, logical, tail); err != nil {
		t.Fatalf("adjacent logical write tripped canary: %v", err)
	}

	// Planted overrun at first tail element (logical + 0).
	saved := buf[logical]
	buf[logical] = float32(math.NaN())
	err := VerifyTailCanary(buf, logical, tail)
	if err == nil || !strings.Contains(err.Error(), "tail element 0") {
		t.Fatalf("overrun at tail element 0 err = %v, want tail element 0 clobber", err)
	}
	buf[logical] = saved

	// Planted overrun at the very last byte of the 128-row tail slack (logical + tail - 1).
	buf[logical+tail-1] = 0.0
	errLast := VerifyTailCanary(buf, logical, tail)
	if errLast == nil || !strings.Contains(errLast.Error(), "tail element 4095") {
		t.Fatalf("overrun at last tail element err = %v, want tail element 4095 clobber", errLast)
	}

	// Alignment checks: 1..16 via kernel.CheckPointerAlignment AND 128/256/4096 arena alignments.
	for _, align := range []int{1, 2, 4, 8, 16, 32, 64, 128, 256, 4096} {
		if err := CheckAlignment("cache", driver.DevicePtr(0x10000), align); err != nil {
			t.Fatalf("CheckAlignment(0x10000, %d): %v", align, err)
		}
		if align > 1 {
			if err := CheckAlignment("cache", driver.DevicePtr(0x10000+uintptr(align/2)), align); err == nil {
				t.Fatalf("CheckAlignment accepted unaligned pointer for align=%d", align)
			}
		}
	}
	for _, badAlign := range []int{-4, 0, 3, 192} {
		if err := CheckAlignment("cache", driver.DevicePtr(0x10000), badAlign); !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("CheckAlignment(badAlign=%d) = %v, want wrapping cuda.ErrUnsupported", badAlign, err)
		}
	}
}

func TestDeviceGateDistinguishesPendingFromInvalidArgs(t *testing.T) {
	noop := func(*cuda.Stream) error { return nil }
	reset := func() error { return nil }
	var zeroSlice cuda.Slice[float32]

	// Invalid arguments must fail with validation errors, NOT ErrHardwarePending.
	if _, _, err := RunCompareKernels(nil, nil, noop, zeroSlice, reset, CompareOpts{}); err == nil || errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("nil runner err = %v, want validation error (not ErrHardwarePending)", err)
	}
	if err := RunCheckTailSlack(nil, zeroSlice, 16, 128, 3, noop); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("non-power-of-two align err = %v, want cuda.ErrUnsupported", err)
	}

	// Valid callbacks with nil *cuda.Device must report cuda.ErrHardwarePending.
	if _, _, err := RunCompareKernels(nil, noop, noop, zeroSlice, reset, CompareOpts{}); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("nil device CompareKernels err = %v, want cuda.ErrHardwarePending", err)
	}
	if err := RunCheckTailSlack(nil, zeroSlice, 16, 128, 128, noop); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("nil device CheckTailSlack err = %v, want cuda.ErrHardwarePending", err)
	}
}
