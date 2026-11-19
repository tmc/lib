// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestOwnedActivationRoundTripOracle(t *testing.T) {
	t.Run("mxfp8_block32", func(t *testing.T) {
		const (
			rows = 16
			cols = 64
		)
		layout, err := NewActivationLayout(ActFormatMXFP8Block32, rows, cols, RoundNearestEven)
		if err != nil {
			t.Fatalf("NewActivationLayout failed: %v", err)
		}
		// Add extra 32B padding to verify non-trivial RowStrideBytes handling.
		layout.RowStrideBytes = 96
		if err := layout.Validate(); err != nil {
			t.Fatalf("layout.Validate failed: %v", err)
		}

		input := make([]float32, rows*cols)
		for i := range input {
			sign := 1.0
			if i%3 == 1 {
				sign = -1.0
			}
			input[i] = float32(sign * (math.Sin(float64(i+1)*0.17)*18.0 + 0.5))
		}

		act, err := QuantizeActivation(input, layout)
		if err != nil {
			t.Fatalf("QuantizeActivation failed: %v", err)
		}
		defer func() {
			if relErr := act.Release(); relErr != nil {
				t.Errorf("Release failed: %v", relErr)
			}
		}()

		deq, err := act.DequantizeFloat32()
		if err != nil {
			t.Fatalf("DequantizeFloat32 failed: %v", err)
		}

		// Verify padding bytes in each row are zero.
		for r := 0; r < rows; r++ {
			for b := cols; b < layout.RowStrideBytes; b++ {
				if got := act.Values[r*layout.RowStrideBytes+b]; got != 0 {
					t.Fatalf("row %d padding byte %d = %#02x, want 0", r, b, got)
				}
			}
		}

		// Independent float64 oracle for MXFP8 block-32 quantization and dequantization.
		compared := 0
		for r := 0; r < rows; r++ {
			for blk := 0; blk < cols/32; blk++ {
				base := r*cols + blk*32
				amax64 := 0.0
				for i := 0; i < 32; i++ {
					av := math.Abs(float64(input[base+i]))
					if av > amax64 {
						amax64 = av
					}
				}
				ratio32 := float64(float32(amax64 / 448.0))
				wantExp := 0
				if ratio32 > 0 {
					wantExp = min(max(int(math.Ceil(math.Log2(ratio32)))+127, 0), 254)
				}
				gotExp := int(act.UE8M0Scales[r*layout.ScaleStride+blk])
				if gotExp != wantExp {
					t.Fatalf("row=%d blk=%d: UE8M0 exp=%d, want %d", r, blk, gotExp, wantExp)
				}
				scale64 := math.Ldexp(1.0, wantExp-127)
				for i := 0; i < 32; i++ {
					idx := base + i
					orig := float64(input[idx])
					wantQ := oracleQuantFP8E4M3Float64(float64(float32(orig/scale64)), true)
					wantDeq := float32(wantQ * scale64)
					if deq[idx] != wantDeq {
						t.Fatalf("idx=%d: deq=%v, want oracle %v", idx, deq[idx], wantDeq)
					}
					relTol := math.Max(0.16*math.Abs(orig), 0.05)
					if diff := math.Abs(float64(deq[idx]) - orig); diff > relTol {
						t.Fatalf("idx=%d: deq=%v vs orig=%v diff=%v > tol=%v", idx, deq[idx], orig, diff, relTol)
					}
					compared++
				}
			}
		}
		if compared < 1000 {
			t.Fatalf("compared %d elements, want >= 1000", compared)
		}
	})

	t.Run("fp8_pertoken", func(t *testing.T) {
		const (
			rows = 24
			cols = 45 // non-multiple of 32 to exercise 32B row stride padding (64B)
		)
		layout, err := NewActivationLayout(ActFormatFP8PerToken, rows, cols, RoundNearestEven)
		if err != nil {
			t.Fatalf("NewActivationLayout failed: %v", err)
		}
		if layout.RowStrideBytes != 64 {
			t.Fatalf("RowStrideBytes = %d, want 64", layout.RowStrideBytes)
		}

		input := make([]float32, rows*cols)
		for i := range input {
			input[i] = float32(math.Cos(float64(i+1)*0.23) * 42.0)
		}

		act, err := QuantizeActivation(input, layout)
		if err != nil {
			t.Fatalf("QuantizeActivation failed: %v", err)
		}
		defer func() {
			if relErr := act.Release(); relErr != nil {
				t.Errorf("Release failed: %v", relErr)
			}
		}()

		for r := 0; r < rows; r++ {
			for b := cols; b < layout.RowStrideBytes; b++ {
				if got := act.Values[r*layout.RowStrideBytes+b]; got != 0 {
					t.Fatalf("row %d padding byte %d = %#02x, want 0", r, b, got)
				}
			}
		}

		deq, err := act.DequantizeFloat32()
		if err != nil {
			t.Fatalf("DequantizeFloat32 failed: %v", err)
		}

		compared := 0
		for r := 0; r < rows; r++ {
			amax := float32(0)
			for c := 0; c < cols; c++ {
				av := float32(math.Abs(float64(input[r*cols+c])))
				if av > amax {
					amax = av
				}
			}
			wantScale := amax / 448.0
			gotScale := act.FP32Scales[r*layout.ScaleStride]
			if gotScale != wantScale {
				t.Fatalf("row %d: scale=%v, want %v", r, gotScale, wantScale)
			}
			invScale := float32(0)
			if wantScale > 0 {
				invScale = 1.0 / wantScale
			}
			for c := 0; c < cols; c++ {
				idx := r*cols + c
				orig := float64(input[idx])
				wantQ := oracleQuantFP8E4M3Float64(float64(input[idx]*invScale), true)
				wantDeq := float32(wantQ) * wantScale
				if deq[idx] != wantDeq {
					t.Fatalf("idx=%d: deq=%v, want oracle %v", idx, deq[idx], wantDeq)
				}
				relTol := math.Max(0.14*math.Abs(orig), 0.05)
				if diff := math.Abs(float64(deq[idx]) - orig); diff > relTol {
					t.Fatalf("idx=%d: deq=%v vs orig=%v diff=%v > tol=%v", idx, deq[idx], orig, diff, relTol)
				}
				compared++
			}
		}
		if compared < 1000 {
			t.Fatalf("compared %d elements, want >= 1000", compared)
		}
	})

	t.Run("bf16", func(t *testing.T) {
		const (
			rows = 32
			cols = 36 // 36 * 2 = 72 bytes -> padded to 96 bytes (multiple of 32B)
		)
		layout, err := NewActivationLayout(ActFormatBF16, rows, cols, RoundNearestEven)
		if err != nil {
			t.Fatalf("NewActivationLayout failed: %v", err)
		}
		if layout.RowStrideBytes != 96 {
			t.Fatalf("RowStrideBytes = %d, want 96", layout.RowStrideBytes)
		}

		input := make([]float32, rows*cols)
		for i := range input {
			input[i] = float32(math.Sin(float64(i+1)*0.31) * 125.5)
		}

		act, err := QuantizeActivation(input, layout)
		if err != nil {
			t.Fatalf("QuantizeActivation failed: %v", err)
		}
		defer func() {
			if relErr := act.Release(); relErr != nil {
				t.Errorf("Release failed: %v", relErr)
			}
		}()

		for r := 0; r < rows; r++ {
			for b := cols * 2; b < layout.RowStrideBytes; b++ {
				if got := act.Values[r*layout.RowStrideBytes+b]; got != 0 {
					t.Fatalf("row %d padding byte %d = %#02x, want 0", r, b, got)
				}
			}
		}

		deq, err := act.DequantizeFloat32()
		if err != nil {
			t.Fatalf("DequantizeFloat32 failed: %v", err)
		}

		compared := 0
		for i, orig := range input {
			bits := math.Float32bits(orig)
			wantBF16 := uint16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
			wantDeq := math.Float32frombits(uint32(wantBF16) << 16)
			if deq[i] != wantDeq {
				t.Fatalf("idx=%d: deq=%v, want oracle %v", i, deq[i], wantDeq)
			}
			relTol := math.Max(0.008*math.Abs(float64(orig)), 1e-4)
			if diff := math.Abs(float64(deq[i] - orig)); diff > relTol {
				t.Fatalf("idx=%d: deq=%v vs orig=%v diff=%v > tol=%v", i, deq[i], orig, diff, relTol)
			}
			compared++
		}
		if compared < 1000 {
			t.Fatalf("compared %d elements, want >= 1000", compared)
		}
	})
}

func TestOwnedActivationRoundingContracts(t *testing.T) {
	if got := RoundNearestEven.String(); got != "round_nearest_even" {
		t.Fatalf("RoundNearestEven.String() = %q, want %q", got, "round_nearest_even")
	}
	if got := RoundTowardZero.String(); got != "round_toward_zero" {
		t.Fatalf("RoundTowardZero.String() = %q, want %q", got, "round_toward_zero")
	}
	if got := RoundingContract(77).String(); got != "RoundingContract(77)" {
		t.Fatalf("RoundingContract(77).String() = %q, want %q", got, "RoundingContract(77)")
	}

	// 1. MXFP8 Block-32 tie & truncation cases:
	// Set element 0 to 448.0 so the block amax is 448.0 -> UE8M0 scale = 1.0 (exp = 127).
	// Fill remaining elements with exact midpoints between odd FP8 codes (lo) and even FP8 codes (hi=lo+1).
	input := make([]float32, 32)
	input[0] = 448.0
	for i := 1; i < 32; i++ {
		lo := (i * 2) - 1 // odd code in [1..61]
		hi := lo + 1      // even code
		mid := float32((fp8E4M3PosTable[lo] + fp8E4M3PosTable[hi]) * 0.5)
		if i%2 == 0 {
			mid = -mid
		}
		input[i] = mid
	}

	layoutRNE, err := NewActivationLayout(ActFormatMXFP8Block32, 1, 32, RoundNearestEven)
	if err != nil {
		t.Fatalf("NewActivationLayout(RNE): %v", err)
	}
	layoutRTZ, err := NewActivationLayout(ActFormatMXFP8Block32, 1, 32, RoundTowardZero)
	if err != nil {
		t.Fatalf("NewActivationLayout(RTZ): %v", err)
	}

	actRNE, err := QuantizeActivation(input, layoutRNE)
	if err != nil {
		t.Fatalf("QuantizeActivation(RNE): %v", err)
	}
	defer func() {
		if relErr := actRNE.Release(); relErr != nil {
			t.Errorf("Release(RNE): %v", relErr)
		}
	}()

	actRTZ, err := QuantizeActivation(input, layoutRTZ)
	if err != nil {
		t.Fatalf("QuantizeActivation(RTZ): %v", err)
	}
	defer func() {
		if relErr := actRTZ.Release(); relErr != nil {
			t.Errorf("Release(RTZ): %v", relErr)
		}
	}()

	deqRNE, err := actRNE.DequantizeFloat32()
	if err != nil {
		t.Fatalf("DequantizeFloat32(RNE): %v", err)
	}
	deqRTZ, err := actRTZ.DequantizeFloat32()
	if err != nil {
		t.Fatalf("DequantizeFloat32(RTZ): %v", err)
	}

	for i := 1; i < 32; i++ {
		lo := uint8((i * 2) - 1)
		hi := lo + 1
		sign := uint8(0)
		if i%2 == 0 {
			sign = 0x80
		}
		if got := actRNE.Values[i]; got != (sign | hi) {
			t.Fatalf("elem %d: RNE code = %#02x, want %#02x (even tie)", i, got, sign|hi)
		}
		if got := actRTZ.Values[i]; got != (sign | lo) {
			t.Fatalf("elem %d: RTZ code = %#02x, want %#02x (truncated toward zero)", i, got, sign|lo)
		}
		if math.Abs(float64(deqRTZ[i])) >= math.Abs(float64(deqRNE[i])) {
			t.Fatalf("elem %d: |deqRTZ|=%v should be strictly less than |deqRNE|=%v", i, deqRTZ[i], deqRNE[i])
		}
	}

	// 2. BF16 tie & truncation cases:
	// 0x3f818000 is halfway between odd BF16 0x3f81 and even BF16 0x3f82.
	bf16Input := make([]float32, 32)
	for i := range bf16Input {
		val := math.Float32frombits(0x3f818000)
		if i%2 == 1 {
			val = -val
		}
		bf16Input[i] = val
	}
	bf16LayoutRNE, err := NewActivationLayout(ActFormatBF16, 1, 32, RoundNearestEven)
	if err != nil {
		t.Fatalf("NewActivationLayout(BF16 RNE): %v", err)
	}
	bf16LayoutRTZ, err := NewActivationLayout(ActFormatBF16, 1, 32, RoundTowardZero)
	if err != nil {
		t.Fatalf("NewActivationLayout(BF16 RTZ): %v", err)
	}
	bf16RNE, err := QuantizeActivation(bf16Input, bf16LayoutRNE)
	if err != nil {
		t.Fatalf("QuantizeActivation(BF16 RNE): %v", err)
	}
	defer func() {
		if relErr := bf16RNE.Release(); relErr != nil {
			t.Errorf("Release(BF16 RNE): %v", relErr)
		}
	}()
	bf16RTZ, err := QuantizeActivation(bf16Input, bf16LayoutRTZ)
	if err != nil {
		t.Fatalf("QuantizeActivation(BF16 RTZ): %v", err)
	}
	defer func() {
		if relErr := bf16RTZ.Release(); relErr != nil {
			t.Errorf("Release(BF16 RTZ): %v", relErr)
		}
	}()

	for i := 0; i < 32; i++ {
		gotRNE := binary.LittleEndian.Uint16(bf16RNE.Values[i*2 : i*2+2])
		gotRTZ := binary.LittleEndian.Uint16(bf16RTZ.Values[i*2 : i*2+2])
		wantSign := uint16(0)
		if i%2 == 1 {
			wantSign = 0x8000
		}
		if gotRNE != (wantSign | 0x3f82) {
			t.Fatalf("bf16 elem %d: RNE=%#04x, want %#04x", i, gotRNE, wantSign|0x3f82)
		}
		if gotRTZ != (wantSign | 0x3f81) {
			t.Fatalf("bf16 elem %d: RTZ=%#04x, want %#04x", i, gotRTZ, wantSign|0x3f81)
		}
	}
}

func TestOwnedActivationValidationAndErrors(t *testing.T) {
	// Layout creation validation errors.
	if _, err := NewActivationLayout(ActFormatMXFP8Block32, 0, 32, RoundNearestEven); err == nil {
		t.Fatal("expected error for rows=0")
	}
	if _, err := NewActivationLayout(ActFormatMXFP8Block32, 2, 0, RoundNearestEven); err == nil {
		t.Fatal("expected error for cols=0")
	}
	if _, err := NewActivationLayout(ActFormatMXFP8Block32, 2, 48, RoundNearestEven); err == nil {
		t.Fatal("expected error for cols=48 not divisible by 32 in ActFormatMXFP8Block32")
	}
	if _, err := NewActivationLayout(ActFormatMXFP8Block32, 2, 32, RoundingContract(0)); err == nil {
		t.Fatal("expected error for invalid RoundingContract(0)")
	}
	if _, err := NewActivationLayout(ActivationFormat("unknown"), 2, 32, RoundNearestEven); err == nil {
		t.Fatal("expected error for unsupported ActivationFormat")
	}

	// Custom layout validation errors (unaligned RowStrideBytes, small RowStrideBytes, bad ScaleBlockSize/ScaleStride).
	validMX, err := NewActivationLayout(ActFormatMXFP8Block32, 2, 64, RoundNearestEven)
	if err != nil {
		t.Fatalf("NewActivationLayout failed: %v", err)
	}
	unaligned := validMX
	unaligned.RowStrideBytes = 80 // not a multiple of 32
	if err := unaligned.Validate(); err == nil {
		t.Fatal("expected error for unaligned RowStrideBytes=80")
	}
	shortStride := validMX
	shortStride.RowStrideBytes = 32 // < cols (64)
	if err := shortStride.Validate(); err == nil {
		t.Fatal("expected error for RowStrideBytes < cols")
	}
	badBlock := validMX
	badBlock.ScaleBlockSize = 16
	if err := badBlock.Validate(); err == nil {
		t.Fatal("expected error for mxfp8 ScaleBlockSize=16")
	}
	badScaleStride := validMX
	badScaleStride.ScaleStride = 1 // < cols/32 (2)
	if err := badScaleStride.Validate(); err == nil {
		t.Fatal("expected error for mxfp8 ScaleStride < cols/32")
	}

	validBF16, err := NewActivationLayout(ActFormatBF16, 2, 32, RoundNearestEven)
	if err != nil {
		t.Fatalf("NewActivationLayout(BF16) failed: %v", err)
	}
	badBF16Stride := validBF16
	badBF16Stride.RowStrideBytes = 32 // < cols*2 (64)
	if err := badBF16Stride.Validate(); err == nil {
		t.Fatal("expected error for bf16 RowStrideBytes < cols*2")
	}
	badBF16Scale := validBF16
	badBF16Scale.ScaleStride = 1
	if err := badBF16Scale.Validate(); err == nil {
		t.Fatal("expected error for non-zero bf16 ScaleStride")
	}

	validTok, err := NewActivationLayout(ActFormatFP8PerToken, 2, 32, RoundNearestEven)
	if err != nil {
		t.Fatalf("NewActivationLayout(FP8PerToken) failed: %v", err)
	}
	badTokBlock := validTok
	badTokBlock.ScaleBlockSize = 16
	if err := badTokBlock.Validate(); err == nil {
		t.Fatal("expected error for fp8 per-token ScaleBlockSize != cols")
	}
	badTokStride := validTok
	badTokStride.ScaleStride = 0
	if err := badTokStride.Validate(); err == nil {
		t.Fatal("expected error for fp8 per-token ScaleStride=0")
	}

	// Input length mismatch & non-finite input rejection.
	if _, err := QuantizeActivation(make([]float32, 31), validMX); err == nil {
		t.Fatal("expected error for input length mismatch")
	}
	for _, nonFinite := range []float32{
		float32(math.NaN()),
		float32(math.Inf(1)),
		float32(math.Inf(-1)),
	} {
		badIn := make([]float32, validMX.Rows*validMX.Cols)
		badIn[len(badIn)/2] = nonFinite
		if _, err := QuantizeActivation(badIn, validMX); err == nil {
			t.Fatalf("expected error for non-finite input %v", nonFinite)
		}
	}

	// Corrupted encoded state rejection in DequantizeFloat32.
	goodIn := make([]float32, validMX.Rows*validMX.Cols)
	for i := range goodIn {
		goodIn[i] = 1.5
	}
	actMX, err := QuantizeActivation(goodIn, validMX)
	if err != nil {
		t.Fatalf("QuantizeActivation failed: %v", err)
	}
	actMX.Values[0] = 0x7F // E4M3 NaN
	if _, err := actMX.DequantizeFloat32(); err == nil {
		t.Fatal("expected DequantizeFloat32 error for E4M3 NaN 0x7f in MXFP8")
	}
	actMX.Values[0] = 0
	actMX.UE8M0Scales[0] = 0xFF // UE8M0 NaN
	if _, err := actMX.DequantizeFloat32(); err == nil {
		t.Fatal("expected DequantizeFloat32 error for UE8M0 NaN 0xff")
	}
	actMX.UE8M0Scales = actMX.UE8M0Scales[:1]
	if _, err := actMX.DequantizeFloat32(); err == nil {
		t.Fatal("expected DequantizeFloat32 error for truncated UE8M0Scales")
	}
	actMX.Values = actMX.Values[:10]
	if _, err := actMX.DequantizeFloat32(); err == nil {
		t.Fatal("expected DequantizeFloat32 error for truncated Values")
	}

	actTok, err := QuantizeActivation(make([]float32, validTok.Rows*validTok.Cols), validTok)
	if err != nil {
		t.Fatalf("QuantizeActivation(FP8PerToken) failed: %v", err)
	}
	actTok.Values[0] = 0xFF // -NaN in E4M3
	if _, err := actTok.DequantizeFloat32(); err == nil {
		t.Fatal("expected DequantizeFloat32 error for E4M3 NaN 0xff in FP8PerToken")
	}
	actTok.Values[0] = 0
	actTok.FP32Scales[0] = float32(math.NaN())
	if _, err := actTok.DequantizeFloat32(); err == nil {
		t.Fatal("expected DequantizeFloat32 error for NaN FP32Scale")
	}

	actBF16, err := QuantizeActivation(make([]float32, validBF16.Rows*validBF16.Cols), validBF16)
	if err != nil {
		t.Fatalf("QuantizeActivation(BF16) failed: %v", err)
	}
	binary.LittleEndian.PutUint16(actBF16.Values[0:2], 0x7FC0) // BF16 quiet NaN
	if _, err := actBF16.DequantizeFloat32(); err == nil {
		t.Fatal("expected DequantizeFloat32 error for BF16 NaN")
	}
}

func TestOwnedActivationLifetime(t *testing.T) {
	var nilAct *OwnedActivation
	if !nilAct.Released() {
		t.Fatal("nil OwnedActivation should report Released() == true")
	}
	if err := nilAct.Release(); err != nil {
		t.Fatalf("nilAct.Release() = %v, want nil", err)
	}
	if _, err := nilAct.DequantizeFloat32(); err == nil {
		t.Fatal("nilAct.DequantizeFloat32() succeeded, want error")
	}

	formats := []ActivationFormat{
		ActFormatMXFP8Block32,
		ActFormatFP8PerToken,
		ActFormatBF16,
	}
	for _, format := range formats {
		t.Run(string(format), func(t *testing.T) {
			layout, err := NewActivationLayout(format, 2, 32, RoundNearestEven)
			if err != nil {
				t.Fatalf("NewActivationLayout(%s): %v", format, err)
			}
			input := make([]float32, layout.Rows*layout.Cols)
			for i := range input {
				input[i] = float32(i+1) * 1.25
			}
			act, err := QuantizeActivation(input, layout)
			if err != nil {
				t.Fatalf("QuantizeActivation(%s): %v", format, err)
			}
			if act.Released() {
				t.Fatal("newly quantized activation reported Released() == true")
			}

			// Retain references to the underlying backing arrays before Release().
			valuesBacking := act.Values
			ue8Backing := act.UE8M0Scales
			fp32Backing := act.FP32Scales

			nonZeroBefore := false
			for _, b := range valuesBacking {
				if b != 0 {
					nonZeroBefore = true
					break
				}
			}
			if !nonZeroBefore {
				t.Fatal("expected non-zero quantized values before Release()")
			}

			if err := act.Release(); err != nil {
				t.Fatalf("Release() failed: %v", err)
			}
			if !act.Released() {
				t.Fatal("Released() == false after Release()")
			}

			// Verify backing storage was zeroed.
			for i, b := range valuesBacking {
				if b != 0 {
					t.Fatalf("valuesBacking[%d] = %#02x after Release(), want 0", i, b)
				}
			}
			for i, s := range ue8Backing {
				if s != 0 {
					t.Fatalf("ue8Backing[%d] = %d after Release(), want 0", i, s)
				}
			}
			for i, s := range fp32Backing {
				if s != 0 {
					t.Fatalf("fp32Backing[%d] = %v after Release(), want 0", i, s)
				}
			}

			// Verify DequantizeFloat32 fails with an explicit error after Release().
			_, deqErr := act.DequantizeFloat32()
			if deqErr == nil {
				t.Fatal("DequantizeFloat32() succeeded after Release(), want error")
			}
			if !strings.Contains(deqErr.Error(), "released") {
				t.Fatalf("DequantizeFloat32() error = %q, want substring %q", deqErr.Error(), "released")
			}

			// Verify Release() is idempotent.
			if err := act.Release(); err != nil {
				t.Fatalf("second Release() failed: %v", err)
			}
			if !act.Released() {
				t.Fatal("Released() == false after second Release()")
			}
		})
	}
}

func TestDeviceActivationLifetime(t *testing.T) {
	var nilDevAct *DeviceActivation
	if !nilDevAct.Released() {
		t.Fatal("nil DeviceActivation should report Released() == true")
	}
	if err := nilDevAct.Release(); err != nil {
		t.Fatalf("nilDevAct.Release() = %v, want nil", err)
	}
	if _, err := nilDevAct.CopyToHost(); err == nil {
		t.Fatal("nilDevAct.CopyToHost() succeeded, want error")
	}

	layout, err := NewActivationLayout(ActFormatMXFP8Block32, 2, 32, RoundNearestEven)
	if err != nil {
		t.Fatalf("NewActivationLayout: %v", err)
	}
	devAct := &DeviceActivation{Layout: layout}
	if devAct.Released() {
		t.Fatal("new DeviceActivation reported Released() == true")
	}
	if _, err := devAct.CopyToHost(); err == nil {
		t.Fatal("CopyToHost on unallocated DeviceActivation succeeded, want error")
	}
	if err := devAct.Release(); err != nil {
		t.Fatalf("devAct.Release() failed: %v", err)
	}
	if !devAct.Released() {
		t.Fatal("devAct.Released() == false after Release()")
	}
	if _, err := devAct.CopyToHost(); err == nil || !strings.Contains(err.Error(), "released") {
		t.Fatalf("CopyToHost after Release() = %v, want released error", err)
	}
	if err := devAct.Release(); err != nil {
		t.Fatalf("second devAct.Release() failed: %v", err)
	}
}

func oracleQuantFP8E4M3Float64(x float64, rne bool) float64 {
	if math.IsNaN(x) {
		return math.NaN()
	}
	sign := 1.0
	if math.Signbit(x) {
		sign = -1.0
		x = -x
	}
	if x >= 448.0 {
		return sign * 448.0
	}
	if x == 0 {
		return sign * 0.0
	}
	var grid [127]float64
	for code := 0; code < 127; code++ {
		exp := (code >> 3) & 0x0F
		mant := code & 0x07
		if exp == 0 {
			grid[code] = float64(mant) / 512.0
		} else {
			grid[code] = math.Ldexp(1.0+float64(mant)/8.0, exp-7)
		}
	}
	if !rne {
		best := 0.0
		for code := 0; code < 127; code++ {
			if grid[code] <= x {
				best = grid[code]
			} else {
				break
			}
		}
		return sign * best
	}
	hi := 126
	for code := 0; code < 127; code++ {
		if grid[code] >= x {
			hi = code
			break
		}
	}
	if hi == 0 {
		return sign * 0.0
	}
	lo := hi - 1
	dl := x - grid[lo]
	du := grid[hi] - x
	if dl < du || (dl == du && lo%2 == 0) {
		return sign * grid[lo]
	}
	return sign * grid[hi]
}

// TestOwnedActivationE4M3RoundTowardZero pins the RoundTowardZero branch of
// float32ToFP8E4M3WithRounding. Each input is three quarters of the way from
// one E4M3 code to the next, so round toward zero gives the lower code and
// round to nearest even the upper one. The codes come from cuda.E4M3frombits,
// not from the table the branch searches.
func TestOwnedActivationE4M3RoundTowardZero(t *testing.T) {
	const cols = 256
	input := make([]float32, cols)
	want := make([]uint8, cols)
	input[0], want[0] = fp8E4M3Max, 0x7e // per-token scale of exactly 1
	n := 1
	for c := 1; c < 0x7e; c++ {
		lo, hi := cuda.E4M3frombits(uint8(c)), cuda.E4M3frombits(uint8(c+1))
		v := lo + 0.75*(hi-lo)
		input[n], want[n] = v, uint8(c)
		input[n+1], want[n+1] = -v, 0x80|uint8(c)
		n += 2
	}

	for i, x := range input[1:n] {
		if got := float32ToFP8E4M3WithRounding(x, RoundTowardZero); got != want[i+1] {
			t.Errorf("float32ToFP8E4M3WithRounding(%v, RoundTowardZero) = %#02x, want %#02x", x, got, want[i+1])
		}
		if got := float32ToFP8E4M3WithRounding(x, RoundNearestEven); got != want[i+1]+1 {
			t.Errorf("float32ToFP8E4M3WithRounding(%v, RoundNearestEven) = %#02x, want %#02x", x, got, want[i+1]+1)
		}
	}

	layout, err := NewActivationLayout(ActFormatFP8PerToken, 1, cols, RoundTowardZero)
	if err != nil {
		t.Fatalf("NewActivationLayout: %v", err)
	}
	act, err := QuantizeActivation(input, layout)
	if err != nil {
		t.Fatalf("QuantizeActivation: %v", err)
	}
	defer func() {
		if err := act.Release(); err != nil {
			t.Errorf("Release: %v", err)
		}
	}()
	if act.FP32Scales[0] != 1 {
		t.Fatalf("scale = %v, want 1", act.FP32Scales[0])
	}
	for i, w := range want {
		if got := act.Values[i]; got != w {
			t.Errorf("Values[%d] (input %v) = %#02x, want %#02x", i, input[i], got, w)
		}
	}
}
