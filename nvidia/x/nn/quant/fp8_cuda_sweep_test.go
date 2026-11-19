// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/eval"
)

// TestFP8HelpersMatchCudaSweep sweeps every redirected FP8 and UE8M0 encoder
// and decoder in nvidia/x/nn/quant against nvidia/x/cuda across Stride: 257
// (16,711,936 float32 patterns across all 10 IEEE classes) plus all 524,288
// upper-16-bit binade/subnormal/tie/non-finite boundary patterns and all 256
// byte codes, with both eval.Control and an explicit perturbed-reference Sweep
// positive control.
func TestFP8HelpersMatchCudaSweep(t *testing.T) {
	// 1. Exhaustive 256-code decoder checks.
	for c := range 256 {
		b := uint8(c)
		if got, want := math.Float32bits(E4M3ToFloat32(b)), math.Float32bits(cuda.E4M3frombits(b)); got != want {
			t.Fatalf("E4M3ToFloat32(%#02x) bits=%#08x, want %#08x", b, got, want)
		}
		if got, want := math.Float32bits(E5M2ToFloat32(b)), math.Float32bits(cuda.E5M2frombits(b)); got != want {
			t.Fatalf("E5M2ToFloat32(%#02x) bits=%#08x, want %#08x", b, got, want)
		}
		if got, want := math.Float32bits(DequantizeScaleUE8M0(b)), math.Float32bits(cuda.E8M0frombits(b)); got != want {
			t.Fatalf("DequantizeScaleUE8M0(%#02x) bits=%#08x, want %#08x", b, got, want)
		}
		if got, want := math.Float32bits(UE8M0(b).Float32()), math.Float32bits(cuda.E8M0frombits(b)); got != want {
			t.Fatalf("UE8M0(%#02x).Float32() bits=%#08x, want %#08x", b, got, want)
		}
		val, ok := fp8E4M3ToFloat32(b)
		wantE4 := cuda.E4M3frombits(b)
		if ok != !math.IsNaN(float64(wantE4)) || math.Float32bits(val) != math.Float32bits(wantE4) {
			t.Fatalf("fp8E4M3ToFloat32(%#02x) = (%#08x, %v), want (%#08x, %v)",
				b, math.Float32bits(val), ok, math.Float32bits(wantE4), !math.IsNaN(float64(wantE4)))
		}
	}

	// 2. Encoder sweeps against x/cuda.
	controls := []uint32{
		0x00000000, 0x80000000, 0x00400001, 0x80400001,
		0x3f800000, 0xbf800000, 0x7f800000, 0xff800000,
		0x7fc00000, 0xffc00001,
	}
	lows := []uint32{0x0000, 0x0001, 0x3fff, 0x4000, 0x7fff, 0x8000, 0x8001, 0xffff}

	wantFloat32ToUE8M0 := func(x uint32) uint32 {
		f := math.Float32frombits(x)
		if f <= 0 {
			return 0
		}
		return uint32(cuda.E8M0bits(f))
	}
	wantEncodeE4M3Scale := func(x uint32) uint32 {
		f := math.Float32frombits(x)
		if f <= 0 {
			return 0
		}
		b := cuda.E4M3bits(f)
		if b == 0 {
			return 1
		}
		return uint32(b)
	}
	wantQuantScale448 := func(x uint32) uint32 {
		a := math.Float32frombits(x &^ (1 << 31))
		return uint32(cuda.E8M0bits(a / 448.0))
	}

	encoders := []struct {
		name string
		got  func(float32) uint8
		want func(uint32) uint32
	}{
		{"Float32ToE4M3", Float32ToE4M3, func(x uint32) uint32 { return uint32(cuda.E4M3bits(math.Float32frombits(x))) }},
		{"Float32ToE5M2", Float32ToE5M2, func(x uint32) uint32 { return uint32(cuda.E5M2bits(math.Float32frombits(x))) }},
		{"float32ToFP8E4M3", float32ToFP8E4M3, func(x uint32) uint32 { return uint32(cuda.E4M3bits(math.Float32frombits(x))) }},
		{"Float32ToUE8M0", func(f float32) uint8 { return uint8(Float32ToUE8M0(f)) }, wantFloat32ToUE8M0},
		{"QuantizeScaleUE8M0_448", func(f float32) uint8 { return QuantizeScaleUE8M0(f, 448.0) }, wantQuantScale448},
		{"QuantizeScaleUE8M0_fallback", func(f float32) uint8 { return QuantizeScaleUE8M0(f, 0) }, wantQuantScale448},
		{"encodeE4M3Scale", encodeE4M3Scale, wantEncodeE4M3Scale},
	}

	for _, enc := range encoders {
		t.Run(enc.name, func(t *testing.T) {
			spec := eval.Spec{
				In:     eval.Float32,
				Stride: 257,
				Eval: func(in, out []uint32) error {
					for i, x := range in {
						out[i] = uint32(enc.got(math.Float32frombits(x)))
					}
					return nil
				},
				Want: enc.want,
			}
			if err := eval.Control(spec, controls); err != nil {
				t.Fatalf("Control: %v", err)
			}
			badSpec := spec
			badSpec.Stride = 65537
			badSpec.Want = func(x uint32) uint32 {
				w := enc.want(x)
				if x == 0x00000000 {
					return w ^ 1
				}
				return w
			}
			badTally, err := eval.Sweep(badSpec)
			if err != nil {
				t.Fatalf("perturbed Sweep: %v", err)
			}
			if badTally.Mismatches() != 1 {
				t.Fatalf("perturbed Sweep mismatches = %d, want 1", badTally.Mismatches())
			}

			tally, err := eval.Sweep(spec)
			if err != nil {
				t.Fatalf("Sweep: %v", err)
			}
			if err := tally.Err(); err != nil {
				t.Fatalf("%v", err)
			}

			for hi := range uint32(1 << 16) {
				for _, lo := range lows {
					x := hi<<16 | lo
					if g, w := uint32(enc.got(math.Float32frombits(x))), enc.want(x); g != w {
						t.Fatalf("boundary %#08x: got %#02x, want %#02x", x, g, w)
					}
				}
			}
		})
	}
}
