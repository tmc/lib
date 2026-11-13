// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/bitsweep"
	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// The reference below is written from the OCP Microscaling Formats (MX)
// v1.0 specification in float64. It shares no code with QuantizeMXFP8:
// it finds the scale by searching powers of two and rounds elements by
// searching the E4M3 value set, where the implementation uses bit
// arithmetic and cudadtype's conversions.

// refE4M3 holds the 127 non-negative finite float8_e4m3fn values, indexed
// by code: exponent field E and mantissa field M give M/8 * 2^-6 for
// E = 0 and (1 + M/8) * 2^(E-7) otherwise; code 0x7f is NaN.
var refE4M3 = func() []float64 {
	v := make([]float64, 127)
	for c := range v {
		e, m := c>>3, float64(c&7)
		if e == 0 {
			v[c] = m / 8 * math.Ldexp(1, -6)
		} else {
			v[c] = (1 + m/8) * math.Ldexp(1, e-7)
		}
	}
	return v
}()

// refE4M3Code rounds the finite x to the nearest E4M3 value, ties to the
// even code, saturating to ±448.
func refE4M3Code(x float64) uint8 {
	sign := uint8(0)
	if math.Signbit(x) {
		sign, x = 0x80, -x
	}
	best := 0
	for c, v := range refE4M3 {
		d, bd := math.Abs(v-x), math.Abs(refE4M3[best]-x)
		if d < bd || d == bd && c%2 == 0 && best%2 == 1 {
			best = c
		}
	}
	return sign | uint8(best)
}

// refBF16 rounds the float32 x to bfloat16 (8 significant bits, the
// smallest subnormal 2^-133), nearest even, in float64.
func refBF16(x float32) float64 {
	v := float64(x)
	if v == 0 || math.IsInf(v, 0) || math.IsNaN(v) {
		return v
	}
	_, exp := math.Frexp(v) // |v| = f * 2^exp, f in [0.5, 1)
	ulp := math.Ldexp(1, max(exp-8, -133))
	r := math.RoundToEven(v/ulp) * ulp
	if math.Abs(r) >= math.Ldexp(1, 128) {
		return math.Inf(int(math.Copysign(1, v)))
	}
	if r == 0 {
		return math.Copysign(0, v)
	}
	return r
}

// refMXFP8 quantizes one block of values already rounded to BF16.
func refMXFP8(block []float64) (scale uint8, codes []uint8) {
	codes = make([]uint8, len(block))
	amax := 0.0
	for _, v := range block {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			for i, w := range block {
				codes[i] = 0x7f
				if math.Signbit(w) {
					codes[i] |= 0x80
				}
			}
			return 0xff, codes
		}
		amax = max(amax, math.Abs(v))
	}
	// The scale is the smallest 2^e, e in [-127, 127], not below the
	// float32 quotient amax/448. A float64 quotient of float32 operands
	// rounds to the same float32 as a float32 division.
	q := float64(float32(amax / 448))
	e := -127
	for e < 127 && math.Ldexp(1, e) < q {
		e++
	}
	for i, v := range block {
		codes[i] = refE4M3Code(v / math.Ldexp(1, e))
	}
	return uint8(e + 127), codes
}

func bf16Bytes(vs ...uint16) []byte {
	b := make([]byte, 2*len(vs))
	for i, v := range vs {
		binary.LittleEndian.PutUint16(b[2*i:], v)
	}
	return b
}

func f32Bytes(vs ...float32) []byte {
	b := make([]byte, 4*len(vs))
	for i, v := range vs {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

// mxfp8Sweep returns a sweep of every BF16 pattern x through
// QuantizeMXFP8, one block per input: x, then rest. The result packs the
// block's scale in bits 16-23, x's code in 8-15 and the second element's
// code in 0-7. quantize is the function under test.
func mxfp8Sweep(t *testing.T, rest []uint16, quantize func(q, scales, src []byte) (int64, error)) bitsweep.Spec {
	block := func(x uint32) []uint16 {
		return append([]uint16{uint16(x)}, rest...)
	}
	return bitsweep.Spec{
		In: bitsweep.BFloat16,
		Eval: func(in, out []uint32) error {
			var src []uint16
			var wantBad int64
			for _, x := range in {
				src = append(src, block(x)...)
				if x&0x7f80 == 0x7f80 {
					wantBad++
				}
			}
			q, scales := make([]byte, len(src)), make([]byte, len(in))
			bad, err := quantize(q, scales, bf16Bytes(src...))
			if err != nil {
				return err
			}
			if bad != wantBad {
				t.Errorf("inputs %#x..: nonfinite = %d, want %d", in[0], bad, wantBad)
			}
			for i := range in {
				out[i] = uint32(scales[i])<<16 | uint32(q[32*i])<<8 | uint32(q[32*i+1])
			}
			return nil
		},
		Want: func(x uint32) uint32 {
			var vs []float64
			for _, h := range block(x) {
				vs = append(vs, float64(math.Float32frombits(uint32(h)<<16)))
			}
			s, c := refMXFP8(vs)
			return uint32(s)<<16 | uint32(c[0])<<8 | uint32(c[1])
		},
	}
}

func quantizeBF16(q, scales, src []byte) (int64, error) {
	return QuantizeMXFP8(q, scales, src, cudadtype.BF16)
}

// controlInputs has one BF16 pattern of each sign and class.
var controlInputs = []uint32{0x0000, 0x8000, 0x0001, 0x8040, 0x3f80, 0xc3e0, 0x7f80, 0xff80, 0x7fc1, 0xffc0}

// TestQuantizeMXFP8Sweep runs every BF16 pattern through QuantizeMXFP8
// twice: alone in a block of zeros, where it sets the scale, and beside
// 448 and -1, where the scale is at least 1 and the pattern rounds across
// E4M3's whole range, subnormals and saturation included.
func TestQuantizeMXFP8Sweep(t *testing.T) {
	zeros := make([]uint16, 31)
	anchored := make([]uint16, 31)
	anchored[0], anchored[1] = 0x43e0, 0xbf80 // 448, -1
	for _, tt := range []struct {
		name string
		rest []uint16
	}{
		{"alone", zeros},
		{"anchored", anchored},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := mxfp8Sweep(t, tt.rest, quantizeBF16)
			if err := bitsweep.Control(s, controlInputs); err != nil {
				t.Fatal(err)
			}
			tally, err := bitsweep.Sweep(s)
			if err != nil {
				t.Fatal(err)
			}
			if err := tally.Err(); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s:\n%s", tt.name, tally)
		})
	}
}

// TestQuantizeMXFP8OldScaleRuleFails runs the sweep against the scale
// rule cudaquant had before it followed OCP: amax floored at 1e-12, so an
// all-zero block took exponent 79. The sweep must reject it at both zeros
// and every BF16 subnormal, at some normals below 1e-12, and at no NaN or
// infinity.
func TestQuantizeMXFP8OldScaleRuleFails(t *testing.T) {
	old := func(amax float32) uint8 {
		r := math.Max(float64(amax), 1e-12) / 448
		return uint8(min(max(int(math.Ceil(math.Log2(float64(float32(r)))))+127, 0), 254))
	}
	s := mxfp8Sweep(t, make([]uint16, 31), func(q, scales, src []byte) (int64, error) {
		bad, err := quantizeBF16(q, scales, src)
		for b := range scales {
			x := binary.LittleEndian.Uint16(src[64*b:])
			if x&0x7f80 == 0x7f80 {
				continue
			}
			scales[b] = old(math.Float32frombits(uint32(x&0x7fff) << 16))
			inv := 1 / math.Ldexp(1, int(scales[b])-127)
			q[32*b] = cudadtype.E4M3bits(float32(float64(cudadtype.BF16frombits(x)) * inv))
			q[32*b+1] = 0
		}
		return bad, err
	})
	tally, err := bitsweep.Sweep(s)
	if err != nil {
		t.Fatal(err)
	}
	if tally.Mismatches() == 0 {
		t.Fatal("the old scale rule passed the sweep")
	}
	tiny := uint64(0) // positive BF16 normals below 1e-12
	for h := uint16(0x0080); cudadtype.BF16frombits(h) < 1e-12; h++ {
		tiny++
	}
	for c := range bitsweep.NumClass {
		want := uint64(0)
		switch c {
		case bitsweep.PosZero, bitsweep.NegZero, bitsweep.PosSubnormal, bitsweep.NegSubnormal:
			want = tally.Compared[c]
		case bitsweep.PosNormal, bitsweep.NegNormal:
			if n := tally.Mismatched[c]; n == 0 || n > tiny {
				t.Errorf("%v: %d mismatched, want 1 to %d", c, n, tiny)
			}
			continue
		}
		if tally.Mismatched[c] != want {
			t.Errorf("%v: %d of %d mismatched, want %d", c, tally.Mismatched[c], tally.Compared[c], want)
		}
	}
}

func TestQuantizeMXFP8(t *testing.T) {
	negZero := float32(math.Copysign(0, -1))
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	tests := []struct {
		name      string
		set       map[int]float32 // the rest of the 32 elements are +0
		scale     uint8
		codes     map[int]uint8 // the rest are 0x00
		nonfinite int64
	}{
		{"all-zero block", nil, 0, nil, 0},
		{"signed zeros keep their signs", map[int]float32{0: negZero, 31: negZero}, 0, map[int]uint8{0: 0x80, 31: 0x80}, 0},
		{"amax 448", map[int]float32{0: 448, 1: -448, 2: 1}, 127, map[int]uint8{0: 0x7e, 1: 0xfe, 2: 0x38}, 0},
		{"amax 1", map[int]float32{5: 1, 6: -0.5}, 119, map[int]uint8{5: 0x78, 6: 0xf0}, 0},
		{"amax just above 448 doubles the scale", map[int]float32{0: 450, 1: 3}, 128, map[int]uint8{0: 0x76, 1: 0x3c}, 0},
		// 1 + 2^-4 + 2^-9 rounds to the BF16 1.0625, an E4M3 tie that goes
		// to even 1.0; rounded to E4M3 directly it would be 1.125.
		{"rounds to bf16 first", map[int]float32{0: 448, 1: 1 + 0x1p-4 + 0x1p-9}, 127, map[int]uint8{0: 0x7e, 1: 0x38}, 0},
		{"quotient at or below 2^-127 takes exponent 0", map[int]float32{0: 0x1p-130, 1: -0x1p-133}, 0, map[int]uint8{0: 0x20, 1: 0x88}, 0},
		{"quotient above 2^-127 takes exponent 1", map[int]float32{0: 0x1p-118}, 1, map[int]uint8{0: 0x78}, 0},
		{"largest finite bf16", map[int]float32{0: math.Float32frombits(0x7f7f0000)}, 247, map[int]uint8{0: 0x78}, 0},
		{"float32 max rounds to an infinite bf16", map[int]float32{0: math.MaxFloat32}, 0xff, nanCodes(map[int]bool{}), 1},
		{"NaN block", map[int]float32{3: nan, 4: -1}, 0xff, nanCodes(map[int]bool{4: true}), 1},
		{"infinities", map[int]float32{0: inf, 1: -inf}, 0xff, nanCodes(map[int]bool{1: true}), 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := make([]float32, 32)
			for i, v := range tt.set {
				src[i] = v
			}
			q, scales := make([]byte, 32), make([]byte, 1)
			bad, err := QuantizeMXFP8(q, scales, f32Bytes(src...), cudadtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			if bad != tt.nonfinite || scales[0] != tt.scale {
				t.Errorf("nonfinite %d scale %d, want %d and %d", bad, scales[0], tt.nonfinite, tt.scale)
			}
			for i, c := range q {
				if want := tt.codes[i]; c != want {
					t.Errorf("code %d = %#02x, want %#02x", i, c, want)
				}
			}
			// The float64 reference agrees with each hand value.
			ref := make([]float64, 32)
			for i, v := range src {
				ref[i] = refBF16(v)
			}
			if s, c := refMXFP8(ref); s != scales[0] || string(c) != string(q) {
				t.Errorf("reference gives scale %d codes %x, quantizer %d %x", s, c, scales[0], q)
			}
		})
	}
}

// nanCodes returns the codes of a non-finite block whose elements are
// +0 or, where neg is set, negative.
func nanCodes(neg map[int]bool) map[int]uint8 {
	m := make(map[int]uint8)
	for i := range 32 {
		m[i] = 0x7f
		if neg[i] {
			m[i] = 0xff
		}
	}
	return m
}

// TestQuantizeMXFP8F32 checks F32 input against the reference on random
// blocks spanning many binades, and that it equals quantizing the same
// values rounded to BF16.
func TestQuantizeMXFP8F32(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	const blocks = 4096
	src := make([]float32, 32*blocks)
	for b := range blocks {
		e := rng.IntN(260) - 140
		for i := range 32 {
			v := float32(math.Ldexp(rng.Float64()*2-1, e-rng.IntN(12)))
			if rng.IntN(16) == 0 {
				v = 0
			}
			src[32*b+i] = v
		}
	}
	q, scales := make([]byte, len(src)), make([]byte, blocks)
	if _, err := QuantizeMXFP8(q, scales, f32Bytes(src...), cudadtype.F32); err != nil {
		t.Fatal(err)
	}
	h := make([]uint16, len(src))
	for i, v := range src {
		h[i] = cudadtype.BF16bits(v)
	}
	qb, scalesB := make([]byte, len(src)), make([]byte, blocks)
	if _, err := QuantizeMXFP8(qb, scalesB, bf16Bytes(h...), cudadtype.BF16); err != nil {
		t.Fatal(err)
	}
	if string(q) != string(qb) || string(scales) != string(scalesB) {
		t.Error("F32 input differs from the same values rounded to BF16")
	}
	for b := range blocks {
		ref := make([]float64, 32)
		for i := range ref {
			ref[i] = refBF16(src[32*b+i])
		}
		s, c := refMXFP8(ref)
		if s != scales[b] || string(c) != string(q[32*b:32*b+32]) {
			t.Fatalf("block %d: scale %d codes %x, reference %d %x", b, scales[b], q[32*b:32*b+32], s, c)
		}
	}
}

func TestQuantizeMXFP8Errors(t *testing.T) {
	tests := []struct {
		name      string
		q, scales int
		src       []byte
		dt        cudadtype.DType
		partial   bool
	}{
		{"partial block", 48, 1, make([]byte, 96), cudadtype.BF16, true},
		{"odd byte", 32, 1, make([]byte, 65), cudadtype.BF16, false},
		{"short codes", 31, 1, make([]byte, 64), cudadtype.BF16, false},
		{"short scales", 64, 1, make([]byte, 128), cudadtype.BF16, false},
		{"unsupported type", 32, 1, make([]byte, 32), cudadtype.E4M3, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := QuantizeMXFP8(make([]byte, tt.q), make([]byte, tt.scales), tt.src, tt.dt)
			if err == nil {
				t.Fatal("no error")
			}
			if errors.Is(err, ErrPartialBlock) != tt.partial {
				t.Errorf("%v: wraps ErrPartialBlock %v, want %v", err, !tt.partial, tt.partial)
			}
		})
	}
}

func TestDequantizeMXFP8(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	const n = 32 * 512
	h := make([]uint16, n)
	for i := range h {
		for {
			h[i] = uint16(rng.Uint32())
			if h[i]&0x7f80 != 0x7f80 {
				break
			}
		}
	}
	q, scales := make([]byte, n), make([]byte, n/32)
	if _, err := QuantizeMXFP8(q, scales, bf16Bytes(h...), cudadtype.BF16); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, n)
	if err := DequantizeMXFP8(got, q, scales); err != nil {
		t.Fatal(err)
	}
	for i, c := range q {
		want := refE4M3[c&0x7f] * math.Ldexp(1, int(scales[i/32])-127)
		if c&0x80 != 0 {
			want = -want
		}
		if float64(got[i]) != float64(float32(want)) || math.Signbit(float64(got[i])) != math.Signbit(want) {
			t.Fatalf("value %d (code %#02x scale %d) = %g, want %g", i, c, scales[i/32], got[i], want)
		}
		// Quantizing loses at most half an E4M3 step of the scaled value,
		// the step being 2^-9 at the bottom and 32 at the top. The float64
		// value is checked: 256 * 2^120 is past float32's range.
		x := float64(cudadtype.BF16frombits(h[i]))
		step := math.Ldexp(1, int(scales[i/32])-127)
		if a := math.Abs(x) / step; a >= 0x1p-6 {
			_, e := math.Frexp(a)
			step *= math.Ldexp(1, e-4)
		} else {
			step *= 0x1p-9
		}
		if d := math.Abs(want - x); d > step/2 {
			t.Fatalf("value %d: %g from %g, off by %g, more than half of %g", i, want, x, d, step)
		}
	}

	nanScale := []byte{0xff}
	if err := DequantizeMXFP8(make([]float32, 32), make([]byte, 32), nanScale); !errors.Is(err, ErrNonFinite) {
		t.Errorf("NaN scale: %v, want ErrNonFinite", err)
	}
	nanCode := make([]byte, 32)
	nanCode[7] = 0xff
	if err := DequantizeMXFP8(make([]float32, 32), nanCode, []byte{127}); !errors.Is(err, ErrNonFinite) {
		t.Errorf("NaN code: %v, want ErrNonFinite", err)
	}
	if err := DequantizeMXFP8(make([]float32, 40), make([]byte, 40), []byte{127, 127}); !errors.Is(err, ErrPartialBlock) {
		t.Errorf("partial block: %v, want ErrPartialBlock", err)
	}
	if err := DequantizeMXFP8(make([]float32, 31), make([]byte, 32), []byte{127}); err == nil {
		t.Error("short dst: no error")
	}
	big := make([]byte, 32)
	big[0] = 0x7e // 448 * 2^127 is beyond float32
	out := make([]float32, 32)
	if err := DequantizeMXFP8(out, big, []byte{254}); err != nil || !math.IsInf(float64(out[0]), 1) {
		t.Errorf("448 * 2^127 = %v, %v; want +Inf", out[0], err)
	}
}

func BenchmarkQuantizeMXFP8(b *testing.B) {
	const n = 32 * 1024
	rng := rand.New(rand.NewPCG(5, 6))
	src := make([]float32, n)
	for i := range src {
		src[i] = float32(rng.NormFloat64())
	}
	for _, dt := range []cudadtype.DType{cudadtype.F32, cudadtype.BF16} {
		in := f32Bytes(src...)
		if dt == cudadtype.BF16 {
			h := make([]uint16, n)
			for i, v := range src {
				h[i] = cudadtype.BF16bits(v)
			}
			in = bf16Bytes(h...)
		}
		b.Run(dt.String(), func(b *testing.B) {
			b.SetBytes(int64(len(in)))
			b.RunParallel(func(pb *testing.PB) {
				q, scales := make([]byte, n), make([]byte, n/32)
				for pb.Next() {
					if _, err := QuantizeMXFP8(q, scales, in, dt); err != nil {
						b.Error(err)
						return
					}
				}
			})
		})
	}
}
