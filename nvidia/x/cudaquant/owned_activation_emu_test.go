// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// TestOwnedActivationKernelEmulated runs each activation kernel under
// cudahostemu, which takes the scalar conversion path, and requires its
// values and scales to match [QuantizeActivation] bit for bit. Each row
// hides its largest magnitude at a random column, so a reduction that
// skips a lane, a warp or a half-warp picks the wrong scale. Outputs start
// poisoned, so a byte the kernel never writes shows up.
func TestOwnedActivationKernelEmulated(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	tests := []struct {
		format ActivationFormat
		rows   int
		cols   int
		block  int
	}{
		{ActFormatBF16, 3, 67, 32},
		{ActFormatBF16, 2, 130, 64},
		{ActFormatFP8PerToken, 4, 67, 32},
		{ActFormatFP8PerToken, 4, 333, 128},
		{ActFormatMXFP8Block32, 4, 96, 32},
		{ActFormatMXFP8Block32, 3, 224, 64},
		{ActFormatMXFP8Block32, 2, 160, 128},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/%dx%d/block%d", tt.format, tt.rows, tt.cols, tt.block), func(t *testing.T) {
			layout, err := NewActivationLayout(tt.format, tt.rows, tt.cols, RoundNearestEven)
			if err != nil {
				t.Fatal(err)
			}
			input := emuActivationInput(tt.rows, tt.cols, uint64(tt.cols*tt.block))
			want, err := QuantizeActivation(input, layout)
			if err != nil {
				t.Fatal(err)
			}
			values, scales, err := runOwnedActivationEmu(t, layout, input, tt.block)
			if err != nil {
				t.Fatal(err)
			}
			for i := range want.Values {
				if values[i] != want.Values[i] {
					t.Fatalf("value byte %d (row %d) = %#02x, want %#02x", i, i/layout.RowStrideBytes, values[i], want.Values[i])
				}
			}
			switch tt.format {
			case ActFormatFP8PerToken:
				for i, w := range want.FP32Scales {
					if got := binary.LittleEndian.Uint32(scales[4*i:]); got != math.Float32bits(w) {
						t.Fatalf("scale %d = %#08x, want %#08x (%v)", i, got, math.Float32bits(w), w)
					}
				}
			case ActFormatMXFP8Block32:
				for i, w := range want.UE8M0Scales {
					if scales[i] != w {
						t.Fatalf("ue8m0 scale %d = %d, want %d", i, scales[i], w)
					}
				}
			}
		})
	}
}

// emuActivationInput returns rows*cols values spanning many binades, with
// a zero row, exact E4M3 rounding ties, and each 32-column block's largest
// magnitude at a random position.
func emuActivationInput(rows, cols int, seed uint64) []float32 {
	rng := rand.New(rand.NewPCG(seed, 5))
	in := make([]float32, rows*cols)
	for r := 1; r < rows; r++ {
		row := in[r*cols : (r+1)*cols]
		for c := range row {
			v := float32(math.Ldexp(rng.Float64()+0.5, rng.IntN(24)-12))
			if rng.IntN(2) == 0 {
				v = -v
			}
			row[c] = v
		}
		for b := 0; b < cols; b += 32 {
			n := min(32, cols-b)
			row[b+rng.IntN(n)] = float32(math.Ldexp(1.75, 14+rng.IntN(4))) * float32(1-2*rng.IntN(2))
		}
		row[rng.IntN(cols)] = 1.0625 // an E4M3 tie once scaled by a power of two
	}
	return in
}

func runOwnedActivationEmu(t *testing.T, layout ActivationLayout, input []float32, block int) (values, scales []byte, err error) {
	src, entry, err := OwnedActivationKernelSource(layout.Format)
	if err != nil {
		return nil, nil, err
	}
	in := make([]byte, 4*len(input))
	for i, v := range input {
		binary.LittleEndian.PutUint32(in[4*i:], math.Float32bits(v))
	}
	buffers := []cudahostemu.Buffer{
		{Name: "in", CType: "float", Data: in},
		{Name: "values", CType: "unsigned char", Data: cudahostemu.Poison(layout.Rows * layout.RowStrideBytes)},
	}
	scalesArg := "(float*)nullptr"
	switch layout.Format {
	case ActFormatFP8PerToken:
		buffers = append(buffers, cudahostemu.Buffer{Name: "scales", CType: "float", Data: cudahostemu.Poison(4 * layout.Rows * layout.ScaleStride)})
		scalesArg = "scales"
	case ActFormatMXFP8Block32:
		buffers = append(buffers, cudahostemu.Buffer{Name: "scales", CType: "unsigned char", Data: cudahostemu.Poison(layout.Rows * layout.ScaleStride)})
		scalesArg = "reinterpret_cast<float*>(scales)"
	}
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, (const float*)in, values, %s, %du, %du, %du, %du)",
		layout.Rows, block, entry, scalesArg, layout.Rows, layout.Cols, layout.RowStrideBytes, layout.ScaleStride)
	out, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{Source: src, Launch: launch, Buffers: buffers})
	if err != nil {
		return nil, nil, err
	}
	values, ok := out["values"]
	if !ok {
		return nil, nil, errors.New("no values buffer")
	}
	return values, out["scales"], nil
}

// TestUE8M0KernelRuleEmulated runs the scale routines of the MXFP8
// activation kernel and the fused SwiGLU kernel over every 509th
// non-negative float32 bit pattern up to +Inf, plus each power of two and
// its neighbours times 448, and requires the result of
// [QuantizeScaleUE8M0]. The emulator takes the routines' integer path, not
// cvt.rp.satfinite.ue8m0x2.f32; TestNativeCvtSweep checks that instruction.
func TestUE8M0KernelRuleEmulated(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	var amax []float32
	for b := uint32(0); b <= 0x7f800000; b += 509 {
		amax = append(amax, math.Float32frombits(b))
	}
	for e := -149; e <= 127; e++ {
		p := float32(math.Ldexp(448, e))
		amax = append(amax, p, math.Nextafter32(p, 0), math.Nextafter32(p, float32(math.Inf(1))))
	}
	amax = append(amax, 0, 1e-12, math.MaxFloat32, float32(math.Inf(1)), float32(math.NaN()))
	in := make([]byte, 4*len(amax))
	for i, v := range amax {
		binary.LittleEndian.PutUint32(in[4*i:], math.Float32bits(v))
	}
	mx, _, err := OwnedActivationKernelSource(ActFormatMXFP8Block32)
	if err != nil {
		t.Fatal(err)
	}
	swiglu, err := FusedSwiGLUPerTokenCastSource(SwiGLUQuantConfig{Tokens: 1, IntermediateDim: 128, Recipe: ScaleRecipeUE8M0})
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct{ name, src, fn string }{
		{"mxfp8_block32", mx, "cudaquant_quant_ue8m0"},
		{"swiglu", swiglu, "swiglu_quant_ue8m0_exp"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := tt.src + `
__global__ void ue8m0_sweep(const float* in, unsigned char* out, unsigned n) {
    for (unsigned i = 0; i < n; ++i) out[i] = ` + tt.fn + `(in[i]);
}
`
			out, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
				Source:  src,
				Launch:  fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 0, ue8m0_sweep, (const float*)in, out, %du)", len(amax)),
				Buffers: []cudahostemu.Buffer{{Name: "in", CType: "float", Data: in}, {Name: "out", CType: "unsigned char", Data: cudahostemu.Poison(len(amax))}},
			})
			if err != nil {
				t.Fatal(err)
			}
			bad := 0
			for i, a := range amax {
				if got, want := out["out"][i], QuantizeScaleUE8M0(a, fp8E4M3Max); got != want {
					if bad++; bad <= 5 {
						t.Errorf("amax %#08x (%g): kernel %d, want %d", math.Float32bits(a), a, got, want)
					}
				}
			}
			if bad > 0 {
				t.Errorf("%d of %d scales differ", bad, len(amax))
			}
		})
	}
}

// swigluExactInput returns a UE8M0 SwiGLU configuration and input whose
// activations the kernel's float32 expf and the host's float64 exp compute
// alike: the gates are 0 and 32, where silu is exactly 0 and, in float32,
// exactly the gate. Row 0 is all zeros carrying the sign of up; row 1 has
// a block whose scale quotient is subnormal.
func swigluExactInput() (SwiGLUQuantConfig, []float32) {
	cfg := SwiGLUQuantConfig{Tokens: 3, IntermediateDim: 256, Recipe: ScaleRecipeUE8M0}
	const d = 256
	gateUp := make([]float32, cfg.Tokens*2*d)
	for tok := range cfg.Tokens {
		row := gateUp[tok*2*d:][:2*d]
		for c := range d {
			u := float32(c%9-4) * 0.75
			switch {
			case tok == 0:
				row[c] = 0
			case tok == 1 && c < 128:
				row[c], u = 32, float32(math.Ldexp(float64(c%5-2), -140))
			default:
				row[c] = 32 * float32(c%2)
			}
			row[d+c] = u
		}
	}
	return cfg, gateUp
}

// TestFusedSwiGLUKernelEmulated runs the fused SwiGLU kernel under
// cudahostemu on [swigluExactInput] and requires its codes, scales and
// packed exponents to match [SwiGLUPerTokenQuantCPU] bit for bit.
func TestFusedSwiGLUKernelEmulated(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	cfg, gateUp := swigluExactInput()
	wantQ, wantScales, wantPacked, err := SwiGLUPerTokenQuantCPU(gateUp, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if wantScales[0] != float32(math.Ldexp(1, -127)) || wantScales[2] != float32(math.Ldexp(1, -127)) {
		t.Fatalf("host scales %v: the zero and subnormal blocks should take 2^-127", wantScales[:3])
	}
	src, err := FusedSwiGLUPerTokenCastSource(cfg)
	if err != nil {
		t.Fatal(err)
	}
	in := make([]byte, 4*len(gateUp))
	for i, v := range gateUp {
		binary.LittleEndian.PutUint32(in[4*i:], math.Float32bits(v))
	}
	out, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(32), 0, fused_swiglu_per_token_fp8_quant, (const float*)in, q, scales, packed, %d)", cfg.Tokens, cfg.Tokens),
		Buffers: []cudahostemu.Buffer{
			{Name: "in", CType: "float", Data: in},
			{Name: "q", CType: "unsigned char", Data: cudahostemu.Poison(len(wantQ))},
			{Name: "scales", CType: "float", Data: cudahostemu.Poison(4 * len(wantScales))},
			{Name: "packed", CType: "unsigned int", Data: make([]byte, 4*len(wantPacked))},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range wantQ {
		if got := out["q"][i]; got != w {
			t.Fatalf("code %d = %#02x, want %#02x", i, got, w)
		}
	}
	for i, w := range wantScales {
		if got := binary.LittleEndian.Uint32(out["scales"][4*i:]); got != math.Float32bits(w) {
			t.Fatalf("scale %d = %#08x, want %#08x", i, got, math.Float32bits(w))
		}
	}
	for i, w := range wantPacked {
		if got := binary.LittleEndian.Uint32(out["packed"][4*i:]); got != w {
			t.Fatalf("packed exponents word %d = %#08x, want %#08x", i, got, w)
		}
	}
}
