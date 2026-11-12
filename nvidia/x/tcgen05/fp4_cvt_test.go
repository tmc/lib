package tcgen05

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/bitsweep"
	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// ue8m0Ceil returns the biased exponent of the smallest power of two not
// below x, clamped to [0, 254], and 255 for NaN; x is not negative.
func ue8m0Ceil(x float32) uint8 {
	switch {
	case math.IsNaN(float64(x)):
		return 255
	case math.IsInf(float64(x), 1):
		return 254
	case x == 0:
		return 0
	}
	frac, exp := math.Frexp(float64(x)) // x = frac * 2^exp, frac in [0.5, 1)
	if frac == 0.5 {
		exp--
	}
	return uint8(min(max(exp+127, 0), 254))
}

// ue4m3 returns s rounded to an unsigned E4M3 byte: 0 for zero and negative
// s, 0x7f for NaN.
func ue4m3(s float32) uint8 {
	b := cudadtype.E4M3bits(s)
	switch {
	case b&0x7f == 0x7f:
		return 0x7f
	case b&0x80 != 0:
		return 0
	}
	return b
}

// TestPreludeFP4ConversionsEmulated runs the Prelude's FP4, UE8M0 and UE4M3
// conversion helpers under cudahostemu, which takes their software path, and
// requires the [cudadtype] encodings the hardware cvt instructions produce:
// E2M1 and E4M3 at every bfloat16 value and at float32 values between them,
// UE8M0 at every power of two and its neighbours.
func TestPreludeFP4ConversionsEmulated(t *testing.T) {
	var in []float32
	for b := 0; b < 1<<16; b++ {
		f := cudadtype.BF16frombits(uint16(b))
		in = append(in, f, math.Float32frombits(math.Float32bits(f)+0x7fff), math.Float32frombits(math.Float32bits(f)+0x8000))
	}
	for e := -150; e <= 128; e++ {
		p := float32(math.Ldexp(1, e))
		in = append(in, p, math.Nextafter32(p, 0), math.Nextafter32(p, float32(math.Inf(1))))
	}
	n := len(in) &^ 1
	in = in[:n]
	src := "#define EG_HOST_EMU 1\n" + Prelude + `
__global__ void fp4_cvt(const float* in, uint8_t* e2m1, uint8_t* ue8, uint8_t* ue4, unsigned n) {
    for (unsigned i = 0; i < n; i += 2) {
        uint32_t q = eg_f32x2_to_e2m1x2(in[i], in[i + 1]);
        e2m1[i] = q & 0xfu;
        e2m1[i + 1] = q >> 4;
        uint32_t s = eg_f32x2_to_ue8m0x2(fabsf(in[i]), fabsf(in[i + 1]));
        ue8[i] = s & 0xffu;
        ue8[i + 1] = s >> 8;
        ue4[i] = eg_f32_to_ue4m3(in[i]);
        ue4[i + 1] = eg_f32_to_ue4m3(in[i + 1]);
    }
}
`
	f32 := make([]byte, 4*n)
	for i, v := range in {
		binary.LittleEndian.PutUint32(f32[4*i:], math.Float32bits(v))
	}
	res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 0, fp4_cvt, (const float*)in, e2m1, ue8, ue4, %du)", n),
		Buffers: []cudahostemu.Buffer{
			{Name: "in", CType: "float", Data: f32},
			{Name: "e2m1", CType: "uint8_t", Data: cudahostemu.Poison(n)},
			{Name: "ue8", CType: "uint8_t", Data: cudahostemu.Poison(n)},
			{Name: "ue4", CType: "uint8_t", Data: cudahostemu.Poison(n)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	bad := 0
	check := func(what string, x float32, got, want uint8) {
		if got != want {
			if bad++; bad <= 10 {
				t.Errorf("%s(%#08x %g) = %#x, want %#x", what, math.Float32bits(x), x, got, want)
			}
		}
	}
	for i, x := range in {
		check("e2m1", x, res["e2m1"][i], cudadtype.E2M1bits(x))
		check("ue8m0", x, res["ue8"][i], ue8m0Ceil(float32(math.Abs(float64(x)))))
		check("ue4m3", x, res["ue4"][i], ue4m3(x))
	}
	if bad > 0 {
		t.Errorf("%d conversions differ", bad)
	}
}

// TestPreludeBF16x2ToE2M1Emulated runs eg_bf16x2_to_e2m1x2 under cudahostemu
// on every bfloat16 code and requires the [cudadtype] E2M1 encoding of each.
// Word j pairs code j, in the low half, with code j+2^15, of the other sign,
// in the high half, so a swap of the halves changes every result.
func TestPreludeBF16x2ToE2M1Emulated(t *testing.T) {
	src := "#define EG_HOST_EMU 1\n" + Prelude + `
__global__ void bf16x2_e2m1(const uint32_t* bf, uint8_t* out, unsigned n) {
    for (unsigned i = 0; i < n; ++i) out[i] = eg_bf16x2_to_e2m1x2(bf[i]);
}
`
	eval := func(in, out []uint32) error {
		n := len(in) / 2
		if 2*n != len(in) {
			return fmt.Errorf("odd batch of %d codes", len(in))
		}
		bf := make([]byte, 4*n)
		for j := range n {
			binary.LittleEndian.PutUint32(bf[4*j:], in[j]|in[j+n]<<16)
		}
		res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
			Source: src,
			Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 0, bf16x2_e2m1, (const uint32_t*)bf, q, %du)", n),
			Buffers: []cudahostemu.Buffer{
				{Name: "bf", CType: "uint32_t", Data: bf},
				{Name: "q", CType: "uint8_t", Data: cudahostemu.Poison(n)},
			},
		})
		if err != nil {
			return err
		}
		for j, q := range res["q"] {
			out[j], out[j+n] = uint32(q&0xf), uint32(q>>4)
		}
		return nil
	}
	tally, err := bitsweep.Sweep(bitsweep.Spec{
		In:    bitsweep.BFloat16,
		Batch: 1 << 16,
		Eval:  eval,
		Want: func(x uint32) uint32 {
			return uint32(cudadtype.E2M1bits(cudadtype.BF16frombits(uint16(x))))
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := tally.Err(); err != nil {
		t.Fatal(err)
	}
}

// TestPreludeFP4ConversionsCompiled builds the conversion helpers to PTX
// and CUBIN and requires cvt.rn.satfinite.e2m1x2.f32 and
// cvt.rp.satfinite.ue8m0x2.f32 in the PTX for sm_100a and sm_121a, and
// neither for the portable sm_100, where ptxas rejects them. It logs the
// packed conversions (F2FP) in the SASS. Nothing runs; the test skips
// without nvcc.
func TestPreludeFP4ConversionsCompiled(t *testing.T) {
	nvcc, err := cudatool.LookTool("nvcc", "")
	if err != nil {
		t.Skipf("nvcc not found (%v)", err)
	}
	src := "#include <cstdint>\n" + Prelude + `
extern "C" __global__ void fp4_cvt(const float* in, const uint32_t* bf, uint32_t* out) {
  const unsigned i = threadIdx.x;
  out[4 * i] = eg_f32x2_to_e2m1x2(in[2 * i], in[2 * i + 1]);
  out[4 * i + 1] = eg_bf16x2_to_e2m1x2(bf[i]);
  out[4 * i + 2] = eg_f32x2_to_ue8m0x2(in[2 * i], in[2 * i + 1]);
  out[4 * i + 3] = eg_f32_to_ue4m3(in[2 * i]);
}
`
	for _, tt := range []struct {
		target string
		hw     bool
	}{
		{"sm_100a", true},
		{"sm_121a", true},
		{"sm_100", false},
	} {
		t.Run(tt.target, func(t *testing.T) {
			if !nvccSupportsTarget(t, nvcc, tt.target) {
				t.Skipf("nvcc cannot build %s", tt.target)
			}
			dir := t.TempDir()
			cu := filepath.Join(dir, "fp4.cu")
			if err := os.WriteFile(cu, []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
			ptx := filepath.Join(dir, "fp4.ptx")
			ctx := testdeadline.Context(t)
			if out, err := testdeadline.Command(ctx, nvcc, "-arch="+tt.target, "-ptx", "-o", ptx, cu).CombinedOutput(); err != nil {
				t.Fatalf("nvcc -arch=%s -ptx: %v\n%s", tt.target, testdeadline.Err(ctx, err), out)
			}
			text, err := os.ReadFile(ptx)
			if err != nil {
				t.Fatal(err)
			}
			for _, inst := range []string{"cvt.rn.satfinite.e2m1x2.f32", "cvt.rp.satfinite.ue8m0x2.f32"} {
				if got := strings.Contains(string(text), inst); got != tt.hw {
					t.Errorf("PTX has %s: %v, want %v", inst, got, tt.hw)
				}
			}
			cubin := filepath.Join(dir, "fp4.cubin")
			if out, err := testdeadline.Command(ctx, nvcc, "-arch="+tt.target, "-cubin", "-o", cubin, cu).CombinedOutput(); err != nil {
				t.Fatalf("nvcc -arch=%s -cubin: %v\n%s", tt.target, testdeadline.Err(ctx, err), out)
			}
			bin, err := os.ReadFile(cubin)
			if err != nil {
				t.Fatal(err)
			}
			d, err := cudasass.DisassembleCUBIN(bin)
			if err != nil {
				t.Skipf("nvdisasm: %v", err)
			}
			for _, f := range d.Functions {
				t.Logf("%s %s: %d F2FP", tt.target, f.Name, f.Summary().Count("F2FP"))
			}
		})
	}
}
