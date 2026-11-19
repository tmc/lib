// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"

	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

// quantGitCommit is injected via -ldflags in device qualification runs.
var quantGitCommit = "uncommitted"

// The conversions the sweep checks, by index into a [cvtCodes].
const (
	cvtBF16       = iota // cudaquant_f32x2_to_bf16x2_rn
	cvtE4M3              // cudaquant_f32x2_to_e4m3x2_rn
	cvtE5M2              // cudaquant_f32x2_to_e5m2x2_rn
	cvtUE8M0             // tcgen05 eg_f32x2_to_ue8m0x2 of |x|
	cvtUE8M0RPRaw        // raw cvt.rp.satfinite.ue8m0x2.f32 without fabsf
	cvtUE8M0RZRaw        // raw cvt.rz.satfinite.ue8m0x2.f32 without fabsf
	cvtE2M1              // tcgen05 eg_f32x2_to_e2m1x2
	cvtScale             // cudaquant_quant_ue8m0, the MXFP8 block scale of amax x
	numCvt
)

var cvtNames = [numCvt]string{
	"bf16",
	"e4m3",
	"e5m2",
	"ue8m0",
	"ue8m0_rp_raw",
	"ue8m0_rz_raw",
	"e2m1",
	"mxfp8_scale",
}

// cvtInstr is the PTX instruction each conversion uses where the target
// has it.
var cvtInstr = [numCvt]string{
	"cvt.rn.bf16x2.f32",
	"cvt.rn.satfinite.e4m3x2.f32",
	"cvt.rn.satfinite.e5m2x2.f32",
	"cvt.rp.satfinite.ue8m0x2.f32",
	"cvt.rp.satfinite.ue8m0x2.f32",
	"cvt.rz.satfinite.ue8m0x2.f32",
	"cvt.rn.satfinite.e2m1x2.f32",
	"cvt.rp.satfinite.ue8m0x2.f32",
}

// cvtCodes holds one input's result from each conversion.
type cvtCodes [numCvt]uint16

// cvtRef returns the host reference results for the float32 bit pattern x.
func cvtRef(x uint32) cvtCodes {
	f := math.Float32frombits(x)
	a := math.Float32frombits(x & 0x7fffffff)
	return cvtCodes{
		cvtBF16:       cuda.BF16bits(f),
		cvtE4M3:       uint16(cuda.E4M3bits(f)),
		cvtE5M2:       uint16(cuda.E5M2bits(f)),
		cvtUE8M0:      uint16(cuda.E8M0bits(a)),
		cvtUE8M0RPRaw: uint16(cuda.E8M0bits(f)),
		cvtUE8M0RZRaw: uint16(cuda.E8M0bitsZero(f)),
		cvtE2M1:       uint16(cuda.E2M1bits(f)),
		cvtScale:      uint16(QuantizeScaleUE8M0(f, fp8E4M3Max)),
	}
}

// ue8m0RoundUp returns the biased exponent of the smallest power of two not
// below x >= 0, as cvt.rp.satfinite.ue8m0x2.f32 is documented to: 0 at or
// below 2^-127, 254 above 2^127 and for +Inf, 255 for NaN.
func ue8m0RoundUp(x float32) uint8 {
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

// ue8m0RoundZero returns the biased exponent of the largest power of two not
// above x >= 0, saturating below 2^-126 to 0, above 2^127 and +Inf to 254,
// and NaN to 255.
func ue8m0RoundZero(x float32) uint8 {
	u := math.Float32bits(x)
	switch {
	case u&0x7fffffff > 0x7f800000:
		return 255
	case x <= 0 || u < 0x00800000:
		return 0
	}
	exp := (u >> 23) & 0xff
	if exp > 254 {
		return 254
	}
	return uint8(exp)
}

// The sweep kernel writes two words per input: codes (uint64) holds bf16 in
// bits 0-15, e4m3 in 16-23, e5m2 in 24-31, ue8m0(|x|) in 32-39, ue8m0_rp_raw(x)
// in 40-47, and ue8m0_rz_raw(x) in 48-55; fp4 (uint16) holds e2m1 in bits 0-3
// and the MXFP8 scale in 8-15. Thread k converts inputs 2k and 2k+1 as one
// lo, hi pair, so a swapped half shows up.
const cvtSweepKernel = `
__device__ __forceinline__ unsigned char cudaquant_f32_to_e5m2_rne(float x) {
    union { float f; unsigned int u; } bits;
    bits.f = x;
    unsigned char sign = (unsigned char)((bits.u >> 24) & 0x80u);
    unsigned int a = bits.u & 0x7fffffffu;
    if (a > 0x7f800000u) {
        return 0x7fu;
    }
    if (a >= 0x47600000u) {
        return sign | 0x7bu;
    }
    if (a == 0u) {
        return sign;
    }
    if (a < 0x38800000u) {
        bits.u = a;
        float scaled = bits.f * 65536.0f;
        int lo = (int)scaled;
        float frac = scaled - (float)lo;
        if (frac > 0.5f || (frac == 0.5f && (lo & 1) != 0)) {
            lo += 1;
        }
        return sign | (unsigned char)lo;
    }
    int e = (int)((a >> 23) & 0xffu) - 127 + 15;
    unsigned int m = (a >> 21) & 0x3u;
    unsigned int rem = a & 0x1fffffu;
    if (rem > 0x100000u || (rem == 0x100000u && (m & 1u) == 1u)) {
        m += 1u;
        if (m == 4u) {
            m = 0u;
            e += 1;
        }
    }
    if (e > 30) {
        return sign | 0x7bu;
    }
    return sign | (unsigned char)((e << 2) | (int)m);
}

__device__ __forceinline__ unsigned short cudaquant_f32x2_to_e5m2x2_rn(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short r;
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return (unsigned short)((unsigned int)cudaquant_f32_to_e5m2_rne(lo) | ((unsigned int)cudaquant_f32_to_e5m2_rne(hi) << 8));
#endif
}

__device__ __forceinline__ unsigned int cudaquant_f32_to_ue8m0_rz_abs(float x) {
    union { float f; unsigned int u; } bits;
    bits.f = x;
    unsigned int a = bits.u & 0x7fffffffu;
    if (a > 0x7f800000u) {
        return 255u;
    }
    if (a < 0x00800000u) {
        return 0u;
    }
    unsigned int exp = (a >> 23) & 0xffu;
    return exp > 254u ? 254u : exp;
}

__device__ __forceinline__ unsigned int cudaquant_f32x2_to_ue8m0x2_rp_raw(float lo, float hi) {
#if defined(EG_HW_FP4_CVT)
    unsigned short r;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return eg_f32_to_ue8m0(fabsf(lo)) | (eg_f32_to_ue8m0(fabsf(hi)) << 8);
#endif
}

__device__ __forceinline__ unsigned int cudaquant_f32x2_to_ue8m0x2_rz_raw(float lo, float hi) {
#if defined(EG_HW_FP4_CVT)
    unsigned short r;
    asm("cvt.rz.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return cudaquant_f32_to_ue8m0_rz_abs(lo) | (cudaquant_f32_to_ue8m0_rz_abs(hi) << 8);
#endif
}

extern "C" __global__ void cudaquant_cvt_sweep(unsigned long long* codes, unsigned short* fp4, unsigned base, unsigned stride, unsigned n) {
    unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n / 2u) return;
    unsigned i = 2u * k;
    float lo = __uint_as_float(base + i * stride);
    float hi = __uint_as_float(base + (i + 1u) * stride);
    unsigned bf = cudaquant_f32x2_to_bf16x2_rn(lo, hi);
    unsigned e4 = cudaquant_f32x2_to_e4m3x2_rn(lo, hi);
    unsigned e5 = cudaquant_f32x2_to_e5m2x2_rn(lo, hi);
    unsigned u8 = eg_f32x2_to_ue8m0x2(fabsf(lo), fabsf(hi));
    unsigned u8rp = cudaquant_f32x2_to_ue8m0x2_rp_raw(lo, hi);
    unsigned u8rz = cudaquant_f32x2_to_ue8m0x2_rz_raw(lo, hi);
    unsigned e2 = eg_f32x2_to_e2m1x2(lo, hi);
    codes[i] = (unsigned long long)(bf & 0xffffu)
        | ((unsigned long long)(e4 & 0xffu) << 16)
        | ((unsigned long long)(e5 & 0xffu) << 24)
        | ((unsigned long long)(u8 & 0xffu) << 32)
        | ((unsigned long long)(u8rp & 0xffu) << 40)
        | ((unsigned long long)(u8rz & 0xffu) << 48);
    codes[i + 1u] = (unsigned long long)(bf >> 16)
        | ((unsigned long long)((e4 >> 8) & 0xffu) << 16)
        | ((unsigned long long)((e5 >> 8) & 0xffu) << 24)
        | ((unsigned long long)((u8 >> 8) & 0xffu) << 32)
        | ((unsigned long long)((u8rp >> 8) & 0xffu) << 40)
        | ((unsigned long long)((u8rz >> 8) & 0xffu) << 48);
    fp4[i] = (unsigned short)((e2 & 0xfu) | (unsigned)cudaquant_quant_ue8m0(lo) << 8);
    fp4[i + 1u] = (unsigned short)(((e2 >> 4) & 0xfu) | (unsigned)cudaquant_quant_ue8m0(hi) << 8);
}
`

// cvtSweepSource returns the sweep kernel with the conversion helpers it
// calls, exactly as the activation kernels and tcgen05.Prelude ship them.
func cvtSweepSource() (string, error) {
	bf16, _, err := OwnedActivationKernelSource(ActFormatBF16)
	if err != nil {
		return "", err
	}
	mx, _, err := OwnedActivationKernelSource(ActFormatMXFP8Block32)
	if err != nil {
		return "", err
	}
	return tcgen05.Prelude + bf16 + mx + cvtSweepKernel, nil
}

func cvtSweepSchema() (kernel.Schema, error) {
	return kernel.NewSchema(
		kernel.Param{Name: "codes", Type: "ptr", IsPointer: true},
		kernel.Param{Name: "fp4", Type: "ptr", IsPointer: true},
		kernel.Param{Name: "base", Type: "u32"},
		kernel.Param{Name: "stride", Type: "u32"},
		kernel.Param{Name: "n", Type: "u32"},
	)
}

// unpackCvt splits the sweep kernel's two output words.
func unpackCvt(code uint64, fp4 uint16) cvtCodes {
	return cvtCodes{
		cvtBF16:       uint16(code),
		cvtE4M3:       uint16(code >> 16 & 0xff),
		cvtE5M2:       uint16(code >> 24 & 0xff),
		cvtUE8M0:      uint16(code >> 32 & 0xff),
		cvtUE8M0RPRaw: uint16(code >> 40 & 0xff),
		cvtUE8M0RZRaw: uint16(code >> 48 & 0xff),
		cvtE2M1:       fp4 & 0xf,
		cvtScale:      fp4 >> 8,
	}
}

// Input classes. Even classes are positive, odd ones negative.
const (
	classZero = iota * 2
	classSubnormal
	classNormal
	classInf
	classNaN
	numClass
)

var classNames = [numClass]string{"+0", "-0", "+subnormal", "-subnormal", "+normal", "-normal", "+inf", "-inf", "+nan", "-nan"}

func cvtClass(x uint32) int {
	a := x & 0x7fffffff
	c := classNormal
	switch {
	case a > 0x7f800000:
		c = classNaN
	case a == 0x7f800000:
		c = classInf
	case a == 0:
		c = classZero
	case a < 0x00800000:
		c = classSubnormal
	}
	return c + int(x>>31)
}

func finiteClass(c int) bool { return c < classInf }

type cvtMismatch struct {
	x         uint32
	got, want uint16
}

// maxCvtExamples is how many mismatches a tally keeps per conversion and class.
const maxCvtExamples = 4

// A cvtTally counts compared inputs per class, mismatches per conversion and
// class, full output-byte histograms for all 8-bit/4-bit conversions across all
// classes, and exact non-finite output distributions (including BF16 Inf/NaN).
type cvtTally struct {
	compared   [numClass]uint64
	mismatch   [numCvt][numClass]uint64
	examples   [numCvt][numClass][]cvtMismatch
	byteHist   [numCvt][numClass][256]uint64
	bf16NonFin [4]map[uint16]uint64 // indexed by c - classInf (+inf, -inf, +nan, -nan)
}

// add compares the kernel's outputs for inputs base + i*stride against ref.
func (t *cvtTally) add(base, stride uint32, codes []uint64, fp4 []uint16, ref func(uint32) cvtCodes) {
	for i := range codes {
		x := base + uint32(i)*stride
		c := cvtClass(x)
		t.compared[c]++
		got, want := unpackCvt(codes[i], fp4[i]), ref(x)
		if c >= classInf {
			m := t.bf16NonFin[c-classInf]
			if m == nil {
				m = make(map[uint16]uint64)
				t.bf16NonFin[c-classInf] = m
			}
			m[got[cvtBF16]]++
		}
		for k := range numCvt {
			if k != cvtBF16 {
				t.byteHist[k][c][got[k]&0xff]++
			}
			if got[k] != want[k] {
				t.mismatch[k][c]++
				if len(t.examples[k][c]) < maxCvtExamples {
					t.examples[k][c] = append(t.examples[k][c], cvtMismatch{x, got[k], want[k]})
				}
			}
		}
	}
}

// addParallel is add split across GOMAXPROCS goroutines. Examples keep
// input order.
func (t *cvtTally) addParallel(base, stride uint32, codes []uint64, fp4 []uint16, ref func(uint32) cvtCodes) {
	parts := make([]cvtTally, runtime.GOMAXPROCS(0))
	step := (len(codes) + len(parts) - 1) / len(parts)
	var wg sync.WaitGroup
	for p := range parts {
		lo, hi := min(p*step, len(codes)), min((p+1)*step, len(codes))
		wg.Go(func() {
			parts[p].add(base+uint32(lo)*stride, stride, codes[lo:hi], fp4[lo:hi], ref)
		})
	}
	wg.Wait()
	for p := range parts {
		t.merge(&parts[p])
	}
}

func (t *cvtTally) merge(o *cvtTally) {
	for c := range numClass {
		t.compared[c] += o.compared[c]
		if c >= classInf && o.bf16NonFin[c-classInf] != nil {
			dst := t.bf16NonFin[c-classInf]
			if dst == nil {
				dst = make(map[uint16]uint64, len(o.bf16NonFin[c-classInf]))
				t.bf16NonFin[c-classInf] = dst
			}
			for code, cnt := range o.bf16NonFin[c-classInf] {
				dst[code] += cnt
			}
		}
		for k := range numCvt {
			t.mismatch[k][c] += o.mismatch[k][c]
			if k != cvtBF16 {
				for b := range 256 {
					t.byteHist[k][c][b] += o.byteHist[k][c][b]
				}
			}
			if n := maxCvtExamples - len(t.examples[k][c]); n > 0 {
				t.examples[k][c] = append(t.examples[k][c], o.examples[k][c][:min(n, len(o.examples[k][c]))]...)
			}
		}
	}
}

func (t *cvtTally) total() uint64 {
	var n uint64
	for _, c := range t.compared {
		n += c
	}
	return n
}

// mismatches returns the number of (input, conversion) mismatches in
// finite classes and in NaN and infinity classes.
func (t *cvtTally) mismatches() (finite, nonfinite uint64) {
	for k := range numCvt {
		for c, n := range t.mismatch[k] {
			if finiteClass(c) {
				finite += n
			} else {
				nonfinite += n
			}
		}
	}
	return finite, nonfinite
}

// err fails on any mismatch at a finite input. Mismatches at NaN and
// infinity are recorded by report, not failed: the references there follow
// the PTX ISA's description, which nothing has measured.
func (t *cvtTally) err() error {
	if finite, _ := t.mismatches(); finite > 0 {
		return fmt.Errorf("%d conversion mismatches at finite inputs", finite)
	}
	return nil
}

func formatByteHist(h *[256]uint64) string {
	var parts []string
	for b, cnt := range h {
		if cnt > 0 {
			parts = append(parts, fmt.Sprintf("%#02x:%d", b, cnt))
		}
	}
	return "[" + strings.Join(parts, " ") + "]"
}

func formatU16Hist(m map[uint16]uint64) string {
	if len(m) == 0 {
		return "[]"
	}
	keys := make([]uint16, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var parts []string
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%#04x:%d", k, m[k]))
	}
	return "[" + strings.Join(parts, " ") + "]"
}

// report writes the denominators, then each nonzero mismatch count with
// its first examples, plus complete output-code histograms across all
// non-finite classes (+inf, -inf, +nan, -nan) and any mismatched finite class.
func (t *cvtTally) report(w io.Writer, paths [numCvt]string) {
	fmt.Fprintf(w, "compared %d inputs:", t.total())
	for c, n := range t.compared {
		fmt.Fprintf(w, " %s=%d", classNames[c], n)
	}
	fmt.Fprintln(w)
	finite, nonfinite := t.mismatches()
	fmt.Fprintf(w, "mismatches: finite=%d nan_or_inf=%d (recorded, not failed)\n", finite, nonfinite)
	for k := range numCvt {
		fmt.Fprintf(w, "%-13s path=%s", cvtNames[k], paths[k])
		var found bool
		for c, n := range t.mismatch[k] {
			if n == 0 {
				continue
			}
			found = true
			fmt.Fprintf(w, "\n  %-10s %d mismatches:", classNames[c], n)
			for _, m := range t.examples[k][c] {
				fmt.Fprintf(w, " x=%#08x(%g) got=%#x want=%#x", m.x, math.Float32frombits(m.x), m.got, m.want)
			}
			if k != cvtBF16 && finiteClass(c) {
				fmt.Fprintf(w, " hist=%s", formatByteHist(&t.byteHist[k][c]))
			}
		}
		if !found {
			fmt.Fprint(w, " mismatches=0")
		}
		fmt.Fprintln(w)
		// Always report complete output-value histograms across +inf, -inf, +nan, -nan
		// (and negative finite classes for raw ue8m0 conversions).
		for c := range numClass {
			if t.compared[c] == 0 {
				continue
			}
			isNegRawUE8M0 := (k == cvtUE8M0RPRaw || k == cvtUE8M0RZRaw) && (c == classZero+1 || c == classSubnormal+1 || c == classNormal+1)
			if c < classInf && !isNegRawUE8M0 {
				continue
			}
			if k == cvtBF16 {
				fmt.Fprintf(w, "  hist %-10s (n=%d): %s\n", classNames[c], t.compared[c], formatU16Hist(t.bf16NonFin[c-classInf]))
			} else {
				fmt.Fprintf(w, "  hist %-10s (n=%d): %s\n", classNames[c], t.compared[c], formatByteHist(&t.byteHist[k][c]))
			}
		}
	}
}

// perturbedCvtRef returns ref with bit 0 of every conversion flipped at
// inputs that are multiples of every: a reference one code step wrong at
// known inputs.
func perturbedCvtRef(ref func(uint32) cvtCodes, every uint32) func(uint32) cvtCodes {
	return func(x uint32) cvtCodes {
		r := ref(x)
		if x%every == 0 {
			for k := range r {
				r[k] ^= 1
			}
		}
		return r
	}
}

// checkCvtControl compares the outputs against a reference perturbed at
// every multiple of every and requires exactly those inputs flagged for
// each conversion. clean must be the unperturbed tally of the same
// outputs; the control is only exact when clean has no mismatches.
func checkCvtControl(clean *cvtTally, base, stride uint32, codes []uint64, fp4 []uint16, every uint32) error {
	if finite, nonfinite := clean.mismatches(); finite+nonfinite > 0 {
		return fmt.Errorf("control not evaluable: unperturbed comparison has %d mismatches", finite+nonfinite)
	}
	var want uint64
	for i := range codes {
		if (base+uint32(i)*stride)%every == 0 {
			want++
		}
	}
	if want == 0 {
		return errors.New("control perturbs no input")
	}
	var bad cvtTally
	bad.addParallel(base, stride, codes, fp4, perturbedCvtRef(cvtRef, every))
	for k := range numCvt {
		var got uint64
		for _, n := range bad.mismatch[k] {
			got += n
		}
		if got != want {
			return fmt.Errorf("control: %s flagged %d of %d perturbed inputs", cvtNames[k], got, want)
		}
	}
	return nil
}

// cvtPaths names each conversion's code path in the sweep kernel's PTX
// for target, and fails unless every conversion the target has in
// hardware uses it: bf16, e4m3 and e5m2 on all owned targets, and ue8m0,
// ue8m0_rp_raw, ue8m0_rz_raw and e2m1 on sm_100a and sm_121a. Otherwise
// the sweep would compare a software routine with its software reference.
func cvtPaths(ptx, target string) ([numCvt]string, error) {
	var paths [numCvt]string
	if ptx == "" {
		return paths, errors.New("no PTX: cannot tell hardware from software paths")
	}
	fp4hw := target == "sm_100a" || target == "sm_121a"
	for k := range numCvt {
		has := strings.Contains(ptx, cvtInstr[k])
		paths[k] = "software"
		if has {
			paths[k] = "hardware " + cvtInstr[k]
		}
		if want := k == cvtBF16 || k == cvtE4M3 || k == cvtE5M2 || fp4hw; has != want {
			return paths, fmt.Errorf("%s on %s: PTX has %s = %v, want %v", cvtNames[k], target, cvtInstr[k], has, want)
		}
	}
	return paths, nil
}

func TestCvtPaths(t *testing.T) {
	all := strings.Join(cvtInstr[:], "\n")
	fp8 := cvtInstr[cvtBF16] + "\n" + cvtInstr[cvtE4M3] + "\n" + cvtInstr[cvtE5M2]
	tests := []struct {
		ptx, target string
		ok          bool
	}{
		{all, "sm_121a", true},
		{all, "sm_100a", true},
		{fp8, "sm_90a", true},
		{fp8, "sm_90", true},
		{fp8, "sm_121a", false}, // FP4 conversions fell back to software
		{all, "sm_90a", false},  // a cvt form ptxas rejects on sm_90a
		{cvtInstr[cvtBF16], "sm_90", false},
		{"", "sm_121a", false},
	}
	for _, tt := range tests {
		paths, err := cvtPaths(tt.ptx, tt.target)
		if (err == nil) != tt.ok {
			t.Errorf("cvtPaths(%q, %s) err = %v, want ok %v", tt.ptx, tt.target, err, tt.ok)
		}
		if tt.ok && paths[cvtBF16] != "hardware "+cvtInstr[cvtBF16] {
			t.Errorf("cvtPaths(%q, %s) bf16 path = %q", tt.ptx, tt.target, paths[cvtBF16])
		}
	}
}

// TestCvtSweepKernelInstructions compiles the sweep kernel for each owned
// target and applies cvtPaths to its PTX, so the GPU host's compile gate
// catches a sweep that would not exercise the hardware. Nothing runs; the
// test skips without NVRTC 12.9.
func TestCvtSweepKernelInstructions(t *testing.T) {
	if err := rawnvrtc.Load(""); err != nil {
		t.Skipf("NVRTC unavailable: %v", err)
	}
	if major, minor, err := rawnvrtc.Version(); err != nil {
		t.Fatal(err)
	} else if major < 12 || major == 12 && minor < 9 {
		t.Skipf("sm_121a requires NVRTC 12.9; NVRTC is %d.%d", major, minor)
	}
	src, err := cvtSweepSource()
	if err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{"sm_90", "sm_90a", "sm_100a", "sm_121a"} {
		t.Run(target, func(t *testing.T) {
			cm, err := nvrtc.Compile(src, nvrtc.WithPhysicalArchTarget(target), nvrtc.WithStandard("c++17"), nvrtc.WithOutput(nvrtc.OutputCUBIN), nvrtc.WithNoCache())
			if err != nil {
				t.Fatal(err)
			}
			paths, err := cvtPaths(cm.PTX(), target)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: %q (rp_count=%d rz_count=%d e5m2_count=%d)",
				target, paths,
				strings.Count(cm.PTX(), "cvt.rp.satfinite.ue8m0x2.f32"),
				strings.Count(cm.PTX(), "cvt.rz.satfinite.ue8m0x2.f32"),
				strings.Count(cm.PTX(), "cvt.rn.satfinite.e5m2x2.f32"))
		})
	}
}

// packCvt is the inverse of unpackCvt, for synthetic kernel outputs.
func packCvt(c cvtCodes) (uint64, uint16) {
	code := uint64(c[cvtBF16]) |
		uint64(c[cvtE4M3])<<16 |
		uint64(c[cvtE5M2])<<24 |
		uint64(c[cvtUE8M0])<<32 |
		uint64(c[cvtUE8M0RPRaw])<<40 |
		uint64(c[cvtUE8M0RZRaw])<<48
	return code, c[cvtE2M1] | c[cvtScale]<<8
}

// cvtSyntheticOutputs returns the outputs a correct kernel would write
// for the n bit patterns starting at base, stride apart.
func cvtSyntheticOutputs(base, stride uint32, n int) ([]uint64, []uint16) {
	codes, fp4 := make([]uint64, n), make([]uint16, n)
	for i := range n {
		codes[i], fp4[i] = packCvt(cvtRef(base + uint32(i)*stride))
	}
	return codes, fp4
}

func TestCvtClass(t *testing.T) {
	tests := []struct {
		x    uint32
		want string
	}{
		{0x00000000, "+0"},
		{0x80000000, "-0"},
		{0x00000001, "+subnormal"},
		{0x807fffff, "-subnormal"},
		{0x00800000, "+normal"},
		{0xff7fffff, "-normal"},
		{0x7f800000, "+inf"},
		{0xff800000, "-inf"},
		{0x7f800001, "+nan"},
		{0xffffffff, "-nan"},
	}
	for _, tt := range tests {
		if got := classNames[cvtClass(tt.x)]; got != tt.want {
			t.Errorf("cvtClass(%#08x) = %s, want %s", tt.x, got, tt.want)
		}
	}
}

func TestUE8M0RoundUp(t *testing.T) {
	tests := []struct {
		x      uint32
		wantRP uint8
		wantRZ uint8
	}{
		{0x00000000, 0, 0},
		{0x00400000, 0, 0},     // 2^-127
		{0x00400001, 1, 0},     // just above 2^-127: rp->1, rz->0
		{0x00800000, 1, 1},     // 2^-126
		{0x00800001, 2, 1},     // just above 2^-126: rp->2, rz->1
		{0x3f800000, 127, 127}, // 1
		{0x3f800001, 128, 127},
		{0x7f000000, 254, 254}, // 2^127
		{0x7f000001, 254, 254}, // saturates
		{0x7f800000, 254, 254}, // +Inf
		{0x7fc00000, 255, 255}, // NaN
	}
	for _, tt := range tests {
		f := math.Float32frombits(tt.x)
		if got := ue8m0RoundUp(f); got != tt.wantRP {
			t.Errorf("ue8m0RoundUp(%#08x) = %d, want %d", tt.x, got, tt.wantRP)
		}
		if got := ue8m0RoundZero(f); got != tt.wantRZ {
			t.Errorf("ue8m0RoundZero(%#08x) = %d, want %d", tt.x, got, tt.wantRZ)
		}
	}
}

// TestCvtTally checks the sweep's comparison on synthetic kernel outputs:
// correct outputs give no mismatch; one wrong code is counted under its
// conversion and input class, finite ones fail and NaN ones do not; and
// the perturbed-reference control flags exactly the perturbed inputs.
func TestCvtTally(t *testing.T) {
	const base, stride, n = 0x7f7ffff0, 1, 64 // crosses +max normal, +Inf, +NaN
	codes, fp4 := cvtSyntheticOutputs(base, stride, n)
	var clean cvtTally
	clean.addParallel(base, stride, codes, fp4, cvtRef)
	if clean.total() != n {
		t.Fatalf("compared %d inputs, want %d", clean.total(), n)
	}
	if f, nf := clean.mismatches(); f+nf != 0 {
		t.Fatalf("correct outputs: %d finite, %d nonfinite mismatches", f, nf)
	}
	if err := clean.err(); err != nil {
		t.Fatal(err)
	}
	// Verify +nan (47 inputs: 0x7f800001..0x7f80002f) histogram counted every NaN output.
	if got := clean.byteHist[cvtE5M2][classNaN][0x7f]; got != 47 {
		t.Fatalf("e5m2 +nan hist[0x7f] = %d, want 47", got)
	}
	if got := clean.bf16NonFin[classNaN-classInf][0x7fc0]; got != 47 {
		t.Fatalf("bf16 +nan hist[0x7fc0] = %d, want 47", got)
	}
	if err := checkCvtControl(&clean, base, stride, codes, fp4, 7); err != nil {
		t.Fatal(err)
	}
	if err := checkCvtControl(&clean, base, stride, codes, fp4, 1<<31); err == nil {
		t.Fatal("control that perturbs no input passed")
	}

	tests := []struct {
		name    string
		i       int // input index base+i
		cvt     int
		class   string
		wantErr bool
	}{
		{"finite bf16", 3, cvtBF16, "+normal", true},
		{"finite e4m3", 0, cvtE4M3, "+normal", true},
		{"finite e5m2", 1, cvtE5M2, "+normal", true},
		{"finite ue8m0", 15, cvtUE8M0, "+normal", true},
		{"finite ue8m0_rp_raw", 14, cvtUE8M0RPRaw, "+normal", true},
		{"finite ue8m0_rz_raw", 13, cvtUE8M0RZRaw, "+normal", true},
		{"inf e2m1", 16, cvtE2M1, "+inf", false},
		{"nan scale", 40, cvtScale, "+nan", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			codes, fp4 := cvtSyntheticOutputs(base, stride, n)
			c := cvtRef(base + uint32(tt.i))
			c[tt.cvt] ^= 2
			codes[tt.i], fp4[tt.i] = packCvt(c)
			var tally cvtTally
			tally.addParallel(base, stride, codes, fp4, cvtRef)
			for k := range numCvt {
				for cl, got := range tally.mismatch[k] {
					want := uint64(0)
					if k == tt.cvt && classNames[cl] == tt.class {
						want = 1
					}
					if got != want {
						t.Errorf("mismatch[%s][%s] = %d, want %d", cvtNames[k], classNames[cl], got, want)
					}
				}
			}
			ex := tally.examples[tt.cvt][cvtClass(base+uint32(tt.i))]
			if len(ex) != 1 || ex[0].x != base+uint32(tt.i) || ex[0].got != c[tt.cvt] {
				t.Errorf("examples = %+v, want the injected input", ex)
			}
			if err := tally.err(); (err != nil) != tt.wantErr {
				t.Errorf("err() = %v, want error %v", err, tt.wantErr)
			}
			if err := checkCvtControl(&tally, base, stride, codes, fp4, 7); err == nil || !strings.Contains(err.Error(), "not evaluable") {
				t.Errorf("control over outputs with a mismatch: err = %v, want not evaluable", err)
			}
			var b strings.Builder
			tally.report(&b, [numCvt]string{})
			if !strings.Contains(b.String(), fmt.Sprintf("x=%#08x", base+uint32(tt.i))) {
				t.Errorf("report omits the mismatch:\n%s", b.String())
			}
		})
	}
}

// TestCvtSweepEmulated runs the sweep kernel under cudahostemu, which
// takes every conversion's scalar path, over 2^14 bit patterns spread
// across the float32 range plus runs of consecutive patterns at the
// class boundaries, and requires no mismatch at a finite input and every
// class compared. It checks the kernel's packing and the comparison end
// to end; the native sweep checks the hardware paths.
func TestCvtSweepEmulated(t *testing.T) {
	if _, err := nnhostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	src, err := cvtSweepSource()
	if err != nil {
		t.Fatal(err)
	}
	type segment struct{ base, stride, n uint32 }
	segs := []segment{{0x7f7f0000, 262147, 1 << 14}} // odd stride: wraps through every sign and exponent
	for _, b := range []uint32{0x00000000, 0x007fff00, 0x3f7fff00, 0x475fff00, 0x476fff00, 0x7f7fff00, 0x80000000, 0x807fff00, 0xbf7fff00, 0xc76fff00, 0xff7fff00} {
		segs = append(segs, segment{b, 1, 512})
	}
	var launch strings.Builder
	var total uint32
	for _, s := range segs {
		fmt.Fprintf(&launch, "eg_emu_launch(dim3(%d), dim3(128), 0, cudaquant_cvt_sweep, (unsigned long long*)codes + %d, (unsigned short*)fp4 + %d, %du, %du, %du);\n",
			s.n/2/128, total, total, s.base, s.stride, s.n)
		total += s.n
	}
	out, err := nnhostemu.Run(t.Context(), t.TempDir(), nnhostemu.Program{
		Source: "#define EG_HOST_EMU 1\n" + src,
		Launch: launch.String(),
		Buffers: []nnhostemu.Buffer{
			{Name: "codes", CType: "unsigned long long", Data: nnhostemu.Poison(8 * int(total))},
			{Name: "fp4", CType: "unsigned short", Data: nnhostemu.Poison(2 * int(total))},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	codes, fp4 := make([]uint64, total), make([]uint16, total)
	for i := range codes {
		codes[i] = binary.LittleEndian.Uint64(out["codes"][8*i:])
		fp4[i] = binary.LittleEndian.Uint16(out["fp4"][2*i:])
	}
	var tally cvtTally
	off := uint32(0)
	for _, s := range segs {
		tally.addParallel(s.base, s.stride, codes[off:off+s.n], fp4[off:off+s.n], cvtRef)
		off += s.n
	}
	var b strings.Builder
	tally.report(&b, [numCvt]string{"software", "software", "software", "software", "software", "software", "software", "software"})
	t.Logf("emulated sweep:\n%s", b.String())
	for c, k := range tally.compared {
		if k == 0 {
			t.Errorf("no %s input compared", classNames[c])
		}
	}
	if err := tally.err(); err != nil {
		t.Error(err)
	}
}

// TestNativeCvtSweep runs the conversion helpers on the device over all
// 2^32 float32 bit patterns and compares each result with the host
// reference: cuda.BF16bits, E4M3bits, E5M2bits, E8M0bits, E8M0bitsZero,
// E2M1bits, and QuantizeScaleUE8M0. It fails on any mismatch at a finite
// input and records mismatches and complete output histograms across NaN
// and infinity. The first chunk is also compared against a reference
// perturbed at known inputs, which must flag exactly those inputs. Each
// conversion's path is read from the PTX; a target that should have the
// hardware form but lacks it fails, since the sweep would then compare
// software with software.
func TestNativeCvtSweep(t *testing.T) {
	r := newNativeRig(t, "CUDAQUANT_SWEEP", "exhaustive conversion sweep (runbook S3)")
	src, err := cvtSweepSource()
	if err != nil {
		t.Fatal(err)
	}
	schema, err := cvtSweepSchema()
	if err != nil {
		t.Fatal(err)
	}
	fn, ptx := r.kernel(src, "cudaquant_cvt_sweep", schema)
	paths, err := cvtPaths(ptx, r.target)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("provenance: git_commit=%s target=%s", quantGitCommit, r.target)
	t.Logf("PTX instruction counts on %s: bf16=%d e4m3=%d e5m2=%d ue8m0_rp=%d ue8m0_rz=%d e2m1=%d",
		r.target,
		strings.Count(ptx, "cvt.rn.bf16x2.f32"),
		strings.Count(ptx, "cvt.rn.satfinite.e4m3x2.f32"),
		strings.Count(ptx, "cvt.rn.satfinite.e5m2x2.f32"),
		strings.Count(ptx, "cvt.rp.satfinite.ue8m0x2.f32"),
		strings.Count(ptx, "cvt.rz.satfinite.ue8m0x2.f32"),
		strings.Count(ptx, "cvt.rn.satfinite.e2m1x2.f32"))

	const chunk = 1 << 26
	codesDev, err := cuda.Alloc[uint64](r.dev, chunk)
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(codesDev.Close)
	fp4Dev, err := cuda.Alloc[uint16](r.dev, chunk)
	if err != nil {
		t.Fatal(err)
	}
	r.onCleanup(fp4Dev.Close)
	codes, fp4 := make([]uint64, chunk), make([]uint16, chunk)
	var tally cvtTally
	for c := range (1 << 32) / chunk {
		base := uint32(c * chunk)
		if err := cuda.OwnedKernel(fn).Grid(chunk/2/256, 1, 1).Block(256, 1, 1).On(r.stream).
			Launch(codesDev, fp4Dev, base, uint32(1), uint32(chunk)); err != nil {
			t.Fatal(err)
		}
		if err := r.stream.Synchronize(t.Context()); err != nil {
			t.Fatal(err)
		}
		if err := codesDev.CopyToHost(codes); err != nil {
			t.Fatal(err)
		}
		if err := fp4Dev.CopyToHost(fp4); err != nil {
			t.Fatal(err)
		}
		var part cvtTally
		part.addParallel(base, 1, codes, fp4, cvtRef)
		if c == 0 {
			if err := checkCvtControl(&part, base, 1, codes, fp4, 4099); err != nil {
				t.Errorf("positive control: %v", err)
			} else {
				t.Logf("positive control: perturbed reference flagged every perturbed input in chunk 0, all %d conversions", numCvt)
			}
		}
		tally.merge(&part)
	}
	if got := tally.total(); got != 1<<32 {
		t.Errorf("compared %d inputs, want 2^32", got)
	}
	var b strings.Builder
	tally.report(&b, paths)
	t.Logf("%s\n%s", r.state, b.String())
	if err := tally.err(); err != nil {
		t.Error(err)
	}
}
