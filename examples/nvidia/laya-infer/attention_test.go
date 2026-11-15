package main

// Correctness of the fused attention kernel against cudaref's float64
// attention oracle. The kernel is the only thing under test, so these run without a model
// and need only a CUDA device.

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaref"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

// attnCase is one attention geometry: B sequences of T padded positions with
// real lengths lens, nh heads of flashHeadDim columns, and a symmetric window
// of win (negative for full attention).
type attnCase struct {
	name      string
	B, T, nh  int
	lens      []int32
	win       int
	allMasked bool // at least one query position past its sequence length
}

// tf32 rounds x the way cvt.rna.tf32.f32 does, so the reference sees the same
// operands the tensor cores do and the comparison measures the algorithm rather
// than the operand precision.
func tf32(x float32) float32 {
	b := math.Float32bits(x)
	if b&0x7f800000 == 0x7f800000 { // inf or NaN round to themselves
		return x
	}
	return math.Float32frombits((b + 0x1000 + ((b >> 13) & 1)) &^ 0x1fff)
}

// A rowFunc returns one attention output row from scaled scores, a mask
// (true hides a key), and the row's values.
type rowFunc func(scores []float64, masked []bool, v []float64) ([]float64, error)

// oracleRow is cudaref's float64 attention oracle for flashHeadDim columns.
func oracleRow(scores []float64, masked []bool, v []float64) ([]float64, error) {
	return cudaref.Attention{HeadDim: flashHeadDim}.Row(scores, masked, v)
}

// online32 adapts one of cudaref's float32 online-attention mutants to a
// rowFunc.
func online32(fn func(scores, values []float32, mask []bool, seqLen, headDim, tileSize int) ([]float32, error)) rowFunc {
	return func(scores []float64, masked []bool, v []float64) ([]float64, error) {
		s32, v32 := make([]float32, len(scores)), make([]float32, len(v))
		for i, x := range scores {
			s32[i] = float32(x)
		}
		for i, x := range v {
			v32[i] = float32(x)
		}
		out, err := fn(s32, v32, masked, len(scores), flashHeadDim, flashTile)
		if err != nil {
			return nil, err
		}
		row := make([]float64, len(out))
		for i, x := range out {
			row[i] = float64(x)
		}
		return row, nil
	}
}

// attnRef computes the expected output row by row in float64, using row for
// the per-row attention. It returns [B*T, nh*headDim] row-major, the layout
// the kernel writes.
func attnRef(t *testing.T, c attnCase, q, k, v []float32, row rowFunc) []float64 {
	t.Helper()
	hd, d := flashHeadDim, c.nh*flashHeadDim
	scale := 1 / math.Sqrt(float64(hd))
	out := make([]float64, c.B*c.T*d)
	scores := make([]float64, c.T)
	mask := make([]bool, c.T)
	vals := make([]float64, c.T*hd)
	for b := range c.B {
		length := int(c.lens[b])
		for h := range c.nh {
			base := ((b * c.nh) + h) * c.T * hd
			for i, x := range v[base : base+c.T*hd] {
				vals[i] = float64(x)
			}
			for i := range c.T {
				lo, hi := 0, -1
				if i < length {
					lo, hi = 0, length-1
					if c.win >= 0 {
						if i-c.win > 0 {
							lo = i - c.win
						}
						if i+c.win < length-1 {
							hi = i + c.win
						}
					}
				}
				for j := range c.T {
					mask[j] = j < lo || j > hi
					var dot float64
					for x := range hd {
						dot += float64(tf32(q[base+i*hd+x])) * float64(tf32(k[base+j*hd+x]))
					}
					scores[j] = dot * scale
				}
				r, err := row(scores, mask, vals)
				if err != nil {
					t.Fatalf("oracle: %v", err)
				}
				copy(out[(b*c.T+i)*d+h*hd:], r)
			}
		}
	}
	return out
}

// attnRun launches FlashAttention, or with half FlashAttentionHalf, over one
// case and returns its output. The half kernel's operands are q, kk and v
// narrowed to half; attnInputs(c, true) makes that exact.
func attnRun(t *testing.T, dev *cuda.Device, k *kernels, c attnCase, q, kk, v []float32, half bool) []float32 {
	t.Helper()
	hd := flashHeadDim
	got := make([]float32, c.B*c.T*c.nh*hd)
	fn := k.flashAttn
	if half {
		fn = k.flashAttnHalf
	}
	if err := dev.WithContext(func() error {
		stream, err := dev.NewStream()
		if err != nil {
			return err
		}
		defer stream.Close()

		var free []func() error
		defer func() {
			for _, f := range free {
				f()
			}
		}()
		up := func(src []float32) (tensor, error) {
			var s tensor
			var err error
			if half {
				s.f16, err = cudamem.Alloc[uint16](dev, len(src))
				if err == nil {
					err = s.f16.CopyFromHost(toHalf(src))
				}
			} else {
				s.f32, err = cudamem.Alloc[float32](dev, len(src))
				if err == nil {
					err = s.f32.CopyFromHost(src)
				}
			}
			free = append(free, s.Free)
			return s, err
		}
		dq, err := up(q)
		if err != nil {
			return err
		}
		dk, err := up(kk)
		if err != nil {
			return err
		}
		dv, err := up(v)
		if err != nil {
			return err
		}
		do, err := up(got)
		if err != nil {
			return err
		}
		dl, err := cudamem.Alloc[int32](dev, c.B)
		if err != nil {
			return err
		}
		free = append(free, dl.Free)
		if err := dl.CopyFromHost(c.lens); err != nil {
			return err
		}
		if err := cudalaunch.Kernel(fn).
			Grid(uint32((c.T+flashTile-1)/flashTile), uint32(c.nh), uint32(c.B)).
			Block(128, 1, 1).On(stream).
			Launch(dq, dk, dv, dl, do,
				int32(c.B), int32(c.T), int32(c.nh), int32(c.win),
				float32(1/math.Sqrt(float64(hd)))); err != nil {
			return err
		}
		if err := stream.Synchronize(nil); err != nil {
			return err
		}
		if !half {
			return do.f32.CopyToHost(got)
		}
		h := make([]uint16, len(got))
		if err := do.f16.CopyToHost(h); err != nil {
			return err
		}
		for i, x := range h {
			got[i] = float16to32(x)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return got
}

// maxDelta returns the largest absolute difference between a and b.
func maxDelta(a []float32, b []float64) float64 {
	var mx float64
	for i := range a {
		if v := math.Abs(float64(a[i]) - b[i]); v > mx {
			mx = v
		}
	}
	return mx
}

// attnInputs returns random operands for c. With half they are exactly
// representable as halves, so the half kernel and the oracle see the same
// values; tf32 rounding in the oracle is then the identity.
func attnInputs(c attnCase, half bool) (q, k, v []float32) {
	r := rand.New(rand.NewPCG(1, 2))
	n := c.B * c.nh * c.T * flashHeadDim
	q, k, v = make([]float32, n), make([]float32, n), make([]float32, n)
	x := func() float32 {
		f := float32(r.NormFloat64())
		if half {
			f = float16to32(float32to16(f))
		}
		return f
	}
	for i := range n {
		q[i], k[i], v[i] = x(), x(), x()
	}
	return q, k, v
}

// toHalf narrows xs to halves.
func toHalf(xs []float32) []uint16 {
	h := make([]uint16, len(xs))
	for i, x := range xs {
		h[i] = float32to16(x)
	}
	return h
}

// attnKernels are the two fused attention kernels under test.
var attnKernels = []struct {
	name string
	half bool
}{
	{"tf32", false},
	{"f16", true},
}

var attnCases = []attnCase{
	{name: "full_one_tile", B: 1, T: 37, nh: 2, lens: []int32{37}, win: -1},
	{name: "full_ragged", B: 2, T: 100, nh: 2, lens: []int32{100, 61}, win: -1, allMasked: true},
	{name: "full_padded_tail", B: 2, T: 200, nh: 1, lens: []int32{200, 3}, win: -1, allMasked: true},
	{name: "window_64", B: 2, T: 200, nh: 2, lens: []int32{200, 137}, win: 64, allMasked: true},
	{name: "window_8", B: 1, T: 130, nh: 1, lens: []int32{130}, win: 8},
}

func TestFlashAttention(t *testing.T) {
	dev := cudatest.Require(t)
	var k *kernels
	if err := dev.WithContext(func() error {
		var err error
		k, err = compileKernels(dev)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.WithContext(k.Close); err != nil {
			t.Error(err)
		}
	})

	// tol covers tf32 rounding of the probabilities and of V, which the oracle
	// keeps in float64, or for the half kernel the half rounding of the
	// probabilities and of the output; it is far below the spread the mutants
	// produce.
	const tol = 5e-3
	for _, kc := range attnKernels {
		for _, c := range attnCases {
			t.Run(kc.name+"/"+c.name, func(t *testing.T) {
				q, kk, v := attnInputs(c, kc.half)
				got := attnRun(t, dev, k, c, q, kk, v, kc.half)
				want := attnRef(t, c, q, kk, v, oracleRow)
				if d := maxDelta(got, want); d > tol {
					t.Fatalf("max |delta| = %g, want <= %g", d, tol)
				} else {
					t.Logf("max |delta| = %g", d)
				}
				if c.allMasked {
					for i, x := range got {
						if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
							t.Fatalf("out[%d] = %g, want finite", i, x)
						}
					}
				}
			})
		}
	}
}

// TestFlashAttentionMutants shows the tolerance above is tight enough to reject
// the two deliberate oracle mutants, so a rescale or normalizer bug in the
// kernel could not pass TestFlashAttention.
func TestFlashAttentionMutants(t *testing.T) {
	dev := cudatest.Require(t)
	var k *kernels
	if err := dev.WithContext(func() error {
		var err error
		k, err = compileKernels(dev)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.WithContext(k.Close); err != nil {
			t.Error(err)
		}
	})

	const tol = 5e-3
	for _, mut := range []struct {
		name string
		fn   rowFunc
	}{
		{"rescale", online32(cudaref.OnlineAttentionRowMutantRescale)},
		{"no_normalizer", online32(cudaref.OnlineAttentionRowMutantNoNormalizer)},
	} {
		for _, kc := range attnKernels {
			t.Run(kc.name+"/"+mut.name, func(t *testing.T) {
				for _, c := range attnCases {
					if c.T <= flashTile {
						continue // a single tile leaves the mutants nothing to corrupt
					}
					q, kk, v := attnInputs(c, kc.half)
					got := attnRun(t, dev, k, c, q, kk, v, kc.half)
					bad := attnRef(t, c, q, kk, v, mut.fn)
					if d := maxDelta(got, bad); d <= tol {
						t.Fatalf("%s: max |delta| to the mutant = %g, want > %g", c.name, d, tol)
					}
				}
			})
		}
	}
}

// tf32Row is FlashAttention's arithmetic in float64: values rounded to tf32
// as the kernel reads them, the online softmax over aligned tiles of
// flashTile keys with a running maximum, and each tile's probabilities
// rounded to tf32 before the PV product while the normalizer sums them
// unrounded. What it leaves out is float32 accumulation and __expf.
func tf32Row(scores []float64, masked []bool, v []float64) ([]float64, error) {
	hd := flashHeadDim
	m, l := math.Inf(-1), 0.0
	acc := make([]float64, hd)
	for jb := 0; jb < len(scores); jb += flashTile {
		end := min(jb+flashTile, len(scores))
		mn := m
		for j := jb; j < end; j++ {
			if !masked[j] {
				mn = max(mn, scores[j])
			}
		}
		if math.IsInf(mn, -1) {
			continue // no key of this row yet
		}
		alpha := math.Exp(m - mn)
		for x := range acc {
			acc[x] *= alpha
		}
		l *= alpha
		for j := jb; j < end; j++ {
			if masked[j] {
				continue
			}
			p := math.Exp(scores[j] - mn)
			l += p
			pr := float64(tf32(float32(p)))
			for x := range hd {
				acc[x] += pr * float64(tf32(float32(v[j*hd+x])))
			}
		}
		m = mn
	}
	if l > 0 {
		for x := range acc {
			acc[x] /= l
		}
	}
	return acc, nil
}

// TestFlashAttentionRounding checks that the tf32 kernel rounds its operands
// to nearest. TestFlashAttention cannot see that: its oracle keeps P and V in
// float64, and its tolerance covers their rounding, so a kernel that truncated
// to tf32 instead would only double an error the tolerance already admits.
//
// Here the reference rounds every operand the way cvt.rna does. Truncation
// moves each operand toward zero by up to 2^-10 of itself, 0.7u on average
// (u = 2^-11), and moves every one the same way, so the output shrinks: the
// signed error relative to the output, which is zero for rounding to nearest
// up to float32 accumulation, comes out near -u. That is what biasTol = u/16
// separates; on the GB10 a correct kernel measures |bias| <= 7e-7 and a
// truncating one 9e-4 to 1.2e-3.
//
// The largest difference cannot separate them as well. Where the kernel's
// float32 probability and the reference's float64 one straddle a rounding
// boundary, the two round apart by one tf32 ulp, 2^-10 of that weighted
// value: a correct kernel measures up to 1.3e-4, a truncating one 1.9e-3 to
// 2.3e-3. maxTol sits between them and catches gross errors; a softmax scale
// off by 1% moves the output by 1e-2.
func TestFlashAttentionRounding(t *testing.T) {
	dev := cudatest.Require(t)
	var k *kernels
	if err := dev.WithContext(func() error {
		var err error
		k, err = compileKernels(dev)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.WithContext(k.Close); err != nil {
			t.Error(err)
		}
	})

	const (
		maxTol  = 5e-4
		biasTol = 0x1p-11 / 16
	)
	for _, c := range attnCases {
		t.Run(c.name, func(t *testing.T) {
			q, kk, v := attnInputs(c, false)
			got := attnRun(t, dev, k, c, q, kk, v, false)
			want := attnRef(t, c, q, kk, v, tf32Row)
			var signed, mag float64
			for i, w := range want {
				signed += (float64(got[i]) - w) * math.Copysign(1, w)
				mag += math.Abs(w)
			}
			d, bias := maxDelta(got, want), signed/mag
			t.Logf("max |delta| = %.3g, relative bias = %.3g", d, bias)
			if d > maxTol {
				t.Errorf("max |delta| = %.3g, want <= %.3g", d, maxTol)
			}
			if math.Abs(bias) > biasTol {
				t.Errorf("relative bias = %.3g, want within +-%.3g", bias, biasTol)
			}
		})
	}
}
