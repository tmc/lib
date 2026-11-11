package main

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// The tests in this file compare the fused decode kernels of
// afmoe_decode.cu with the kernel sequences they replace: bit for bit for
// the norm, projection and argmax fusions, and within a stated bound for
// the split attention, which sums in a different order.

func afmoeNativeDecode(t *testing.T, dev *cuda.Device) *afmoeDecodeModule {
	t.Helper()
	m, err := compileAfmoeDecodeModule(dev)
	if m != nil {
		t.Cleanup(func() {
			if err := m.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func afmoeNativeDecodeScratch(t *testing.T, dev *cuda.Device, s afmoeAttentionShape, context int) *afmoeDecodeScratch {
	t.Helper()
	sc, err := newAfmoeDecodeScratch(dev, s, context)
	t.Cleanup(func() {
		if err := sc.Close(); err != nil {
			t.Error(err)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	return &sc
}

// afmoeNativeKernelTime returns the CUDA-event time per call of n calls of
// launch on the default stream, after one warmup call. It includes the gaps
// between back-to-back eager launches.
func afmoeNativeKernelTime(t *testing.T, dev *cuda.Device, n int, launch func() error) time.Duration {
	t.Helper()
	if err := launch(); err != nil {
		t.Fatal(err)
	}
	event := func() *cuda.Event {
		e, err := dev.NewEvent()
		if e != nil {
			t.Cleanup(func() {
				if err := e.Close(); err != nil {
					t.Error(err)
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	start, stop := event(), event()
	if err := start.Record(dev.DefaultStream()); err != nil {
		t.Fatal(err)
	}
	for range n {
		if err := launch(); err != nil {
			t.Fatal(err)
		}
	}
	if err := stop.Record(dev.DefaultStream()); err != nil {
		t.Fatal(err)
	}
	afmoeNativeSync(t, dev)
	d, err := stop.ElapsedSince(start)
	if err != nil {
		t.Fatal(err)
	}
	return d / time.Duration(n)
}

func afmoeNativeSeq(emit ...func() error) func() error {
	return func() error {
		for _, f := range emit {
			if err := f(); err != nil {
				return err
			}
		}
		return nil
	}
}

func TestAFMoENativeDecodeArgmax(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	core := afmoeNativeCore(t, dev)
	m := afmoeNativeDecode(t, dev)
	sc := afmoeNativeDecodeScratch(t, dev, afmoeAttentionShape{32, 4, 128}, 1)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(7, 7))
	const vocab = 200192
	stride := afmoeArgmaxBlocks * 256
	type pattern struct {
		name string
		fill func(v []float32)
		want func(n int) int32 // -2: no independent expectation
	}
	fixed := func(i int32) func(int) int32 { return func(int) int32 { return i } }
	last := func(n int) int32 { return int32(n - 1) }
	none := func(int) int32 { return -2 }
	patterns := []pattern{
		{"random", func(v []float32) {
			for i := range v {
				v[i] = afmoeBF16(float32(r.NormFloat64() * 4))
			}
		}, none},
		{"all_equal", func(v []float32) {
			for i := range v {
				v[i] = 1.5
			}
		}, fixed(0)},
		{"max_first", func(v []float32) {
			for i := range v {
				v[i] = -float32(i % 1000)
			}
			v[0] = 3
		}, fixed(0)},
		{"max_last", func(v []float32) {
			for i := range v {
				v[i] = float32(i%7) - 10
			}
			v[len(v)-1] = 3
		}, last},
		{"ties_across_blocks", func(v []float32) {
			for i := range v {
				v[i] = -1
			}
			// Equal maxima in a later block, the same thread's later
			// stride, a different block, and the last index.
			for _, i := range []int{len(v) - 1, len(v) / 2, 300 + stride, 300, 5000} {
				if i < len(v) {
					v[i] = 9
				}
			}
		}, fixed(300)},
		{"signed_zero_tie", func(v []float32) {
			for i := range v {
				v[i] = -1
			}
			v[len(v)-1] = float32(math.Copysign(0, -1))
			v[len(v)/2] = 0
		}, func(n int) int32 { return int32(n / 2) }},
		{"nan", func(v []float32) { v[len(v)-1] = float32(math.NaN()) }, fixed(-1)},
		{"inf", func(v []float32) { v[len(v)/2] = float32(math.Inf(1)) }, fixed(-1)},
		{"neg_inf", func(v []float32) { v[0] = float32(math.Inf(-1)) }, fixed(-1)},
	}
	for _, n := range []int{1, 3, 255, 257, stride + 301, vocab} {
		for _, p := range patterns {
			if p.name == "ties_across_blocks" && n < 5001 || p.name == "signed_zero_tie" && n < 3 {
				continue
			}
			t.Run(fmt.Sprintf("%s_%d", p.name, n), func(t *testing.T) {
				v := make([]float32, n)
				p.fill(v)
				logits := afmoeNativeUpload(t, dev, v)
				oldTok := afmoeNativeUpload(t, dev, []int32{-9})
				newTok := afmoeNativeUpload(t, dev, []int32{-9})
				if err := core.emitArgmax(logits, oldTok, emit); err != nil {
					t.Fatal(err)
				}
				afmoeNativeSync(t, dev)
				want := afmoeNativeDownload(t, oldTok)[0]
				if w := p.want(n); w != -2 && w != want {
					t.Fatalf("old argmax %d, want %d", want, w)
				}
				// Repeat to check that the completion counter resets.
				for rep := range 3 {
					if err := newTok.CopyFromHost([]int32{-9}); err != nil {
						t.Fatal(err)
					}
					if err := m.emitArgmax(logits, sc, newTok, emit); err != nil {
						t.Fatal(err)
					}
					afmoeNativeSync(t, dev)
					if got := afmoeNativeDownload(t, newTok)[0]; got != want {
						t.Fatalf("run %d: split argmax %d, want %d", rep, got, want)
					}
				}
			})
		}
	}
	t.Run("time", func(t *testing.T) {
		v := make([]float32, vocab)
		for i := range v {
			v[i] = afmoeBF16(float32(r.NormFloat64()))
		}
		logits := afmoeNativeUpload(t, dev, v)
		tok := afmoeNativeUpload(t, dev, []int32{0})
		old := afmoeNativeKernelTime(t, dev, 100, func() error { return core.emitArgmax(logits, tok, emit) })
		split := afmoeNativeKernelTime(t, dev, 100, func() error { return m.emitArgmax(logits, sc, tok, emit) })
		t.Logf("argmax %d logits: old %v, split %v", vocab, old, split)
	})
}

func TestAFMoENativeDecodeFusions(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	core := afmoeNativeCore(t, dev)
	attn := afmoeNativeAttention(t, dev)
	m := afmoeNativeDecode(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(8, 8))
	const eps = 1e-5
	normWeight := func(n int) []float32 {
		w := afmoeNativeRandom(r, n, 0.1)
		for i := range w {
			w[i] = afmoeBF16(1 + w[i])
		}
		return w
	}

	for _, n := range []int{64, 300, 2048} {
		t.Run(fmt.Sprintf("add_norm_%d", n), func(t *testing.T) {
			y, x := afmoeNativeRandom(r, n, 2), afmoeNativeRandom(r, n, 1)
			wy := afmoeNativeUpload(t, dev, normWeight(n))
			wx := afmoeNativeUpload(t, dev, normWeight(n))
			yRef, xRef := afmoeNativeUpload(t, dev, y), afmoeNativeUpload(t, dev, x)
			post, outRef := afmoeNativeUpload(t, dev, make([]float32, n)), afmoeNativeUpload(t, dev, make([]float32, n))
			yNew, xNew := afmoeNativeUpload(t, dev, y), afmoeNativeUpload(t, dev, x)
			outNew := afmoeNativeUpload(t, dev, make([]float32, n))
			old := afmoeNativeSeq(
				func() error { return attn.emitHeadNorm(yRef, post, wy, 1, n, eps, emit) },
				func() error { return core.emitResidual(xRef, xRef, post, emit) },
				func() error { return attn.emitHeadNorm(xRef, outRef, wx, 1, n, eps, emit) },
			)
			if err := old(); err != nil {
				t.Fatal(err)
			}
			fused := func() error { return m.emitAddNorm(yNew, wy, xNew, wx, outNew, eps, emit) }
			if err := fused(); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "x", afmoeNativeDownload(t, xNew), afmoeNativeDownload(t, xRef))
			afmoeNativeSameBits(t, "out", afmoeNativeDownload(t, outNew), afmoeNativeDownload(t, outRef))
			if n == 2048 {
				t.Logf("add norm %d: old 3 launches %v, fused %v", n,
					afmoeNativeKernelTime(t, dev, 200, old), afmoeNativeKernelTime(t, dev, 200, fused))
			}
		})
	}

	t.Run("embed_norm", func(t *testing.T) {
		const vocab, hidden = 300, 2048
		table := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, vocab*hidden, 0.02))
		w := afmoeNativeUpload(t, dev, normWeight(hidden))
		scale := float32(math.Sqrt(hidden))
		stale := afmoeNativeRandom(r, hidden, 1)
		for _, token := range []int32{7, vocab - 1, -1, vocab} {
			tok := afmoeNativeUpload(t, dev, []int32{token})
			xRef, outRef := afmoeNativeUpload(t, dev, stale), afmoeNativeUpload(t, dev, make([]float32, hidden))
			xNew, outNew := afmoeNativeUpload(t, dev, stale), afmoeNativeUpload(t, dev, make([]float32, hidden))
			old := afmoeNativeSeq(
				func() error { return core.emitEmbeddingAt(table, xRef, tok, vocab, hidden, scale, emit) },
				func() error { return attn.emitHeadNorm(xRef, outRef, w, 1, hidden, eps, emit) },
			)
			fused := func() error { return m.emitEmbedNormAt(table, xNew, outNew, w, tok, vocab, hidden, scale, eps, emit) }
			if err := old(); err != nil {
				t.Fatal(err)
			}
			if err := fused(); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, fmt.Sprintf("token %d x", token), afmoeNativeDownload(t, xNew), afmoeNativeDownload(t, xRef))
			afmoeNativeSameBits(t, fmt.Sprintf("token %d out", token), afmoeNativeDownload(t, outNew), afmoeNativeDownload(t, outRef))
			if token == 7 {
				t.Logf("embed norm: old 2 launches %v, fused %v",
					afmoeNativeKernelTime(t, dev, 200, old), afmoeNativeKernelTime(t, dev, 200, fused))
			}
		}
	})

	for _, tt := range []struct{ q, kv, cols, maxPos, pos int }{{64, 32, 64, 4, 3}, {4096, 512, 2048, 4, 2}, {4096, 512, 2048, 4, 4}} {
		t.Run(fmt.Sprintf("qkvg_%dx%d_pos%d", tt.q, tt.cols, tt.pos), func(t *testing.T) {
			wq := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, tt.q*tt.cols, 0.03))
			wk := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, tt.kv*tt.cols, 0.03))
			wv := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, tt.kv*tt.cols, 0.03))
			wg := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, tt.q*tt.cols, 0.03))
			in := afmoeNativeUpload(t, dev, afmoeNativeRandom(r, tt.cols, 1))
			pos := afmoeNativeUpload(t, dev, []int32{int32(tt.pos)})
			cache := afmoeNativeRandom(r, tt.maxPos*tt.kv, 1)
			type outs struct{ q, g, k, v cudamem.Slice[float32] }
			alloc := func() outs {
				return outs{afmoeNativeUpload(t, dev, make([]float32, tt.q)), afmoeNativeUpload(t, dev, make([]float32, tt.q)),
					afmoeNativeUpload(t, dev, cache), afmoeNativeUpload(t, dev, cache)}
			}
			ref, got := alloc(), alloc()
			old := afmoeNativeSeq(
				func() error { return core.emitLinear(wq, in, ref.q, tt.q, tt.cols, true, emit) },
				func() error { return core.emitLinearAt(wk, in, ref.k, pos, tt.maxPos, tt.kv, tt.cols, true, emit) },
				func() error { return core.emitLinearAt(wv, in, ref.v, pos, tt.maxPos, tt.kv, tt.cols, true, emit) },
				func() error { return core.emitLinear(wg, in, ref.g, tt.q, tt.cols, true, emit) },
			)
			fused := func() error {
				return m.emitQKVGAt(wq, wk, wv, wg, in, got.q, got.k, got.v, got.g, pos, tt.maxPos, tt.q, tt.kv, tt.cols, emit)
			}
			if err := old(); err != nil {
				t.Fatal(err)
			}
			if err := fused(); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "q", afmoeNativeDownload(t, got.q), afmoeNativeDownload(t, ref.q))
			afmoeNativeSameBits(t, "gate", afmoeNativeDownload(t, got.g), afmoeNativeDownload(t, ref.g))
			afmoeNativeSameBits(t, "keys", afmoeNativeDownload(t, got.k), afmoeNativeDownload(t, ref.k))
			afmoeNativeSameBits(t, "values", afmoeNativeDownload(t, got.v), afmoeNativeDownload(t, ref.v))
			if tt.q == 4096 && tt.pos < tt.maxPos {
				t.Logf("qkvg q%d kv%d cols%d: old 4 launches %v, fused %v", tt.q, tt.kv, tt.cols,
					afmoeNativeKernelTime(t, dev, 50, old), afmoeNativeKernelTime(t, dev, 50, fused))
			}
		})
	}

	for _, tt := range []struct {
		s        afmoeAttentionShape
		maxPos   int
		pos      int
		rope     bool
		validPos bool
	}{
		{afmoeAttentionShape{4, 2, 16}, 8, 5, true, true},
		{afmoeAttentionShape{32, 4, 128}, 3000, 0, true, true},
		{afmoeAttentionShape{32, 4, 128}, 3000, 2999, true, true},
		{afmoeAttentionShape{32, 4, 128}, 3000, 1234, false, true},
		{afmoeAttentionShape{32, 4, 128}, 3000, 3000, true, false},
	} {
		t.Run(fmt.Sprintf("qk_norm_rope_heads%d_pos%d_rope%v", tt.s.Heads, tt.pos, tt.rope), func(t *testing.T) {
			hd, stride := tt.s.HeadDim, tt.s.KVHeads*tt.s.HeadDim
			qw, kw := afmoeNativeUpload(t, dev, normWeight(hd)), afmoeNativeUpload(t, dev, normWeight(hd))
			qv, kv := afmoeNativeRandom(r, tt.s.Heads*hd, 2), afmoeNativeRandom(r, tt.maxPos*stride, 2)
			pos := afmoeNativeUpload(t, dev, []int32{int32(tt.pos)})
			qRef, kRef := afmoeNativeUpload(t, dev, qv), afmoeNativeUpload(t, dev, kv)
			qNew, kNew := afmoeNativeUpload(t, dev, qv), afmoeNativeUpload(t, dev, kv)
			seq := []func() error{
				func() error { return attn.emitHeadNorm(qRef, qRef, qw, tt.s.Heads, hd, eps, emit) },
				func() error { return attn.emitHeadNormAt(kRef, kw, pos, tt.maxPos, tt.s.KVHeads, hd, eps, emit) },
			}
			if tt.rope {
				seq = append(seq,
					func() error { return attn.emitRoPEAt(qRef, pos, tt.maxPos, false, tt.s.Heads, hd, 10000, emit) },
					func() error { return attn.emitRoPEAt(kRef, pos, tt.maxPos, true, tt.s.KVHeads, hd, 10000, emit) })
			}
			old := afmoeNativeSeq(seq...)
			fused := func() error {
				return m.emitQKNormRoPEAt(qNew, kNew, qw, kw, pos, tt.maxPos, tt.s, eps, 10000, tt.rope, emit)
			}
			if err := old(); err != nil {
				t.Fatal(err)
			}
			if err := fused(); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "q", afmoeNativeDownload(t, qNew), afmoeNativeDownload(t, qRef))
			afmoeNativeSameBits(t, "keys", afmoeNativeDownload(t, kNew), afmoeNativeDownload(t, kRef))
			if tt.s.Heads == 32 && tt.rope && tt.validPos && tt.pos > 0 {
				t.Logf("qk norm rope: old %d launches %v, fused %v", len(seq),
					afmoeNativeKernelTime(t, dev, 200, old), afmoeNativeKernelTime(t, dev, 200, fused))
			}
		})
	}
}

// afmoeBF16ULP returns the BF16 spacing at |v|.
func afmoeBF16ULP(v float32) float64 {
	a := float32(math.Abs(float64(v)))
	bits := safetensors.Float32ToBFloat16(a)
	next := safetensors.BFloat16ToFloat32(bits + 1)
	return float64(next) - float64(safetensors.BFloat16ToFloat32(bits))
}

// afmoeAttentionReference is attention in float64 without intermediate
// rounding: the ideal both kernels approximate.
func afmoeAttentionReference(q, keys, values []float32, s afmoeAttentionShape, pos, window int) []float64 {
	start := afmoeAttentionStart(pos, window)
	stride, group := s.KVHeads*s.HeadDim, s.Heads/s.KVHeads
	out := make([]float64, s.Heads*s.HeadDim)
	scale := 1 / math.Sqrt(float64(s.HeadDim))
	for h := range s.Heads {
		kvh := h / group
		scores := make([]float64, pos-start+1)
		m := math.Inf(-1)
		for t := range scores {
			var dot float64
			for d := range s.HeadDim {
				dot += float64(q[h*s.HeadDim+d]) * float64(keys[(start+t)*stride+kvh*s.HeadDim+d])
			}
			scores[t] = dot * scale
			m = math.Max(m, scores[t])
		}
		var sum float64
		for t := range scores {
			scores[t] = math.Exp(scores[t] - m)
			sum += scores[t]
		}
		for d := range s.HeadDim {
			var v float64
			for t := range scores {
				v += scores[t] / sum * float64(values[(start+t)*stride+kvh*s.HeadDim+d])
			}
			out[h*s.HeadDim+d] = v
		}
	}
	return out
}

// TestAFMoENativeDecodeAttention compares the split decode attention with
// AfmoeAttentionDecodeAt at Trinity-Mini's shape (32 query heads, 4 KV
// heads, head_dim 128), for sliding (window 2048) and full layers and at
// windows of 1, 17, 300 and 2100 positions, the last past the sliding
// window.
//
// Bound: both kernels round scores, probabilities and outputs to BF16 at
// the same points and differ only in f32 summation order, so an output can
// differ by its final rounding (one BF16 ULP) plus the effect of scores or
// probabilities whose BF16 rounding flips. The test requires every output
// within two BF16 ULPs of the old one plus 2^-12 absolute, and requires
// the split kernel's largest error against a float64 reference to be no
// more than 1.25 times the exact kernel's plus 2^-12.
func TestAFMoENativeDecodeAttention(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	attn := afmoeNativeAttention(t, dev)
	m := afmoeNativeDecode(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(9, 9))
	for _, tt := range []struct {
		s       afmoeAttentionShape
		context int
		window  int
		qScale  float64
	}{
		{afmoeAttentionShape{4, 2, 16}, 1, 0, 1},
		{afmoeAttentionShape{4, 2, 16}, 9, 5, 1},
		{afmoeAttentionShape{8, 8, 64}, 40, 0, 1},
		{afmoeAttentionShape{32, 4, 128}, 1, 2048, 1},
		{afmoeAttentionShape{32, 4, 128}, 1, 0, 1},
		{afmoeAttentionShape{32, 4, 128}, 17, 2048, 1},
		{afmoeAttentionShape{32, 4, 128}, 17, 0, 1},
		{afmoeAttentionShape{32, 4, 128}, 300, 2048, 1},
		{afmoeAttentionShape{32, 4, 128}, 300, 0, 1},
		{afmoeAttentionShape{32, 4, 128}, 300, 0, 4},
		{afmoeAttentionShape{32, 4, 128}, 2100, 2048, 1},
		{afmoeAttentionShape{32, 4, 128}, 2100, 0, 1},
		{afmoeAttentionShape{32, 4, 128}, 2100, 2048, 4},
	} {
		name := fmt.Sprintf("heads%d_kv%d_dim%d_ctx%d_window%d_q%g", tt.s.Heads, tt.s.KVHeads, tt.s.HeadDim, tt.context, tt.window, tt.qScale)
		t.Run(name, func(t *testing.T) {
			s := tt.s
			maxPos := tt.context + 3
			pos := tt.context - 1
			width, stride := s.Heads*s.HeadDim, s.KVHeads*s.HeadDim
			// Normalized Q and K rows have unit RMS; qScale sharpens the softmax.
			qh := afmoeNativeRandom(r, width, tt.qScale)
			kh := afmoeNativeRandom(r, maxPos*stride, 1)
			vh := afmoeNativeRandom(r, maxPos*stride, 1)
			gh := afmoeNativeRandom(r, width, 2)
			q, keys, values := afmoeNativeUpload(t, dev, qh), afmoeNativeUpload(t, dev, kh), afmoeNativeUpload(t, dev, vh)
			gate := afmoeNativeUpload(t, dev, gh)
			posPtr := afmoeNativeUpload(t, dev, []int32{int32(pos)})
			sc := afmoeNativeDecodeScratch(t, dev, s, maxPos)
			oldOut, newOut := afmoeNativeUpload(t, dev, make([]float32, width)), afmoeNativeUpload(t, dev, make([]float32, width))
			oldGated, newGated := afmoeNativeUpload(t, dev, make([]float32, width)), afmoeNativeUpload(t, dev, make([]float32, width))
			oldRun := func(out cudamem.Slice[float32], gated bool) func() error {
				return func() error {
					if err := attn.emitDecodeAt(q, keys, values, out, posPtr, maxPos, s, tt.window, emit); err != nil {
						return err
					}
					if gated {
						return attn.emitGate(out, gate, emit)
					}
					return nil
				}
			}
			newRun := func(out cudamem.Slice[float32], g cudamem.Slice[float32]) func() error {
				return func() error {
					return m.emitAttentionAt(q, keys, values, out, g, posPtr, maxPos, s, tt.window, sc, emit)
				}
			}
			for _, f := range []func() error{oldRun(oldOut, false), oldRun(oldGated, true), newRun(newOut, cudamem.Slice[float32]{}), newRun(newGated, gate)} {
				if err := f(); err != nil {
					t.Fatal(err)
				}
			}
			afmoeNativeSync(t, dev)
			oldV, newV := afmoeNativeDownload(t, oldOut), afmoeNativeDownload(t, newOut)
			ref := afmoeAttentionReference(qh, kh, vh, s, pos, tt.window)
			var oldErr, newErr, maxDiff float64
			var diffs int
			for i := range oldV {
				if !afmoeFinite(newV[i]) || afmoeBF16(newV[i]) != newV[i] {
					t.Fatalf("split[%d] = %g is not finite BF16", i, newV[i])
				}
				d := math.Abs(float64(newV[i] - oldV[i]))
				if d > 0 {
					diffs++
				}
				maxDiff = max(maxDiff, d)
				if bound := 2*afmoeBF16ULP(oldV[i]) + 1.0/4096; d > bound {
					t.Errorf("split[%d] = %g, exact %g: differ by %g > %g", i, newV[i], oldV[i], d, bound)
				}
				oldErr = max(oldErr, math.Abs(float64(oldV[i])-ref[i]))
				newErr = max(newErr, math.Abs(float64(newV[i])-ref[i]))
			}
			if newErr > 1.25*oldErr+1.0/4096 {
				t.Errorf("split error %g against float64, exact kernel %g", newErr, oldErr)
			}
			// The fused gate is AfmoeAttentionGate applied to the split output.
			gated := make([]float32, width)
			for i, v := range newV {
				sig := afmoeBF16(float32(1 / (1 + math.Exp(-float64(gh[i])))))
				gated[i] = afmoeBF16(v * sig)
			}
			gotGated := afmoeNativeDownload(t, newGated)
			oldG := afmoeNativeDownload(t, oldGated)
			var gateDiff float64
			for i := range gotGated {
				gateDiff = max(gateDiff, math.Abs(float64(gotGated[i]-oldG[i])))
				if math.Abs(float64(gotGated[i]-gated[i])) > afmoeBF16ULP(gated[i])+1e-6 {
					t.Fatalf("gated split[%d] = %g, want %g", i, gotGated[i], gated[i])
				}
			}
			// Repeated launches give identical bits.
			again := afmoeNativeUpload(t, dev, make([]float32, width))
			if err := newRun(again, gate)(); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "repeat", afmoeNativeDownload(t, again), gotGated)
			t.Logf("%d/%d outputs differ, max %g (gated %g); max error vs float64: exact %g, split %g",
				diffs, width, maxDiff, gateDiff, oldErr, newErr)
			if s.Heads == 32 {
				t.Logf("attention+gate ctx %d window %d: old %v, split %v", tt.context, tt.window,
					afmoeNativeKernelTime(t, dev, 100, oldRun(oldGated, true)), afmoeNativeKernelTime(t, dev, 100, newRun(newGated, gate)))
			}
		})
	}
}

// afmoeNativeTinyWeights returns random weights for cfg.
func afmoeNativeTinyWeights(t *testing.T, dev *cuda.Device, cfg *afmoeConfig, r *rand.Rand) *afmoeWeights {
	t.Helper()
	weights := &afmoeWeights{Tensors: make(map[string]deviceWeight)}
	for _, spec := range cfg.tensors() {
		n := 1
		for _, d := range spec.Shape {
			n *= d
		}
		if len(spec.Shape) == 2 {
			weights.Tensors[spec.Name] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, n, 1/math.Sqrt(float64(spec.Shape[1]))))
			continue
		}
		v := afmoeNativeRandom(r, n, 0.01)
		if !strings.HasSuffix(spec.Name, "bias") {
			for i := range v {
				v[i] = afmoeBF16(1 + 10*v[i])
			}
		}
		weights.Tensors[spec.Name] = deviceWeight{buf: afmoeNativeUpload(t, dev, v), dtype: weightF32}
	}
	return weights
}

// TestAFMoENativeDecodeGraph runs a synthetic model for more steps than its
// sliding window in four ways, feeding every one the tokens the original
// kernels choose:
//
//   - old: forward without sampling (the original per-op kernels, eager),
//     then the original final norm, lm_head and argmax;
//   - exact graph: the captured decode graph with LLAMA_AFMOE_DECODE_EXACT
//     attention;
//   - split graph: the captured decode graph with split attention;
//   - split eager: the same decode step launched eagerly.
//
// The exact graph must equal old, and the split graph split eager, bit for
// bit in KV caches, logits and tokens. The split graph's logits must stay
// close to old.
func TestAFMoENativeDecodeGraph(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	cfg := afmoeNativeTinyConfig()
	r := rand.New(rand.NewPCG(10, 10))
	weights := afmoeNativeTinyWeights(t, dev, cfg, r)
	const context, steps = 16, 14
	newDecoder := func(exact bool) *afmoeDecoder {
		d, err := newAfmoeDecoder(dev, cfg, weights, context, false)
		if d != nil {
			t.Cleanup(func() {
				if err := d.Close(); err != nil {
					t.Error(err)
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}
		if exact {
			d.exactAttention = true
			if err := d.decodeExec.Destroy(); err != nil {
				t.Fatal(err)
			}
			d.decodeExec = nil
			if err := d.decodeGraph.Destroy(); err != nil {
				t.Fatal(err)
			}
			d.decodeGraph = nil
			if err := d.initDecodeGraph(); err != nil {
				t.Fatal(err)
			}
		}
		return d
	}
	old, exact, split, eager := newDecoder(false), newDecoder(true), newDecoder(false), newDecoder(false)
	eagerExec := eager.decodeExec
	t.Cleanup(func() { eager.decodeExec = eagerExec })

	h := cfg.HiddenSize
	oldStep := func(tok int32, pos int) int32 {
		t.Helper()
		if _, err := old.forward(tok, pos, false); err != nil {
			t.Fatal(err)
		}
		err := dev.WithContext(func() error {
			emit := func(l *cudalaunch.Launcher, args ...any) error { return l.Launch(args...) }
			if err := old.attn.emitHeadNorm(old.f32["x"], old.f32["final"], old.finalNorm, 1, h, cfg.RmsNormEps, emit); err != nil {
				return err
			}
			if err := old.core.emitLinear(old.lmHead, old.f32["final"], old.f32["logits"], cfg.VocabSize, h, true, emit); err != nil {
				return err
			}
			if err := old.core.emitArgmax(old.f32["logits"], old.token.Slice(0, 1), emit); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		})
		if err != nil {
			t.Fatal(err)
		}
		return afmoeNativeDownload(t, old.token)[0]
	}
	kv := cfg.NumKeyValueHeads * cfg.HeadDim()
	// kvState returns the written cache rows, 0 through pos.
	kvState := func(d *afmoeDecoder, pos int) []float32 {
		var out []float32
		for _, l := range d.layers {
			out = append(out, afmoeNativeDownload(t, l.keys)[:(pos+1)*kv]...)
			out = append(out, afmoeNativeDownload(t, l.values)[:(pos+1)*kv]...)
		}
		return out
	}
	tok := int32(r.IntN(cfg.VocabSize))
	var worst float64
	for pos := range steps {
		want := oldStep(tok, pos)
		got := map[string]int32{}
		for name, d := range map[string]*afmoeDecoder{"exact": exact, "split": split, "eager": eager} {
			if name == "eager" {
				d.decodeExec = nil
			}
			next, err := d.forward(tok, pos, true)
			if name == "eager" {
				d.decodeExec = eagerExec
			}
			if err != nil {
				t.Fatalf("pos %d %s: %v", pos, name, err)
			}
			got[name] = next
		}
		if got["exact"] != want {
			t.Fatalf("pos %d: exact graph token %d, old %d", pos, got["exact"], want)
		}
		if got["split"] != got["eager"] {
			t.Fatalf("pos %d: split graph token %d, eager %d", pos, got["split"], got["eager"])
		}
		oldLogits := afmoeNativeDownload(t, old.f32["logits"])
		afmoeNativeSameBits(t, fmt.Sprintf("pos %d exact logits", pos), afmoeNativeDownload(t, exact.f32["logits"]), oldLogits)
		afmoeNativeSameBits(t, fmt.Sprintf("pos %d exact KV", pos), kvState(exact, pos), kvState(old, pos))
		splitLogits := afmoeNativeDownload(t, split.f32["logits"])
		afmoeNativeSameBits(t, fmt.Sprintf("pos %d eager logits", pos), afmoeNativeDownload(t, eager.f32["logits"]), splitLogits)
		afmoeNativeSameBits(t, fmt.Sprintf("pos %d eager KV", pos), kvState(eager, pos), kvState(split, pos))
		var scale, diff float64
		for i := range oldLogits {
			scale = max(scale, math.Abs(float64(oldLogits[i])))
			diff = max(diff, math.Abs(float64(splitLogits[i]-oldLogits[i])))
		}
		worst = max(worst, diff/scale)
		if diff > 0.05*scale {
			t.Errorf("pos %d: split logits differ from old by %g (max |logit| %g)", pos, diff, scale)
		}
		if got["split"] != want {
			t.Logf("pos %d: split token %d, old %d (logits %g, %g)", pos, got["split"], want, splitLogits[got["split"]], oldLogits[want])
		}
		tok = want
	}
	t.Logf("%d steps: largest split-vs-old logit difference %.3g of max |logit|", steps, worst)
}

func TestAFMoEBatchedPagedDecodeScratchLayout(t *testing.T) {
	const ctx = 2048
	total := afmoeDecodeScratchInts(ctx)
	var next driver.DevicePtr = 4096
	dev := &cuda.Device{}
	sc := afmoeDecodeScratch{
		ints: afmoeDevSlice[int32](t, dev, &next, total),
	}
	regions := []struct {
		name string
		s    cudamem.Slice[int32]
	}{
		{"argmaxPartial", sc.argmaxPartial()},
		{"argmaxCounter", sc.argmaxCounter()},
		{"batchedArgmaxPartial", sc.batchedArgmaxPartial(afmoeMaxPagedBatch)},
		{"batchedArgmaxCounter", sc.batchedArgmaxCounter(afmoeMaxPagedBatch)},
		{"pagedTokensIn", sc.pagedTokensIn(afmoeMaxPagedBatch)},
		{"pagedTokensOut", sc.pagedTokensOut(afmoeMaxPagedBatch)},
		{"pagedSeqLens", sc.pagedSeqLens(afmoeMaxPagedBatch)},
		{"pagedBlockTable", sc.pagedBlockTable(afmoeMaxPagedBatch * 128)},
	}
	for i, a := range regions {
		if a.s.Ptr() == 0 || a.s.Len() <= 0 {
			t.Fatalf("region %s empty", a.name)
		}
		for _, b := range regions[i+1:] {
			if afmoeCoreOverlap(a.s.Ptr(), a.s.Len()*4, b.s.Ptr(), b.s.Len()*4) {
				t.Fatalf("regions %s and %s overlap", a.name, b.name)
			}
		}
	}
}

func TestAFMoEBatchedPagedDecodeParityAndBuckets(t *testing.T) {
	dev := newAFMoENativeDevice(t)

	t.Run("synthetic_parity_and_mutation", func(t *testing.T) {
		cfg := afmoeNativeTinyConfig()
		cfg.MaxSeqLen = 256
		r := rand.New(rand.NewPCG(42, 42))
		weights := afmoeNativeTinyWeights(t, dev, cfg, r)
		const (
			contextLen      = 128
			blockSize       = 4
			maxBlocksPerSeq = 8
			decodeSteps     = 4
		)
		newDec := func() *afmoeDecoder {
			d, err := newAfmoeDecoder(dev, cfg, weights, contextLen, false)
			if d != nil {
				t.Cleanup(func() {
					if err := d.Close(); err != nil {
						t.Error(err)
					}
				})
			}
			if err != nil {
				t.Fatal(err)
			}
			return d
		}
		dPaged := newDec()
		sess, err := newAfmoePagedBatchDecodeSession(dPaged, blockSize, maxBlocksPerSeq, []int{1, 2, 4})
		if sess != nil {
			t.Cleanup(func() {
				if err := sess.Close(); err != nil {
					t.Error(err)
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}

		// 4 sequences of mixed prompt lengths spanning 2 to 5 physical blocks.
		prompts := [][]int32{
			{3, 7, 11, 15, 19},
			{2, 5, 8, 12, 16, 20, 24, 28, 31},
			{1, 4, 6, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45},
			{5, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70},
		}
		seqIDs := []string{"s0", "s1", "s2", "s3"}

		// 1. Run each sequence individually at B=1 via afmoePagedBatchDecodeSession.
		wantB1 := make([][]int32, len(prompts))
		for b, p := range prompts {
			first, err := sess.PrefillSequences([]string{seqIDs[b]}, [][]int32{p})
			if err != nil {
				t.Fatalf("B=1 prefill seq %d: %v", b, err)
			}
			traj := make([]int32, 0, decodeSteps+1)
			traj = append(traj, first[0])
			cur := first[0]
			for step := 0; step < decodeSteps; step++ {
				next, err := sess.DecodeStep([]string{seqIDs[b]}, []int32{cur}, true)
				if err != nil {
					t.Fatalf("B=1 decode seq %d step %d: %v", b, step, err)
				}
				traj = append(traj, next[0])
				cur = next[0]
			}
			wantB1[b] = traj
		}

		// 2. Run all 4 sequences simultaneously at B=4 via AfmoeModelBatchEngine serving path.
		eng := NewAfmoeModelBatchEngine(16, cfg.VocabSize, cfg.HiddenSize)
		eng.AttachPagedSession(sess)
		items := make([]AfmoePrefillBatchItem, len(prompts))
		for b, p := range prompts {
			pInt := make([]int, len(p))
			for j, tok := range p {
				pInt[j] = int(tok)
			}
			items[b] = AfmoePrefillBatchItem{SeqID: seqIDs[b], PromptTokens: pInt}
		}
		states, firstBatch, err := eng.BatchPrefill(context.Background(), items)
		if err != nil {
			t.Fatalf("B=4 BatchPrefill: %v", err)
		}
		gotB4 := make([][]int32, len(prompts))
		curToks := make([]int, len(prompts))
		for b, tok := range firstBatch {
			gotB4[b] = append(gotB4[b], int32(tok))
			curToks[b] = tok
		}
		for step := 0; step < decodeSteps; step++ {
			nextBatch, err := eng.BatchDecodeStep(context.Background(), states, curToks)
			if err != nil {
				t.Fatalf("B=4 BatchDecodeStep %d: %v", step, err)
			}
			for b, tok := range nextBatch {
				gotB4[b] = append(gotB4[b], int32(tok))
				curToks[b] = tok
			}
		}
		for b := range prompts {
			if !slices.Equal(gotB4[b], wantB1[b]) {
				t.Fatalf("seq %d (promptLen=%d): B=4 trajectory %v != B=1 trajectory %v", b, len(prompts[b]), gotB4[b], wantB1[b])
			}
		}
		t.Logf("[Synthetic 2-layer B=4 vs B=1 Parity] PASS: trajectories=%v", gotB4)

		// 3. Must-fail mutation control: wrong block_table_stride (maxBlocksPerSeq + 1).
		firstMut, err := sess.PrefillSequences(seqIDs, prompts)
		if err != nil {
			t.Fatalf("mutation prefill: %v", err)
		}
		_, err = sess.DecodeStepWithStride(seqIDs, firstMut, maxBlocksPerSeq+1, false)
		if err != nil {
			t.Fatalf("mutation decode step: %v", err)
		}
		mutLogits := slices.Clone(afmoeNativeDownload(t, dPaged.f32["paged_logits"].Slice(0, len(prompts)*cfg.VocabSize)))

		firstGood, err := sess.PrefillSequences(seqIDs, prompts)
		if err != nil {
			t.Fatalf("control prefill: %v", err)
		}
		_, err = sess.DecodeStepWithStride(seqIDs, firstGood, maxBlocksPerSeq, false)
		if err != nil {
			t.Fatalf("control decode step: %v", err)
		}
		goodLogits := slices.Clone(afmoeNativeDownload(t, dPaged.f32["paged_logits"].Slice(0, len(prompts)*cfg.VocabSize)))
		mismatches := 0
		for i := range goodLogits {
			if mutLogits[i] != goodLogits[i] {
				mismatches++
			}
		}
		if mismatches == 0 {
			t.Fatalf("expected wrong block_table_stride (%d vs %d) to corrupt logits, got 0 mismatches", maxBlocksPerSeq+1, maxBlocksPerSeq)
		}
		t.Logf("[Synthetic Mutation Control] PASS: wrong block_table_stride=%d produced %d/%d mismatched logits",
			maxBlocksPerSeq+1, mismatches, len(goodLogits))
	})

	t.Run("trinity_mini_32layer_e2e_buckets", func(t *testing.T) {
		modelDir := os.Getenv("LLAMA_AFMOE_MODEL_DIR")
		if modelDir == "" {
			home, _ := os.UserHomeDir()
			modelDir = filepath.Join(home, ".cache/huggingface/hub/models--arcee-ai--Trinity-Mini/snapshots/cdb81e8130815fec299cccc8f8700004b8366e1e")
		}
		if _, err := os.Stat(modelDir); err != nil {
			t.Skipf("Trinity-Mini checkpoint not present at %s: %v", modelDir, err)
		}
		ck, cfg, err := openAfmoeCheckpoint(modelDir)
		if ck != nil {
			t.Cleanup(func() {
				if err := ck.Close(); err != nil {
					t.Error(err)
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}
		weights, err := streamAfmoeWeights(dev, ck, cfg)
		if weights != nil {
			t.Cleanup(func() {
				if err := weights.Free(); err != nil {
					t.Error(err)
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}
		const (
			contextLen           = 6144
			blockSize            = 16
			maxBlocksPerSeq      = 8
			decodeSteps          = 63  // 1 prefill greedy token + 63 decode steps = 64 greedy tokens
			afmoeOracleTieMargin = 0.1 // top-two float32 logit margin rule for genuine 32-layer BF16 rounding ties
		)
		dec, err := newAfmoeDecoder(dev, cfg, weights, contextLen, true)
		if dec != nil {
			t.Cleanup(func() {
				if err := dec.Close(); err != nil {
					t.Error(err)
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}
		sess, err := newAfmoePagedBatchDecodeSession(dec, blockSize, maxBlocksPerSeq, afmoePagedBuckets)
		if sess != nil {
			t.Cleanup(func() {
				if sess != nil {
					if err := sess.Close(); err != nil {
						t.Error(err)
					}
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}

		// 1. Real English prompts tokenized with arcee-ai/Trinity-Mini AutoTokenizer
		// (vocab_size=200000, bos_token_id=0, snapshot cdb81e8130815fec299cccc8f8700004b8366e1e)
		// and independent greedy oracle from HuggingFace transformers 5.17.0 / torch 2.14.0+cu130
		// (AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, attn_implementation="eager"),
		// do_sample=False, max_new_tokens=64).
		promptTexts := []string{
			"The capital of France is Paris, and the capital of Japan is",
			"The sequence of positive integers from one to twenty is: one, two, three, four,",
			"The planets of the Solar System in order from the Sun are Mercury, Venus, Earth, Mars,",
			"The Go programming language was designed at Google by Robert Griesemer, Rob Pike, and",
		}
		prompts := [][]int32{
			{0, 581, 4533, 323, 6364, 351, 8849, 43, 326, 296, 4533, 323, 4060, 351},
			{0, 581, 5552, 323, 2747, 12014, 488, 653, 325, 10809, 351, 57, 653, 43, 953, 43, 1629, 43, 2310, 43},
			{0, 581, 11698, 323, 296, 15279, 2346, 320, 1988, 488, 296, 6150, 429, 24319, 43, 21459, 43, 3386, 43, 9578, 43},
			{0, 581, 3411, 8659, 2135, 493, 3534, 475, 5195, 479, 8434, 509, 1851, 71222, 43, 6111, 66754, 43, 326},
		}
		hfOracle64 := [][]int32{
			{20355, 45, 405, 4533, 323, 296, 2717, 2973, 351, 6923, 43, 453, 3074, 45, 405, 4533, 323, 296, 2717, 10793, 351, 4898, 45, 405, 4533, 323, 5708, 351, 53728, 45, 405, 4533, 323, 5719, 351, 39832, 45, 405, 4533, 323, 11499, 351, 51372, 123905, 45, 405, 4533, 323, 9591, 351, 9591, 4705, 45, 405, 4533, 323, 6774, 351, 16036, 45, 405, 4533, 323, 9206},
			{3283, 43, 3749, 43, 6877, 43, 6383, 43, 10169, 43, 4596, 43, 28846, 43, 16950, 43, 35975, 43, 38728, 43, 23248, 43, 36444, 43, 50408, 43, 39554, 43, 59404, 43, 10809, 373, 1634, 1007, 296, 1749, 323, 296, 969, 10809, 2747, 12014, 43, 451, 474, 854, 296, 5473, 364, 296, 1749, 323, 315, 17751, 3138, 57, 371, 399, 340, 46, 49, 616, 387, 96},
			{19273, 43, 24273, 43, 37933, 43, 326, 32279, 45, 405, 2310, 6954, 11698, 429, 25804, 11698, 43, 1167, 5744, 4835, 326, 6254, 45, 405, 2310, 11317, 11698, 429, 10172, 11698, 43, 1167, 21285, 618, 8767, 800, 296, 4115, 138339, 45, 405, 953, 5481, 43, 19273, 326, 24273, 43, 429, 3842, 24469, 43, 1167, 10779, 9204, 323, 10643, 326, 36152, 45, 405, 953, 59686, 11698},
			{11737, 16976, 45, 671, 351, 290, 102803, 37295, 43, 20993, 2135, 388, 24316, 4565, 326, 3990, 3169, 3450, 45, 3411, 351, 2051, 364, 692, 13014, 43, 5431, 43, 326, 71562, 1372, 373, 581, 3411, 2135, 651, 290, 2225, 1718, 325, 1858, 17791, 8659, 43, 1194, 22748, 326, 32159, 3116, 323, 22997, 45, 671, 772, 651, 4569, 3008, 1372, 364, 71562, 388, 36505, 53790, 326},
		}
		// hfOracleTop2Margin records the independent HF transformers oracle's
		// unrounded float32 lm_head top-2 logit margin at any position where the
		// 32-layer BF16 decode path hits a 1-ULP BF16 boundary tie:
		//   - seq=3 pos=45 (after token 1194): HF transformers on CUDA (dtype=torch.bfloat16,
		//     attn_implementation="eager") produces BF16 logits 22.5 for both token 7680
		//     and token 22748 (0.0 BF16 margin; 1 BF16 ULP at |x|=22.5 is 0.125), and its
		//     unrounded float32 lm_head dot products are 22.489679 (token 22748) vs
		//     22.460060 (token 7680), so float32_margin = 0.029619 < 0.10.
		hfOracleTop2Margin := map[[2]int]float32{
			{3, 45}: 0.029619,
		}
		seqIDs := []string{"mini-0", "mini-1", "mini-2", "mini-3"}

		eng := NewAfmoeModelBatchEngine(32, cfg.VocabSize, cfg.HiddenSize)
		eng.AttachPagedSession(sess)

		top2StatsAtStep0 := func() (top1ID, top2ID int, top1Val, top2Val, margin float32) {
			if err := dec.dev.WithContext(func() error {
				emit := func(l *cudalaunch.Launcher, args ...any) error { return l.Launch(args...) }
				if err := dec.core.emitLinearTokens(dec.lmHead, dec.f32["tokens_norm"].Slice(0, cfg.HiddenSize), dec.f32["paged_logits"].Slice(0, cfg.VocabSize), cfg.VocabSize, cfg.HiddenSize, 1, false, emit); err != nil {
					return err
				}
				return driver.CtxSynchronize()
			}); err != nil {
				t.Fatalf("unrounded float32 lm_head: %v", err)
			}
			logits := afmoeNativeDownload(t, dec.f32["paged_logits"].Slice(0, cfg.VocabSize))
			top1Val = float32(math.Inf(-1))
			top2Val = float32(math.Inf(-1))
			top1ID, top2ID = -1, -1
			for id, v := range logits {
				if v > top1Val {
					top2Val, top2ID = top1Val, top1ID
					top1Val, top1ID = v, id
				} else if v > top2Val {
					top2Val, top2ID = v, id
				}
			}
			return top1ID, top2ID, top1Val, top2Val, top1Val - top2Val
		}

		wantB1 := make([][]int32, len(prompts))
		for b, p := range prompts {
			pInt := make([]int, len(p))
			for j, tok := range p {
				pInt[j] = int(tok)
			}
			st, first, err := eng.BatchPrefill(context.Background(), []AfmoePrefillBatchItem{{SeqID: seqIDs[b], PromptTokens: pInt}})
			if err != nil {
				t.Fatalf("Trinity-Mini B=1 prefill seq %d: %v", b, err)
			}
			traj := []int32{int32(first[0])}
			top1IDs := make([]int, 0, decodeSteps+1)
			top2IDs := make([]int, 0, decodeSteps+1)
			top1Vals := make([]float32, 0, decodeSteps+1)
			top2Vals := make([]float32, 0, decodeSteps+1)
			margins := make([]float32, 0, decodeSteps+1)
			{
				t1i, t2i, t1v, t2v, m := top2StatsAtStep0()
				top1IDs = append(top1IDs, t1i)
				top2IDs = append(top2IDs, t2i)
				top1Vals = append(top1Vals, t1v)
				top2Vals = append(top2Vals, t2v)
				margins = append(margins, m)
			}
			cur := first[0]
			for step := 0; step < decodeSteps; step++ {
				next, err := eng.BatchDecodeStep(context.Background(), st, []int{cur})
				if err != nil {
					t.Fatalf("Trinity-Mini B=1 decode seq %d step %d: %v", b, step, err)
				}
				t1i, t2i, t1v, t2v, m := top2StatsAtStep0()
				top1IDs = append(top1IDs, t1i)
				top2IDs = append(top2IDs, t2i)
				top1Vals = append(top1Vals, t1v)
				top2Vals = append(top2Vals, t2v)
				margins = append(margins, m)
				traj = append(traj, int32(next[0]))
				cur = next[0]
			}
			wantB1[b] = traj

			// Compare B=1 greedy trajectory against independent HF transformers oracle using the 0.1 float32 margin rule.
			matchPrefix := 0
			for matchPrefix < len(traj) && matchPrefix < len(hfOracle64[b]) && traj[matchPrefix] == hfOracle64[b][matchPrefix] {
				matchPrefix++
			}
			if matchPrefix == len(traj) {
				t.Logf("[Trinity-Mini HF Transformers Independent Oracle] seq=%d prompt=%q promptLen=%d exactMatch=%d/%d tokens\n  ours_64=%v\n  hf_64  =%v",
					b, promptTexts[b], len(p), matchPrefix, len(traj), traj, hfOracle64[b])
			} else {
				d := matchPrefix
				ourMargin := margins[d]
				refMargin := ourMargin
				if rm, ok := hfOracleTop2Margin[[2]int{b, d}]; ok {
					refMargin = rm
				}
				hfTok := int(hfOracle64[b][d])
				t.Logf("[Trinity-Mini HF Transformers Independent Oracle] seq=%d prompt=%q promptLen=%d exactPrefixMatch=%d/%d tokens; first divergence at pos=%d: ours=%d (logit=%.6f) vs hf=%d (our_top2=%d logit=%.6f, our_f32_margin=%.6f) hf_float32_margin=%.6f (< %.2f tie threshold)\n  ours_64=%v\n  hf_64  =%v",
					b, promptTexts[b], len(p), matchPrefix, len(traj), d, traj[d], top1Vals[d], hfTok, top2IDs[d], top2Vals[d], ourMargin, refMargin, afmoeOracleTieMargin, traj, hfOracle64[b])
				if refMargin >= afmoeOracleTieMargin || (hfTok != top1IDs[d] && hfTok != top2IDs[d]) {
					t.Fatalf("Trinity-Mini seq %d: greedy output diverged from HF transformers oracle at pos=%d (ours=%d vs hf=%d) with reference float32 top-2 logit margin %.6f >= %.2f (our_top1=%d:%.6f, our_top2=%d:%.6f)",
						b, d, traj[d], hfTok, refMargin, afmoeOracleTieMargin, top1IDs[d], top1Vals[d], top2IDs[d], top2Vals[d])
				}
			}
		}

		// 1b. B=4 Batched Paged Decode Parity over 64 greedy tokens against B=1.
		itemsB4 := make([]AfmoePrefillBatchItem, len(prompts))
		for b, p := range prompts {
			pInt := make([]int, len(p))
			for j, tok := range p {
				pInt[j] = int(tok)
			}
			itemsB4[b] = AfmoePrefillBatchItem{SeqID: seqIDs[b], PromptTokens: pInt}
		}
		statesB4, firstB4, err := eng.BatchPrefill(context.Background(), itemsB4)
		if err != nil {
			t.Fatalf("Trinity-Mini B=4 BatchPrefill: %v", err)
		}
		gotB4 := make([][]int32, len(prompts))
		curToksB4 := make([]int, len(prompts))
		for b, tok := range firstB4 {
			gotB4[b] = []int32{int32(tok)}
			curToksB4[b] = tok
		}
		for step := 0; step < decodeSteps; step++ {
			nextB4, err := eng.BatchDecodeStep(context.Background(), statesB4, curToksB4)
			if err != nil {
				t.Fatalf("Trinity-Mini B=4 BatchDecodeStep %d: %v", step, err)
			}
			for b, tok := range nextB4 {
				gotB4[b] = append(gotB4[b], int32(tok))
				curToksB4[b] = tok
			}
		}
		for b := range prompts {
			if !slices.Equal(gotB4[b], wantB1[b]) {
				t.Fatalf("Trinity-Mini seq %d (len=%d): B=4 64-token greedy trajectory %v != B=1 %v", b, len(prompts[b]), gotB4[b], wantB1[b])
			}
			t.Logf("[Trinity-Mini 32-Layer B=4 vs B=1 64-Token Greedy Parity] seq=%d promptLen=%d genLen=%d (EXACT MATCH)",
				b, len(prompts[b]), len(gotB4[b]))
		}

		// 1c. B=32 Batched Paged Decode Parity over 64 greedy tokens against B=1 and HF Oracle.
		const batch32 = 32
		itemsB32 := make([]AfmoePrefillBatchItem, batch32)
		for b := 0; b < batch32; b++ {
			p := prompts[b%len(prompts)]
			pInt := make([]int, len(p))
			for j, tok := range p {
				pInt[j] = int(tok)
			}
			itemsB32[b] = AfmoePrefillBatchItem{
				SeqID:        fmt.Sprintf("mini-b32-%02d", b),
				PromptTokens: pInt,
			}
		}
		statesB32, firstB32, err := eng.BatchPrefill(context.Background(), itemsB32)
		if err != nil {
			t.Fatalf("Trinity-Mini B=32 BatchPrefill: %v", err)
		}
		gotB32 := make([][]int32, batch32)
		curToksB32 := make([]int, batch32)
		for b, tok := range firstB32 {
			gotB32[b] = []int32{int32(tok)}
			curToksB32[b] = tok
		}
		for step := 0; step < decodeSteps; step++ {
			nextB32, err := eng.BatchDecodeStep(context.Background(), statesB32, curToksB32)
			if err != nil {
				t.Fatalf("Trinity-Mini B=32 BatchDecodeStep %d: %v", step, err)
			}
			for b, tok := range nextB32 {
				gotB32[b] = append(gotB32[b], int32(tok))
				curToksB32[b] = tok
			}
		}
		for b := 0; b < batch32; b++ {
			refIdx := b % len(prompts)
			if !slices.Equal(gotB32[b], wantB1[refIdx]) {
				t.Fatalf("Trinity-Mini B=32 slot %d (prompt %d, len=%d): 64-token greedy trajectory %v != B=1 %v",
					b, refIdx, len(prompts[refIdx]), gotB32[b], wantB1[refIdx])
			}
		}
		t.Logf("[Trinity-Mini 32-Layer B=32 vs B=1 64-Token Greedy Parity] all %d sequences matched B=1 and HF oracle over %d greedy tokens (EXACT MATCH)",
			batch32, decodeSteps+1)

		// Switch decoder to tensor-core MMA mode (exactPrefill=false) for the
		// throughput scaling benchmark across B in {1, 2, 4, 8, 16, 32}.
		if err := sess.Close(); err != nil {
			t.Fatal(err)
		}
		sess = nil
		dec.exactPrefill = false
		sess, err = newAfmoePagedBatchDecodeSession(dec, blockSize, maxBlocksPerSeq, afmoePagedBuckets)
		if err != nil {
			t.Fatal(err)
		}

		// 2. End-to-end 32-layer Trinity-Mini decode tok/s across B in {1, 2, 4, 8, 16, 32}
		// under counterbalanced ABBA pass ordering across buckets and modes, plus B=1 roofline analysis.
		const (
			abbaPassRounds = 2 // 2 rounds x 4 passes (A, B, B, A) = 8 trials per bucket
			iters          = 8 // 8 decode steps per trial
		)
		eagerSamplesByB := make(map[int][]time.Duration, len(afmoePagedBuckets))
		graphSamplesByB := make(map[int][]time.Duration, len(afmoePagedBuckets))

		runBucketTrial := func(B int, graphFirst bool) error {
			if err := sess.clearAllSequences(); err != nil {
				return err
			}
			bSeqIDs := make([]string, B)
			bTokens := make([]int32, B)
			for b := 0; b < B; b++ {
				id := fmt.Sprintf("bench-b%d-s%d", B, b)
				bSeqIDs[b] = id
				seqLen := 33 + ((b * 11) % 32) // mixed lengths in [33, 64] (3..4 blocks of 16)
				if err := sess.cache.AllocSequence(sess.seqHandle(id), seqLen); err != nil {
					return err
				}
				sess.seqLengths[id] = seqLen
				bTokens[b] = prompts[b%len(prompts)][len(prompts[b%len(prompts)])-1]
			}
			bt, seqLens, err := sess.exportTables(bSeqIDs, maxBlocksPerSeq)
			if err != nil {
				return err
			}
			exec := sess.execs[B]

			if len(graphSamplesByB[B]) == 0 {
				eagerOut, err := dec.stepPagedDecode(bTokens, seqLens, bt, B, blockSize, maxBlocksPerSeq, nil)
				if err != nil {
					return fmt.Errorf("B=%d eager warmup: %w", B, err)
				}
				graphOut, err := dec.stepPagedDecode(bTokens, seqLens, bt, B, blockSize, maxBlocksPerSeq, exec)
				if err != nil {
					return fmt.Errorf("B=%d graph warmup: %w", B, err)
				}
				if !slices.Equal(eagerOut, graphOut) {
					return fmt.Errorf("B=%d: graph sampled tokens %v != eager %v", B, graphOut, eagerOut)
				}
			}

			return dev.WithContext(func() error {
				if err := dec.decScratch.pagedTokensIn(B).CopyFromHost(bTokens); err != nil {
					return err
				}
				if err := dec.decScratch.pagedSeqLens(B).CopyFromHost(seqLens); err != nil {
					return err
				}
				if err := dec.decScratch.pagedBlockTable(B * maxBlocksPerSeq).CopyFromHost(bt); err != nil {
					return err
				}
				emit := func(l *cudalaunch.Launcher, args ...any) error { return l.Launch(args...) }
				runEager := func() (time.Duration, error) {
					if err := driver.CtxSynchronize(); err != nil {
						return 0, err
					}
					t0 := time.Now()
					for range iters {
						if err := dec.emitBatchedPagedDecodeStep(B, blockSize, maxBlocksPerSeq, emit); err != nil {
							return 0, err
						}
					}
					if err := driver.CtxSynchronize(); err != nil {
						return 0, err
					}
					return time.Since(t0) / time.Duration(iters), nil
				}
				runGraph := func() (time.Duration, error) {
					if err := driver.CtxSynchronize(); err != nil {
						return 0, err
					}
					t0 := time.Now()
					for range iters {
						if err := exec.Launch(nil); err != nil {
							return 0, err
						}
					}
					if err := driver.CtxSynchronize(); err != nil {
						return 0, err
					}
					return time.Since(t0) / time.Duration(iters), nil
				}
				if graphFirst {
					dG, err := runGraph()
					if err != nil {
						return err
					}
					dE, err := runEager()
					if err != nil {
						return err
					}
					graphSamplesByB[B] = append(graphSamplesByB[B], dG)
					eagerSamplesByB[B] = append(eagerSamplesByB[B], dE)
				} else {
					dE, err := runEager()
					if err != nil {
						return err
					}
					dG, err := runGraph()
					if err != nil {
						return err
					}
					eagerSamplesByB[B] = append(eagerSamplesByB[B], dE)
					graphSamplesByB[B] = append(graphSamplesByB[B], dG)
				}
				return nil
			})
		}

		descBuckets := make([]int, len(afmoePagedBuckets))
		for i, b := range afmoePagedBuckets {
			descBuckets[len(afmoePagedBuckets)-1-i] = b
		}
		abbaSchedule := []struct {
			name       string
			order      []int
			graphFirst bool
		}{
			{name: "A(asc,E->G)", order: afmoePagedBuckets, graphFirst: false},
			{name: "B(desc,G->E)", order: descBuckets, graphFirst: true},
			{name: "B(desc,G->E)", order: descBuckets, graphFirst: true},
			{name: "A(asc,E->G)", order: afmoePagedBuckets, graphFirst: false},
		}
		for round := 0; round < abbaPassRounds; round++ {
			for _, pass := range abbaSchedule {
				for _, B := range pass.order {
					if err := runBucketTrial(B, pass.graphFirst); err != nil {
						t.Fatalf("round=%d pass=%s B=%d benchmark: %v", round, pass.name, B, err)
					}
				}
			}
		}

		t.Logf("[Trinity-Mini 32-Layer Batched Paged Decode Scaling Curve] N=%d trials/bucket x %d steps/trial, ABBA schedule=[A(1..32,E->G), B(32..1,G->E), B(32..1,G->E), A(1..32,E->G)] x %d rounds:",
			len(graphSamplesByB[1]), iters, abbaPassRounds)
		t.Logf("%-4s | %-6s | %-14s | %-21s | %-14s | %-21s | %-15s | %-15s | %-10s",
			"B", "N", "Graph Med (ms)", "Graph Min-Max (ms)", "Eager Med (ms)", "Eager Min-Max (ms)", "Graph tok/s", "Eager tok/s", "Scale vs B1")

		var b1GraphTokPerSec, b1GraphMedMS float64
		for _, B := range afmoePagedBuckets {
			eMin, eMed, _, eMax, _ := afmoeDurationSeriesStats(eagerSamplesByB[B])
			gMin, gMed, _, gMax, _ := afmoeDurationSeriesStats(graphSamplesByB[B])
			gMedMS := float64(gMed.Nanoseconds()) / 1e6
			gMinMS := float64(gMin.Nanoseconds()) / 1e6
			gMaxMS := float64(gMax.Nanoseconds()) / 1e6
			eMedMS := float64(eMed.Nanoseconds()) / 1e6
			eMinMS := float64(eMin.Nanoseconds()) / 1e6
			eMaxMS := float64(eMax.Nanoseconds()) / 1e6
			eagerTokPerSec := float64(B) / eMed.Seconds()
			graphTokPerSec := float64(B) / gMed.Seconds()
			if B == 1 {
				b1GraphTokPerSec = graphTokPerSec
				b1GraphMedMS = gMedMS
			}
			scalingVsB1 := graphTokPerSec / max(b1GraphTokPerSec, 1e-9)
			t.Logf("%-4d | %-6d | %14.2f | %9.2f - %-9.2f | %14.2f | %9.2f - %-9.2f | %15.2f | %15.2f | %9.2fx",
				B, len(graphSamplesByB[B]), gMedMS, gMinMS, gMaxMS, eMedMS, eMinMS, eMaxMS, graphTokPerSec, eagerTokPerSec, scalingVsB1)
		}

		// B=1 Roofline Analysis via cudaroofline.LookupDeviceCeiling("NVIDIA GB10", cudaroofline.DeviceResident):
		// Active weights per token on 32-layer Trinity-Mini (BF16 = 2 bytes/param):
		//   - Embed + LMHead: 200192 * 2048 * 2 = 0.820 GB
		//   - 32 Attention layers (WQ, WK, WV, WGate, WO): 32 * (4096+512+512+4096+4096) * 2048 * 2 = 1.720 GB
		//   - 2 Dense MLP layers (gate, up, down): 2 * 3 * 6144 * 2048 * 2 = 0.151 GB
		//   - 30 MoE layers (router + 1 shared + 8 routed experts of [1536, 2048]):
		//     30 * (128*2048 + 9 * 3 * 1536 * 2048) * 2 = 3.415 GB
		//   Total active weight bytes per token at B=1 = 6.106 GB (~6.11 GB decimal, 5.69 GiB binary).
		const activeWeightBytesB1 = 6_106_000_000
		ceiling, err := cudaroofline.LookupDeviceCeiling("NVIDIA GB10", cudaroofline.DeviceResident)
		if err != nil {
			t.Fatalf("missing cudaroofline ceiling for NVIDIA GB10 DeviceResident: %v", err)
		}
		if ceiling.MemoryProvenance != cudaroofline.Measured {
			t.Fatalf("cudaroofline ceiling MemoryProvenance = %s, want %s", ceiling.MemoryProvenance, cudaroofline.Measured)
		}
		rooflineModel := cudaroofline.NewModelWithCeiling(ceiling)
		b1ColdCheck, err := rooflineModel.CheckColdBenchmark(cudaroofline.ColdCheckInput{
			Name:               "trinity_mini_b1_decode_step",
			BytesPerIter:       activeWeightBytesB1,
			DistinctBuffers:    32, // 32 distinct transformer layers streamed per decode step
			WorkingSetBytes:    activeWeightBytesB1,
			MinWorkingSetBytes: cudaroofline.DefaultMinWorkingSetBytes,
			DurationPerIterNs:  b1GraphMedMS * 1e6,
		})
		if err != nil {
			t.Fatalf("B=1 CheckColdBenchmark: %v", err)
		}
		b1FloorMS := (float64(activeWeightBytesB1) / (ceiling.PeakMemoryGBps * 1e9)) * 1e3
		pctRoofline := b1ColdCheck.BandwidthFraction * 100.0
		t.Logf("[Trinity-Mini B=1 cudaroofline Analysis] active_weights=6.11 GB/token, cudaroofline_ceiling=%.1f GB/s (%s), cudaroofline_floor=%.2f ms, B=1 graph_med=%.2f ms (%.2f tok/s), achieved_weight_bw=%.1f GB/s (%.1f%% of cudaroofline ceiling; %s)",
			ceiling.PeakMemoryGBps, ceiling.MemoryProvenance, b1FloorMS, b1GraphMedMS, b1GraphTokPerSec, b1ColdCheck.AchievedGBps, pctRoofline, b1ColdCheck.Format)
	})
}
