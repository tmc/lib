package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

// TestAFMoENativeAttentionPrefill compares the tensor-core prompt attention
// with AfmoeAttentionTokens and AfmoeAttentionGate at Trinity-Mini's shape
// (32 query heads, 4 KV heads, head_dim 128) for 1, 17, 128 and 300
// positions on sliding (window 2048) and full layers, for tiles past
// position 0 and the sliding window, and at other GQA groups.
//
// Bound: the kernels round scores, probabilities and outputs to BF16 at the
// same points and differ only in FP32 summation order (of Q*K, the softmax
// denominator and P*V). An output can therefore differ by its final
// rounding plus the effect of a score or probability whose BF16 rounding
// flips. Flips are rare (a denominator that differs in its last FP32 bit
// flips a probability's rounding about once in 2^-24/2^-9 = 3e-5), but one
// flip of a large probability moves every output of its row by up to
// ulp(p)*|v|, many output ulps when the output is small. Each output may
// differ from the old kernel's by two BF16 ulps plus 2^-12 plus the largest
// effect of one flip in its row: over keys t, (ulp(p_t) + 2*p_t*ulp(s_t))
// times (|v_t| + |out|), with p_t and s_t the float64 probability and score.
// The largest error against a float64 reference must be no more than 1.25
// times the old kernel's plus 2^-12. The gated output must be
// AfmoeAttentionGate applied to the new ungated output, bit for bit.
func TestAFMoENativeAttentionPrefill(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeAttention(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(15, 15))
	mini := afmoeAttentionShape{32, 4, 128}
	for _, tt := range []struct {
		s                   afmoeAttentionShape
		pos, tokens, window int
	}{
		{mini, 0, 1, 2048}, {mini, 0, 1, 0},
		{mini, 0, 17, 2048}, {mini, 0, 17, 0},
		{mini, 0, 128, 2048}, {mini, 0, 128, 0},
		{mini, 0, 300, 2048}, {mini, 0, 300, 0},
		{mini, 128, 128, 2048}, {mini, 1990, 128, 2048}, {mini, 1990, 128, 0},
		{afmoeAttentionShape{4, 2, 128}, 3, 21, 5}, {afmoeAttentionShape{8, 8, 128}, 0, 9, 0}, {afmoeAttentionShape{16, 1, 128}, 0, 33, 7},
	} {
		s := tt.s
		name := fmt.Sprintf("heads%d_kv%d_pos%d_tokens%d_window%d", s.Heads, s.KVHeads, tt.pos, tt.tokens, tt.window)
		t.Run(name, func(t *testing.T) {
			width, stride := s.Heads*s.HeadDim, s.KVHeads*s.HeadDim
			rows := tt.pos + tt.tokens + 3
			qh := afmoeNativeRandom(r, tt.tokens*width, 1)
			kh, vh := afmoeNativeRandom(r, rows*stride, 1), afmoeNativeRandom(r, rows*stride, 1)
			gh := afmoeNativeRandom(r, tt.tokens*width, 2)
			q, keys, values := afmoeNativeUpload(t, dev, qh), afmoeNativeUpload(t, dev, kh), afmoeNativeUpload(t, dev, vh)
			gate := afmoeNativeUpload(t, dev, gh)
			alloc := func() cudamem.Slice[float32] { return afmoeNativeUpload(t, dev, make([]float32, tt.tokens*width)) }
			oldOut, oldGated, newOut, newGated := alloc(), alloc(), alloc(), alloc()
			old := func(out cudamem.Slice[float32], gated bool) func() error {
				return func() error {
					if err := m.emitDecodeTokens(q, keys, values, out, s, tt.pos, tt.tokens, tt.window, emit); err != nil || !gated {
						return err
					}
					return m.emitGate(out, gate, emit)
				}
			}
			tc := func(out, g cudamem.Slice[float32]) func() error {
				return func() error { return m.emitPrefill(q, keys, values, g, out, s, tt.pos, tt.tokens, tt.window, emit) }
			}
			for _, f := range []func() error{old(oldOut, false), old(oldGated, true), tc(newOut, cudamem.Slice[float32]{}), tc(newGated, gate)} {
				if err := f(); err != nil {
					t.Fatal(err)
				}
			}
			afmoeNativeSync(t, dev)
			oldV, newV := afmoeNativeDownload(t, oldOut), afmoeNativeDownload(t, newOut)
			var oldErr, newErr, maxDiff, maxULPs float64
			var diffs, flips int
			for tok := range tt.tokens {
				ref, flip := afmoeAttentionFlipReference(qh[tok*width:(tok+1)*width], kh, vh, s, tt.pos+tok, tt.window)
				for j, want := range ref {
					i := tok*width + j
					if !afmoeFinite(newV[i]) || afmoeBF16(newV[i]) != newV[i] {
						t.Fatalf("prefill[%d] = %g is not finite BF16", i, newV[i])
					}
					d := math.Abs(float64(newV[i] - oldV[i]))
					if d > 0 {
						diffs++
						maxULPs = max(maxULPs, d/afmoeBF16ULP(oldV[i]))
					}
					maxDiff = max(maxDiff, d)
					bound := 2*afmoeBF16ULP(oldV[i]) + 1.0/4096
					if d > bound {
						flips++
					}
					if d > bound+flip[j] {
						t.Fatalf("prefill[%d] = %g, old %g: differ by %g > %g + one flip %g", i, newV[i], oldV[i], d, bound, flip[j])
					}
					oldErr = max(oldErr, math.Abs(float64(oldV[i])-want))
					newErr = max(newErr, math.Abs(float64(newV[i])-want))
				}
			}
			if newErr > 1.25*oldErr+1.0/4096 {
				t.Errorf("prefill error %g against float64, old kernel %g", newErr, oldErr)
			}
			// The fused gate is AfmoeAttentionGate applied to the new output.
			if err := m.emitGate(newOut, gate, emit); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "gated", afmoeNativeDownload(t, newGated), afmoeNativeDownload(t, newOut))
			t.Logf("%d/%d outputs differ, max %g (%.2f BF16 ulps), %d past two ulps + 2^-12; max error vs float64: old %g, prefill %g",
				diffs, len(newV), maxDiff, maxULPs, flips, oldErr, newErr)
			if s == mini && tt.pos == 0 {
				t.Logf("attention+gate M=%d window %d: old %v, tensor core %v", tt.tokens, tt.window,
					afmoeNativeKernelTime(t, dev, 20, old(oldGated, true)), afmoeNativeKernelTime(t, dev, 100, tc(newGated, gate)))
			}
		})
	}
}

// afmoeAttentionFlipReference returns afmoeAttentionReference and, for each
// output, the largest effect on it of one BF16 rounding flip of a score or
// probability of its row: over keys t, (ulp(p_t) + 2*p_t*ulp(s_t)) times
// (|v_t| + |out|).
func afmoeAttentionFlipReference(q, keys, values []float32, s afmoeAttentionShape, pos, window int) (out, flip []float64) {
	out = afmoeAttentionReference(q, keys, values, s, pos, window)
	flip = make([]float64, len(out))
	start := afmoeAttentionStart(pos, window)
	stride, group := s.KVHeads*s.HeadDim, s.Heads/s.KVHeads
	scale := 1 / math.Sqrt(float64(s.HeadDim))
	scores := make([]float64, pos-start+1)
	for h := range s.Heads {
		kvh := h / group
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
		for _, v := range scores {
			sum += math.Exp(v - m)
		}
		for t, v := range scores {
			p := math.Exp(v-m) / sum
			w := afmoeBF16ULP(float32(p)) + 2*p*afmoeBF16ULP(float32(v))
			row := (start+t)*stride + kvh*s.HeadDim
			for d := range s.HeadDim {
				i := h*s.HeadDim + d
				flip[i] = max(flip[i], w*(math.Abs(float64(values[row+d]))+math.Abs(out[i])))
			}
		}
	}
	return out, flip
}
