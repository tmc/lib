package main

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
)

// refLogits runs tokens through the model in float64 on the CPU and
// returns the logits at each position of at, in order. It is the
// reference -logits-ref writes: it computes what [Forward] computes, but
// every product and sum is a float64 operation on the weights, which a
// BF16 or float32 checkpoint gives exactly. Only the rotary inverse
// frequencies are float32, as [ropeInvFreqs] and the standard
// implementations compute them; they are part of the model's definition.
//
// It runs the whole sequence a layer at a time on every CPU, so its cost
// is that of a prefill of len(tokens) tokens in float64.
func refLogits(w *ModelWeights, cfg *ModelConfig, tokens []int32, at []int) ([][]float64, error) {
	n, h, hd := len(tokens), cfg.HiddenSize, cfg.HeadDim()
	if n == 0 || n > cfg.MaxSeqLen {
		return nil, fmt.Errorf("reference logits: %d tokens, context %d", n, cfg.MaxSeqLen)
	}
	if len(w.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("reference logits: %d layers, config has %d", len(w.Layers), cfg.NumHiddenLayers)
	}
	for _, p := range at {
		if p < 0 || p >= n {
			return nil, fmt.Errorf("reference logits: position %d outside %d tokens", p, n)
		}
	}
	qh, kvh := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	group := qh / kvh
	eps := float64(cfg.RmsNormEps)
	scale := 1 / math.Sqrt(float64(hd))
	inv := ropeInvFreqs(hd, cfg.RopeTheta, cfg.RoPEScaling)

	x := make([][]float64, n)
	for i, tok := range tokens {
		if tok < 0 || int(tok) >= cfg.VocabSize {
			return nil, fmt.Errorf("reference logits: token %d at %d outside [0, %d)", tok, i, cfg.VocabSize)
		}
		x[i] = make([]float64, h)
		for j, v := range w.EmbedTokens[int(tok)*h : (int(tok)+1)*h] {
			x[i][j] = float64(v)
		}
	}
	rotate := func(v []float64, pos int) {
		for head := range len(v) / hd {
			r := v[head*hd : (head+1)*hd]
			for d := range hd / 2 {
				a := float64(pos) * float64(inv[d])
				c, s := math.Cos(a), math.Sin(a)
				r0, r1 := r[d], r[d+hd/2]
				r[d], r[d+hd/2] = r0*c-r1*s, r0*s+r1*c
			}
		}
	}
	for li := range w.Layers {
		l := &w.Layers[li]
		a := rmsRows(x, l.InputNorm, eps)
		q := matmulRef(l.WQ, a, qh*hd)
		k := matmulRef(l.WK, a, kvh*hd)
		v := matmulRef(l.WV, a, kvh*hd)
		for i := range n {
			addBiasRef(q[i], l.QBias)
			addBiasRef(k[i], l.KBias)
			addBiasRef(v[i], l.VBias)
			rotate(q[i], i)
			rotate(k[i], i)
		}
		o := make([][]float64, n)
		parallel(n, func(i int) {
			o[i] = make([]float64, qh*hd)
			s := make([]float64, i+1)
			for head := range qh {
				kv := (head / group) * hd
				qi := q[i][head*hd : (head+1)*hd]
				mx := math.Inf(-1)
				for u := range s {
					s[u] = dotRef(qi, k[u][kv:kv+hd]) * scale
					mx = max(mx, s[u])
				}
				var sum float64
				for u := range s {
					s[u] = math.Exp(s[u] - mx)
					sum += s[u]
				}
				oi := o[i][head*hd : (head+1)*hd]
				for u := range s {
					p := s[u] / sum
					for d, vd := range v[u][kv : kv+hd] {
						oi[d] += p * vd
					}
				}
			}
		})
		y := matmulRef(l.WO, o, h)
		for i := range n {
			for j := range y[i] {
				y[i][j] += x[i][j]
			}
		}
		b := rmsRows(y, l.PostNorm, eps)
		g := matmulRef(l.WGate, b, cfg.IntermediateSize)
		u := matmulRef(l.WUp, b, cfg.IntermediateSize)
		for i := range n {
			for j, gj := range g[i] {
				g[i][j] = gj / (1 + math.Exp(-gj)) * u[i][j]
			}
		}
		x = matmulRef(l.WDown, g, h)
		for i := range n {
			for j := range x[i] {
				x[i][j] += y[i][j]
			}
		}
	}
	last := make([][]float64, len(at))
	for i, p := range at {
		last[i] = x[p]
	}
	head := w.LMHead
	if len(head) == 0 {
		head = w.EmbedTokens
	}
	if len(head) != cfg.VocabSize*h {
		return nil, errors.New("reference logits: lm_head has the wrong size")
	}
	return matmulRef(head, rmsRows(last, w.Norm, eps), cfg.VocabSize), nil
}

func addBiasRef(v []float64, b []float32) {
	if len(b) != len(v) {
		return
	}
	for i, bi := range b {
		v[i] += float64(bi)
	}
}

// rmsRows returns the RMS norm of each row of x, scaled by g.
func rmsRows(x [][]float64, g []float32, eps float64) [][]float64 {
	out := make([][]float64, len(x))
	for i, r := range x {
		var ss float64
		for _, v := range r {
			ss += v * v
		}
		inv := 1 / math.Sqrt(ss/float64(len(r))+eps)
		out[i] = make([]float64, len(r))
		for j, v := range r {
			out[i][j] = v * inv * float64(g[j])
		}
	}
	return out
}

// matmulRef returns w x[i] for each row of x, where w is a row-major
// [out, len(x[i])] float32 matrix, in float64.
func matmulRef(w []float32, x [][]float64, out int) [][]float64 {
	in := len(x[0])
	y := make([][]float64, len(x))
	for i := range y {
		y[i] = make([]float64, out)
	}
	// Each task converts a block of rows of w to float64 once and
	// multiplies every row of x by it, so x streams once per block.
	const rows = 16
	blocks := (out + rows - 1) / rows
	parallel(blocks, func(b int) {
		lo, hi := b*rows, min((b+1)*rows, out)
		wb := make([]float64, (hi-lo)*in)
		for i, v := range w[lo*in : hi*in] {
			wb[i] = float64(v)
		}
		for t, xt := range x {
			yt := y[t]
			for r := lo; r < hi; r++ {
				yt[r] = dotRef(wb[(r-lo)*in:(r-lo+1)*in], xt)
			}
		}
	})
	return y
}

func dotRef(a, b []float64) float64 {
	b = b[:len(a)]
	var s0, s1, s2, s3 float64
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// parallel calls f(i) for i in [0, n) on every CPU.
func parallel(n int, f func(i int)) {
	var wg sync.WaitGroup
	next := make(chan int)
	for range min(n, runtime.GOMAXPROCS(0)) {
		wg.Go(func() {
			for i := range next {
				f(i)
			}
		})
	}
	for i := range n {
		next <- i
	}
	close(next)
	wg.Wait()
}
