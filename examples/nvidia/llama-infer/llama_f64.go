package main

import (
	"errors"
	"fmt"
	"math"
)

// llamaF64 is a float64 Llama forward and backward over one flat parameter
// vector, the oracle the CPU and GPU training paths are checked against.
// It computes what [Forward] computes (GQA, an explicit head_dim, optional
// Q/K/V biases, Llama-3 RoPE scaling, a tied lm_head) without rounding to
// float32.
type llamaF64 struct {
	cfg    ModelConfig
	layers []llamaF64Layer
	embed  span
	norm   span
	head   span // equals embed when the lm_head is tied
	size   int  // parameters in the flat vector
	tied   bool
	bias   bool
}

// A span is one tensor's [off, off+n) range in the flat parameter vector.
type span struct{ off, n int }

func (s span) of(p []float64) []float64 { return p[s.off : s.off+s.n] }

type llamaF64Layer struct {
	inNorm, postNorm, wq, wk, wv, qb, kb, vb, wo, wg, wu, wd span
}

// newLlamaF64 lays out the parameters of w, which must have cfg's shapes.
// Biases are included when w has them and the lm_head is shared when w ties
// it to the embedding.
func newLlamaF64(cfg *ModelConfig, w *ModelWeights) (*llamaF64, error) {
	if cfg == nil || w == nil {
		return nil, errors.New("llama f64: nil config or weights")
	}
	h, inter, v, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize, cfg.HeadDim()
	if h <= 0 || inter <= 0 || v <= 0 || hd <= 0 || hd%2 != 0 || cfg.NumKeyValueHeads <= 0 || cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return nil, fmt.Errorf("llama f64: unsupported config %+v", *cfg)
	}
	if len(w.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("llama f64: %d layers, config has %d", len(w.Layers), cfg.NumHiddenLayers)
	}
	q, kv := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	m := &llamaF64{cfg: *cfg, tied: tiedHead(w), bias: len(w.Layers) > 0 && len(w.Layers[0].QBias) > 0}
	next := func(n int) span {
		s := span{m.size, n}
		m.size += n
		return s
	}
	m.embed = next(v * h)
	for range cfg.NumHiddenLayers {
		var l llamaF64Layer
		l.inNorm, l.postNorm = next(h), next(h)
		l.wq, l.wk, l.wv = next(q*h), next(kv*h), next(kv*h)
		if m.bias {
			l.qb, l.kb, l.vb = next(q), next(kv), next(kv)
		}
		l.wo, l.wg, l.wu, l.wd = next(h*q), next(inter*h), next(inter*h), next(h*inter)
		m.layers = append(m.layers, l)
	}
	m.norm = next(h)
	m.head = m.embed
	if !m.tied {
		m.head = next(v * h)
	}
	if err := m.check(w); err != nil {
		return nil, err
	}
	return m, nil
}

// check reports whether every tensor of w has its span's length.
func (m *llamaF64) check(w *ModelWeights) error {
	for _, t := range m.tensors(w) {
		if len(*t.t) != t.s.n {
			return fmt.Errorf("llama f64: tensor has %d elements, want %d", len(*t.t), t.s.n)
		}
	}
	return nil
}

// tensors returns each span of the layout paired with its tensor in w.
func (m *llamaF64) tensors(w *ModelWeights) []struct {
	s span
	t *[]float32
} {
	type pair = struct {
		s span
		t *[]float32
	}
	ps := []pair{{m.embed, &w.EmbedTokens}}
	for i, l := range m.layers {
		lw := &w.Layers[i]
		ps = append(ps, pair{l.inNorm, &lw.InputNorm}, pair{l.postNorm, &lw.PostNorm},
			pair{l.wq, &lw.WQ}, pair{l.wk, &lw.WK}, pair{l.wv, &lw.WV})
		if m.bias {
			ps = append(ps, pair{l.qb, &lw.QBias}, pair{l.kb, &lw.KBias}, pair{l.vb, &lw.VBias})
		}
		ps = append(ps, pair{l.wo, &lw.WO}, pair{l.wg, &lw.WGate}, pair{l.wu, &lw.WUp}, pair{l.wd, &lw.WDown})
	}
	ps = append(ps, pair{m.norm, &w.Norm})
	if !m.tied {
		ps = append(ps, pair{m.head, &w.LMHead})
	}
	return ps
}

// params flattens w into a new float64 parameter vector.
func (m *llamaF64) params(w *ModelWeights) ([]float64, error) {
	if err := m.check(w); err != nil {
		return nil, err
	}
	p := make([]float64, m.size)
	for _, t := range m.tensors(w) {
		for i, x := range *t.t {
			p[t.s.off+i] = float64(x)
		}
	}
	return p, nil
}

// weights rounds p to float32 model weights, tying the lm_head when m does.
func (m *llamaF64) weights(p []float64) *ModelWeights {
	w := &ModelWeights{Layers: make([]LayerWeights, len(m.layers))}
	for _, t := range m.tensors(w) {
		*t.t = make([]float32, t.s.n)
		for i, x := range t.s.of(p) {
			(*t.t)[i] = float32(x)
		}
	}
	if m.tied {
		w.LMHead = w.EmbedTokens
	}
	return w
}

// llamaTape holds the activations of one forward that backward reads.
type llamaTape struct {
	tokens []int
	layers []llamaLayerTape
	x      [][]float64 // final residual stream, by position
	logits [][]float64
}

type llamaLayerTape struct {
	x, a, qr, kr, v, p, o, y, b, g, u [][]float64 // by position
}

func rmsInv(x []float64, eps float64) float64 {
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	return 1 / math.Sqrt(ss/float64(len(x))+eps)
}

func rmsNormF64(x, g []float64, eps float64) []float64 {
	r := rmsInv(x, eps)
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = v * r * g[i]
	}
	return out
}

// matVecF64 returns w x for a row-major [out, len(x)] matrix w.
func matVecF64(w, x []float64, out int) []float64 {
	in := len(x)
	y := make([]float64, out)
	for o := range y {
		var s float64
		for i, wi := range w[o*in : (o+1)*in] {
			s += wi * x[i]
		}
		y[o] = s
	}
	return y
}

// ropeF64 rotates each head of v by pos, or by -pos when inverse is set,
// which is the transpose the backward needs.
func (m *llamaF64) ropeF64(v []float64, pos int, inverse bool) {
	hd := m.cfg.HeadDim()
	inv := ropeInvFreqs(hd, m.cfg.RopeTheta, m.cfg.RoPEScaling)
	for h := 0; h < len(v)/hd; h++ {
		x := v[h*hd : (h+1)*hd]
		for d := range hd / 2 {
			a := float64(pos) * float64(inv[d])
			c, s := math.Cos(a), math.Sin(a)
			if inverse {
				s = -s
			}
			x0, x1 := x[d], x[d+hd/2]
			x[d], x[d+hd/2] = x0*c-x1*s, x0*s+x1*c
		}
	}
}

func silu(g float64) float64 { return g / (1 + math.Exp(-g)) }

// forward runs tokens through the model with parameters p and returns the
// logits at every position and the tape backward needs.
func (m *llamaF64) forward(p []float64, tokens []int) (*llamaTape, error) {
	c := &m.cfg
	n, h, hd := len(tokens), c.HiddenSize, c.HeadDim()
	if n == 0 || n > c.MaxSeqLen {
		return nil, fmt.Errorf("llama f64: %d tokens, max %d", n, c.MaxSeqLen)
	}
	if len(p) != m.size {
		return nil, fmt.Errorf("llama f64: %d parameters, want %d", len(p), m.size)
	}
	eps := float64(c.RmsNormEps)
	group := c.NumAttentionHeads / c.NumKeyValueHeads
	scale := 1 / math.Sqrt(float64(hd))
	t := &llamaTape{tokens: tokens, layers: make([]llamaLayerTape, len(m.layers))}
	x := make([][]float64, n)
	for i, tok := range tokens {
		if tok < 0 || tok >= c.VocabSize {
			return nil, fmt.Errorf("llama f64: token %d at %d outside [0, %d)", tok, i, c.VocabSize)
		}
		x[i] = append([]float64(nil), m.embed.of(p)[tok*h:(tok+1)*h]...)
	}
	for li, l := range m.layers {
		lt := &t.layers[li]
		lt.x = x
		for _, f := range []*[][]float64{&lt.a, &lt.qr, &lt.kr, &lt.v, &lt.p, &lt.o, &lt.y, &lt.b, &lt.g, &lt.u} {
			*f = make([][]float64, n)
		}
		for i := range n {
			a := rmsNormF64(x[i], l.inNorm.of(p), eps)
			q := matVecF64(l.wq.of(p), a, l.wq.n/h)
			k := matVecF64(l.wk.of(p), a, l.wk.n/h)
			v := matVecF64(l.wv.of(p), a, l.wv.n/h)
			if m.bias {
				addTo(q, l.qb.of(p))
				addTo(k, l.kb.of(p))
				addTo(v, l.vb.of(p))
			}
			m.ropeF64(q, i, false)
			m.ropeF64(k, i, false)
			lt.a[i], lt.qr[i], lt.kr[i], lt.v[i] = a, q, k, v
		}
		next := make([][]float64, n)
		for i := range n {
			// probs holds softmax rows for every head: [head][0..i].
			o := make([]float64, len(lt.qr[i]))
			probs := make([]float64, 0, c.NumAttentionHeads*(i+1))
			for hh := range c.NumAttentionHeads {
				kh := hh / group
				q := lt.qr[i][hh*hd : (hh+1)*hd]
				s := make([]float64, i+1)
				mx := math.Inf(-1)
				for u := range s {
					s[u] = dotF64(q, lt.kr[u][kh*hd:(kh+1)*hd]) * scale
					mx = max(mx, s[u])
				}
				var sum float64
				for u := range s {
					s[u] = math.Exp(s[u] - mx)
					sum += s[u]
				}
				for u := range s {
					s[u] /= sum
					vh := lt.v[u][kh*hd : (kh+1)*hd]
					for d := range hd {
						o[hh*hd+d] += s[u] * vh[d]
					}
				}
				probs = append(probs, s...)
			}
			y := matVecF64(l.wo.of(p), o, h)
			addTo(y, x[i])
			b := rmsNormF64(y, l.postNorm.of(p), eps)
			g := matVecF64(l.wg.of(p), b, l.wg.n/h)
			u := matVecF64(l.wu.of(p), b, l.wu.n/h)
			act := make([]float64, len(g))
			for j := range g {
				act[j] = silu(g[j]) * u[j]
			}
			xn := matVecF64(l.wd.of(p), act, h)
			addTo(xn, y)
			lt.p[i], lt.o[i], lt.y[i], lt.b[i], lt.g[i], lt.u[i] = probs, o, y, b, g, u
			next[i] = xn
		}
		x = next
	}
	t.x = x
	t.logits = make([][]float64, n)
	for i := range n {
		t.logits[i] = matVecF64(m.head.of(p), rmsNormF64(x[i], m.norm.of(p), eps), c.VocabSize)
	}
	return t, nil
}

// loss returns the mean cross-entropy of t's logits against targets, one
// per position; a negative target is not scored.
func (t *llamaTape) loss(targets []int) (float64, error) {
	if len(targets) != len(t.logits) {
		return 0, fmt.Errorf("llama f64: %d targets for %d positions", len(targets), len(t.logits))
	}
	var sum float64
	scored := 0
	for i, y := range targets {
		if y < 0 {
			continue
		}
		z := t.logits[i]
		if y >= len(z) {
			return 0, fmt.Errorf("llama f64: target %d at %d outside [0, %d)", y, i, len(z))
		}
		mx := math.Inf(-1)
		for _, v := range z {
			mx = max(mx, v)
		}
		var se float64
		for _, v := range z {
			se += math.Exp(v - mx)
		}
		sum += mx + math.Log(se) - z[y]
		scored++
	}
	if scored == 0 {
		return 0, errors.New("llama f64: no scored targets")
	}
	return sum / float64(scored), nil
}

// lossAndGrad returns the loss of tokens against targets and its gradient
// with respect to p.
func (m *llamaF64) lossAndGrad(p []float64, tokens, targets []int) (float64, []float64, error) {
	t, err := m.forward(p, tokens)
	if err != nil {
		return 0, nil, err
	}
	loss, err := t.loss(targets)
	if err != nil {
		return 0, nil, err
	}
	return loss, m.backward(p, t, targets), nil
}

// backward returns the gradient of t.loss(targets) with respect to p.
func (m *llamaF64) backward(p []float64, t *llamaTape, targets []int) []float64 {
	c := &m.cfg
	n, h, hd := len(t.tokens), c.HiddenSize, c.HeadDim()
	eps := float64(c.RmsNormEps)
	group := c.NumAttentionHeads / c.NumKeyValueHeads
	scale := 1 / math.Sqrt(float64(hd))
	g := make([]float64, m.size)

	scored := 0
	for _, y := range targets {
		if y >= 0 {
			scored++
		}
	}
	dx := make([][]float64, n)
	for i := range n {
		dx[i] = make([]float64, h)
		if targets[i] < 0 {
			continue
		}
		z := t.logits[i]
		mx := math.Inf(-1)
		for _, v := range z {
			mx = max(mx, v)
		}
		var se float64
		for _, v := range z {
			se += math.Exp(v - mx)
		}
		dz := make([]float64, len(z))
		for j, v := range z {
			dz[j] = math.Exp(v-mx) / se / float64(scored)
		}
		dz[targets[i]] -= 1 / float64(scored)
		f := rmsNormF64(t.x[i], m.norm.of(p), eps)
		df := matVecBackward(m.head.of(p), m.head.of(g), f, dz)
		dx[i] = rmsNormBackward(t.x[i], m.norm.of(p), m.norm.of(g), df, eps)
	}

	for li := len(m.layers) - 1; li >= 0; li-- {
		l, lt := m.layers[li], &t.layers[li]
		dy := make([][]float64, n)
		for i := range n {
			// x' = y + Wd (silu(Wg b) * Wu b)
			act := make([]float64, len(lt.g[i]))
			for j := range act {
				act[j] = silu(lt.g[i][j]) * lt.u[i][j]
			}
			dact := matVecBackward(l.wd.of(p), l.wd.of(g), act, dx[i])
			dg, du := make([]float64, len(act)), make([]float64, len(act))
			for j, gj := range lt.g[i] {
				sig := 1 / (1 + math.Exp(-gj))
				du[j] = dact[j] * silu(gj)
				dg[j] = dact[j] * lt.u[i][j] * sig * (1 + gj*(1-sig))
			}
			db := matVecBackward(l.wg.of(p), l.wg.of(g), lt.b[i], dg)
			addTo(db, matVecBackward(l.wu.of(p), l.wu.of(g), lt.b[i], du))
			dy[i] = rmsNormBackward(lt.y[i], l.postNorm.of(p), l.postNorm.of(g), db, eps)
			addTo(dy[i], dx[i])
		}
		// y = x + Wo o
		dq := make([][]float64, n)
		dk := make([][]float64, n)
		dv := make([][]float64, n)
		for i := range n {
			dq[i] = make([]float64, len(lt.qr[i]))
			dk[i] = make([]float64, len(lt.kr[i]))
			dv[i] = make([]float64, len(lt.v[i]))
		}
		for i := range n {
			do := matVecBackward(l.wo.of(p), l.wo.of(g), lt.o[i], dy[i])
			for hh := range c.NumAttentionHeads {
				kh := hh / group
				pr := lt.p[i][hh*(i+1) : (hh+1)*(i+1)]
				doh := do[hh*hd : (hh+1)*hd]
				q := lt.qr[i][hh*hd : (hh+1)*hd]
				dp := make([]float64, i+1)
				var pdp float64
				for u := range dp {
					dp[u] = dotF64(doh, lt.v[u][kh*hd:(kh+1)*hd])
					pdp += pr[u] * dp[u]
					dvh := dv[u][kh*hd : (kh+1)*hd]
					for d := range hd {
						dvh[d] += pr[u] * doh[d]
					}
				}
				for u := range dp {
					ds := pr[u] * (dp[u] - pdp) * scale
					k := lt.kr[u][kh*hd : (kh+1)*hd]
					dkh := dk[u][kh*hd : (kh+1)*hd]
					for d := range hd {
						dq[i][hh*hd+d] += ds * k[d]
						dkh[d] += ds * q[d]
					}
				}
			}
		}
		for i := range n {
			m.ropeF64(dq[i], i, true)
			m.ropeF64(dk[i], i, true)
			if m.bias {
				addTo(l.qb.of(g), dq[i])
				addTo(l.kb.of(g), dk[i])
				addTo(l.vb.of(g), dv[i])
			}
			da := matVecBackward(l.wq.of(p), l.wq.of(g), lt.a[i], dq[i])
			addTo(da, matVecBackward(l.wk.of(p), l.wk.of(g), lt.a[i], dk[i]))
			addTo(da, matVecBackward(l.wv.of(p), l.wv.of(g), lt.a[i], dv[i]))
			dxi := rmsNormBackward(lt.x[i], l.inNorm.of(p), l.inNorm.of(g), da, eps)
			addTo(dxi, dy[i])
			dx[i] = dxi
		}
	}
	for i, tok := range t.tokens {
		addTo(m.embed.of(g)[tok*h:(tok+1)*h], dx[i])
	}
	return g
}

// matVecBackward accumulates dy xᵀ into dw for y = w x and returns wᵀ dy.
func matVecBackward(w, dw, x, dy []float64) []float64 {
	in := len(x)
	dx := make([]float64, in)
	for o, d := range dy {
		row, drow := w[o*in:(o+1)*in], dw[o*in:(o+1)*in]
		for i := range in {
			dx[i] += row[i] * d
			drow[i] += d * x[i]
		}
	}
	return dx
}

// rmsNormBackward accumulates into dg for a = x r g, r = (mean(x²)+eps)^-½,
// and returns dx.
func rmsNormBackward(x, gw, dg, da []float64, eps float64) []float64 {
	r := rmsInv(x, eps)
	var s float64
	for i := range x {
		dg[i] += da[i] * x[i] * r
		s += da[i] * gw[i] * x[i]
	}
	k := r * r * r * s / float64(len(x))
	dx := make([]float64, len(x))
	for i := range x {
		dx[i] = r*gw[i]*da[i] - k*x[i]
	}
	return dx
}

func addTo(dst, src []float64) {
	for i, v := range src {
		dst[i] += v
	}
}

func dotF64(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
