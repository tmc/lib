package main

import (
	"fmt"
	"math"
)

// A ref64 is the float64 reference forward pass: the weights as the
// checkpoint decodes them to float32, and every activation, accumulation
// and cache entry in float64. It is the "trainer" side of a logprob
// comparison: slow, but with no rounding a serving kernel would add.
type ref64 struct {
	w       *ModelWeights
	cfg     *ModelConfig
	invFreq []float32
	k, v    [][][]float64 // [layer][pos][kvDim]

	// trace, when set, receives each block's input and output at each
	// position, for localization.
	trace func(pos int, name string, in, out []float64)
}

func newRef64(w *ModelWeights, cfg *ModelConfig) (*ref64, error) {
	invFreq, err := cfg.RopeInvFreq()
	if err != nil {
		return nil, fmt.Errorf("ref64: %w", err)
	}
	return &ref64{w: w, cfg: cfg, invFreq: invFreq, k: make([][][]float64, cfg.NumHiddenLayers), v: make([][][]float64, cfg.NumHiddenLayers)}, nil
}

// step reads token at pos, which must be the next position, and returns
// the logits of the following token.
func (r *ref64) step(token int32, pos int) ([]float64, error) {
	cfg := r.cfg
	if len(r.k[0]) != pos {
		return nil, fmt.Errorf("ref64: step at position %d, cache holds %d", pos, len(r.k[0]))
	}
	if token < 0 || int(token) >= cfg.VocabSize {
		return nil, fmt.Errorf("ref64: token %d out of range", token)
	}
	headDim := cfg.HeadDim()
	qHeads, kvHeads := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	group := qHeads / kvHeads
	scale := 1 / math.Sqrt(float64(headDim))
	eps := float64(cfg.RmsNormEps)
	d := cfg.HiddenSize

	x := widen(r.w.EmbedTokens[int(token)*d : (int(token)+1)*d])
	r.emit(pos, "embed", nil, x)
	for l := range cfg.NumHiddenLayers {
		lw := &r.w.Layers[l]
		in := clone64(x)
		h := rmsNorm64(x, lw.InputNorm, eps)
		q := matVec64(h, lw.WQ, d, qHeads*headDim)
		k := matVec64(h, lw.WK, d, kvHeads*headDim)
		v := matVec64(h, lw.WV, d, kvHeads*headDim)
		addBias64(q, lw.QBias)
		addBias64(k, lw.KBias)
		addBias64(v, lw.VBias)
		if cfg.QKNorm {
			for hh := range qHeads {
				copy(q[hh*headDim:], rmsNorm64(q[hh*headDim:(hh+1)*headDim], lw.QNorm, eps))
			}
			for hh := range kvHeads {
				copy(k[hh*headDim:], rmsNorm64(k[hh*headDim:(hh+1)*headDim], lw.KNorm, eps))
			}
		}
		rope64(q, pos, qHeads, headDim, r.invFreq)
		rope64(k, pos, kvHeads, headDim, r.invFreq)
		r.k[l] = append(r.k[l], k)
		r.v[l] = append(r.v[l], v)

		attn := make([]float64, qHeads*headDim)
		scores := make([]float64, pos+1)
		for hh := range qHeads {
			kv := hh / group
			qh := q[hh*headDim : (hh+1)*headDim]
			m := math.Inf(-1)
			for t := 0; t <= pos; t++ {
				kt := r.k[l][t][kv*headDim : (kv+1)*headDim]
				var dot float64
				for i := range qh {
					dot += qh[i] * kt[i]
				}
				scores[t] = dot * scale
				m = max(m, scores[t])
			}
			var z float64
			for t := range scores {
				scores[t] = math.Exp(scores[t] - m)
				z += scores[t]
			}
			out := attn[hh*headDim : (hh+1)*headDim]
			for t := 0; t <= pos; t++ {
				vt := r.v[l][t][kv*headDim : (kv+1)*headDim]
				p := scores[t] / z
				for i := range out {
					out[i] += p * vt[i]
				}
			}
		}
		o := matVec64(attn, lw.WO, qHeads*headDim, d)
		for i := range x {
			x[i] += o[i]
		}
		h = rmsNorm64(x, lw.PostNorm, eps)
		gate := matVec64(h, lw.WGate, d, cfg.IntermediateSize)
		up := matVec64(h, lw.WUp, d, cfg.IntermediateSize)
		for i := range gate {
			gate[i] = gate[i] / (1 + math.Exp(-gate[i])) * up[i]
		}
		f := matVec64(gate, lw.WDown, cfg.IntermediateSize, d)
		for i := range x {
			x[i] += f[i]
		}
		r.emit(pos, fmt.Sprintf("layer.%d", l), in, x)
	}
	h := rmsNorm64(x, r.w.Norm, eps)
	r.emit(pos, "final_norm", x, h)
	logits := matVec64(h, r.w.LMHead, d, cfg.VocabSize)
	r.emit(pos, "lm_head", h, logits)
	return logits, nil
}

func (r *ref64) emit(pos int, name string, in, out []float64) {
	if r.trace != nil {
		r.trace(pos, name, in, out)
	}
}

func widen(x []float32) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v)
	}
	return out
}

func clone64(x []float64) []float64 { return append([]float64(nil), x...) }

func rmsNorm64(x []float64, w []float32, eps float64) []float64 {
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	r := 1 / math.Sqrt(ss/float64(len(x))+eps)
	out := make([]float64, len(x))
	for i, v := range x {
		wi := 1.0
		if i < len(w) {
			wi = float64(w[i])
		}
		out[i] = v * r * wi
	}
	return out
}

func matVec64(x []float64, w []float32, in, out int) []float64 {
	y := make([]float64, out)
	for o := range out {
		row := w[o*in : (o+1)*in]
		var s float64
		for i, v := range row {
			s += x[i] * float64(v)
		}
		y[o] = s
	}
	return y
}

func addBias64(x []float64, b []float32) {
	if len(b) != len(x) {
		return
	}
	for i := range x {
		x[i] += float64(b[i])
	}
}

func rope64(vec []float64, pos, heads, headDim int, invFreq []float32) {
	half := headDim / 2
	for h := range heads {
		hv := vec[h*headDim : (h+1)*headDim]
		for i := range half {
			a := float64(pos) * float64(invFreq[i])
			c, s := math.Cos(a), math.Sin(a)
			v0, v1 := hv[i], hv[i+half]
			hv[i] = v0*c - v1*s
			hv[i+half] = v0*s + v1*c
		}
	}
}
