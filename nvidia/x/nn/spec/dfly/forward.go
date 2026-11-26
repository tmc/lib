package dfly

import (
	"fmt"
	"math"
	"slices"

	st "github.com/tmc/lib/nvidia/x/host/safetensors"
)

// Model holds FP32 dense weights and optional packed experts for CPU inference.
type Model struct {
	c      Config
	w      map[string][]float32
	packed map[string][]packedExpert
}

// NewModel materializes a checkpoint into a CPU model.
func NewModel(cp *Checkpoint) (*Model, error) {
	if cp == nil {
		return nil, fmt.Errorf("dfly: nil checkpoint")
	}
	c := cp.Config
	if c.exported {
		return loadExport(cp)
	}
	spec, err := c.specs()
	if err != nil {
		return nil, err
	}
	// Retain private copies of the layer maps used during inference.
	c.TargetIndexLayer = slices.Clone(c.TargetIndexLayer)
	c.TargetKVLayers = slices.Clone(c.TargetKVLayers)
	m := &Model{c: c, w: make(map[string][]float32)}
	for name := range spec {
		t, err := cp.Tensor(name)
		if err != nil {
			return nil, err
		}
		m.w[name], err = st.DecodeFloat32(t.Dtype, t.Data)
		if err != nil {
			return nil, fmt.Errorf("dfly: decode %s: %w", name, err)
		}
	}
	// AngelSpec stores the batched expert projections input-major.
	// Transpose each expert in place once so all inference uses row-major matrices.
	h, f := c.HiddenSize, c.MoEIntermediateSize
	scratch := make([]float32, h*f)
	for i := 0; i < c.NumHiddenLayers; i++ {
		p := fmt.Sprintf("layers.%d.mlp.", i)
		transposeExperts(m.w[p+"experts_gate_proj.weight"], h, f, scratch)
		transposeExperts(m.w[p+"experts_up_proj.weight"], h, f, scratch)
		transposeExperts(m.w[p+"experts_down_proj.weight"], f, h, scratch)
	}
	return m, nil
}

func transposeExperts(weights []float32, rows, cols int, scratch []float32) {
	size := rows * cols
	for start := 0; start < len(weights); start += size {
		matrix := weights[start : start+size]
		for row := 0; row < rows; row++ {
			for col := 0; col < cols; col++ {
				scratch[col*rows+row] = matrix[row*cols+col]
			}
		}
		copy(matrix, scratch)
	}
}

// Forward evaluates one block using block.Previous for teacher-forced correction.
func (m *Model) Forward(t TargetState, block Block) (Result, error) {
	return m.forward(t, block, true)
}

func (m *Model) forward(t TargetState, block Block, attentive bool) (Result, error) {
	return m.forwardBlock(t, block, attentive, nil)
}

// next receives the corrected logits and returns the previous token for the
// next slot. A negative token ends correction.
func (m *Model) forwardBlock(t TargetState, block Block, attentive bool, next func([]float32, float32) int) (Result, error) {
	c, w := m.c, m.w
	b, h := c.BlockSize, c.HiddenSize
	if t == nil || block.Position < 0 || block.Position > c.MaxPositionEmbeddings-b ||
		block.Anchor < 0 || block.Anchor >= c.VocabSize || next == nil && len(block.Previous) != b {
		return Result{}, fmt.Errorf("dfly: invalid draft block")
	}
	for _, token := range block.Previous {
		if token < 0 || token >= c.VocabSize {
			return Result{}, fmt.Errorf("dfly: invalid previous token %d", token)
		}
	}
	final := t.FinalHidden()
	if len(final) != c.TargetHiddenSize || len(final) != h {
		return Result{}, fmt.Errorf("dfly: unexpected target final hidden width %d", len(final))
	}
	norm := make([]float32, h)
	if err := t.Normalize(norm, final); err != nil {
		return Result{}, fmt.Errorf("dfly: normalize target hidden: %w", err)
	}
	var out Result
	var logits []float32
	if next == nil {
		out = Result{Logits: make([]float32, b*c.VocabSize), Confidence: make([]float32, b),
			Correction: make([]float32, b*h), Fusion: make([]float32, b*h),
			Hidden: make([]float32, b*h), PrenormHidden: make([]float32, b*h), CorrectedHidden: make([]float32, b*h)}
		if !c.EnableConfidenceHead {
			out.Confidence = nil
		}
	} else {
		logits = make([]float32, c.VocabSize)
	}
	var collapsed, streams [][]float32
	for i := 0; i < b; i++ {
		token := c.MaskTokenID
		if i == 0 {
			token = block.Anchor
		}
		x := make([]float32, h)
		if err := t.Embed(x, token); err != nil {
			return Result{}, fmt.Errorf("dfly: embed draft slot %d: %w", i, err)
		}
		if i == 0 {
			z := append(rms(x, w["mtp_fusion.enorm.weight"], c.RMSNormEps), rms(norm, w["mtp_fusion.hnorm.weight"], c.RMSNormEps)...)
			f := linear(w["mtp_fusion.eh_proj.weight"], z)
			for j := range f {
				fusion := f[j] * w["mtp_fusion.gate"][j]
				x[j] += fusion
				if next == nil {
					out.Fusion[j] = fusion
				}
			}
		}
		s := make([]float32, h*c.HCMult)
		for j := 0; j < c.HCMult; j++ {
			copy(s[j*h:], x)
		}
		collapsed = append(collapsed, x)
		streams = append(streams, s)
	}
	sources := make([]contextRows, c.NumHiddenLayers)
	for layer := range sources {
		var err error
		sources[layer], err = m.context(t, layer, block.Position)
		if err != nil {
			return Result{}, err
		}
	}
	for layer, source := range sources {
		p := fmt.Sprintf("layers.%d.", layer)
		a := p + "self_attn."
		kv := make([][]float32, b)
		input := make([][]float32, b)
		for i, x := range collapsed {
			input[i] = rms(x, w[p+"input_layernorm.weight"], c.RMSNormEps)
			kv[i] = rms(linear(w[a+"wkv.weight"], input[i]), w[a+"kv_norm.weight"], c.RMSNormEps)
			m.rope(kv[i], block.Position+i, false)
		}
		for i, x := range input {
			pre, post, comb := m.mixes(p+"hc_attn_", streams[i])
			q := m.query(a, "wq_a", x)
			y := m.attention(a, q, source.keys(i, kv), block.Position+i, nil, i)
			streams[i] = hcPost(streams[i], y, post, comb)
			ffPre, ffPost, ffComb := m.mixes(p+"hc_ffn_", streams[i])
			x = rms(hcPre(streams[i], pre), w[p+"post_attention_layernorm.weight"], c.RMSNormEps)
			streams[i] = hcPost(streams[i], m.moe(p+"mlp.", x), ffPost, ffComb)
			collapsed[i] = hcPre(streams[i], ffPre)
		}
	}
	const p = "hidden_correction."
	const a = p + "attention."
	blockKeys := make([][]float32, b)
	l := c.AttentiveCorrectionSourceLayer
	if l < 0 {
		l += len(sources)
	}
	previous := block.Anchor
	for i, row := range collapsed {
		var confidence float32
		if c.EnableConfidenceHead {
			confidence = dot(w["confidence_head.proj.weight"], row) + w["confidence_head.proj.bias"][0]
		}
		hidden := rms(row, w["final_norm.weight"], c.RMSNormEps)
		if next == nil {
			previous = block.Previous[i]
		}
		emb := make([]float32, h)
		if err := t.Embed(emb, previous); err != nil {
			return Result{}, fmt.Errorf("dfly: embed correction slot %d: %w", i, err)
		}
		x := append(rms(hidden, w[p+"hidden_norm.weight"], c.RMSNormEps), rms(emb, w[p+"embed_norm.weight"], c.RMSNormEps)...)
		if attentive && c.AttentiveCorrectionBlockKeys {
			blockKeys[i] = rms(linear(w[a+"kv_in.weight"], x), w[a+"kv_norm.weight"], c.RMSNormEps)
			m.rope(blockKeys[i], block.Position+i, false)
		}
		// Slot zero contributes a causal correction key but is not a proposal.
		if next != nil && i == 0 {
			continue
		}
		delta := swiglu(w[p+"gate_proj.weight"], w[p+"up_proj.weight"], w[p+"down_proj.weight"], x, 0)
		if attentive {
			q := m.query(a, "q_in", x)
			var gated *gatedAttention
			if c.AttentiveCorrectionBlockKeys {
				gated = &gatedAttention{blockKeys[:i+1], linear(w[a+"block_gate.weight"], x)}
			}
			y := m.attention(a, q, sources[l].keys(i, nil), block.Position+i, gated, i)
			for j := range delta {
				delta[j] += y[j]
			}
		}
		for j := range delta {
			y := hidden[j] + delta[j]
			if next == nil {
				out.Correction[i*h+j] = y - hidden[j]
				out.Hidden[i*h+j] = hidden[j]
				out.PrenormHidden[i*h+j] = row[j]
				out.CorrectedHidden[i*h+j] = y
			}
			delta[j] = y
		}
		if next == nil {
			if c.EnableConfidenceHead {
				out.Confidence[i] = confidence
			}
			logits = out.Logits[i*c.VocabSize : (i+1)*c.VocabSize]
		}
		if err := t.LMHead(logits, delta); err != nil {
			return Result{}, fmt.Errorf("dfly: project draft slot %d: %w", i, err)
		}
		if next != nil {
			previous = next(logits, confidence)
			if previous < 0 {
				break
			}
		}
	}
	return out, nil
}

type contextRows struct {
	rows                    []float32
	picks                   [][]int
	base, start, end, width int
}

func (m *Model) context(t TargetState, layer, anchor int) (contextRows, error) {
	c := m.c
	base, rows := t.KV(c.TargetKVLayers[layer])
	start, end := t.LocalWindow(anchor, c.ContextLocalWindow)
	if base < 0 || base > anchor || len(rows)%c.HeadDim != 0 || len(rows)/c.HeadDim != anchor-base ||
		start < base || end != anchor || start > end || end-start > c.ContextLocalWindow {
		return contextRows{}, fmt.Errorf("dfly: invalid target KV or local window for draft layer %d", layer)
	}
	s := contextRows{rows: rows, base: base, start: start, end: end, width: c.HeadDim, picks: make([][]int, c.BlockSize)}
	for i := range s.picks {
		picks := t.TopK(c.TargetIndexLayer[layer], i)
		if len(picks) > c.TargetIndexTopk {
			return contextRows{}, fmt.Errorf("dfly: too many indexer picks at layer %d, slot %d", layer, i)
		}
		for _, p := range picks {
			if p != -1 && (p < base || p >= anchor) {
				return contextRows{}, fmt.Errorf("dfly: invalid indexer position %d", p)
			}
		}
		s.picks[i] = picks
	}
	return s, nil
}

func (s contextRows) keys(slot int, draft [][]float32) [][]float32 {
	picks := s.picks[slot]
	keys := make([][]float32, 0, len(picks)+s.end-s.start+len(draft))
	row := func(p int) []float32 {
		i := (p - s.base) * s.width
		return s.rows[i : i+s.width]
	}
	seen := make(map[int]bool, len(picks))
	for _, p := range picks {
		if p >= 0 && p < s.start && !seen[p] {
			keys = append(keys, row(p))
			seen[p] = true
		}
	}
	for p := s.start; p < s.end; p++ {
		keys = append(keys, row(p))
	}
	return append(keys, draft...)
}

func (m *Model) query(p, name string, x []float32) []float32 {
	w := m.w
	q := rms(linear(w[p+name+".weight"], x), w[p+"q_norm.weight"], m.c.RMSNormEps)
	return linear(w[p+"wq_b.weight"], q)
}

type gatedAttention struct {
	keys  [][]float32
	gates []float32
}

func (m *Model) attention(p string, q []float32, keys [][]float32, pos int, gated *gatedAttention, slot int) []float32 {
	c, w := m.c, m.w
	for head := 0; head < c.NumAttentionHeads; head++ {
		row := q[head*c.HeadDim : (head+1)*c.HeadDim]
		m.rope(row, pos, false)
		y := attend(row, keys, w[p+"attn_sink"][head], nil, slot)
		if gated != nil {
			z := attend(row, gated.keys, w[p+"block_sink"][head], w[p+"block_rel_bias"][head*16:(head+1)*16], slot)
			scale := float32(math.Tanh(float64(gated.gates[head] + w[p+"block_gate_bias"][head*16+slot])))
			for j := range y {
				y[j] += scale * z[j]
			}
		}
		m.rope(y, pos, true)
		copy(row, y)
	}
	width := len(q) / c.OGroups
	z := make([]float32, 0, c.OGroups*c.OLoRARank)
	for g := 0; g < c.OGroups; g++ {
		i := g * c.OLoRARank * width
		z = append(z, linear(w[p+"wo_a.weight"][i:i+c.OLoRARank*width], q[g*width:(g+1)*width])...)
	}
	return linear(w[p+"wo_b.weight"], z)
}

func attend(q []float32, keys [][]float32, sink float32, bias []float32, slot int) []float32 {
	scale := 1 / float32(math.Sqrt(float64(len(q))))
	scores := make([]float32, len(keys))
	peak := sink
	for i, k := range keys {
		scores[i] = dot(q, k) * scale
		if bias != nil {
			scores[i] += bias[slot-i]
		}
		peak = max(peak, scores[i])
	}
	den := exp(sink - peak)
	out := make([]float32, len(q))
	for i, k := range keys {
		w := exp(scores[i] - peak)
		den += w
		for j, x := range k {
			out[j] += w * x
		}
	}
	for j := range out {
		out[j] /= den
	}
	return out
}

func (m *Model) rope(x []float32, pos int, inverse bool) {
	c := m.c
	d := c.QKRopeHeadDim
	x = x[len(x)-d:]
	turn := func(beta float64) float64 {
		return float64(d) * math.Log(float64(c.OriginalSeqLen)/(beta*2*math.Pi)) / (2 * math.Log(c.RopeTheta))
	}
	lo, hi := max(math.Floor(turn(c.BetaFast)), 0), min(math.Ceil(turn(c.BetaSlow)), float64(d-1))
	if lo == hi {
		hi += 0.001
	}
	for i := 0; i < d; i += 2 {
		freq := math.Pow(c.RopeTheta, float64(i)/float64(d))
		ramp := min(1, max(0, (float64(i/2)-lo)/(hi-lo)))
		angle := float64(pos) * ((1-ramp)/freq + ramp/(c.RopeFactor*freq))
		if inverse {
			angle = -angle
		}
		si, co := math.Sincos(angle)
		a, b := x[i], x[i+1]
		x[i] = a*float32(co) - b*float32(si)
		x[i+1] = b*float32(co) + a*float32(si)
	}
}

func dot(a, b []float32) float32 {
	var sum float32
	for i, x := range a {
		sum += x * b[i]
	}
	return sum
}

func linear(w, x []float32) []float32 {
	out := make([]float32, len(w)/len(x))
	for i := range out {
		out[i] = dot(w[i*len(x):(i+1)*len(x)], x)
	}
	return out
}

func rms(x, w []float32, eps float64) []float32 {
	n := 1 / float32(math.Sqrt(float64(dot(x, x)/float32(len(x)))+eps))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * n * w[i]
	}
	return out
}

func exp(x float32) float32     { return float32(math.Exp(float64(x))) }
func sigmoid(x float32) float32 { return 1 / (1 + exp(-x)) }

func (m *Model) mixes(prefix string, streams []float32) (pre, post, comb []float32) {
	c, w := m.c, m.w
	n := c.HCMult
	eps := float32(c.HCEps)
	scale, base := w[prefix+"scale"], w[prefix+"base"]
	z := linear(w[prefix+"fn"], streams)
	norm := 1 / float32(math.Sqrt(float64(dot(streams, streams)/float32(len(streams)))+c.RMSNormEps))
	pre, post, comb = z[:n], z[n:2*n], z[2*n:]
	for i := range pre {
		pre[i] = sigmoid(pre[i]*norm*scale[0]+base[i]) + eps
		post[i] = 2 * sigmoid(post[i]*norm*scale[1]+base[i+n])
	}
	for j := 0; j < n; j++ {
		row := comb[j*n : (j+1)*n]
		peak := float32(math.Inf(-1))
		for i := range row {
			row[i] = row[i]*norm*scale[2] + base[2*n+j*n+i]
			peak = max(peak, row[i])
		}
		var sum float32
		for i := range row {
			row[i] = exp(row[i] - peak)
			sum += row[i]
		}
		for i := range row {
			row[i] = row[i]/sum + eps
		}
	}
	normalize := func(stride, step int) {
		for j := 0; j < n; j++ {
			var sum float32
			for i := 0; i < n; i++ {
				sum += comb[j*stride+i*step]
			}
			for i := 0; i < n; i++ {
				comb[j*stride+i*step] /= sum + eps
			}
		}
	}
	normalize(1, n)
	for i := 1; i < c.HCSinkhornIters; i++ {
		normalize(n, 1)
		normalize(1, n)
	}
	return pre, post, comb
}

func hcPre(streams, pre []float32) []float32 {
	h := len(streams) / len(pre)
	out := make([]float32, h)
	for i, scale := range pre {
		for j, x := range streams[i*h : (i+1)*h] {
			out[j] += scale * x
		}
	}
	return out
}

func hcPost(streams, x, post, comb []float32) []float32 {
	h, n := len(x), len(post)
	out := make([]float32, len(streams))
	for i, p := range post {
		for j, v := range x {
			var sum float32
			for k := 0; k < n; k++ {
				sum += streams[k*h+j] * comb[k*n+i]
			}
			out[i*h+j] = v*p + sum
		}
	}
	return out
}

func swiglu(gate, up, down, x []float32, limit float32) []float32 {
	g, u := linear(gate, x), linear(up, x)
	for i, v := range g {
		if limit > 0 {
			v = min(v, limit)
			u[i] = min(limit, max(-limit, u[i]))
		}
		g[i] = v * sigmoid(v) * u[i]
	}
	return linear(down, g)
}

func (m *Model) moe(p string, x []float32) []float32 {
	w, c := m.w, m.c
	h, f := c.HiddenSize, c.MoEIntermediateSize
	score := linear(w[p+"router.gate.weight"], x)
	bias := w[p+"expert_bias"]
	ids := make([]int, len(score))
	for i, v := range score {
		if v <= 20 {
			v = float32(math.Log1p(math.Exp(float64(v))))
		}
		score[i] = float32(math.Sqrt(float64(v)))
		ids[i] = i
	}
	slices.SortStableFunc(ids, func(i, j int) int {
		a, b := score[i]+bias[i], score[j]+bias[j]
		if a > b {
			return -1
		}
		if a < b {
			return 1
		}
		return 0
	})
	ids = ids[:c.NumExpertsPerTok]
	var sum float32
	for _, i := range ids {
		sum += score[i]
	}
	slices.Sort(ids)
	out := make([]float32, h)
	for _, i := range ids {
		var y []float32
		if experts := m.packed[p]; experts != nil {
			y = experts[i].forward(x, float32(c.SwigluLimit))
		} else {
			start, end := i*h*f, (i+1)*h*f
			g := w[p+"experts_gate_proj.weight"][start:end]
			u := w[p+"experts_up_proj.weight"][start:end]
			d := w[p+"experts_down_proj.weight"][start:end]
			y = swiglu(g, u, d, x, float32(c.SwigluLimit))
		}
		weight := score[i] / (sum + 1e-20) * float32(c.RouterScalingFactor)
		for j, v := range y {
			out[j] += weight * v
		}
	}
	var limit float32
	if c.SharedExpertSwigluClamp {
		limit = float32(c.SwigluLimit)
	}
	shared := swiglu(w[p+"shared_mlp.gate_proj.weight"], w[p+"shared_mlp.up_proj.weight"], w[p+"shared_mlp.down_proj.weight"], x, limit)
	for i, v := range shared {
		out[i] += v
	}
	return out
}
