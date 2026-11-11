package main

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"sort"
	"sync"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/modelopt"
)

// This file is the host reference forward of one Qwen3.5-MoE decoder layer,
// in float32 with float64 dot products. It follows Hugging Face transformers
// 5.12.1, models/qwen3_5_moe/modeling_qwen3_5_moe.py, run without a cache on
// a whole sequence. Weights are float32: BF16 widened exactly, and NVFP4
// experts dequantized by mxfp4.NVFP4Weight.Dequantize.

// qwen35Matrix is a row-major [N, K] weight, a Hugging Face nn.Linear weight.
type qwen35Matrix struct {
	n, k int
	w    []float32
}

// apply returns W x for each row of x ([T, K] -> [T, N]).
func (m *qwen35Matrix) apply(x [][]float32) [][]float32 {
	out := make([][]float32, len(x))
	for t := range out {
		out[t] = make([]float32, m.n)
	}
	workers := runtime.GOMAXPROCS(0)
	chunk := (m.n + workers - 1) / workers
	var wg sync.WaitGroup
	for lo := 0; lo < m.n; lo += chunk {
		hi := min(lo+chunk, m.n)
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := lo; r < hi; r++ {
				row := m.w[r*m.k : (r+1)*m.k]
				for t, xt := range x {
					out[t][r] = float32(qwen35Dot(row, xt))
				}
			}
		}()
	}
	wg.Wait()
	return out
}

func qwen35Dot(a, b []float32) float64 {
	var s float64
	for i, v := range a {
		s += float64(v) * float64(b[i])
	}
	return s
}

func qwen35SiLU(x float32) float32    { return x / (1 + float32(math.Exp(float64(-x)))) }
func qwen35Sigmoid(x float32) float32 { return 1 / (1 + float32(math.Exp(float64(-x)))) }

// qwen35Softplus is torch.nn.functional.softplus with beta 1 and threshold 20.
func qwen35Softplus(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// qwen35RMSNorm returns x / rms(x) * scale(w) for one vector, where scale is
// 1+w for the decoder norms (Qwen3_5MoeRMSNorm, zero-centred weights) and
// w for the DeltaNet gated norm (Qwen3_5MoeRMSNormGated).
func qwen35RMSNorm(x, w []float32, eps float64, offset float32) []float32 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss/float64(len(x))+eps))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv * (offset + w[i])
	}
	return out
}

// qwen35L2Norm is the fla-compatible l2norm: x * rsqrt(sum(x^2) + 1e-6).
func qwen35L2Norm(x []float32) []float32 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss+1e-6))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv
	}
	return out
}

// qwen35Trace records named intermediates, row-major, by the names the O1
// dump uses.
type qwen35Trace map[string][]float32

func (tr qwen35Trace) put(name string, rows [][]float32) {
	if tr != nil {
		tr[name] = slices.Concat(rows...)
	}
}

// qwen35Expert is one routed expert's SwiGLU, dequantized.
type qwen35Expert struct {
	gate, up, down *qwen35Matrix
}

// qwen35Layer is one decoder layer's weights.
type qwen35Layer struct {
	cfg  *qwen35Config
	idx  int
	kind string

	inputNorm, postNorm []float32

	// Gated DeltaNet (linear_attention).
	inQKV, inZ, inA, inB, outProj *qwen35Matrix
	conv                          []float32 // [conv_dim, kernel]
	aLog, dtBias, gatedNorm       []float32

	// Full attention.
	qProj, kProj, vProj, oProj *qwen35Matrix
	qNorm, kNorm               []float32

	// Sparse MoE.
	router                         *qwen35Matrix
	sharedGate, sharedUp, sharedDn *qwen35Matrix
	sharedExpertGate               *qwen35Matrix
	expert                         func(e int) (*qwen35Expert, error)

	// Rounding sites, resolved from a cudadtype.Plan by setPlan.
	routed cudadtype.Site // moe.routed: the weighted sum of routed experts
}

// qwen35FP32Plan is the float32 reference's plan: float32 results, the
// routed-expert sum accumulated in float64.
var qwen35FP32Plan = cudadtype.Plan{
	"moe.routed": {Store: cudadtype.F32, Acc: cudadtype.F64},
}

// setPlan resolves l's rounding sites from p. It is an error for p to lack
// a site l reads or to name one l does not read.
func (l *qwen35Layer) setPlan(p cudadtype.Plan) error {
	sites := map[string]*cudadtype.Site{"moe.routed": &l.routed}
	for name := range p {
		if sites[name] == nil {
			return fmt.Errorf("qwen35 layer %d: plan site %q is not read by the layer", l.idx, name)
		}
	}
	for name, dst := range sites {
		s, err := p.Site(name)
		if err != nil {
			return fmt.Errorf("qwen35 layer %d: %w", l.idx, err)
		}
		*dst = s
	}
	return nil
}

// loadQwen35Layer reads layer idx's BF16 weights. Routed experts are read
// and dequantized only when the router selects them.
func loadQwen35Layer(ck *qwen35Checkpoint, idx int) (*qwen35Layer, error) {
	c := ck.cfg
	p := fmt.Sprintf("%slayers.%d.", qwen35TextPrefix, idx)
	l := &qwen35Layer{cfg: c, idx: idx, kind: c.LayerTypes[idx]}
	if err := l.setPlan(qwen35FP32Plan); err != nil {
		return nil, err
	}
	var err error
	vec := func(name string, n ...int) []float32 {
		if err != nil {
			return nil
		}
		var v []float32
		v, err = ck.float32s(p+name, n...)
		return v
	}
	mat := func(name string, n, k int) *qwen35Matrix {
		return &qwen35Matrix{n, k, vec(name, n, k)}
	}
	h := c.HiddenSize
	l.inputNorm = vec("input_layernorm.weight", h)
	l.postNorm = vec("post_attention_layernorm.weight", h)
	switch l.kind {
	case "linear_attention":
		kd := c.LinearNumKeyHeads * c.LinearKeyHeadDim
		vd := c.LinearNumValueHeads * c.LinearValueHeadDim
		nv := c.LinearNumValueHeads
		l.inQKV = mat("linear_attn.in_proj_qkv.weight", 2*kd+vd, h)
		l.inZ = mat("linear_attn.in_proj_z.weight", vd, h)
		l.inA = mat("linear_attn.in_proj_a.weight", nv, h)
		l.inB = mat("linear_attn.in_proj_b.weight", nv, h)
		l.outProj = mat("linear_attn.out_proj.weight", h, vd)
		l.conv = vec("linear_attn.conv1d.weight", 2*kd+vd, 1, c.LinearConvKernelDim)
		l.aLog = vec("linear_attn.A_log", nv)
		l.dtBias = vec("linear_attn.dt_bias", nv)
		l.gatedNorm = vec("linear_attn.norm.weight", c.LinearValueHeadDim)
	case "full_attention":
		q, kv := c.NumAttentionHeads*c.HeadDim, c.NumKeyValueHeads*c.HeadDim
		l.qProj = mat("self_attn.q_proj.weight", 2*q, h)
		l.kProj = mat("self_attn.k_proj.weight", kv, h)
		l.vProj = mat("self_attn.v_proj.weight", kv, h)
		l.oProj = mat("self_attn.o_proj.weight", h, q)
		l.qNorm = vec("self_attn.q_norm.weight", c.HeadDim)
		l.kNorm = vec("self_attn.k_norm.weight", c.HeadDim)
	default:
		return nil, fmt.Errorf("qwen35 layer %d: unknown layer type %q", idx, l.kind)
	}
	si := c.SharedExpertIntermediateSz
	l.router = mat("mlp.gate.weight", c.NumExperts, h)
	l.sharedGate = mat("mlp.shared_expert.gate_proj.weight", si, h)
	l.sharedUp = mat("mlp.shared_expert.up_proj.weight", si, h)
	l.sharedDn = mat("mlp.shared_expert.down_proj.weight", h, si)
	l.sharedExpertGate = mat("mlp.shared_expert_gate.weight", 1, h)
	if err != nil {
		return nil, fmt.Errorf("qwen35 layer %d: %w", idx, err)
	}
	var mu sync.Mutex
	cache := make(map[int]*qwen35Expert)
	l.expert = func(e int) (*qwen35Expert, error) {
		mu.Lock()
		defer mu.Unlock()
		if x := cache[e]; x != nil {
			return x, nil
		}
		x := new(qwen35Expert)
		for _, proj := range []struct {
			name string
			dst  **qwen35Matrix
		}{{"gate_proj", &x.gate}, {"up_proj", &x.up}, {"down_proj", &x.down}} {
			lin, err := modelopt.ReadNVFP4Linear(ck, fmt.Sprintf("%smlp.experts.%d.%s", p, e, proj.name))
			if err != nil {
				return nil, err
			}
			w, err := lin.Weight.Dequantize()
			if err != nil {
				return nil, err
			}
			*proj.dst = &qwen35Matrix{lin.Weight.Rows, lin.Weight.Cols, w}
		}
		cache[e] = x
		return x, nil
	}
	return l, nil
}

// forward runs the layer on hidden states x ([T, hidden], positions 0..T-1)
// and returns its output, recording intermediates in tr if it is not nil.
func (l *qwen35Layer) forward(x [][]float32, tr qwen35Trace) ([][]float32, error) {
	eps := l.cfg.RMSNormEps
	h := make([][]float32, len(x))
	for t := range x {
		h[t] = qwen35RMSNorm(x[t], l.inputNorm, eps, 1)
	}
	tr.put("input_norm", h)
	var mixed [][]float32
	switch l.kind {
	case "linear_attention":
		mixed = l.deltaNet(h, tr)
	case "full_attention":
		mixed = l.attention(h, tr)
	}
	tr.put("mixer_out", mixed)
	res := make([][]float32, len(x))
	for t := range x {
		res[t] = make([]float32, len(x[t]))
		for i := range res[t] {
			res[t][i] = x[t][i] + mixed[t][i]
		}
	}
	tr.put("attn_residual", res)
	hn := make([][]float32, len(x))
	for t := range res {
		hn[t] = qwen35RMSNorm(res[t], l.postNorm, eps, 1)
	}
	tr.put("post_norm", hn)
	moe, err := l.moe(hn, tr)
	if err != nil {
		return nil, err
	}
	tr.put("moe_out", moe)
	out := make([][]float32, len(x))
	for t := range x {
		out[t] = make([]float32, len(x[t]))
		for i := range out[t] {
			out[t][i] = res[t][i] + moe[t][i]
		}
	}
	tr.put("layer_out", out)
	return out, nil
}

// deltaNet is Qwen3_5MoeGatedDeltaNet.forward without a cache: the causal
// depthwise conv over the q|k|v channels with SiLU, L2-normalised q and k
// (q scaled by 1/sqrt(dk)), k heads repeat_interleaved onto the v heads, the
// gated delta rule in its recurrent form with float32 state, then the gated
// RMSNorm (plain w) times qwen35SiLU(z), then out_proj.
func (l *qwen35Layer) deltaNet(h [][]float32, tr qwen35Trace) [][]float32 {
	c := l.cfg
	T := len(h)
	nk, nv := c.LinearNumKeyHeads, c.LinearNumValueHeads
	dk, dv := c.LinearKeyHeadDim, c.LinearValueHeadDim
	kd := nk * dk
	width := c.LinearConvKernelDim
	qkv := l.inQKV.apply(h)
	z := l.inZ.apply(h)
	a := l.inA.apply(h)
	b := l.inB.apply(h)
	tr.put("in_proj_qkv", qkv)
	tr.put("in_proj_z", z)
	tr.put("in_proj_a", a)
	tr.put("in_proj_b", b)

	// Conv1d with padding width-1, keeping the first T outputs: output t
	// sees inputs t-width+1..t, tap j weighting input t-width+1+j.
	conv := make([][]float32, T)
	for t := range T {
		conv[t] = make([]float32, len(qkv[t]))
		for ch := range qkv[t] {
			var s float64
			for j := range width {
				if src := t - width + 1 + j; src >= 0 {
					s += float64(l.conv[ch*width+j]) * float64(qkv[src][ch])
				}
			}
			conv[t][ch] = qwen35SiLU(float32(s))
		}
	}
	tr.put("conv_out", conv)

	rep := nv / nk
	query := make([][]float32, T)
	key := make([][]float32, T)
	value := make([][]float32, T)
	g := make([][]float32, T)
	beta := make([][]float32, T)
	for t := range T {
		query[t] = make([]float32, nv*dk)
		key[t] = make([]float32, nv*dk)
		g[t] = make([]float32, nv)
		beta[t] = make([]float32, nv)
		for hv := range nv {
			hk := hv / rep // repeat_interleave
			copy(query[t][hv*dk:(hv+1)*dk], conv[t][hk*dk:(hk+1)*dk])
			copy(key[t][hv*dk:(hv+1)*dk], conv[t][kd+hk*dk:kd+(hk+1)*dk])
			beta[t][hv] = qwen35Sigmoid(b[t][hv])
			g[t][hv] = -float32(math.Exp(float64(l.aLog[hv]))) * qwen35Softplus(a[t][hv]+l.dtBias[hv])
		}
		value[t] = conv[t][2*kd:]
	}
	tr.put("dn_query", query)
	tr.put("dn_key", key)
	tr.put("dn_value", value)
	tr.put("dn_g", g)
	tr.put("dn_beta", beta)

	core := make([][]float32, T)
	for t := range core {
		core[t] = make([]float32, nv*dv)
	}
	scale := float32(1 / math.Sqrt(float64(dk)))
	for hv := range nv {
		S := make([]float32, dk*dv) // S[i*dv+j], key dim i, value dim j
		kvMem := make([]float64, dv)
		for t := range T {
			q := qwen35L2Norm(query[t][hv*dk : (hv+1)*dk])
			k := qwen35L2Norm(key[t][hv*dk : (hv+1)*dk])
			v := value[t][hv*dv : (hv+1)*dv]
			for i := range q {
				q[i] *= scale
			}
			decay := float32(math.Exp(float64(g[t][hv])))
			for i := range S {
				S[i] *= decay
			}
			clear(kvMem)
			for i := range dk {
				for j := range dv {
					kvMem[j] += float64(S[i*dv+j]) * float64(k[i])
				}
			}
			for i := range dk {
				for j := range dv {
					delta := (v[j] - float32(kvMem[j])) * beta[t][hv]
					S[i*dv+j] += k[i] * delta
				}
			}
			out := core[t][hv*dv : (hv+1)*dv]
			for j := range dv {
				var s float64
				for i := range dk {
					s += float64(S[i*dv+j]) * float64(q[i])
				}
				out[j] = float32(s)
			}
		}
	}
	tr.put("dn_core_recurrent", core)

	normed := make([][]float32, T)
	for t := range T {
		normed[t] = make([]float32, nv*dv)
		for hv := range nv {
			o := qwen35RMSNorm(core[t][hv*dv:(hv+1)*dv], l.gatedNorm, c.RMSNormEps, 0)
			for j, v := range o {
				normed[t][hv*dv+j] = v * qwen35SiLU(z[t][hv*dv+j])
			}
		}
	}
	tr.put("gated_norm", normed)
	return l.outProj.apply(normed)
}

// attention is Qwen3_5MoeAttention.forward with a causal mask: q_proj's
// output is [q | gate] per head, q and k get the (1+w) RMSNorm per head,
// RoPE rotates the first rotaryDim dims with rotate_half pairing, GQA
// attention runs in float32 softmax, and the output is multiplied by
// qwen35Sigmoid(gate) before o_proj.
func (l *qwen35Layer) attention(h [][]float32, tr qwen35Trace) [][]float32 {
	c := l.cfg
	T := len(h)
	nh, nkv, d := c.NumAttentionHeads, c.NumKeyValueHeads, c.HeadDim
	qg := l.qProj.apply(h)
	kp := l.kProj.apply(h)
	vp := l.vProj.apply(h)
	tr.put("q_proj", qg)
	tr.put("k_proj", kp)
	tr.put("v_proj", vp)
	q := make([][]float32, T)
	gate := make([][]float32, T)
	k := make([][]float32, T)
	for t := range T {
		q[t] = make([]float32, nh*d)
		gate[t] = make([]float32, nh*d)
		for hd := range nh {
			copy(q[t][hd*d:(hd+1)*d], qwen35RMSNorm(qg[t][hd*2*d:hd*2*d+d], l.qNorm, c.RMSNormEps, 1))
			copy(gate[t][hd*d:(hd+1)*d], qg[t][hd*2*d+d:(hd+1)*2*d])
		}
		k[t] = make([]float32, nkv*d)
		for hd := range nkv {
			copy(k[t][hd*d:(hd+1)*d], qwen35RMSNorm(kp[t][hd*d:(hd+1)*d], l.kNorm, c.RMSNormEps, 1))
		}
	}
	tr.put("q_norm", q)
	tr.put("k_norm", k)

	cos, sin := qwen35Rope(c, T)
	tr.put("rope_cos", cos)
	tr.put("rope_sin", sin)
	rot := c.rotaryDim()
	rope := func(x []float32, t int) {
		half := rot / 2
		for i := range half {
			a, b := x[i], x[i+half]
			x[i] = a*cos[t][i] - b*sin[t][i]
			x[i+half] = b*cos[t][i+half] + a*sin[t][i+half]
		}
	}
	for t := range T {
		for hd := range nh {
			rope(q[t][hd*d:(hd+1)*d], t)
		}
		for hd := range nkv {
			rope(k[t][hd*d:(hd+1)*d], t)
		}
	}
	tr.put("q_rope", q)
	tr.put("k_rope", k)

	scaling := 1 / math.Sqrt(float64(d))
	core := make([][]float32, T)
	probs := make([][]float32, T)
	group := nh / nkv
	for t := range T {
		core[t] = make([]float32, nh*d)
		probs[t] = make([]float32, nh*T)
		for hd := range nh {
			kh := hd / group
			qh := q[t][hd*d : (hd+1)*d]
			s := make([]float64, t+1)
			maxS := math.Inf(-1)
			for u := 0; u <= t; u++ {
				s[u] = qwen35Dot(qh, k[u][kh*d:(kh+1)*d]) * scaling
				maxS = max(maxS, s[u])
			}
			var sum float64
			for u := range s {
				s[u] = math.Exp(s[u] - maxS)
				sum += s[u]
			}
			out := core[t][hd*d : (hd+1)*d]
			for u := range s {
				p := float32(s[u] / sum)
				probs[t][hd*T+u] = p
				vh := vp[u][kh*d : (kh+1)*d]
				for i := range out {
					out[i] += p * vh[i]
				}
			}
		}
	}
	tr.put("attn_probs", probs)
	tr.put("attn_core", core)
	gated := make([][]float32, T)
	for t := range T {
		gated[t] = make([]float32, nh*d)
		for i := range gated[t] {
			gated[t][i] = core[t][i] * qwen35Sigmoid(gate[t][i])
		}
	}
	tr.put("attn_gated", gated)
	return l.oProj.apply(gated)
}

// qwen35Rope returns the cos and sin tables for positions 0..T-1 over the
// rotary dims: inv_freq[i] = theta^(-2i/rot), duplicated across both halves.
// It computes in float32 as Hugging Face does. Interleaved mRoPE reduces to
// this for text, whose three position streams are equal.
func qwen35Rope(c *qwen35Config, T int) (cos, sin [][]float32) {
	rot := c.rotaryDim()
	half := rot / 2
	inv := make([]float32, half)
	for i := range inv {
		inv[i] = 1 / float32(math.Pow(c.RopeParameters.RopeTheta, float64(float32(2*i)/float32(rot))))
	}
	cos = make([][]float32, T)
	sin = make([][]float32, T)
	for t := range T {
		cos[t] = make([]float32, rot)
		sin[t] = make([]float32, rot)
		for i := range rot {
			f := inv[i%half] * float32(t)
			cos[t][i] = float32(math.Cos(float64(f)))
			sin[t][i] = float32(math.Sin(float64(f)))
		}
	}
	return cos, sin
}

// moe is Qwen3_5MoeSparseMoeBlock.forward: softmax over all experts in
// float32, the top-k probabilities renormalised to sum to 1, the selected
// experts' SwiGLUs weighted by them, plus the shared expert scaled by
// qwen35Sigmoid(shared_expert_gate x).
func (l *qwen35Layer) moe(h [][]float32, tr qwen35Trace) ([][]float32, error) {
	c := l.cfg
	T := len(h)
	logits := l.router.apply(h)
	tr.put("router_logits", logits)
	weights := make([][]float32, T)
	indices := make([][]float32, T)
	selected := make([][]int, T)
	for t := range T {
		p := make([]float64, len(logits[t]))
		m := math.Inf(-1)
		for _, v := range logits[t] {
			m = max(m, float64(v))
		}
		var sum float64
		for e, v := range logits[t] {
			p[e] = math.Exp(float64(v) - m)
			sum += p[e]
		}
		order := make([]int, len(p))
		for e := range order {
			order[e] = e
		}
		sort.SliceStable(order, func(i, j int) bool { return p[order[i]] > p[order[j]] })
		top := order[:c.NumExpertsPerTok]
		var topSum float64
		for _, e := range top {
			topSum += p[e] / sum
		}
		selected[t] = top
		weights[t] = make([]float32, len(top))
		indices[t] = make([]float32, len(top))
		for i, e := range top {
			weights[t][i] = float32(p[e] / sum / topSum)
			indices[t][i] = float32(e)
		}
	}
	tr.put("router_weights", weights)
	tr.put("router_indices", indices)

	shared := qwen35SwiGLU(l.sharedGate, l.sharedUp, l.sharedDn, h)
	tr.put("shared_expert", shared)
	sg := l.sharedExpertGate.apply(h)
	tr.put("shared_expert_gate", sg)

	routed := make([][]float32, T)
	for t := range T {
		ys := make([][]float32, len(selected[t]))
		for i, e := range selected[t] {
			x, err := l.expert(e)
			if err != nil {
				return nil, fmt.Errorf("qwen35 layer %d expert %d: %w", l.idx, e, err)
			}
			ys[i] = qwen35SwiGLU(x.gate, x.up, x.down, h[t:t+1])[0]
		}
		routed[t] = qwen35RoutedSum(l.routed, ys, weights[t])
	}
	tr.put("routed_experts", routed)

	out := make([][]float32, T)
	for t := range T {
		s := qwen35Sigmoid(sg[t][0])
		out[t] = make([]float32, c.HiddenSize)
		for j := range out[t] {
			out[t][j] = routed[t][j] + s*shared[t][j]
		}
	}
	return out, nil
}

// qwen35RoutedSum returns the sum over i of ys[i]·w[i], in order, with
// site's numerics: each float32 product accumulated by site.Add and the
// sum rounded to site.Store.
func qwen35RoutedSum(site cudadtype.Site, ys [][]float32, w []float32) []float32 {
	if len(ys) == 0 {
		return nil
	}
	acc := make([]float64, len(ys[0]))
	for i, y := range ys {
		for j, v := range y {
			acc[j] = site.Add(acc[j], float64(v*w[i]))
		}
	}
	out := make([]float32, len(acc))
	for j, v := range acc {
		out[j] = site.Round(float32(v))
	}
	return out
}

// qwen35SwiGLU is down(qwen35SiLU(gate x) * up x).
func qwen35SwiGLU(gate, up, down *qwen35Matrix, x [][]float32) [][]float32 {
	g := gate.apply(x)
	u := up.apply(x)
	for t := range g {
		for i := range g[t] {
			g[t][i] = qwen35SiLU(g[t][i]) * u[t][i]
		}
	}
	return down.apply(g)
}
