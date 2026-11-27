package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

// QwenFullAttention describes the full-attention branch through O projection.
// Q and the K/V projections are Tile IR. Finish evaluates the continuation
// on the host. The input is the BF16 attention-normalized residual.
type QwenFullAttention struct {
	Q          *PackedQGatePlan
	KVLaunches []PackedQGateLaunch
	Weights    []Weight // K projection, V projection, K RMSNorm, O projection
	Key, Value Tensor   // F32 checkpoint-order projections consumed by Finish
	Output     Tensor   // F32 attention branch before residual addition
	layer      modelfacts.Layer
	tokens     int
	hidden     int
	kvWidth    int
}

// QwenAttentionCache describes caller-owned, token-major E4M3FN KV storage.
// Its two non-overlapping byte slices have the same length and hold whole [kvHeads, headDim]
// rows. The first Length rows are readable. Positive, finite K/V scales are
// checkpoint-supplied per tensor: write round-to-nearest-even(x/scale), read
// scale*decode(byte). K stores the same rotary interleave as Query; V stays
// in checkpoint column order. A cache belongs to one sequence and layer.
type QwenAttentionCache struct {
	Key, Value           []byte
	Length               int
	KeyScale, ValueScale float32
}

// QwenAttentionInputs are the outputs of the projection launches and the
// remaining checkpoint weights. Q is already normalized and rotated for the
// consecutive positions starting at StartPosition.
// Key and Value are the unnormalized K/V projections. KeyGain and OutWeight
// are BF16, with the O weight in [hidden, heads*headDim] order.
type QwenAttentionInputs struct {
	StartPosition           int
	Query, Gate, Key, Value []float32
	KeyGain, OutWeight      []uint16
}

// LowerQwenFullAttention builds the packed Q and K/V projection launches
// for a layer with a causal full-attention branch and scaled E4M3FN KV.
func LowerQwenFullAttention(m *modelfacts.Model, layer, tokens int) (*QwenFullAttention, error) {
	q, err := LowerPackedQGate(m, layer, tokens)
	if err != nil {
		return nil, err
	}
	f := m.Layers[layer]
	if m.KVCache != "e4m3" || f.Attention.ScaleExpr != nil || f.Attention.SlidingWindow != 0 || f.Attention.Softcap != 0 ||
		f.Attention.Sinks != "" || f.K.Bias != "" || f.V.Bias != "" || f.O.Bias != "" ||
		!(f.Attention.Scale > 0) || math.IsInf(f.Attention.Scale, 0) {
		return nil, fmt.Errorf("full attention: requires causal full attention, E4M3 KV and unbiased projections")
	}
	if f.QKNorm.K.Weight == "" || f.QKNorm.K.DType != "" && f.QKNorm.K.DType != "bf16" || !qwenFinite(float32(f.QKNorm.K.Offset)) ||
		!qwenFinite(float32(f.QKNorm.K.Eps)) || float32(f.QKNorm.K.Eps) <= 0 {
		return nil, fmt.Errorf("full attention: invalid F32 key RMSNorm")
	}
	norm := *f.QKNorm
	f.QKNorm = &norm
	rope := *f.RoPE
	f.RoPE = &rope
	if f.RoPE.Scaling != nil {
		scaling := *f.RoPE.Scaling
		f.RoPE.Scaling = &scaling
	}
	kvWidth := f.KVHeads * f.HeadDim
	p := &QwenFullAttention{
		Q: q, layer: f, tokens: tokens, hidden: m.Hidden, kvWidth: kvWidth,
		Key:    Tensor{Name: "k_projected", DType: F32, Shape: []int{tokens, f.KVHeads, f.HeadDim}},
		Value:  Tensor{Name: "v_projected", DType: F32, Shape: []int{tokens, f.KVHeads, f.HeadDim}},
		Output: Tensor{Name: "attn_projected", DType: F32, Shape: []int{tokens, m.Hidden}},
		Weights: []Weight{
			{Name: f.K.Weight, Leaf: "k_weight", DType: BF16, Shape: []int{kvWidth, m.Hidden}},
			{Name: f.V.Weight, Leaf: "v_weight", DType: BF16, Shape: []int{kvWidth, m.Hidden}},
			{Name: f.QKNorm.K.Weight, Leaf: "k_gain", DType: BF16, Shape: []int{f.HeadDim}},
			{Name: f.O.Weight, Leaf: "o_weight", DType: BF16, Shape: []int{m.Hidden, f.Heads * f.HeadDim}},
		},
	}
	for i, out := range []Tensor{p.Key, p.Value} {
		spec := egraph.ScaleSpecBF16()
		mm := Matmul{Name: out.Name, M: tokens, N: kvWidth, K: m.Hidden, Scale: &spec, TransposeB: true, OutputDType: F32}
		mod, err := LowerMatmul(mm)
		if err != nil {
			return nil, err
		}
		grid, err := mm.Grid()
		if err != nil {
			return nil, err
		}
		p.KVLaunches = append(p.KVLaunches, PackedQGateLaunch{
			Module: mod, Grid: grid, Args: []string{out.Name, q.Inputs[0].Name, p.Weights[i].Leaf},
		})
	}
	return p, nil
}

// Finish runs causal grouped-query attention, sigmoid gating and O projection.
// Q must have been rotated at positions cache.Length through
// cache.Length+p.tokens-1. Cache rows become visible only after all inputs
// and the resulting branch are valid. The caller serializes cache access.
func (p *QwenFullAttention) Finish(cache *QwenAttentionCache, in QwenAttentionInputs) ([]float32, error) {
	if p == nil || p.tokens <= 0 || cache == nil {
		return nil, fmt.Errorf("full attention: missing plan or cache")
	}
	f := &p.layer
	d, h, kv := f.HeadDim, f.Heads, f.KVHeads
	qWidth := h * d
	if len(cache.Key) != len(cache.Value) || len(cache.Key)%p.kvWidth != 0 ||
		cache.Length < 0 || cache.Length != in.StartPosition || p.tokens > len(cache.Key)/p.kvWidth-cache.Length || cache.Length > math.MaxInt32-p.tokens+1 {
		return nil, fmt.Errorf("full attention: cache capacity or position out of range")
	}
	if !qwenFinite(cache.KeyScale) || !qwenFinite(cache.ValueScale) || cache.KeyScale <= 0 || cache.ValueScale <= 0 ||
		!qwenFinite(448*cache.KeyScale) || !qwenFinite(448*cache.ValueScale) {
		return nil, fmt.Errorf("full attention: invalid static E4M3 scales")
	}
	if !qwenCount(len(in.Query), p.tokens, qWidth) || len(in.Gate) != len(in.Query) ||
		!qwenCount(len(in.Key), p.tokens, p.kvWidth) || len(in.Value) != len(in.Key) ||
		len(in.KeyGain) != d || !qwenCount(len(in.OutWeight), p.hidden, qWidth) {
		return nil, fmt.Errorf("full attention: invalid projection buffer extents")
	}
	for _, values := range [][]float32{in.Query, in.Gate, in.Key, in.Value} {
		for _, x := range values {
			if !qwenFinite(x) {
				return nil, fmt.Errorf("full attention: nonfinite projection")
			}
		}
	}
	for _, weights := range [][]uint16{in.KeyGain, in.OutWeight} {
		for _, x := range weights {
			if x&0x7f80 == 0x7f80 {
				return nil, fmt.Errorf("full attention: nonfinite weight")
			}
		}
	}
	offset := cache.Length * p.kvWidth
	if cuda.IndexE4M3NaN(cache.Key[:offset]) >= 0 || cuda.IndexE4M3NaN(cache.Value[:offset]) >= 0 {
		return nil, fmt.Errorf("full attention: nonfinite cached KV")
	}

	kData, vData := make([]byte, len(in.Key)), make([]byte, len(in.Value))
	norm := make([]float32, d)
	inv := InverseFrequencies(*f.RoPE)
	order := Interleave{}
	if !f.RoPE.Interleaved {
		order = Interleave{HeadDim: d, RotaryDim: f.RoPE.RotaryDim}
	}
	for t := range p.tokens {
		for head := range kv {
			base := (t*kv + head) * d
			var ss float64
			for _, x := range in.Key[base : base+d] {
				ss += float64(x) * float64(x)
			}
			r := float32(1 / math.Sqrt(ss/float64(d)+f.QKNorm.K.Eps))
			for i := range d {
				src := order.Source(i)
				gain := float32(f.QKNorm.K.Offset) + cuda.BF16frombits(in.KeyGain[src])
				norm[i] = in.Key[base+src] * r * gain
			}
			for i, freq := range inv {
				sin, cos := math.Sincos(float64(cache.Length+t) * freq)
				a, b := norm[2*i], norm[2*i+1]
				norm[2*i] = a*float32(cos) - b*float32(sin)
				norm[2*i+1] = b*float32(cos) + a*float32(sin)
			}
			for i, x := range norm {
				if !qwenFinite(x) {
					return nil, fmt.Errorf("full attention: nonfinite normalized key")
				}
				kData[base+i] = cuda.E4M3bits(x / cache.KeyScale)
				vData[base+i] = cuda.E4M3bits(in.Value[base+i] / cache.ValueScale)
			}
		}
	}

	lookup := func(pos, head int, key bool) []byte {
		base := (pos*kv + head) * d
		data := cache.Value
		if key {
			data = cache.Key
		}
		if pos >= cache.Length {
			base -= offset
			data = vData
			if key {
				data = kData
			}
		}
		return data[base : base+d]
	}
	result := make([]float32, p.tokens*p.hidden)
	scores := make([]float64, cache.Length+p.tokens)
	gated := make([]float32, qWidth)
	for t := range p.tokens {
		clear(gated)
		for head := range h {
			qh := in.Query[(t*h+head)*d : (t*h+head+1)*d]
			kvHead := head / (h / kv)
			row := scores[:cache.Length+t+1]
			maxScore := math.Inf(-1)
			for j := range row {
				var dot float64
				for i, x := range lookup(j, kvHead, true) {
					k := cuda.E4M3frombits(x) * cache.KeyScale
					dot += float64(qh[i]) * float64(k)
				}
				row[j] = dot * f.Attention.Scale
				if math.IsInf(row[j], 0) {
					return nil, fmt.Errorf("full attention: nonfinite attention score")
				}
				maxScore = max(maxScore, row[j])
			}
			var sum float64
			for j := range row {
				row[j] = math.Exp(row[j] - maxScore)
				sum += row[j]
			}
			out := gated[head*d : (head+1)*d]
			for j, score := range row {
				weight := float32(score / sum)
				for i, x := range lookup(j, kvHead, false) {
					out[i] += weight * (cuda.E4M3frombits(x) * cache.ValueScale)
				}
			}
			for i := range out {
				g := in.Gate[(t*h+head)*d+i]
				out[i] *= float32(1 / (1 + math.Exp(-float64(g))))
			}
		}
		for row := range p.hidden {
			var dot float64
			for i, x := range gated {
				dot += float64(x) * float64(cuda.BF16frombits(in.OutWeight[row*qWidth+i]))
			}
			x := float32(dot)
			if !qwenFinite(x) {
				return nil, fmt.Errorf("full attention: nonfinite output projection")
			}
			result[t*p.hidden+row] = x
		}
	}
	copy(cache.Key[offset:], kData)
	copy(cache.Value[offset:], vData)
	cache.Length += p.tokens
	return result, nil
}

func qwenCount(count, rows, width int) bool {
	return rows > 0 && width > 0 && count%rows == 0 && count/rows == width
}

func qwenFinite(x float32) bool {
	return math.Float32bits(x)&0x7f800000 != 0x7f800000
}
