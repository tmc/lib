package qwen3

import (
	"fmt"
	"math"
)

// ParamGroup identifies which optimizer group owns a parameter tensor.
type ParamGroup uint8

const (
	GroupMuon ParamGroup = iota + 1
	GroupHead
	GroupAdam
)

// TensorSpec describes one named parameter tensor in a Qwen3 model.
type TensorSpec struct {
	Name  string
	Rows  int
	Cols  int // 1 for 1D tensors
	NDim  int // 1 or 2
	Group ParamGroup
}

// Numel returns the number of elements in the tensor.
func (s TensorSpec) Numel() int {
	if s.NDim == 1 {
		return s.Rows
	}
	return s.Rows * s.Cols
}

// TensorSpecs returns the ordered list of parameter tensor specifications for
// cfg, using the exact PyTorch state_dict names from baselines/qwen3_130m/model.py.
func TensorSpecs(cfg Config) []TensorSpec {
	d := cfg.Hidden
	i := cfg.Inter
	qDim := cfg.Heads * cfg.HeadDim
	kvDim := cfg.KVHeads * cfg.HeadDim
	hd := cfg.HeadDim

	specs := make([]TensorSpec, 0, 3+cfg.Layers*13)
	specs = append(specs, TensorSpec{Name: "embed.weight", Rows: cfg.Vocab, Cols: d, NDim: 2, Group: GroupAdam})
	for l := 0; l < cfg.Layers; l++ {
		p := fmt.Sprintf("layers.%d.", l)
		specs = append(specs,
			TensorSpec{Name: p + "q_proj.weight", Rows: qDim, Cols: d, NDim: 2, Group: GroupMuon},
			TensorSpec{Name: p + "k_proj.weight", Rows: kvDim, Cols: d, NDim: 2, Group: GroupMuon},
			TensorSpec{Name: p + "v_proj.weight", Rows: kvDim, Cols: d, NDim: 2, Group: GroupMuon},
			TensorSpec{Name: p + "o_proj.weight", Rows: d, Cols: qDim, NDim: 2, Group: GroupMuon},
			TensorSpec{Name: p + "gate_proj.weight", Rows: i, Cols: d, NDim: 2, Group: GroupMuon},
			TensorSpec{Name: p + "up_proj.weight", Rows: i, Cols: d, NDim: 2, Group: GroupMuon},
			TensorSpec{Name: p + "down_proj.weight", Rows: d, Cols: i, NDim: 2, Group: GroupMuon},
			TensorSpec{Name: p + "input_layernorm", Rows: d, Cols: 1, NDim: 1, Group: GroupAdam},
			TensorSpec{Name: p + "post_attn_layernorm", Rows: d, Cols: 1, NDim: 1, Group: GroupAdam},
			TensorSpec{Name: p + "post_attention_layernorm", Rows: d, Cols: 1, NDim: 1, Group: GroupAdam},
			TensorSpec{Name: p + "post_mlp_layernorm", Rows: d, Cols: 1, NDim: 1, Group: GroupAdam},
			TensorSpec{Name: p + "q_norm", Rows: hd, Cols: 1, NDim: 1, Group: GroupAdam},
			TensorSpec{Name: p + "k_norm", Rows: hd, Cols: 1, NDim: 1, Group: GroupAdam},
		)
	}
	specs = append(specs,
		TensorSpec{Name: "norm", Rows: d, Cols: 1, NDim: 1, Group: GroupAdam},
		TensorSpec{Name: "lm_head.weight", Rows: cfg.Vocab, Cols: d, NDim: 2, Group: GroupHead},
	)
	return specs
}

// LayerWeights holds FP32 parameter slices for one transformer block.
type LayerWeights struct {
	QProj             []float32 // [Heads*HeadDim, Hidden]
	KProj             []float32 // [KVHeads*HeadDim, Hidden]
	VProj             []float32 // [KVHeads*HeadDim, Hidden]
	OProj             []float32 // [Hidden, Heads*HeadDim]
	GateProj          []float32 // [Inter, Hidden]
	UpProj            []float32 // [Inter, Hidden]
	DownProj          []float32 // [Hidden, Inter]
	InputLayerNorm    []float32 // [Hidden]
	PostAttnLayerNorm []float32 // [Hidden]
	PostAttentionNorm []float32 // [Hidden]
	PostMLPLayerNorm  []float32 // [Hidden]
	QNorm             []float32 // [HeadDim]
	KNorm             []float32 // [HeadDim]
}

// Weights holds all FP32 master weights for a Qwen3 model in row-major order.
type Weights struct {
	Config Config
	Embed  []float32 // [Vocab, Hidden]
	Layers []LayerWeights
	Norm   []float32 // [Hidden]
	LMHead []float32 // [Vocab, Hidden]
}

// NewWeights allocates zero-initialized weights for cfg (with all 1D norm
// weights initialized to 1.0).
func NewWeights(cfg Config) (*Weights, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	d := cfg.Hidden
	i := cfg.Inter
	qDim := cfg.Heads * cfg.HeadDim
	kvDim := cfg.KVHeads * cfg.HeadDim
	hd := cfg.HeadDim

	ones := func(n int) []float32 {
		s := make([]float32, n)
		for k := range s {
			s[k] = 1.0
		}
		return s
	}

	w := &Weights{
		Config: cfg,
		Embed:  make([]float32, cfg.Vocab*d),
		Layers: make([]LayerWeights, cfg.Layers),
		Norm:   ones(d),
		LMHead: make([]float32, cfg.Vocab*d),
	}
	for l := 0; l < cfg.Layers; l++ {
		w.Layers[l] = LayerWeights{
			QProj:             make([]float32, qDim*d),
			KProj:             make([]float32, kvDim*d),
			VProj:             make([]float32, kvDim*d),
			OProj:             make([]float32, d*qDim),
			GateProj:          make([]float32, i*d),
			UpProj:            make([]float32, i*d),
			DownProj:          make([]float32, d*i),
			InputLayerNorm:    ones(d),
			PostAttnLayerNorm: ones(d),
			PostAttentionNorm: ones(d),
			PostMLPLayerNorm:  ones(d),
			QNorm:             ones(hd),
			KNorm:             ones(hd),
		}
	}
	return w, nil
}

// Clone returns a deep copy of w.
func (w *Weights) Clone() *Weights {
	cp := func(s []float32) []float32 {
		out := make([]float32, len(s))
		copy(out, s)
		return out
	}
	out := &Weights{
		Config: w.Config,
		Embed:  cp(w.Embed),
		Layers: make([]LayerWeights, len(w.Layers)),
		Norm:   cp(w.Norm),
		LMHead: cp(w.LMHead),
	}
	for l, lw := range w.Layers {
		out.Layers[l] = LayerWeights{
			QProj:             cp(lw.QProj),
			KProj:             cp(lw.KProj),
			VProj:             cp(lw.VProj),
			OProj:             cp(lw.OProj),
			GateProj:          cp(lw.GateProj),
			UpProj:            cp(lw.UpProj),
			DownProj:          cp(lw.DownProj),
			InputLayerNorm:    cp(lw.InputLayerNorm),
			PostAttnLayerNorm: cp(lw.PostAttnLayerNorm),
			PostAttentionNorm: cp(lw.PostAttentionNorm),
			PostMLPLayerNorm:  cp(lw.PostMLPLayerNorm),
			QNorm:             cp(lw.QNorm),
			KNorm:             cp(lw.KNorm),
		}
	}
	return out
}

// Tensor returns the backing slice for the named PyTorch state_dict tensor.
func (w *Weights) Tensor(name string) ([]float32, bool) {
	switch name {
	case "embed.weight":
		return w.Embed, true
	case "norm":
		return w.Norm, true
	case "lm_head.weight":
		return w.LMHead, true
	}
	var layer int
	var field string
	if n, err := fmt.Sscanf(name, "layers.%d.%s", &layer, &field); err == nil && n == 2 {
		if layer < 0 || layer >= len(w.Layers) {
			return nil, false
		}
		lw := &w.Layers[layer]
		switch field {
		case "q_proj.weight":
			return lw.QProj, true
		case "k_proj.weight":
			return lw.KProj, true
		case "v_proj.weight":
			return lw.VProj, true
		case "o_proj.weight":
			return lw.OProj, true
		case "gate_proj.weight":
			return lw.GateProj, true
		case "up_proj.weight":
			return lw.UpProj, true
		case "down_proj.weight":
			return lw.DownProj, true
		case "input_layernorm":
			return lw.InputLayerNorm, true
		case "post_attn_layernorm":
			return lw.PostAttnLayerNorm, true
		case "post_attention_layernorm":
			return lw.PostAttentionNorm, true
		case "post_mlp_layernorm":
			return lw.PostMLPLayerNorm, true
		case "q_norm":
			return lw.QNorm, true
		case "k_norm":
			return lw.KNorm, true
		}
	}
	return nil, false
}

// GroupRelL2Diff computes the relative L2 difference ||a - b||_2 / max(||b||_2, 1e-12)
// separately for the muon, head, and adam parameter groups.
func GroupRelL2Diff(a, b *Weights) (muon, head, adam float64, err error) {
	if a.Config != b.Config {
		return 0, 0, 0, fmt.Errorf("qwen3: config mismatch between weights")
	}
	var diffSq [4]float64
	var refSq [4]float64
	for _, spec := range TensorSpecs(a.Config) {
		ta, okA := a.Tensor(spec.Name)
		tb, okB := b.Tensor(spec.Name)
		if !okA || !okB || len(ta) != len(tb) {
			return 0, 0, 0, fmt.Errorf("qwen3: missing or mismatched tensor %q", spec.Name)
		}
		var ds, rs float64
		for i := range ta {
			d := float64(ta[i]) - float64(tb[i])
			r := float64(tb[i])
			ds += d * d
			rs += r * r
		}
		diffSq[spec.Group] += ds
		refSq[spec.Group] += rs
	}
	rel := func(g ParamGroup) float64 {
		den := math.Sqrt(refSq[g])
		if den < 1e-12 {
			den = 1e-12
		}
		return math.Sqrt(diffSq[g]) / den
	}
	return rel(GroupMuon), rel(GroupHead), rel(GroupAdam), nil
}
