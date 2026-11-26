package plan

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// A WeightFormat says how a weight matrix W [N, K] is stored in memory.
type WeightFormat uint8

const (
	WeightBF16 WeightFormat = iota + 1
	WeightBF16HiLo
	WeightNVFP4
	WeightE4M3
)

func (w WeightFormat) String() string {
	switch w {
	case WeightBF16:
		return "bf16"
	case WeightBF16HiLo:
		return "bf16hilo"
	case WeightNVFP4:
		return "nvfp4"
	case WeightE4M3:
		return "e4m3"
	}
	return fmt.Sprintf("WeightFormat(%d)", uint8(w))
}

// Execution mode names selected for layer compilation.
const (
	ModePersistentMegakernel = "persistent_megakernel"
	ModeStreamKWarpSpec      = "streamk_warpspec"
	ModeMultiLaunch          = "multi_launch"
)

// SelectLayerExecutionMode returns the execution mode for a layer at batchM.
func SelectLayerExecutionMode(batchM int) string {
	switch {
	case batchM <= 8:
		return ModePersistentMegakernel
	case batchM >= 64:
		return ModeStreamKWarpSpec
	default:
		return ModeMultiLaunch
	}
}

// AttentionType classifies the attention block structure of a layer.
type AttentionType string

const (
	AttentionGQA      AttentionType = "gqa"
	AttentionGatedGQA AttentionType = "gated_gqa"
	AttentionMLA      AttentionType = "mla"
)

// FFNType classifies the feed-forward network structure of a layer.
type FFNType string

const (
	FFNSwiGLU    FFNType = "swiglu"
	FFNRoutedMoE FFNType = "routed_moe"
)

// ArchConfig describes a transformer decoder architecture (dense GQA or
// routed MoE, optional gated attention and QK norm, BF16/E4M3/NVFP4 weights)
// for layer compilation and cost estimation. [ArchConfigFromFacts] fills it
// from a [modelfacts.Model]; it carries no RoPE facts.
type ArchConfig struct {
	HiddenSize          int        `json:"hidden_size"`
	IntermediateSize    int        `json:"intermediate_size"`
	MoEIntermediateSize int        `json:"moe_intermediate_size,omitempty"`
	NumHiddenLayers     int        `json:"num_hidden_layers"`
	NumAttentionHeads   int        `json:"num_attention_heads"`
	NumKeyValueHeads    int        `json:"num_key_value_heads"`
	HeadDim             int        `json:"head_dim,omitempty"`
	NumLocalExperts     int        `json:"num_local_experts,omitempty"`
	NumExperts          int        `json:"num_experts,omitempty"`
	NumExpertsPerTok    int        `json:"num_experts_per_tok,omitempty"`
	RMSNormEps          float32    `json:"rms_norm_eps,omitempty"`
	QKNorm              bool       `json:"qk_norm,omitempty"`
	AttentionGate       bool       `json:"attention_gate,omitempty"`
	WeightDType         cuda.DType `json:"-"` // BF16, E4M3, E2M1 (inferred from quantization_config or explicit)
	KVDType             cuda.DType `json:"-"` // BF16 or E4M3
}

// ArchConfigFromFacts summarizes m as an [ArchConfig] for
// [BuildLayerProgram]. Every layer must agree on the facts ArchConfig
// carries, and m must not need what the compiled layer leaves out; see
// archCaps for each fact.
func ArchConfigFromFacts(m *modelfacts.Model) (ArchConfig, error) {
	if err := m.Validate(); err != nil {
		return ArchConfig{}, fmt.Errorf("arch config: %w", err)
	}
	if err := archCaps.Check(m); err != nil {
		return ArchConfig{}, err
	}
	l0 := m.Layers[0]
	c := ArchConfig{
		HiddenSize:        m.Hidden,
		IntermediateSize:  l0.MLP.Intermediate,
		NumHiddenLayers:   len(m.Layers),
		NumAttentionHeads: l0.Heads,
		NumKeyValueHeads:  l0.KVHeads,
		HeadDim:           l0.HeadDim,
		RMSNormEps:        float32(l0.AttnNorm.Eps),
		AttentionGate:     l0.Attention.OutputGate,
		WeightDType:       formatDType[m.Weights],
		KVDType:           formatDType[m.KVCache],
	}
	if e := l0.MLP.Experts; e != nil {
		c.NumExperts, c.NumExpertsPerTok, c.MoEIntermediateSize = e.Count, e.TopK, e.Intermediate
	}
	for i := range m.Layers {
		if err := archLayerFits(&m.Layers[i], &c); err != nil {
			return ArchConfig{}, fmt.Errorf("arch config: layer %d: %w", i, err)
		}
	}
	return ValidateArchConfig(c)
}

var formatDType = map[string]cuda.DType{"bf16": cuda.BF16, "e4m3": cuda.E4M3, "nvfp4": cuda.E2M1}

// archCaps records what [ArchConfigFromFacts] and [BuildLayerProgram] do
// with each fact. The compiled layer binds weights to fixed input slots,
// so tensor names are ignored. Facts it would compute wrongly are refused,
// except where refusing would refuse every checkpoint egcompile serves:
// those are ignored, and their reasons begin "owed:".
var archCaps = &modelfacts.Caps{
	Name: "arch config",
	Fields: map[string]modelfacts.Cap{
		"hidden": modelfacts.Lower(),
		"vocab":  modelfacts.Ignore("the compiled layer has no embedding or output head"),
		// E4M3 weights compile as BF16, and with an E4M3 cache fail to.
		"weights":        modelfacts.Only("bf16", "nvfp4"),
		"weight_format":  modelfacts.Only(),
		"mtp":            modelfacts.Only(),
		"kv_cache":       modelfacts.Ignore("owed: the compiled attention reads an E4M3 cache whatever the record says"),
		"embed_scale":    modelfacts.Ignore("the compiled layer has no embedding or output head"),
		"visits.ordinal": modelfacts.Only(),
		"visits.layer":   modelfacts.Only(),
		"visits.kv_slot": modelfacts.Only(),

		"layers.kind":            modelfacts.Only(modelfacts.LayerKind(""), modelfacts.LayerAttention),
		"layers.gated_delta_net": modelfacts.Only(),
		"layers.heads":           modelfacts.Lower(),
		"layers.kv_heads":        modelfacts.Lower(),
		// BuildLayerProgram sizes q, the caches and attention with
		// cudalower.HeadDim, not ArchConfig.HeadDim.
		"layers.head_dim": modelfacts.Only(64),

		"layers.attn_norm.weight": modelfacts.Ignore("bound to slot attn_norm_w"),
		"layers.attn_norm.eps":    modelfacts.Lower(),
		"layers.attn_norm.offset": modelfacts.Only(0.0),
		"layers.attn_norm.dtype":  modelfacts.Only(""),
		"layers.post_attn_norm":   modelfacts.Only(),
		"layers.mlp_norm.weight":  modelfacts.Ignore("bound to slot ffn_norm_w"),
		// archLayerFits requires it to equal attn_norm.eps.
		"layers.mlp_norm.eps":    modelfacts.Lower(),
		"layers.mlp_norm.offset": modelfacts.Only(0.0),
		"layers.mlp_norm.dtype":  modelfacts.Only(""),
		"layers.post_mlp_norm":   modelfacts.Only(),
		// The compiled layer normalizes all of q as one row with the
		// attention norm's eps and computes no k; the facts' norms are
		// per head, on q and k.
		"layers.qk_norm": modelfacts.Only(),

		"layers.q.weight": modelfacts.Ignore("bound to slot wq"),
		"layers.q.bias":   modelfacts.Only(""),
		"layers.k.weight": modelfacts.Ignore("the compiled layer reads k from k_cache"),
		"layers.k.bias":   modelfacts.Only(""),
		"layers.v.weight": modelfacts.Ignore("the compiled layer reads v from v_cache"),
		"layers.v.bias":   modelfacts.Only(""),
		"layers.o.weight": modelfacts.Ignore("bound to slot wo"),
		"layers.o.bias":   modelfacts.Only(""),

		"layers.rope": modelfacts.Ignore("owed: the compiled layer applies no RoPE to q"),

		// cudalower.PagedAttention scales scores by 1/sqrt(cudalower.HeadDim).
		"layers.attention.scale":          modelfacts.Only(0.125),
		"layers.attention.scale_expr":     modelfacts.Only(),
		"layers.attention.sliding_window": modelfacts.Only(0),
		"layers.attention.packed_q_gate":  modelfacts.Only(false),
		"layers.attention.output_gate":    modelfacts.Lower(),
		"layers.attention.softcap":        modelfacts.Only(0.0),
		"layers.attention.sinks":          modelfacts.Only(""),

		"layers.residual":                  modelfacts.Only(1.0),
		"layers.mlp.activation":            modelfacts.Only(modelfacts.ActivationSiLU),
		"layers.mlp.intermediate":          modelfacts.Lower(),
		"layers.mlp.gate.weight":           modelfacts.Ignore("bound to slot w_gate_up; archLayerFits refuses it beside experts"),
		"layers.mlp.gate.bias":             modelfacts.Only(""),
		"layers.mlp.up.weight":             modelfacts.Ignore("bound to slot w_gate_up"),
		"layers.mlp.up.bias":               modelfacts.Only(""),
		"layers.mlp.down.weight":           modelfacts.Ignore("bound to slot w_down"),
		"layers.mlp.down.bias":             modelfacts.Only(""),
		"layers.mlp.shared_expert_gate":    modelfacts.Only(),
		"layers.mlp.experts.weight_format": modelfacts.Only(""),
		"layers.mlp.experts.tensor_prefix": modelfacts.Only(""),
		"layers.mlp.experts":               modelfacts.Lower(),
		"layers.mlp.experts.count":         modelfacts.Lower(),
		"layers.mlp.experts.top_k":         modelfacts.Lower(),
		"layers.mlp.experts.intermediate":  modelfacts.Lower(),
		"layers.mlp.experts.router":        modelfacts.Ignore("bound to slot router_logits"),
		// BuildLayerProgram routes with a fixed cudalower.RowTopK:
		// sigmoid scores, normalized and unscaled.
		"layers.mlp.experts.score":             modelfacts.Only(modelfacts.ScoreSigmoid),
		"layers.mlp.experts.selection_bias":    modelfacts.Ignore("bound to slot router_bias"),
		"layers.mlp.experts.selection_bias_on": modelfacts.Only(""),
		"layers.mlp.experts.normalize":         modelfacts.Only(true),
		"layers.mlp.experts.normalize_eps":     modelfacts.Only(0.0),
		"layers.mlp.experts.scale":             modelfacts.Only(1.0),
		"layers.mlp.experts.router_dtype":      modelfacts.Only(""),
		"layers.mlp.experts.combine_dtype":     modelfacts.Only(""),
	},
}

// archLayerFits reports how l differs from c, or pairs facts the compiled
// layer cannot: archCaps refuses each fact alone.
func archLayerFits(l *modelfacts.Layer, c *ArchConfig) error {
	var experts [3]int
	if e := l.MLP.Experts; e != nil {
		experts = [3]int{e.Count, e.TopK, e.Intermediate}
	}
	switch {
	case l.Heads != c.NumAttentionHeads || l.KVHeads != c.NumKeyValueHeads || l.HeadDim != c.HeadDim:
		return fmt.Errorf("heads %d/%d×%d differ from layer 0", l.Heads, l.KVHeads, l.HeadDim)
	case l.MLP.Intermediate != c.IntermediateSize || experts != [3]int{c.NumExperts, c.NumExpertsPerTok, c.MoEIntermediateSize}:
		return fmt.Errorf("mlp sizes differ from layer 0")
	case l.Attention.OutputGate != c.AttentionGate:
		return fmt.Errorf("output gate differs from layer 0")
	case float32(l.AttnNorm.Eps) != c.RMSNormEps || float32(l.MLPNorm.Eps) != c.RMSNormEps:
		return fmt.Errorf("norm eps differs from layer 0")
	case l.MLP.Experts != nil && l.MLP.Gate.Weight != "":
		return fmt.Errorf("shared experts are not compiled")
	}
	return nil
}

// IsMoE reports whether c configures a routed Mixture-of-Experts layer.
func (c ArchConfig) IsMoE() bool {
	return c.NumExperts > 0 || c.NumLocalExperts > 0
}

// AttentionKind returns the [AttentionType] of c.
func (c ArchConfig) AttentionKind() AttentionType {
	if c.AttentionGate {
		return AttentionGatedGQA
	}
	return AttentionGQA
}

// FFNKind returns the [FFNType] of c.
func (c ArchConfig) FFNKind() FFNType {
	if c.IsMoE() {
		return FFNRoutedMoE
	}
	return FFNSwiGLU
}

// WeightFormat returns the [WeightFormat] corresponding to c.WeightDType.
func (c ArchConfig) WeightFormat() WeightFormat {
	switch c.WeightDType {
	case cuda.E2M1:
		return WeightNVFP4
	case cuda.E4M3:
		return WeightE4M3
	default:
		return WeightBF16
	}
}

// ValidateArchConfig validates and normalizes c, filling defaults for
// NumKeyValueHeads, HeadDim, NumHiddenLayers, RMSNormEps, MoE expert counts,
// WeightDType, and KVDType.
func ValidateArchConfig(c ArchConfig) (ArchConfig, error) {
	if c.HiddenSize <= 0 {
		return c, fmt.Errorf("arch config: hidden_size %d must be positive", c.HiddenSize)
	}
	if c.NumAttentionHeads <= 0 {
		return c, fmt.Errorf("arch config: num_attention_heads %d must be positive", c.NumAttentionHeads)
	}
	if c.NumKeyValueHeads <= 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return c, fmt.Errorf("arch config: num_attention_heads %d not divisible by num_key_value_heads %d",
			c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.HeadDim <= 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	if c.NumHiddenLayers <= 0 {
		c.NumHiddenLayers = 1
	}
	if c.RMSNormEps <= 0 {
		c.RMSNormEps = 1e-5
	}
	if c.NumLocalExperts == 0 && c.NumExperts > 0 {
		c.NumLocalExperts = c.NumExperts
	}
	if c.NumExperts == 0 && c.NumLocalExperts > 0 {
		c.NumExperts = c.NumLocalExperts
	}
	if c.IsMoE() {
		if c.NumExpertsPerTok <= 0 {
			c.NumExpertsPerTok = min(2, c.NumExperts)
		}
		if c.MoEIntermediateSize <= 0 {
			c.MoEIntermediateSize = c.IntermediateSize
		}
		if c.MoEIntermediateSize <= 0 {
			return c, fmt.Errorf("arch config: moe_intermediate_size must be positive")
		}
	} else if c.IntermediateSize <= 0 {
		return c, fmt.Errorf("arch config: intermediate_size %d must be positive", c.IntermediateSize)
	}
	if c.WeightDType == 0 {
		c.WeightDType = cuda.BF16
	}
	if c.KVDType == 0 {
		if c.WeightDType == cuda.E4M3 || c.WeightDType == cuda.E2M1 {
			c.KVDType = cuda.E4M3
		} else {
			c.KVDType = cuda.BF16
		}
	}
	return c, nil
}

// LayerOpKind identifies a logical operator stage in a [LayerProgram].
type LayerOpKind string

const (
	OpRMSNorm             LayerOpKind = "rmsnorm"
	OpQProj               LayerOpKind = "q_proj"
	OpQKNorm              LayerOpKind = "qk_norm"
	OpGateProj            LayerOpKind = "attn_gate_proj"
	OpPagedAttention      LayerOpKind = "paged_attention"
	OpGatedPagedAttention LayerOpKind = "gated_paged_attention"
	OpOProj               LayerOpKind = "o_proj"
	OpResidualAdd         LayerOpKind = "residual_add"
	OpGateUpProj          LayerOpKind = "gate_up_proj"
	OpSwiGLU              LayerOpKind = "swiglu"
	OpDownProj            LayerOpKind = "down_proj"
	OpMoERouteTopK        LayerOpKind = "moe_route_topk"
	OpMoEExpertAlign      LayerOpKind = "moe_expert_align"
	OpMoEGroupedGateUp    LayerOpKind = "moe_grouped_gate_up"
	OpMoEGroupedDown      LayerOpKind = "moe_grouped_down"
	OpMoEExpertSum        LayerOpKind = "moe_expert_sum"
	OpResidualRMSNorm     LayerOpKind = "residual_rmsnorm"
)

// A LayerOp describes one operator node in a [LayerProgram].
type LayerOp struct {
	Name    string      `json:"name"`
	Kind    LayerOpKind `json:"kind"`
	Inputs  []string    `json:"inputs"`
	Outputs []string    `json:"outputs"`
	M       int         `json:"m,omitempty"`
	N       int         `json:"n,omitempty"`
	K       int         `json:"k,omitempty"`
}

// LayerProgram is an alias for [TermProgram].
type LayerProgram = TermProgram

func buildLayerOps(cfg ArchConfig, batchM, seqLen int) []LayerOp {
	H := cfg.HiddenSize
	qDim := cfg.NumAttentionHeads * 64
	var ops []LayerOp
	ops = append(ops,
		LayerOp{Name: "attn_rmsnorm", Kind: OpRMSNorm, Inputs: []string{"x", "attn_norm_w"}, Outputs: []string{"norm1"}, M: batchM, K: H},
		LayerOp{Name: "q_proj", Kind: OpQProj, Inputs: []string{"norm1", "wq"}, Outputs: []string{"q"}, M: batchM, N: qDim, K: H},
	)
	if cfg.QKNorm {
		ops = append(ops, LayerOp{Name: "qk_norm", Kind: OpQKNorm, Inputs: []string{"q", "qk_norm_w"}, Outputs: []string{"q_normed"}, M: batchM, K: qDim})
	}
	if cfg.AttentionGate {
		ops = append(ops,
			LayerOp{Name: "attn_gate_proj", Kind: OpGateProj, Inputs: []string{"norm1", "w_attn_gate"}, Outputs: []string{"attn_gate"}, M: batchM, N: qDim, K: H},
			LayerOp{Name: "paged_attn", Kind: OpGatedPagedAttention, Inputs: []string{"q", "k_cache", "v_cache", "page_table", "seqlens", "attn_gate"}, Outputs: []string{"attn_out"}, M: batchM, N: qDim, K: seqLen},
		)
	} else {
		ops = append(ops,
			LayerOp{Name: "paged_attn", Kind: OpPagedAttention, Inputs: []string{"q", "k_cache", "v_cache", "page_table", "seqlens"}, Outputs: []string{"attn_out"}, M: batchM, N: qDim, K: seqLen},
		)
	}
	ops = append(ops,
		LayerOp{Name: "o_proj", Kind: OpOProj, Inputs: []string{"attn_out", "wo"}, Outputs: []string{"o_out"}, M: batchM, N: H, K: qDim},
		LayerOp{Name: "attn_residual", Kind: OpResidualAdd, Inputs: []string{"o_out", "x"}, Outputs: []string{"h1"}, M: batchM, K: H},
		LayerOp{Name: "ffn_rmsnorm", Kind: OpRMSNorm, Inputs: []string{"h1", "ffn_norm_w"}, Outputs: []string{"norm2"}, M: batchM, K: H},
	)
	if cfg.IsMoE() {
		I := cfg.MoEIntermediateSize
		ops = append(ops,
			LayerOp{Name: "moe_topk", Kind: OpMoERouteTopK, Inputs: []string{"router_logits", "router_bias"}, Outputs: []string{"expert_ids", "expert_weights"}, M: batchM, K: cfg.NumExperts},
			LayerOp{Name: "moe_align", Kind: OpMoEExpertAlign, Inputs: []string{"expert_ids", "local_start"}, Outputs: []string{"offsets", "rows", "slots"}, M: batchM},
			LayerOp{Name: "moe_w13", Kind: OpMoEGroupedGateUp, Inputs: []string{"norm2", "w13", "offsets", "rows"}, Outputs: []string{"moe_inter"}, M: batchM, N: 2 * I, K: H},
			LayerOp{Name: "moe_w2", Kind: OpMoEGroupedDown, Inputs: []string{"moe_inter", "w2", "offsets"}, Outputs: []string{"moe_down"}, M: batchM, N: H, K: I},
			LayerOp{Name: "moe_sum", Kind: OpMoEExpertSum, Inputs: []string{"moe_down", "post_expert_w", "slots", "expert_weights"}, Outputs: []string{"mlp_out"}, M: batchM, K: H},
		)
	} else {
		I := cfg.IntermediateSize
		ops = append(ops,
			LayerOp{Name: "gate_up_proj", Kind: OpGateUpProj, Inputs: []string{"norm2", "w_gate_up"}, Outputs: []string{"gate_up"}, M: batchM, N: 2 * I, K: H},
			LayerOp{Name: "swiglu", Kind: OpSwiGLU, Inputs: []string{"gate_up"}, Outputs: []string{"mlp_act"}, M: batchM, K: I},
			LayerOp{Name: "down_proj", Kind: OpDownProj, Inputs: []string{"mlp_act", "w_down"}, Outputs: []string{"mlp_out"}, M: batchM, N: H, K: I},
		)
	}
	ops = append(ops,
		LayerOp{Name: "post_residual_rmsnorm", Kind: OpResidualRMSNorm, Inputs: []string{"mlp_out", "h1", "post_norm_w"}, Outputs: []string{"out"}, M: batchM, K: H},
	)
	return ops
}

// A CostEstimate records the roofline traffic, FLOPs, estimated latency, and
// selected schedule of one kernel step in a compiled plan.
type CostEstimate struct {
	Name        string  `json:"name"`
	Op          string  `json:"op"`
	Schedule    string  `json:"schedule,omitempty"`
	Bytes       uint64  `json:"bytes"`
	FLOPs       uint64  `json:"flops"`
	EstimatedNs float64 `json:"estimated_ns"`
}

// LayerCostBreakdown aggregates per-step [CostEstimate] metrics for a layer.
//
// MemoryGBps and TensorTFLOPS are the device ceilings the estimate divides
// by, and ComputeCeiling says where TensorTFLOPS came from. When the device
// has no tensor peak, TensorTFLOPS is zero, ComputeCeiling says it is
// unknown, and each step's EstimatedNs is its memory time only, a lower
// bound.
type LayerCostBreakdown struct {
	Device         string         `json:"device"`
	Mode           string         `json:"mode"`
	MemoryGBps     float64        `json:"memory_gbps"`
	TensorTFLOPS   float64        `json:"tensor_tflops"`
	ComputeCeiling string         `json:"compute_ceiling"`
	Steps          []CostEstimate `json:"steps"`
	TotalBytes     uint64         `json:"total_bytes"`
	TotalFLOPs     uint64         `json:"total_flops"`
	TotalNs        float64        `json:"total_ns"`
	ArithmeticI    float64        `json:"arithmetic_intensity"`
}

// EstimateLayerCost computes an analytical roofline breakdown for prog on
// device, a product cudaroofline holds a measured ceiling for, such as
// "NVIDIA H200". It divides memory traffic by the device's bandwidth and
// FLOPs by its BF16 tensor peak; a device with no ceiling is an error, and
// one with no tensor peak is costed by memory alone (see
// [LayerCostBreakdown]).
func EstimateLayerCost(cfg ArchConfig, batchM, seqLen int, device string) (*LayerCostBreakdown, error) {
	prog, err := BuildLayerProgram(cfg, batchM, seqLen)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(device) == "" {
		return nil, errors.New("estimate layer cost: no device")
	}
	ceil, err := diag.LookupDeviceCeiling(device, diag.DeviceResident)
	if err != nil {
		return nil, fmt.Errorf("estimate layer cost: %w", err)
	}
	bw := ceil.PeakMemoryGBps
	tflops, prov, err := diag.NewModelWithCeiling(ceil).PeakTFLOPSFor(diag.BF16Tensor)
	computeCeiling := fmt.Sprintf("bf16_tensor %.2f TFLOPS (%s)", tflops, prov)
	if err != nil {
		tflops = 0
		computeCeiling = "unknown: " + err.Error()
	}
	const launchNs = 2000.0
	wBits := max(prog.Config.WeightDType.Bits(), 4)
	var (
		steps      []CostEstimate
		totalBytes uint64
		totalFLOPs uint64
		totalNs    float64
	)
	for _, op := range prog.Ops {
		b, f := opTraffic(prog.Config, op, wBits)
		ns := float64(b) / bw
		if tflops > 0 {
			ns = math.Max(ns, float64(f)/(tflops*1000.0))
		}
		ns += launchNs
		steps = append(steps, CostEstimate{
			Name:        op.Name,
			Op:          string(op.Kind),
			Bytes:       b,
			FLOPs:       f,
			EstimatedNs: ns,
		})
		totalBytes += b
		totalFLOPs += f
		totalNs += ns
	}
	var ai float64
	if totalBytes > 0 {
		ai = float64(totalFLOPs) / float64(totalBytes)
	}
	return &LayerCostBreakdown{
		Device:         device,
		Mode:           SelectLayerExecutionMode(batchM),
		MemoryGBps:     bw,
		TensorTFLOPS:   tflops,
		ComputeCeiling: computeCeiling,
		Steps:          steps,
		TotalBytes:     totalBytes,
		TotalFLOPs:     totalFLOPs,
		TotalNs:        totalNs,
		ArithmeticI:    ai,
	}, nil
}

// opTraffic returns the bytes op moves and the FLOPs it performs, with
// weights wBits wide. It depends on no device.
func opTraffic(cfg ArchConfig, op LayerOp, wBits int) (bytes, flops uint64) {
	switch op.Kind {
	case OpQProj, OpGateProj, OpOProj, OpGateUpProj, OpDownProj, OpMoEGroupedGateUp, OpMoEGroupedDown:
		wBytes := uint64(op.N * op.K * wBits / 8)
		xBytes := uint64(op.M * op.K * 2)
		outBytes := uint64(op.M * op.N * 2)
		return wBytes + xBytes + outBytes, uint64(2 * op.M * op.N * op.K)
	case OpPagedAttention, OpGatedPagedAttention:
		return uint64(op.M * op.K * cfg.NumKeyValueHeads * 64 * 2),
			uint64(op.M * cfg.NumAttentionHeads * op.K * 4 * 64)
	default:
		return uint64(op.M * max(op.K, 64) * 4), uint64(op.M * max(op.K, 64) * 4)
	}
}

// layerTraffic returns the bytes and FLOPs of one pass of cfg's layer at
// batchM and seqLen, as [EstimateLayerCost] counts them.
func layerTraffic(cfg ArchConfig, batchM, seqLen int) (bytes, flops uint64, err error) {
	prog, err := BuildLayerProgram(cfg, batchM, seqLen)
	if err != nil {
		return 0, 0, err
	}
	wBits := max(prog.Config.WeightDType.Bits(), 4)
	for _, op := range prog.Ops {
		b, f := opTraffic(prog.Config, op, wBits)
		bytes += b
		flops += f
	}
	return bytes, flops, nil
}

// MultiBucketConfig configures multi-bucket M compilation.
type MultiBucketConfig struct {
	Config  ArchConfig
	Buckets []int
	SeqLen  int
	Device  string
}

// ValidateBuckets deduplicates and sorts positive M buckets in ascending order.
func ValidateBuckets(buckets []int) ([]int, error) {
	if len(buckets) == 0 {
		return nil, fmt.Errorf("compile multi-bucket layer: empty buckets")
	}
	seen := make(map[int]bool, len(buckets))
	var sorted []int
	for _, m := range buckets {
		if m <= 0 {
			return nil, fmt.Errorf("compile multi-bucket layer: bucket M %d must be positive", m)
		}
		if !seen[m] {
			seen[m] = true
			sorted = append(sorted, m)
		}
	}
	slices.Sort(sorted)
	return sorted, nil
}

// BucketPlanSpec holds the emitted source and metadata of one M bucket for
// [BuildMultiBucketDispatcherSource].
type BucketPlanSpec struct {
	M          int
	PlanName   string
	Mode       string
	TotalNs    float64
	PlanSource string
}

// BuildMultiBucketDispatcherSource emits a combined C++ translation unit
// containing all bucket plans and the dispatch_layer_m / dispatch_layer_m_c
// entry points.
func BuildMultiBucketDispatcherSource(prelude string, buckets []BucketPlanSpec, params, callArgs []string) string {
	var b strings.Builder
	b.WriteString(prelude)

	for _, bk := range buckets {
		pSrc := strings.TrimPrefix(bk.PlanSource, prelude)
		fmt.Fprintf(&b, "\n// === Bucket M <= %d (mode: %s, est: %.1f ns) ===\n", bk.M, bk.Mode, bk.TotalNs)
		b.WriteString(pSrc)
	}

	paramSig := strings.Join(append([]string{"int M"}, params...), ", ")
	argList := strings.Join(callArgs, ", ")

	fmt.Fprintf(&b, "\ninline void dispatch_layer_m(%s, cudaStream_t stream) {\n", paramSig)
	for i, bk := range buckets {
		runFn := fmt.Sprintf("%s_run", bk.PlanName)
		if i < len(buckets)-1 {
			fmt.Fprintf(&b, "    if (M <= %d) {\n        %s(%s, stream);\n        return;\n    }\n", bk.M, runFn, argList)
		} else {
			fmt.Fprintf(&b, "    %s(%s, stream);\n", runFn, argList)
		}
	}
	b.WriteString("}\n")
	fmt.Fprintf(&b, "\nextern \"C\" void dispatch_layer_m_c(%s, cudaStream_t stream) {\n    dispatch_layer_m(M, %s, stream);\n}\n",
		paramSig, argList)
	return b.String()
}
