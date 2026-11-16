package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// Vera Rubin target constants, from the CUDA 13.4 toolkit: nvcc lists
// compute_107, and ptxas requires PTX ISA 9.4 for sm_107a.
const (
	// ArchRubin is the Vera Rubin GPU architecture target identifier.
	ArchRubin = "sm_107a"

	// RubinPTXVersion is the PTX ISA version targeting Vera Rubin (sm_107a).
	RubinPTXVersion = "9.4"
)

// rubinMaxClusterSize is the largest cluster the Rubin lowering requests:
// cudadevicetable's portable cluster size for Rubin. Its non-portable
// limit is unknown, so nothing larger is assumed.
func rubinMaxClusterSize() (int, error) {
	p, err := devicetable.LookupProfile("Rubin")
	if err != nil {
		return 0, fmt.Errorf("rubin cluster size: %w", err)
	}
	if !p.ClusterSize.Known() || p.ClusterSize.Value < 1 {
		return 0, fmt.Errorf("rubin cluster size: unknown: %s", p.ClusterSize.Note)
	}
	return int(p.ClusterSize.Value), nil
}

// RubinCrossLayerConfig configures multi-layer decoder megakernel lowering
// for Vera Rubin (ArchRubin / sm_107a / PTX 9.4) with vectorized
// f16x2/bf16x2 SIMD epilogue intrinsics and cluster barrier hints
// (barrier.cluster.arrive.relaxed.aligned).
type RubinCrossLayerConfig struct {
	// Name is the megakernel identifier (defaults to "rubin_sm107a_crosslayer_mega").
	Name string

	// NumLayers is the number of decoder layers to fuse (defaults to 2; must be >= 2).
	NumLayers int

	// Tokens is the decode token batch size M (defaults to 1; must be in 1..16).
	Tokens int

	// HiddenDim is the model hidden dimension H (defaults to 64; multiple of 64).
	HiddenDim int

	// QDim is the query projection dimension (defaults to HiddenDim).
	QDim int

	// KVDim is the key/value projection dimension (defaults to HiddenDim).
	KVDim int

	// IntermediateDim is the SwiGLU FFN intermediate dimension (defaults to HiddenDim).
	IntermediateDim int

	// Eps is the RMSNorm epsilon (defaults to 1e-5).
	Eps float32

	// ClusterSize is the cooperative CTA cluster rank (defaults to, and must
	// not exceed, cudadevicetable's portable Rubin cluster size; a power of
	// two).
	ClusterSize int

	// NVL144Ranks is the number of participating GPUs (defaults to 1). No
	// source this repository cites states a Rubin rack's GPU count, so no
	// upper bound is assumed.
	NVL144Ranks int

	// UseFP16x2Epilogue selects packed FP16x2/BF16x2 SIMD epilogue lowering
	// (add.rn.f16x2, fma.rn.bf16x2) in the generated Rubin PTX 9.4 preview.
	UseFP16x2Epilogue bool

	// RetainInterLayerOutputs keeps intermediate bridge RMSNorm outputs in Temps.
	RetainInterLayerOutputs bool
}

func (c RubinCrossLayerConfig) norm() (RubinCrossLayerConfig, error) {
	if c.Name == "" {
		c.Name = "rubin_sm107a_crosslayer_mega"
	}
	if !cIdent(c.Name) {
		return c, fmt.Errorf("rubin cross-layer megakernel: bad name %q", c.Name)
	}
	if c.NumLayers == 0 {
		c.NumLayers = 2
	}
	if c.NumLayers < 2 || c.NumLayers > 64 {
		return c, fmt.Errorf("rubin cross-layer megakernel %s: NumLayers %d must be in 2..64", c.Name, c.NumLayers)
	}
	if c.Tokens < 0 || c.Tokens > 16 {
		return c, fmt.Errorf("rubin cross-layer megakernel %s: Tokens %d must be in 1..16", c.Name, c.Tokens)
	}
	if c.Tokens == 0 {
		c.Tokens = 1
	}
	if c.HiddenDim == 0 {
		c.HiddenDim = 256
	}
	if c.HiddenDim < 64 || c.HiddenDim%64 != 0 {
		return c, fmt.Errorf("rubin cross-layer megakernel %s: HiddenDim %d must be a positive multiple of 64", c.Name, c.HiddenDim)
	}
	if c.QDim == 0 {
		c.QDim = c.HiddenDim
	}
	if c.KVDim == 0 {
		c.KVDim = max(c.HiddenDim/4, 64)
	}
	if c.IntermediateDim == 0 {
		c.IntermediateDim = c.HiddenDim
	}
	if c.QDim < 64 || c.QDim%64 != 0 || c.KVDim < 64 || c.KVDim%64 != 0 || c.IntermediateDim < 64 || c.IntermediateDim%64 != 0 {
		return c, fmt.Errorf("rubin cross-layer megakernel %s: QDim (%d), KVDim (%d), IntermediateDim (%d) must be positive multiples of 64",
			c.Name, c.QDim, c.KVDim, c.IntermediateDim)
	}
	if c.Eps <= 0 {
		c.Eps = 1e-5
	}
	maxCluster, err := rubinMaxClusterSize()
	if err != nil {
		return c, fmt.Errorf("rubin cross-layer megakernel %s: %w", c.Name, err)
	}
	if c.ClusterSize == 0 {
		c.ClusterSize = maxCluster
	}
	if n := c.ClusterSize; n < 1 || n > maxCluster || n&(n-1) != 0 {
		return c, fmt.Errorf("rubin cross-layer megakernel %s: ClusterSize %d must be a power of two in 1..%d",
			c.Name, c.ClusterSize, maxCluster)
	}
	if c.NVL144Ranks < 0 {
		return c, fmt.Errorf("rubin cross-layer megakernel %s: NVL144Ranks %d must be >= 1", c.Name, c.NVL144Ranks)
	}
	if c.NVL144Ranks == 0 {
		c.NVL144Ranks = 1
	}
	return c, nil
}

// BuildRubinCrossLayerMegakernel lowers a multi-layer decoder stack tuned for
// Vera Rubin (ArchRubin / sm_107a / PTX 9.4), fusing post-attention FFN stages
// (o_proj, residual RMSNorm, gate/up SwiGLU, down_proj, inter-layer bridge
// RMSNorm) and next-layer QKV projections across NumLayers layers.
func BuildRubinCrossLayerMegakernel(cfg RubinCrossLayerConfig) (*Plan, *Megakernel, error) {
	normCfg, err := cfg.norm()
	if err != nil {
		return nil, nil, err
	}

	layers := make([]DecoderLayerPlans, normCfg.NumLayers)
	for l := 0; l < normCfg.NumLayers; l++ {
		postPlan, qkvPlan, err := buildRubinLayerPlans(normCfg, l)
		if err != nil {
			return nil, nil, err
		}
		layers[l] = DecoderLayerPlans{
			LayerIndex: l,
			AttnIn:     qkvPlan,
			Post:       postPlan,
		}
	}

	stack, err := FuseDecoderLayerStack(layers, CrossLayerStackConfig{
		NamePrefix:         normCfg.Name,
		BridgeInput:        "xn",
		RetainBridgeOutput: normCfg.RetainInterLayerOutputs,
		Mega:               true,
		PackArena:          true,
	})
	if err != nil {
		return nil, nil, err
	}

	// Combine all boundary plans into a single cross-layer plan & persistent Megakernel
	// when NumLayers == 2, or chain all boundary plans across the stack.
	if len(stack.CrossBoundaries) == 0 {
		return nil, nil, fmt.Errorf("rubin cross-layer megakernel %s: no cross-layer boundaries produced", normCfg.Name)
	}
	combinedPlan := clonePlan(stack.CrossBoundaries[0])
	for i := 1; i < len(stack.CrossBoundaries); i++ {
		bPlan := stack.CrossBoundaries[i]
		seenIn := make(map[string]bool)
		for _, in := range combinedPlan.Inputs {
			seenIn[in.Name] = true
		}
		for _, in := range bPlan.Inputs {
			if !seenIn[in.Name] {
				seenIn[in.Name] = true
				combinedPlan.Inputs = append(combinedPlan.Inputs, cloneTensor(in))
			}
		}
		seenTmp := make(map[string]bool)
		for _, t := range combinedPlan.Temps {
			seenTmp[t.Name] = true
		}
		if combinedPlan.Output.Name != "" && !seenTmp[combinedPlan.Output.Name] {
			seenTmp[combinedPlan.Output.Name] = true
			combinedPlan.Temps = append(combinedPlan.Temps, cloneTensor(combinedPlan.Output))
		}
		for _, t := range bPlan.Temps {
			if !seenTmp[t.Name] {
				seenTmp[t.Name] = true
				combinedPlan.Temps = append(combinedPlan.Temps, cloneTensor(t))
			}
		}
		combinedPlan.Output = cloneTensor(bPlan.Output)
		combinedPlan.Kernels = append(combinedPlan.Kernels, bPlan.Kernels...)
	}
	combinedPlan.Name = normCfg.Name
	mega, err := combinedPlan.Megakernel(normCfg.Name)
	if err != nil {
		return nil, nil, fmt.Errorf("rubin cross-layer megakernel %s: %w", normCfg.Name, err)
	}
	return combinedPlan, &mega, nil
}

func buildRubinLayerPlans(cfg RubinCrossLayerConfig, layerIdx int) (postPlan *Plan, qkvPlan *Plan, err error) {
	m := cfg.Tokens
	h := max((cfg.HiddenDim+255)/256*256, 256)
	qDim := max((cfg.QDim+255)/256*256, 256)
	kvDim := max((cfg.KVDim+63)/64*64, 64)
	inter := max((cfg.IntermediateDim+255)/256*256, 256)

	bPost := NewBuilder()
	attn := bPost.Input("attn", BF16, m, qDim)
	x := bPost.Input("x", F32, m, h)
	wo := bPost.Input("w_o", BF16, h, qDim)
	hid := bPost.Map(MustLambda("(add $0 $1)"), bPost.MatMul(attn, wo), x)
	ffnNorm := bPost.Cast(BF16, bPost.RMSNorm(hid, bPost.Input("ffn_norm", F32, h), h, cfg.Eps))
	act := bPost.SwiGLU(bPost.MatMul(ffnNorm, bPost.Input("w_gu", BF16, 2*inter, h)))
	down := bPost.Map(MustLambda("(add $0 $1)"), bPost.MatMul(act, bPost.Input("w_down", BF16, h, inter)), hid)
	xnOut := bPost.Cast(BF16, bPost.RMSNorm(down, bPost.Input("next_norm", F32, h), h, cfg.Eps))

	postExpr, err := Optimize(bPost.G, xnOut)
	if err != nil {
		return nil, nil, fmt.Errorf("rubin layer %d optimize post: %w", layerIdx, err)
	}
	postPlan, err = Compile(postExpr, fmt.Sprintf("rubin_l%d_post", layerIdx), BF16)
	if err != nil {
		return nil, nil, fmt.Errorf("rubin layer %d compile post: %w", layerIdx, err)
	}

	bQKV := NewBuilder()
	xnIn := bQKV.Input("xn", BF16, m, h)
	wqkv := bQKV.Input("w_qkv", BF16, qDim+2*kvDim, h)
	qkv := bQKV.MatMul(xnIn, wqkv)
	qkvExpr, err := Optimize(bQKV.G, qkv)
	if err != nil {
		return nil, nil, fmt.Errorf("rubin layer %d optimize qkv: %w", layerIdx, err)
	}
	qkvPlan, err = Compile(qkvExpr, fmt.Sprintf("rubin_l%d_qkv", layerIdx), F32)
	if err != nil {
		return nil, nil, fmt.Errorf("rubin layer %d compile qkv: %w", layerIdx, err)
	}
	return postPlan, qkvPlan, nil
}

// RubinPTX94Preview emits a PTX 9.4 assembly preview for m targeting Vera Rubin
// (ArchRubin / sm_107a), including cluster directives sized to the portable
// Rubin cluster, relaxed cluster barrier hints
// (barrier.cluster.arrive.relaxed.aligned), and vectorized SIMD epilogue
// instructions (add.rn.f16x2, fma.rn.bf16x2) for each stage in the
// megakernel. It returns "" if the cluster size is unknown.
func (m *Megakernel) RubinPTX94Preview() string {
	if m == nil {
		return ""
	}
	cluster, err := rubinMaxClusterSize()
	if err != nil {
		return ""
	}
	_, block := m.Grid()
	threads := max(block[0], 256)
	stages := make([]mega.RubinPreviewStage, len(m.Stages))
	for i, st := range m.Stages {
		stages[i] = mega.RubinPreviewStage{
			Name:    st.Name,
			Blocks:  st.Blocks,
			Threads: st.Threads,
			Shared:  st.Shared,
			IsRow:   st.Kernel.Row != nil,
		}
	}
	return mega.EmitCUDALowerRubinPTX94Preview(
		string(ArchRubin), RubinPTXVersion, m.Name,
		threads, cluster,
		stages,
	)
}
