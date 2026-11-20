package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"sort"
	"strings"
	"text/tabwriter"
)

func init() {
	registerSubcommand("resolve", runResolveCmd)
}

// CheckpointDialect identifies the structural naming and packing convention of a checkpoint.
type CheckpointDialect string

const (
	DialectStandardHF       CheckpointDialect = "standard"
	DialectMegatron         CheckpointDialect = "megatron"
	DialectPackedQKV        CheckpointDialect = "packed"
	DialectStacked3DExperts CheckpointDialect = "stacked3d"
)

// ParseCheckpointDialect parses a case-insensitive dialect identifier into a CheckpointDialect.
func ParseCheckpointDialect(s string) (CheckpointDialect, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "standard", "standard_hf", "hf":
		return DialectStandardHF, nil
	case "megatron", "four_norm", "4norm", "gated":
		return DialectMegatron, nil
	case "packed", "packed_qkv", "fused":
		return DialectPackedQKV, nil
	case "stacked3d", "stacked_3d", "3d", "experts3d":
		return DialectStacked3DExperts, nil
	default:
		return "", fmt.Errorf("unsupported checkpoint dialect %q (want standard, megatron, packed, or stacked3d)", s)
	}
}

// RawTensorHeader describes a tensor entry parsed from a safetensors header or index.
type RawTensorHeader struct {
	Name  string `json:"name"`
	Shape []int  `json:"shape"`
	DType DType  `json:"dtype"`
}

// CheckpointLayout summarizes the structural dialect and features detected from raw tensor headers.
type CheckpointLayout struct {
	Dialect             CheckpointDialect `json:"dialect"`
	LayerPrefixFmt      string            `json:"layer_prefix_fmt"`
	AttnSubmodule       string            `json:"attn_submodule"`
	EmbedTokensName     string            `json:"embed_tokens_name"`
	FinalNormName       string            `json:"final_norm_name"`
	LMHeadName          string            `json:"lm_head_name"`
	TiedEmbeddings      bool              `json:"tied_embeddings"`
	FourNorm            bool              `json:"four_norm"`
	NormCountPerLayer   int               `json:"norm_count_per_layer"`
	HasQKNorm           bool              `json:"has_qk_norm"`
	HasGatedAttn        bool              `json:"has_gated_attn"`
	HasPackedQKV        bool              `json:"has_packed_qkv"`
	HasFusedGateUp      bool              `json:"has_fused_gate_up"`
	HasStacked3DExperts bool              `json:"has_stacked_3d_experts"`
	HasRouterExpertBias bool              `json:"has_router_expert_bias"`
	HasBlockScales      bool              `json:"has_block_scales"`
}

// DetectCheckpointLayout inspects a list of raw safetensors headers and automatically
// determines the naming prefix convention, tied vs untied output embeddings, 2-norm vs 4-norm
// block structure, QK-Norm presence, gated attention presence, projection packing, and MoE
// expert storage layout (2D per-expert matrices vs 3D stacked tensors).
func DetectCheckpointLayout(headers []RawTensorHeader) (*CheckpointLayout, error) {
	if len(headers) == 0 {
		return nil, errors.New("detect checkpoint layout: empty tensor header list")
	}

	layout := &CheckpointLayout{
		Dialect:           DialectStandardHF,
		LayerPrefixFmt:    "model.layers.%d.",
		AttnSubmodule:     "self_attn",
		EmbedTokensName:   "model.embed_tokens.weight",
		FinalNormName:     "model.norm.weight",
		LMHeadName:        "lm_head.weight",
		NormCountPerLayer: 2,
	}

	var hasEmbed, hasLMHead bool

	for _, h := range headers {
		name := h.Name
		if strings.HasSuffix(name, ".weight_scale") || h.DType == DTypeMXFP8 {
			layout.HasBlockScales = true
		}

		// Detect prefix convention.
		switch {
		case strings.HasPrefix(name, "model.layers."):
			layout.LayerPrefixFmt = "model.layers.%d."
		case strings.HasPrefix(name, "transformer.h."):
			layout.LayerPrefixFmt = "transformer.h.%d."
		case strings.HasPrefix(name, "layers."):
			layout.LayerPrefixFmt = "layers.%d."
		}

		// Detect attention submodule name.
		if strings.Contains(name, ".attn.") && !strings.Contains(name, ".self_attn.") {
			layout.AttnSubmodule = "attn"
		}

		// Detect embedding, final norm, and output head names.
		switch name {
		case "model.embed_tokens.weight", "transformer.wte.weight", "embed_tokens.weight", "tok_embeddings.weight":
			layout.EmbedTokensName = name
			hasEmbed = true
		case "model.norm.weight", "transformer.ln_f.weight", "norm.weight":
			layout.FinalNormName = name
		case "lm_head.weight", "output.weight":
			layout.LMHeadName = name
			hasLMHead = true
		}

		// Detect 4-norm structure (pre_mlp_layernorm + post_mlp_layernorm).
		if strings.Contains(name, "pre_mlp_layernorm") || strings.Contains(name, "post_mlp_layernorm") ||
			strings.Contains(name, "pre_feedforward_layernorm") || strings.Contains(name, "post_feedforward_layernorm") {
			layout.FourNorm = true
			layout.NormCountPerLayer = 4
		}

		// Detect QK-Norm presence.
		if strings.HasSuffix(name, ".q_norm.weight") || strings.HasSuffix(name, ".k_norm.weight") {
			layout.HasQKNorm = true
		}

		// Detect gated attention presence.
		if strings.HasSuffix(name, ".self_attn.gate_proj.weight") || strings.HasSuffix(name, ".attn.gate_proj.weight") {
			layout.HasGatedAttn = true
		}

		// Detect packed QKV projection.
		if strings.HasSuffix(name, ".qkv_proj.weight") || strings.HasSuffix(name, ".c_attn.weight") {
			layout.HasPackedQKV = true
		}

		// Detect fused gate_up projection (either 2D or 3D).
		if strings.Contains(name, ".gate_up_proj") {
			layout.HasFusedGateUp = true
		}

		// Detect stacked 3D MoE expert tensors.
		if strings.Contains(name, ".experts.gate_up_proj") || strings.Contains(name, ".experts.down_proj") ||
			(strings.Contains(name, ".experts.") && len(h.Shape) == 3 && !strings.HasSuffix(name, ".weight_scale")) {
			layout.HasStacked3DExperts = true
		}

		// Detect router expert_bias.
		if strings.HasSuffix(name, ".expert_bias") || strings.HasSuffix(name, ".e_score_correction_bias") {
			layout.HasRouterExpertBias = true
		}
	}

	if !hasLMHead && hasEmbed {
		layout.TiedEmbeddings = true
		layout.LMHeadName = layout.EmbedTokensName
	}

	switch {
	case layout.HasStacked3DExperts:
		layout.Dialect = DialectStacked3DExperts
	case layout.HasPackedQKV || layout.HasFusedGateUp:
		layout.Dialect = DialectPackedQKV
	case layout.LayerPrefixFmt == "transformer.h.%d." || layout.FourNorm || layout.HasQKNorm || layout.HasGatedAttn || layout.HasRouterExpertBias:
		layout.Dialect = DialectMegatron
	default:
		layout.Dialect = DialectStandardHF
	}

	return layout, nil
}

// SliceKind describes how a canonical tensor is extracted from a raw source checkpoint tensor.
type SliceKind string

const (
	SliceDirect      SliceKind = "direct"
	SliceTiedAlias   SliceKind = "tied_alias"
	SliceRowWindow   SliceKind = "row_window"
	SliceExpert3D    SliceKind = "expert_3d"
	SliceExpert3DRow SliceKind = "expert_3d_row"
)

// CanonicalTensorBinding maps a canonical topology tensor to its concrete source tensor name,
// element/row slice window, byte range, and optional MXFP8 block-scale tensor binding.
type CanonicalTensorBinding struct {
	CanonicalName  string    `json:"canonical_name"`
	SourceName     string    `json:"source_name"`
	CanonicalShape []int     `json:"canonical_shape"`
	SourceShape    []int     `json:"source_shape"`
	DType          DType     `json:"dtype"`
	Layer          int       `json:"layer"`
	Expert         int       `json:"expert"`
	Replicated     bool      `json:"replicated"`
	SliceKind      SliceKind `json:"slice_kind"`

	// ExpertIndex is the 0-based index along axis 0 when slicing a 3D [E, N, K] expert stack, or -1.
	ExpertIndex int   `json:"expert_index"`
	RowOffset   int   `json:"row_offset"`
	RowCount    int   `json:"row_count"`
	ColCount    int   `json:"col_count"`
	ByteOffset  int64 `json:"byte_offset"`
	ByteLength  int64 `json:"byte_length"`

	// Companion block-32 scale binding when MXFP8 is active on a linear projection.
	HasScale        bool   `json:"has_scale"`
	ScaleCanonical  string `json:"scale_canonical,omitempty"`
	ScaleSourceName string `json:"scale_source_name,omitempty"`
	ScaleShape      []int  `json:"scale_shape,omitempty"`
	ScaleRowOffset  int    `json:"scale_row_offset,omitempty"`
	ScaleRowCount   int    `json:"scale_row_count,omitempty"`
	ScaleColCount   int    `json:"scale_col_count,omitempty"`
	ScaleByteOffset int64  `json:"scale_byte_offset,omitempty"`
	ScaleByteLength int64  `json:"scale_byte_length,omitempty"`
}

// ResolveCanonicalBindings resolves every canonical tensor required by topo on rank epRank of
// epDegree against the provided raw checkpoint tensor headers.
func ResolveCanonicalBindings(topo *Topology, headers []RawTensorHeader, epRank, epDegree int) ([]CanonicalTensorBinding, error) {
	if err := topo.Validate(); err != nil {
		return nil, fmt.Errorf("resolve canonical bindings: %w", err)
	}
	shard := ShardSpec{EPRank: epRank, EPDegree: epDegree}
	if err := shard.Validate(topo); err != nil {
		return nil, fmt.Errorf("resolve canonical bindings: %w", err)
	}
	layout, err := DetectCheckpointLayout(headers)
	if err != nil {
		return nil, err
	}

	byName := make(map[string]RawTensorHeader, len(headers))
	for _, h := range headers {
		byName[h.Name] = h
	}
	if name, ok := mlxPackedTensor(byName); ok {
		return nil, fmt.Errorf("%s: the MLX packed quantized layout (uint32-packed weights with .scales) is unsupported; mk reads e4m3 weights with _scale tensors, as mk quantize writes them", name)
	}

	isMXFP8 := topo.DType == DTypeMXFP8 || (topo.Quant != nil && strings.EqualFold(topo.Quant.Method, "mxfp8")) || layout.HasBlockScales
	linearDType := topo.DType
	if linearDType == "" {
		if isMXFP8 {
			linearDType = DTypeMXFP8
		} else {
			linearDType = DTypeBF16
		}
	}
	nonQuantDType := DTypeBF16
	if topo.DType == DTypeF32 {
		nonQuantDType = DTypeF32
	}

	var expStart, expEnd int
	if topo.MoE != nil {
		expStart, expEnd, err = shard.ExpertRange(topo.MoE.NumExperts)
		if err != nil {
			return nil, err
		}
	}

	var bindings []CanonicalTensorBinding

	resolveScaleName := func(srcWeightName string) (string, RawTensorHeader, bool) {
		candidates := []string{
			srcWeightName + "_scale",
			strings.TrimSuffix(srcWeightName, ".weight") + ".weight_scale",
			srcWeightName + ".weight_scale",
		}
		for _, c := range candidates {
			if sh, ok := byName[c]; ok {
				return c, sh, true
			}
		}
		return "", RawTensorHeader{}, false
	}

	addDirectNonQuant := func(canonicalName string, candidates []string, shape []int, layer int, kind SliceKind) error {
		var src RawTensorHeader
		var found bool
		for _, c := range candidates {
			if h, ok := byName[c]; ok {
				src = h
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("missing source tensor for canonical %q (tried %v)", canonicalName, candidates)
		}
		dt := src.DType
		if dt == "" {
			dt = nonQuantDType
		}
		rows := shape[0]
		cols := 1
		if len(shape) > 1 {
			cols = shape[1]
		}
		byteLen := int64(rows) * int64(cols) * dt.BytesPerElem()
		bindings = append(bindings, CanonicalTensorBinding{
			CanonicalName:  canonicalName,
			SourceName:     src.Name,
			CanonicalShape: append([]int(nil), shape...),
			SourceShape:    append([]int(nil), src.Shape...),
			DType:          dt,
			Layer:          layer,
			Expert:         -1,
			Replicated:     true,
			SliceKind:      kind,
			ExpertIndex:    -1,
			RowOffset:      0,
			RowCount:       rows,
			ColCount:       cols,
			ByteOffset:     0,
			ByteLength:     byteLen,
		})
		return nil
	}

	addDirectLinear := func(canonicalPrefix string, srcCandidates []string, outDim, inDim, layer, expert int, replicated bool) error {
		var src RawTensorHeader
		var found bool
		for _, c := range srcCandidates {
			if h, ok := byName[c]; ok {
				src = h
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("missing source tensor for canonical %q (tried %v)", canonicalPrefix+".weight", srcCandidates)
		}
		dt := src.DType
		if dt == "" {
			dt = linearDType
		}
		byteLen := int64(outDim) * int64(inDim) * dt.BytesPerElem()
		b := CanonicalTensorBinding{
			CanonicalName:  canonicalPrefix + ".weight",
			SourceName:     src.Name,
			CanonicalShape: []int{outDim, inDim},
			SourceShape:    append([]int(nil), src.Shape...),
			DType:          dt,
			Layer:          layer,
			Expert:         expert,
			Replicated:     replicated,
			SliceKind:      SliceDirect,
			ExpertIndex:    -1,
			RowOffset:      0,
			RowCount:       outDim,
			ColCount:       inDim,
			ByteOffset:     0,
			ByteLength:     byteLen,
		}
		if isMXFP8 {
			scName, _, ok := resolveScaleName(src.Name)
			if !ok {
				return fmt.Errorf("missing mxfp8 scale tensor for %q", src.Name)
			}
			scCols := inDim / 32
			b.HasScale = true
			b.ScaleCanonical = canonicalPrefix + ".weight_scale"
			b.ScaleSourceName = scName
			b.ScaleShape = []int{outDim, scCols}
			b.ScaleRowOffset = 0
			b.ScaleRowCount = outDim
			b.ScaleColCount = scCols
			b.ScaleByteOffset = 0
			b.ScaleByteLength = int64(outDim) * int64(scCols)
		}
		bindings = append(bindings, b)
		return nil
	}

	addRowWindowLinear := func(canonicalPrefix, srcName string, rowOff, rowCount, inDim, layer, expert int, replicated bool) error {
		src, ok := byName[srcName]
		if !ok {
			return fmt.Errorf("missing packed source tensor %q for %q", srcName, canonicalPrefix+".weight")
		}
		dt := src.DType
		if dt == "" {
			dt = linearDType
		}
		elemBytes := dt.BytesPerElem()
		byteOff := int64(rowOff) * int64(inDim) * elemBytes
		byteLen := int64(rowCount) * int64(inDim) * elemBytes
		b := CanonicalTensorBinding{
			CanonicalName:  canonicalPrefix + ".weight",
			SourceName:     src.Name,
			CanonicalShape: []int{rowCount, inDim},
			SourceShape:    append([]int(nil), src.Shape...),
			DType:          dt,
			Layer:          layer,
			Expert:         expert,
			Replicated:     replicated,
			SliceKind:      SliceRowWindow,
			ExpertIndex:    -1,
			RowOffset:      rowOff,
			RowCount:       rowCount,
			ColCount:       inDim,
			ByteOffset:     byteOff,
			ByteLength:     byteLen,
		}
		if isMXFP8 {
			scName, _, ok := resolveScaleName(src.Name)
			if !ok {
				return fmt.Errorf("missing mxfp8 scale tensor for packed %q", src.Name)
			}
			scCols := inDim / 32
			b.HasScale = true
			b.ScaleCanonical = canonicalPrefix + ".weight_scale"
			b.ScaleSourceName = scName
			b.ScaleShape = []int{rowCount, scCols}
			b.ScaleRowOffset = rowOff
			b.ScaleRowCount = rowCount
			b.ScaleColCount = scCols
			b.ScaleByteOffset = int64(rowOff) * int64(scCols)
			b.ScaleByteLength = int64(rowCount) * int64(scCols)
		}
		bindings = append(bindings, b)
		return nil
	}

	addExpert3DLinear := func(canonicalPrefix string, srcCandidates []string, expertIdx, rowsPerExpert, rowOff, rowCount, inDim, layer int, kind SliceKind) error {
		var src RawTensorHeader
		var found bool
		for _, c := range srcCandidates {
			if h, ok := byName[c]; ok {
				src = h
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("missing 3D expert source tensor for %q (tried %v)", canonicalPrefix+".weight", srcCandidates)
		}
		dt := src.DType
		if dt == "" {
			dt = linearDType
		}
		elemBytes := dt.BytesPerElem()
		totalRowOff := int64(expertIdx)*int64(rowsPerExpert) + int64(rowOff)
		byteOff := totalRowOff * int64(inDim) * elemBytes
		byteLen := int64(rowCount) * int64(inDim) * elemBytes
		b := CanonicalTensorBinding{
			CanonicalName:  canonicalPrefix + ".weight",
			SourceName:     src.Name,
			CanonicalShape: []int{rowCount, inDim},
			SourceShape:    append([]int(nil), src.Shape...),
			DType:          dt,
			Layer:          layer,
			Expert:         expertIdx,
			Replicated:     false,
			SliceKind:      kind,
			ExpertIndex:    expertIdx,
			RowOffset:      rowOff,
			RowCount:       rowCount,
			ColCount:       inDim,
			ByteOffset:     byteOff,
			ByteLength:     byteLen,
		}
		if isMXFP8 {
			scName, _, ok := resolveScaleName(src.Name)
			if !ok {
				return fmt.Errorf("missing mxfp8 scale tensor for 3D expert %q", src.Name)
			}
			scCols := inDim / 32
			b.HasScale = true
			b.ScaleCanonical = canonicalPrefix + ".weight_scale"
			b.ScaleSourceName = scName
			b.ScaleShape = []int{rowCount, scCols}
			b.ScaleRowOffset = rowOff
			b.ScaleRowCount = rowCount
			b.ScaleColCount = scCols
			b.ScaleByteOffset = totalRowOff * int64(scCols)
			b.ScaleByteLength = int64(rowCount) * int64(scCols)
		}
		bindings = append(bindings, b)
		return nil
	}

	// 1. Token embeddings (replicated).
	if err := addDirectNonQuant(
		"model.embed_tokens.weight",
		[]string{layout.EmbedTokensName, "model.embed_tokens.weight", "transformer.wte.weight", "embed_tokens.weight"},
		[]int{topo.VocabSize, topo.HiddenSize},
		-1,
		SliceDirect,
	); err != nil {
		return nil, err
	}

	qDim := topo.NumAttentionHeads * topo.HeadDim
	kvDim := topo.NumKeyValueHeads * topo.HeadDim
	hDim := topo.HiddenSize

	// 2. Per-layer tensors.
	for _, layer := range topo.Layers {
		l := layer.Index
		cp := fmt.Sprintf("model.layers.%d", l)
		sp := fmt.Sprintf(layout.LayerPrefixFmt, l)
		attnSub := layout.AttnSubmodule

		if err := addDirectNonQuant(
			cp+".input_layernorm.weight",
			[]string{sp + "input_layernorm.weight", sp + "ln_1.weight"},
			[]int{hDim},
			l,
			SliceDirect,
		); err != nil {
			return nil, err
		}

		if layout.HasQKNorm {
			if err := addDirectNonQuant(
				cp+".self_attn.q_norm.weight",
				[]string{sp + attnSub + ".q_norm.weight", sp + "self_attn.q_norm.weight"},
				[]int{topo.HeadDim},
				l,
				SliceDirect,
			); err != nil {
				return nil, err
			}
			if err := addDirectNonQuant(
				cp+".self_attn.k_norm.weight",
				[]string{sp + attnSub + ".k_norm.weight", sp + "self_attn.k_norm.weight"},
				[]int{topo.HeadDim},
				l,
				SliceDirect,
			); err != nil {
				return nil, err
			}
		}

		// Q, K, V projections: either packed qkv_proj or split q_proj/k_proj/v_proj.
		qkvPackedName := ""
		for _, cand := range []string{sp + attnSub + ".qkv_proj.weight", sp + "self_attn.qkv_proj.weight", sp + attnSub + ".c_attn.weight"} {
			if _, ok := byName[cand]; ok {
				qkvPackedName = cand
				break
			}
		}
		if qkvPackedName != "" {
			if err := addRowWindowLinear(cp+".self_attn.q_proj", qkvPackedName, 0, qDim, hDim, l, -1, true); err != nil {
				return nil, err
			}
			if err := addRowWindowLinear(cp+".self_attn.k_proj", qkvPackedName, qDim, kvDim, hDim, l, -1, true); err != nil {
				return nil, err
			}
			if err := addRowWindowLinear(cp+".self_attn.v_proj", qkvPackedName, qDim+kvDim, kvDim, hDim, l, -1, true); err != nil {
				return nil, err
			}
		} else {
			if err := addDirectLinear(cp+".self_attn.q_proj", []string{sp + attnSub + ".q_proj.weight", sp + "self_attn.q_proj.weight"}, qDim, hDim, l, -1, true); err != nil {
				return nil, err
			}
			if err := addDirectLinear(cp+".self_attn.k_proj", []string{sp + attnSub + ".k_proj.weight", sp + "self_attn.k_proj.weight"}, kvDim, hDim, l, -1, true); err != nil {
				return nil, err
			}
			if err := addDirectLinear(cp+".self_attn.v_proj", []string{sp + attnSub + ".v_proj.weight", sp + "self_attn.v_proj.weight"}, kvDim, hDim, l, -1, true); err != nil {
				return nil, err
			}
		}

		if layout.HasGatedAttn {
			if err := addDirectLinear(cp+".self_attn.gate_proj", []string{sp + attnSub + ".gate_proj.weight", sp + "self_attn.gate_proj.weight"}, qDim, hDim, l, -1, true); err != nil {
				return nil, err
			}
		}

		if err := addDirectLinear(cp+".self_attn.o_proj", []string{sp + attnSub + ".o_proj.weight", sp + "self_attn.o_proj.weight", sp + attnSub + ".c_proj.weight"}, hDim, qDim, l, -1, true); err != nil {
			return nil, err
		}

		if err := addDirectNonQuant(
			cp+".post_attention_layernorm.weight",
			[]string{sp + "post_attention_layernorm.weight", sp + "ln_2.weight"},
			[]int{hDim},
			l,
			SliceDirect,
		); err != nil {
			return nil, err
		}

		if layout.FourNorm {
			if err := addDirectNonQuant(
				cp+".pre_mlp_layernorm.weight",
				[]string{sp + "pre_mlp_layernorm.weight", sp + "pre_feedforward_layernorm.weight"},
				[]int{hDim},
				l,
				SliceDirect,
			); err != nil {
				return nil, err
			}
		}

		if layer.FFN == FFNDense {
			inter := topo.IntermediateSize
			fusedDense := sp + "mlp.gate_up_proj.weight"
			if _, ok := byName[fusedDense]; ok {
				if err := addRowWindowLinear(cp+".mlp.gate_proj", fusedDense, 0, inter, hDim, l, -1, true); err != nil {
					return nil, err
				}
				if err := addRowWindowLinear(cp+".mlp.up_proj", fusedDense, inter, inter, hDim, l, -1, true); err != nil {
					return nil, err
				}
			} else {
				if err := addDirectLinear(cp+".mlp.gate_proj", []string{sp + "mlp.gate_proj.weight"}, inter, hDim, l, -1, true); err != nil {
					return nil, err
				}
				if err := addDirectLinear(cp+".mlp.up_proj", []string{sp + "mlp.up_proj.weight"}, inter, hDim, l, -1, true); err != nil {
					return nil, err
				}
			}
			if err := addDirectLinear(cp+".mlp.down_proj", []string{sp + "mlp.down_proj.weight"}, hDim, inter, l, -1, true); err != nil {
				return nil, err
			}
		} else if topo.MoE != nil {
			if err := addDirectNonQuant(
				cp+".mlp.gate.weight",
				[]string{sp + "mlp.gate.weight", sp + "mlp.router.weight"},
				[]int{topo.MoE.NumExperts, hDim},
				l,
				SliceDirect,
			); err != nil {
				return nil, err
			}
			if layout.HasRouterExpertBias {
				if err := addDirectNonQuant(
					cp+".mlp.gate.expert_bias",
					[]string{sp + "mlp.gate.expert_bias", sp + "mlp.expert_bias", sp + "mlp.gate.e_score_correction_bias"},
					[]int{topo.MoE.NumExperts},
					l,
					SliceDirect,
				); err != nil {
					return nil, err
				}
			}
			if topo.MoE.NumSharedExperts > 0 {
				sharedInter := topo.MoE.NumSharedExperts * topo.MoE.ExpertInterSize
				fusedShared := sp + "mlp.shared_experts.gate_up_proj.weight"
				if _, ok := byName[fusedShared]; ok {
					if err := addRowWindowLinear(cp+".mlp.shared_experts.gate_proj", fusedShared, 0, sharedInter, hDim, l, -1, true); err != nil {
						return nil, err
					}
					if err := addRowWindowLinear(cp+".mlp.shared_experts.up_proj", fusedShared, sharedInter, sharedInter, hDim, l, -1, true); err != nil {
						return nil, err
					}
				} else {
					if err := addDirectLinear(cp+".mlp.shared_experts.gate_proj", []string{sp + "mlp.shared_experts.gate_proj.weight"}, sharedInter, hDim, l, -1, true); err != nil {
						return nil, err
					}
					if err := addDirectLinear(cp+".mlp.shared_experts.up_proj", []string{sp + "mlp.shared_experts.up_proj.weight"}, sharedInter, hDim, l, -1, true); err != nil {
						return nil, err
					}
				}
				if err := addDirectLinear(cp+".mlp.shared_experts.down_proj", []string{sp + "mlp.shared_experts.down_proj.weight"}, hDim, sharedInter, l, -1, true); err != nil {
					return nil, err
				}
			}

			expInter := topo.MoE.ExpertInterSize
			stackedGateUp := []string{sp + "mlp.experts.gate_up_proj", sp + "mlp.experts.gate_up_proj.weight"}
			stackedDown := []string{sp + "mlp.experts.down_proj", sp + "mlp.experts.down_proj.weight"}
			has3D := false
			for _, c := range stackedGateUp {
				if _, ok := byName[c]; ok {
					has3D = true
					break
				}
			}

			for e := expStart; e < expEnd; e++ {
				cep := fmt.Sprintf("%s.mlp.experts.%d", cp, e)
				sep := fmt.Sprintf("%smlp.experts.%d", sp, e)
				if has3D {
					if err := addExpert3DLinear(cep+".gate_proj", stackedGateUp, e, 2*expInter, 0, expInter, hDim, l, SliceExpert3DRow); err != nil {
						return nil, err
					}
					if err := addExpert3DLinear(cep+".up_proj", stackedGateUp, e, 2*expInter, expInter, expInter, hDim, l, SliceExpert3DRow); err != nil {
						return nil, err
					}
					if err := addExpert3DLinear(cep+".down_proj", stackedDown, e, hDim, 0, hDim, expInter, l, SliceExpert3D); err != nil {
						return nil, err
					}
				} else if _, ok := byName[sep+".gate_up_proj.weight"]; ok {
					fusedExp := sep + ".gate_up_proj.weight"
					if err := addRowWindowLinear(cep+".gate_proj", fusedExp, 0, expInter, hDim, l, e, false); err != nil {
						return nil, err
					}
					if err := addRowWindowLinear(cep+".up_proj", fusedExp, expInter, expInter, hDim, l, e, false); err != nil {
						return nil, err
					}
					if err := addDirectLinear(cep+".down_proj", []string{sep + ".down_proj.weight"}, hDim, expInter, l, e, false); err != nil {
						return nil, err
					}
				} else {
					if err := addDirectLinear(cep+".gate_proj", []string{sep + ".gate_proj.weight"}, expInter, hDim, l, e, false); err != nil {
						return nil, err
					}
					if err := addDirectLinear(cep+".up_proj", []string{sep + ".up_proj.weight"}, expInter, hDim, l, e, false); err != nil {
						return nil, err
					}
					if err := addDirectLinear(cep+".down_proj", []string{sep + ".down_proj.weight"}, hDim, expInter, l, e, false); err != nil {
						return nil, err
					}
				}
			}
		}

		if layout.FourNorm {
			if err := addDirectNonQuant(
				cp+".post_mlp_layernorm.weight",
				[]string{sp + "post_mlp_layernorm.weight", sp + "post_feedforward_layernorm.weight"},
				[]int{hDim},
				l,
				SliceDirect,
			); err != nil {
				return nil, err
			}
		}
	}

	// 3. Final norm.
	if err := addDirectNonQuant(
		"model.norm.weight",
		[]string{layout.FinalNormName, "model.norm.weight", "transformer.ln_f.weight", "norm.weight"},
		[]int{hDim},
		-1,
		SliceDirect,
	); err != nil {
		return nil, err
	}

	// 4. Output head (direct or tied alias to embed_tokens.weight).
	if layout.TiedEmbeddings {
		if err := addDirectNonQuant(
			"lm_head.weight",
			[]string{layout.EmbedTokensName, "model.embed_tokens.weight", "transformer.wte.weight"},
			[]int{topo.VocabSize, hDim},
			-1,
			SliceTiedAlias,
		); err != nil {
			return nil, err
		}
	} else {
		if err := addDirectNonQuant(
			"lm_head.weight",
			[]string{layout.LMHeadName, "lm_head.weight", "output.weight"},
			[]int{topo.VocabSize, hDim},
			-1,
			SliceDirect,
		); err != nil {
			return nil, err
		}
	}

	return bindings, nil
}

// TensorBuffer holds an in-memory tensor in either BF16 ([]uint16) or MXFP8 ([]uint8 + block-32 scales).
type TensorBuffer struct {
	DType      DType    `json:"dtype"`
	Shape      []int    `json:"shape"`
	BF16       []uint16 `json:"bf16,omitempty"`
	FP8        []uint8  `json:"fp8,omitempty"`
	Scales     []uint8  `json:"scales,omitempty"`
	ScaleShape []int    `json:"scale_shape,omitempty"`
}

func slice2DRows(src TensorBuffer, totalRows, cols, rowOff, rowCount int) (TensorBuffer, error) {
	if rowOff < 0 || rowCount <= 0 || rowOff+rowCount > totalRows {
		return TensorBuffer{}, fmt.Errorf("row window [%d, %d) out of bounds for %d rows", rowOff, rowOff+rowCount, totalRows)
	}
	if cols <= 0 {
		return TensorBuffer{}, fmt.Errorf("cols must be positive, got %d", cols)
	}
	elemStart := rowOff * cols
	elemEnd := (rowOff + rowCount) * cols

	switch src.DType {
	case DTypeBF16, "":
		if len(src.BF16) != totalRows*cols {
			return TensorBuffer{}, fmt.Errorf("bf16 buffer length %d != %d*%d", len(src.BF16), totalRows, cols)
		}
		out := make([]uint16, rowCount*cols)
		copy(out, src.BF16[elemStart:elemEnd])
		return TensorBuffer{
			DType: DTypeBF16,
			Shape: []int{rowCount, cols},
			BF16:  out,
		}, nil

	case DTypeMXFP8:
		if cols%32 != 0 {
			return TensorBuffer{}, fmt.Errorf("mxfp8 cols %d must be divisible by 32", cols)
		}
		if len(src.FP8) != totalRows*cols {
			return TensorBuffer{}, fmt.Errorf("mxfp8 data length %d != %d*%d", len(src.FP8), totalRows, cols)
		}
		scCols := cols / 32
		if len(src.Scales) != totalRows*scCols {
			return TensorBuffer{}, fmt.Errorf("mxfp8 scale length %d != %d*%d", len(src.Scales), totalRows, scCols)
		}
		outData := make([]uint8, rowCount*cols)
		copy(outData, src.FP8[elemStart:elemEnd])
		scStart := rowOff * scCols
		scEnd := (rowOff + rowCount) * scCols
		outScales := make([]uint8, rowCount*scCols)
		copy(outScales, src.Scales[scStart:scEnd])
		return TensorBuffer{
			DType:      DTypeMXFP8,
			Shape:      []int{rowCount, cols},
			FP8:        outData,
			Scales:     outScales,
			ScaleShape: []int{rowCount, scCols},
		}, nil

	default:
		return TensorBuffer{}, fmt.Errorf("unsupported tensor buffer dtype %q", src.DType)
	}
}

// SplitPackedQKV splits a packed QKV projection tensor of shape [qRows + 2*kvRows, cols]
// into separate Q ([qRows, cols]), K ([kvRows, cols]), and V ([kvRows, cols]) buffers.
// Supports both BF16 ([]uint16) and MXFP8 ([]uint8 data + []uint8 block-32 scales).
func SplitPackedQKV(packed TensorBuffer, qRows, kvRows, cols int) (q, k, v TensorBuffer, err error) {
	if qRows <= 0 || kvRows <= 0 || cols <= 0 {
		return TensorBuffer{}, TensorBuffer{}, TensorBuffer{},
			fmt.Errorf("split packed qkv: invalid dimensions qRows=%d kvRows=%d cols=%d", qRows, kvRows, cols)
	}
	totalRows := qRows + 2*kvRows
	if len(packed.Shape) == 2 && (packed.Shape[0] != totalRows || packed.Shape[1] != cols) {
		return TensorBuffer{}, TensorBuffer{}, TensorBuffer{},
			fmt.Errorf("split packed qkv: shape %v does not match [%d, %d]", packed.Shape, totalRows, cols)
	}
	q, err = slice2DRows(packed, totalRows, cols, 0, qRows)
	if err != nil {
		return TensorBuffer{}, TensorBuffer{}, TensorBuffer{}, fmt.Errorf("split packed qkv (q): %w", err)
	}
	k, err = slice2DRows(packed, totalRows, cols, qRows, kvRows)
	if err != nil {
		return TensorBuffer{}, TensorBuffer{}, TensorBuffer{}, fmt.Errorf("split packed qkv (k): %w", err)
	}
	v, err = slice2DRows(packed, totalRows, cols, qRows+kvRows, kvRows)
	if err != nil {
		return TensorBuffer{}, TensorBuffer{}, TensorBuffer{}, fmt.Errorf("split packed qkv (v): %w", err)
	}
	return q, k, v, nil
}

// SplitFusedGateUp splits a fused 2D gate_up_proj tensor of shape [2*interRows, cols]
// into canonical gate_proj ([interRows, cols]) and up_proj ([interRows, cols]) buffers.
// Supports both BF16 ([]uint16) and MXFP8 ([]uint8 data + []uint8 block-32 scales).
func SplitFusedGateUp(fused TensorBuffer, interRows, cols int) (gate, up TensorBuffer, err error) {
	if interRows <= 0 || cols <= 0 {
		return TensorBuffer{}, TensorBuffer{},
			fmt.Errorf("split fused gate_up: invalid dimensions interRows=%d cols=%d", interRows, cols)
	}
	totalRows := 2 * interRows
	if len(fused.Shape) == 2 && (fused.Shape[0] != totalRows || fused.Shape[1] != cols) {
		return TensorBuffer{}, TensorBuffer{},
			fmt.Errorf("split fused gate_up: shape %v does not match [%d, %d]", fused.Shape, totalRows, cols)
	}
	gate, err = slice2DRows(fused, totalRows, cols, 0, interRows)
	if err != nil {
		return TensorBuffer{}, TensorBuffer{}, fmt.Errorf("split fused gate_up (gate): %w", err)
	}
	up, err = slice2DRows(fused, totalRows, cols, interRows, interRows)
	if err != nil {
		return TensorBuffer{}, TensorBuffer{}, fmt.Errorf("split fused gate_up (up): %w", err)
	}
	return gate, up, nil
}

// Unstack3DExpertTensor slices a 3D stacked expert tensor of shape [E, rows, cols]
// into E canonical 2D per-expert buffers of shape [rows, cols].
// Supports both BF16 ([]uint16) and MXFP8 ([]uint8 data + []uint8 block-32 scales).
func Unstack3DExpertTensor(stacked TensorBuffer) ([]TensorBuffer, error) {
	if len(stacked.Shape) != 3 {
		return nil, fmt.Errorf("unstack 3d expert tensor: expected 3D shape [E, N, K], got %v", stacked.Shape)
	}
	numExperts, rows, cols := stacked.Shape[0], stacked.Shape[1], stacked.Shape[2]
	if numExperts <= 0 || rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("unstack 3d expert tensor: invalid shape %v", stacked.Shape)
	}
	flatRows := numExperts * rows
	flat := stacked
	flat.Shape = []int{flatRows, cols}

	out := make([]TensorBuffer, numExperts)
	for e := 0; e < numExperts; e++ {
		slice, err := slice2DRows(flat, flatRows, cols, e*rows, rows)
		if err != nil {
			return nil, fmt.Errorf("unstack 3d expert %d: %w", e, err)
		}
		out[e] = slice
	}
	return out, nil
}

// SynthesizeDialectHeaders constructs a complete set of raw safetensors headers for topo
// formatted according to the specified CheckpointDialect.
func SynthesizeDialectHeaders(topo *Topology, dialect CheckpointDialect) ([]RawTensorHeader, error) {
	if err := topo.Validate(); err != nil {
		return nil, err
	}
	isMXFP8 := topo.DType == DTypeMXFP8 || (topo.Quant != nil && strings.EqualFold(topo.Quant.Method, "mxfp8"))
	linearDT := topo.DType
	if linearDT == "" {
		linearDT = DTypeBF16
	}
	nonQuantDT := DTypeBF16
	if topo.DType == DTypeF32 {
		nonQuantDT = DTypeF32
	}

	var headers []RawTensorHeader
	addNonQuant := func(name string, shape ...int) {
		headers = append(headers, RawTensorHeader{
			Name:  name,
			Shape: shape,
			DType: nonQuantDT,
		})
	}
	addLinear := func(name string, hasWeightSuffix bool, shape ...int) {
		wName := name
		if hasWeightSuffix {
			wName = name + ".weight"
		}
		headers = append(headers, RawTensorHeader{
			Name:  wName,
			Shape: shape,
			DType: linearDT,
		})
		if isMXFP8 {
			scShape := make([]int, len(shape))
			copy(scShape, shape)
			scShape[len(scShape)-1] = shape[len(shape)-1] / 32
			headers = append(headers, RawTensorHeader{
				Name:  name + ".weight_scale",
				Shape: scShape,
				DType: DTypeMXFP8,
			})
		}
	}

	layerPrefixFmt := "model.layers.%d."
	attnSub := "self_attn"
	embedName := "model.embed_tokens.weight"
	normName := "model.norm.weight"
	if dialect == DialectMegatron {
		layerPrefixFmt = "transformer.h.%d."
		attnSub = "attn"
		embedName = "transformer.wte.weight"
		normName = "transformer.ln_f.weight"
	}

	addNonQuant(embedName, topo.VocabSize, topo.HiddenSize)

	qDim := topo.NumAttentionHeads * topo.HeadDim
	kvDim := topo.NumKeyValueHeads * topo.HeadDim
	hDim := topo.HiddenSize

	for _, layer := range topo.Layers {
		l := layer.Index
		p := fmt.Sprintf(layerPrefixFmt, l)

		addNonQuant(p+"input_layernorm.weight", hDim)

		if dialect == DialectMegatron {
			addNonQuant(p+attnSub+".q_norm.weight", topo.HeadDim)
			addNonQuant(p+attnSub+".k_norm.weight", topo.HeadDim)
		}

		if dialect == DialectPackedQKV {
			addLinear(p+attnSub+".qkv_proj", true, qDim+2*kvDim, hDim)
		} else {
			addLinear(p+attnSub+".q_proj", true, qDim, hDim)
			addLinear(p+attnSub+".k_proj", true, kvDim, hDim)
			addLinear(p+attnSub+".v_proj", true, kvDim, hDim)
		}

		if dialect == DialectMegatron {
			addLinear(p+attnSub+".gate_proj", true, qDim, hDim)
		}

		addLinear(p+attnSub+".o_proj", true, hDim, qDim)
		addNonQuant(p+"post_attention_layernorm.weight", hDim)

		if dialect == DialectMegatron {
			addNonQuant(p+"pre_mlp_layernorm.weight", hDim)
		}

		if layer.FFN == FFNDense {
			if dialect == DialectPackedQKV {
				addLinear(p+"mlp.gate_up_proj", true, 2*topo.IntermediateSize, hDim)
			} else {
				addLinear(p+"mlp.gate_proj", true, topo.IntermediateSize, hDim)
				addLinear(p+"mlp.up_proj", true, topo.IntermediateSize, hDim)
			}
			addLinear(p+"mlp.down_proj", true, hDim, topo.IntermediateSize)
		} else if topo.MoE != nil {
			addNonQuant(p+"mlp.gate.weight", topo.MoE.NumExperts, hDim)
			if dialect == DialectMegatron {
				addNonQuant(p+"mlp.gate.expert_bias", topo.MoE.NumExperts)
			}
			if topo.MoE.NumSharedExperts > 0 {
				sharedInter := topo.MoE.NumSharedExperts * topo.MoE.ExpertInterSize
				if dialect == DialectPackedQKV {
					addLinear(p+"mlp.shared_experts.gate_up_proj", true, 2*sharedInter, hDim)
				} else {
					addLinear(p+"mlp.shared_experts.gate_proj", true, sharedInter, hDim)
					addLinear(p+"mlp.shared_experts.up_proj", true, sharedInter, hDim)
				}
				addLinear(p+"mlp.shared_experts.down_proj", true, hDim, sharedInter)
			}

			expInter := topo.MoE.ExpertInterSize
			switch dialect {
			case DialectStacked3DExperts:
				addLinear(p+"mlp.experts.gate_up_proj", false, topo.MoE.NumExperts, 2*expInter, hDim)
				addLinear(p+"mlp.experts.down_proj", false, topo.MoE.NumExperts, hDim, expInter)
			case DialectPackedQKV:
				for e := 0; e < topo.MoE.NumExperts; e++ {
					ep := fmt.Sprintf("%smlp.experts.%d.", p, e)
					addLinear(ep+"gate_up_proj", true, 2*expInter, hDim)
					addLinear(ep+"down_proj", true, hDim, expInter)
				}
			default:
				for e := 0; e < topo.MoE.NumExperts; e++ {
					ep := fmt.Sprintf("%smlp.experts.%d.", p, e)
					addLinear(ep+"gate_proj", true, expInter, hDim)
					addLinear(ep+"up_proj", true, expInter, hDim)
					addLinear(ep+"down_proj", true, hDim, expInter)
				}
			}
		}

		if dialect == DialectMegatron {
			addNonQuant(p+"post_mlp_layernorm.weight", hDim)
		}
	}

	addNonQuant(normName, hDim)
	if dialect != DialectStandardHF || !topo.TieWordEmbeddings {
		if dialect != DialectStandardHF {
			addNonQuant("lm_head.weight", topo.VocabSize, hDim)
		} else if !topo.TieWordEmbeddings {
			addNonQuant("lm_head.weight", topo.VocabSize, hDim)
		}
	}

	return headers, nil
}

// ResolveOutput is the structured JSON payload emitted by `mk resolve -json`.
type ResolveOutput struct {
	Dialect  CheckpointDialect        `json:"dialect"`
	EPRank   int                      `json:"ep_rank"`
	EPDegree int                      `json:"ep_degree"`
	Layout   *CheckpointLayout        `json:"layout"`
	Bindings []CanonicalTensorBinding `json:"bindings"`
}

func runResolveCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("resolve", flag.ContinueOnError)
	fs.SetOutput(stderr)

	configPath := fs.String("config", "", "path to topology JSON or model config.json")
	preset := fs.String("preset", "small", "built-in structural preset: small, medium, or extended")
	dialectStr := fs.String("dialect", "standard", "checkpoint dialect: standard, megatron, packed, or stacked3d")
	epDegree := fs.Int("ep", 1, "expert parallel degree")
	epRank := fs.Int("ep-rank", 0, "expert parallel rank")
	dtypeFlag := fs.String("dtype", "", "override dtype (bf16, f32, fp8_e4m3, mxfp8)")
	jsonOut := fs.Bool("json", false, "emit structured JSON report")

	if err := fs.Parse(args); err != nil {
		return err
	}

	dialect, err := ParseCheckpointDialect(*dialectStr)
	if err != nil {
		return err
	}

	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}
	if dialect == DialectStandardHF && *configPath == "" {
		topo.TieWordEmbeddings = true
	}
	if *dtypeFlag != "" {
		dt, err := ParseDType(*dtypeFlag)
		if err != nil {
			return err
		}
		topo.DType = dt
		if dt == DTypeMXFP8 && topo.Quant == nil {
			topo.Quant = &QuantSpec{
				Method:      "mxfp8",
				BlockSize:   32,
				DataFormat:  "e4m3",
				ScaleFormat: "ue8m0",
			}
		}
	}
	if err := topo.Validate(); err != nil {
		return fmt.Errorf("validate topology: %w", err)
	}

	headers, err := SynthesizeDialectHeaders(topo, dialect)
	if err != nil {
		return err
	}
	layout, err := DetectCheckpointLayout(headers)
	if err != nil {
		return err
	}
	bindings, err := ResolveCanonicalBindings(topo, headers, *epRank, *epDegree)
	if err != nil {
		return err
	}

	if *jsonOut {
		out := ResolveOutput{
			Dialect:  layout.Dialect,
			EPRank:   *epRank,
			EPDegree: *epDegree,
			Layout:   layout,
			Bindings: bindings,
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintf(tw, "Dialect:\t%s\tPrefix:\t%s\tNorms/Layer:\t%d\tTiedEmbed:\t%v\n",
		layout.Dialect, layout.LayerPrefixFmt, layout.NormCountPerLayer, layout.TiedEmbeddings); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Features:\tQKNorm=%v\tGatedAttn=%v\tPackedQKV=%v\tFusedGateUp=%v\tStacked3D=%v\tExpertBias=%v\n",
		layout.HasQKNorm, layout.HasGatedAttn, layout.HasPackedQKV, layout.HasFusedGateUp, layout.HasStacked3DExperts, layout.HasRouterExpertBias); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Shard:\tEPRank=%d/%d\tCanonicalBindings=%d\tSourceHeaders=%d\n\n",
		*epRank, *epDegree, len(bindings), len(headers)); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "CanonicalTensor\tSourceTensor\tSliceKind\tShape\tRowWin\tByteOffset\tByteLen\tScaleSource"); err != nil {
		return err
	}
	for _, b := range bindings {
		rowWin := fmt.Sprintf("[%d:%d]", b.RowOffset, b.RowOffset+b.RowCount)
		if b.ExpertIndex >= 0 {
			rowWin = fmt.Sprintf("e=%d[%d:%d]", b.ExpertIndex, b.RowOffset, b.RowOffset+b.RowCount)
		}
		scSrc := "-"
		if b.HasScale {
			scSrc = b.ScaleSourceName
		}
		if _, err := fmt.Fprintf(tw, "%s\t%s\t%s\t%v\t%s\t%d\t%d\t%s\n",
			b.CanonicalName, b.SourceName, b.SliceKind, b.CanonicalShape, rowWin, b.ByteOffset, b.ByteLength, scSrc); err != nil {
			return err
		}
	}
	return tw.Flush()
}

// mlxPackedTensor returns a weight stored in MLX's packed quantized
// layout, a PREFIX.weight beside a PREFIX.scales, if byName has one.
func mlxPackedTensor(byName map[string]RawTensorHeader) (string, bool) {
	names := make([]string, 0, len(byName))
	for name := range byName {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		if prefix, ok := strings.CutSuffix(name, ".scales"); ok {
			if _, ok := byName[prefix+".weight"]; ok {
				return prefix + ".weight", true
			}
		}
	}
	return "", false
}
