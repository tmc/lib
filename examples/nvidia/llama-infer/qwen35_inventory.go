package main

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	ckptbind "github.com/tmc/lib/nvidia/x/nn/ckpt"
	modelopt "github.com/tmc/lib/nvidia/x/nn/ckpt"
)

// Tensor-name prefixes of the pinned checkpoint.
const (
	qwen35TextPrefix   = "model.language_model."
	qwen35VisionPrefix = "model.visual."
	qwen35MTPPrefix    = "mtp."
)

// qwen35Role says what the host does with a checkpoint tensor.
type qwen35Role string

const (
	qwen35RoleBF16   qwen35Role = "bf16"   // read as BF16
	qwen35RoleNVFP4  qwen35Role = "nvfp4"  // part of a ModelOpt NVFP4 linear
	qwen35RoleVision qwen35Role = "vision" // skipped: the vision tower is not supported
	qwen35RoleMTP    qwen35Role = "mtp"    // skipped: the MTP head is not supported
)

// qwen35Ignore names the checkpoint tensors the text model does not read.
var qwen35Ignore = []ckptbind.Ignore{
	{Pattern: qwen35VisionPrefix + "*", Reason: "the vision tower is not supported"},
	{Pattern: qwen35MTPPrefix + "*", Reason: "the MTP head is not supported"},
}

// qwen35Want is one tensor the text model reads.
type qwen35Want struct {
	Dtype safetensors.Dtype
	Shape []int
	Role  qwen35Role
}

// qwen35Expected lists every tensor of the text model with its dtype and
// shape. Only the routed experts are NVFP4; their four tensors per linear
// are listed individually.
func (c *qwen35Config) qwen35Expected() map[string]qwen35Want {
	out := make(map[string]qwen35Want)
	bf16 := func(name string, shape ...int) { out[name] = qwen35Want{safetensors.BF16, shape, qwen35RoleBF16} }
	nvfp4 := func(module string, n, k int) {
		out[module+".weight"] = qwen35Want{safetensors.U8, []int{n, k / 2}, qwen35RoleNVFP4}
		out[module+".weight_scale"] = qwen35Want{safetensors.F8E4M3, []int{n, k / 16}, qwen35RoleNVFP4}
		out[module+".weight_scale_2"] = qwen35Want{safetensors.F32, []int{}, qwen35RoleNVFP4}
		out[module+".input_scale"] = qwen35Want{safetensors.F32, []int{}, qwen35RoleNVFP4}
	}
	h := c.HiddenSize
	bf16(qwen35TextPrefix+"embed_tokens.weight", c.VocabSize, h)
	bf16("lm_head.weight", c.VocabSize, h)
	bf16(qwen35TextPrefix+"norm.weight", h)
	for i, kind := range c.LayerTypes {
		p := fmt.Sprintf("%slayers.%d.", qwen35TextPrefix, i)
		bf16(p+"input_layernorm.weight", h)
		bf16(p+"post_attention_layernorm.weight", h)
		switch kind {
		case "linear_attention":
			kd := c.LinearNumKeyHeads * c.LinearKeyHeadDim
			vd := c.LinearNumValueHeads * c.LinearValueHeadDim
			a := p + "linear_attn."
			bf16(a+"in_proj_qkv.weight", 2*kd+vd, h)
			bf16(a+"in_proj_z.weight", vd, h)
			bf16(a+"in_proj_a.weight", c.LinearNumValueHeads, h)
			bf16(a+"in_proj_b.weight", c.LinearNumValueHeads, h)
			bf16(a+"conv1d.weight", 2*kd+vd, 1, c.LinearConvKernelDim)
			bf16(a+"A_log", c.LinearNumValueHeads)
			bf16(a+"dt_bias", c.LinearNumValueHeads)
			bf16(a+"norm.weight", c.LinearValueHeadDim)
			bf16(a+"out_proj.weight", h, vd)
		case "full_attention":
			a := p + "self_attn."
			bf16(a+"q_proj.weight", 2*c.NumAttentionHeads*c.HeadDim, h)
			bf16(a+"k_proj.weight", c.NumKeyValueHeads*c.HeadDim, h)
			bf16(a+"v_proj.weight", c.NumKeyValueHeads*c.HeadDim, h)
			bf16(a+"o_proj.weight", h, c.NumAttentionHeads*c.HeadDim)
			bf16(a+"q_norm.weight", c.HeadDim)
			bf16(a+"k_norm.weight", c.HeadDim)
		}
		m := p + "mlp."
		bf16(m+"gate.weight", c.NumExperts, h)
		bf16(m+"shared_expert.gate_proj.weight", c.SharedExpertIntermediateSz, h)
		bf16(m+"shared_expert.up_proj.weight", c.SharedExpertIntermediateSz, h)
		bf16(m+"shared_expert.down_proj.weight", h, c.SharedExpertIntermediateSz)
		bf16(m+"shared_expert_gate.weight", 1, h)
		for e := range c.NumExperts {
			x := fmt.Sprintf("%sexperts.%d.", m, e)
			nvfp4(x+"gate_proj", c.MoEIntermediateSize, h)
			nvfp4(x+"up_proj", c.MoEIntermediateSize, h)
			nvfp4(x+"down_proj", h, c.MoEIntermediateSize)
		}
	}
	return out
}

// qwen35Inventory is the result of auditing a checkpoint's tensors.
type qwen35Inventory struct {
	Roles        map[string]qwen35Role // every tensor in the checkpoint
	Count        map[qwen35Role]int
	Bytes        map[qwen35Role]int64
	PerLayer     map[string]int // text tensors per layer type, from layer 0 and 3
	NVFP4Modules int
	Excluded     map[string]int // exclude pattern -> modules it matched
}

// auditQwen35 checks a checkpoint's tensor inventory: index maps each name to
// a shard, shards holds each shard's header. [ckptbind.Bind] checks that
// every tensor is a text tensor with exactly the expected dtype and shape,
// or lies under the unsupported vision tower or MTP head, which are skipped
// by name, and that every expected tensor is present. NVFP4 modules must not
// match hf_quant_config.json's exclude_modules, every BF16 linear the exporter
// could have quantized must match one, and every exclude pattern must match
// something, so the inventory and the exporter's record agree.
func auditQwen35(c *qwen35Config, q *modelopt.QuantConfig, index map[string]string, shards map[string][]safetensors.TensorInfo) (*qwen35Inventory, error) {
	if q.Quantization.QuantAlgo != "NVFP4" || q.Quantization.GroupSize != 16 || q.Quantization.KVCacheQuantAlgo != "FP8" {
		return nil, fmt.Errorf("qwen35 audit: hf_quant_config %+v, want NVFP4 group 16 with FP8 KV", q.Quantization)
	}
	if !slices.Equal(slices.Sorted(slices.Values(q.Quantization.ExcludeModules)), slices.Sorted(slices.Values(c.Ignore))) {
		return nil, fmt.Errorf("qwen35 audit: hf_quant_config exclude_modules and config.json quantization_config.ignore differ")
	}
	headers := make(map[string]safetensors.TensorInfo)
	for shard, infos := range shards {
		for _, info := range infos {
			if index[info.Name] != shard {
				return nil, fmt.Errorf("qwen35 audit: %s is in %s, but the index maps it to %q", info.Name, shard, index[info.Name])
			}
			headers[info.Name] = info
		}
	}
	for name, shard := range index {
		if _, ok := headers[name]; !ok {
			return nil, fmt.Errorf("qwen35 audit: index maps %s to %s, whose header lacks it", name, shard)
		}
	}
	want := c.qwen35Expected()
	slots := make([]ckptbind.Slot, 0, len(want))
	for name, w := range want {
		slots = append(slots, ckptbind.Slot{Name: name, Dtypes: []safetensors.Dtype{w.Dtype}, Shape: w.Shape})
	}
	tensors := make([]ckptbind.Tensor, 0, len(headers))
	for name, info := range headers {
		tensors = append(tensors, ckptbind.Tensor{Name: name, Dtype: info.Dtype, Shape: info.Shape, Size: info.Size, Shard: index[name]})
	}
	r, err := ckptbind.Bind(slots, qwen35Ignore, tensors)
	if err != nil {
		return nil, fmt.Errorf("qwen35 audit: %w", err)
	}
	inv := &qwen35Inventory{
		Roles:    make(map[string]qwen35Role, len(headers)),
		Count:    make(map[qwen35Role]int),
		Bytes:    make(map[qwen35Role]int64),
		PerLayer: make(map[string]int),
		Excluded: make(map[string]int),
	}
	for _, e := range r.Entries {
		role := want[e.Name].Role
		if e.State == ckptbind.Ignored {
			role = qwen35RoleVision
			if strings.HasPrefix(e.Name, qwen35MTPPrefix) {
				role = qwen35RoleMTP
			}
		}
		inv.Roles[e.Name] = role
		inv.Count[role]++
		inv.Bytes[role] += e.Size
		for _, layer := range []struct{ prefix, kind string }{{qwen35TextPrefix + "layers.0.", "linear_attention"}, {qwen35TextPrefix + "layers.3.", "full_attention"}} {
			if strings.HasPrefix(e.Name, layer.prefix) {
				inv.PerLayer[layer.kind]++
			}
		}
	}
	// Cross-check against the exporter: a module's tensors share its name
	// up to the last dot.
	modules := make(map[string]qwen35Role)
	for name, role := range inv.Roles {
		if role == qwen35RoleBF16 && !qwen35Quantizable(name) {
			continue
		}
		modules[name[:strings.LastIndexByte(name, '.')]] = role
	}
	for _, module := range slices.Sorted(maps.Keys(modules)) {
		role := modules[module]
		patterns := q.ExcludedBy(module)
		for _, p := range patterns {
			inv.Excluded[p]++
		}
		switch {
		case role == qwen35RoleNVFP4 && len(patterns) > 0:
			return nil, fmt.Errorf("qwen35 audit: %s is NVFP4 but hf_quant_config excludes it (%q)", module, patterns)
		case role == qwen35RoleNVFP4:
			inv.NVFP4Modules++
		case len(patterns) == 0:
			return nil, fmt.Errorf("qwen35 audit: %s is %s but hf_quant_config does not exclude it", module, role)
		}
	}
	for _, p := range q.Quantization.ExcludeModules {
		if inv.Excluded[p] == 0 {
			return nil, fmt.Errorf("qwen35 audit: exclude pattern %q matches no module", p)
		}
	}
	return inv, nil
}

// qwen35Quantizable reports whether name is the weight of a module the
// exporter treats as an nn.Linear, or a tensor of the vision tower or MTP
// head, which hf_quant_config excludes by prefix. The router (mlp.gate) is
// a plain parameter in Hugging Face's Qwen3_5MoeTopKRouter, not a Linear, so
// the exporter neither quantizes nor lists it.
func qwen35Quantizable(name string) bool {
	if strings.HasPrefix(name, qwen35VisionPrefix) || strings.HasPrefix(name, qwen35MTPPrefix) {
		return true
	}
	if !strings.HasSuffix(name, ".weight") || strings.HasSuffix(name, "mlp.gate.weight") {
		return false
	}
	for _, s := range []string{"_proj.weight", "shared_expert_gate.weight", "lm_head.weight"} {
		if strings.HasSuffix(name, s) {
			return true
		}
	}
	return false
}
