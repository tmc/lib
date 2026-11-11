package main

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// GPULayerWeights holds GPU-allocated parameter buffers for one transformer layer.
type GPULayerWeights struct {
	InputNorm cudamem.Slice[float32]
	PostNorm  cudamem.Slice[float32]
	WQ        cudamem.Slice[float32]
	WK        cudamem.Slice[float32]
	WV        cudamem.Slice[float32]
	WO        cudamem.Slice[float32]
	WGate     cudamem.Slice[float32]
	WUp       cudamem.Slice[float32]
	WDown     cudamem.Slice[float32]
}

// GPUModelWeights holds all model weights residing in GPU device memory.
type GPUModelWeights struct {
	EmbedTokens cudamem.Slice[float32]
	Layers      []GPULayerWeights
	Norm        cudamem.Slice[float32]
	LMHead      cudamem.Slice[float32] // EmbedTokens itself when tied

	tied bool // LMHead is EmbedTokens
}

// Free releases all GPU memory buffers.
func (mw *GPUModelWeights) Free() {
	if mw.EmbedTokens.Len() > 0 {
		mw.EmbedTokens.Free()
	}
	for _, l := range mw.Layers {
		l.InputNorm.Free()
		l.PostNorm.Free()
		l.WQ.Free()
		l.WK.Free()
		l.WV.Free()
		l.WO.Free()
		l.WGate.Free()
		l.WUp.Free()
		l.WDown.Free()
	}
	if mw.Norm.Len() > 0 {
		mw.Norm.Free()
	}
	if mw.LMHead.Len() > 0 && !mw.tied {
		mw.LMHead.Free()
	}
}

// Names of the checkpoint tensors the LM head can come from.
const (
	lmHeadName = "lm_head.weight"
	embedName  = "model.embed_tokens.weight"
)

// lmHead returns the LM head of the checkpoint sw. If sw has
// lm_head.weight, lmHead returns its values. Otherwise, if tie is set, as
// tie_word_embeddings sets it, the head is the embedding matrix and
// lmHead returns tied true and no data. An untied checkpoint without
// lm_head.weight is an error.
func lmHead(sw *safetensors.Sharded, tie bool) (data []float32, tied bool, err error) {
	if _, ok := sw.Info(lmHeadName); ok {
		t, err := sw.Tensor(lmHeadName)
		if err != nil {
			return nil, false, err
		}
		return decodeTensorToFloat32(t.Data, string(t.Dtype)), false, nil
	}
	if !tie {
		return nil, false, fmt.Errorf("missing tensor %s and tie_word_embeddings is false", lmHeadName)
	}
	if _, ok := sw.Info(embedName); !ok {
		return nil, false, fmt.Errorf("missing tensor %s, which tie_word_embeddings makes the lm_head", embedName)
	}
	return nil, true, nil
}

// A tensorSpec names a checkpoint tensor LoadGPUModel uploads and the
// number of elements it must hold.
type tensorSpec struct {
	name string
	n    int
}

// modelTensors returns the tensors LoadGPUModel uploads for cfg, in
// upload order. The LM head is not among them; lmHead selects it.
//
// Every tensor is required, for every architecture: none is optional.
// ForwardToken passes each one, except o_proj and model.norm, to a kernel
// that reads all n elements and has no path for an absent buffer. o_proj
// and model.norm are read by no kernel, but every Qwen2, Qwen3 and Llama
// checkpoint has them.
//
// The tensors that are optional by architecture are not here because no
// kernel takes them: Qwen2's self_attn.{q,k,v}_proj.bias, Qwen3's
// self_attn.{q,k}_norm.weight, and Llama's biases under attention_bias
// and mlp_bias. The fused QKV kernel computes x·W with no bias term and
// the RoPE kernel normalizes neither q nor k, so LoadGPUModel neither
// reads nor checks them, and the kernels compute those layers without
// them.
func modelTensors(cfg *QwenConfig) []tensorSpec {
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim
	h, ff := cfg.HiddenSize, cfg.IntermediateSize

	specs := []tensorSpec{
		{embedName, cfg.VocabSize * h},
		{"model.norm.weight", h},
	}
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		p := fmt.Sprintf("model.layers.%d.", i)
		specs = append(specs,
			tensorSpec{p + "input_layernorm.weight", h},
			tensorSpec{p + "post_attention_layernorm.weight", h},
			tensorSpec{p + "self_attn.q_proj.weight", h * qDim},
			tensorSpec{p + "self_attn.k_proj.weight", h * kvDim},
			tensorSpec{p + "self_attn.v_proj.weight", h * kvDim},
			tensorSpec{p + "self_attn.o_proj.weight", qDim * h},
			tensorSpec{p + "mlp.gate_proj.weight", h * ff},
			tensorSpec{p + "mlp.up_proj.weight", h * ff},
			tensorSpec{p + "mlp.down_proj.weight", ff * h},
		)
	}
	return specs
}

// checkTensors reports the first tensor of specs that sw does not have,
// holds in a dtype decodeTensorToFloat32 does not decode, or holds with
// a different number of elements.
func checkTensors(sw *safetensors.Sharded, specs []tensorSpec) error {
	for _, s := range specs {
		info, ok := sw.Info(s.name)
		if !ok {
			return fmt.Errorf("missing tensor %s", s.name)
		}
		switch info.Dtype {
		case safetensors.F32, safetensors.F16, safetensors.BF16:
		default:
			return fmt.Errorf("tensor %s has dtype %s, want F32, F16 or BF16", s.name, info.Dtype)
		}
		n := 1
		for _, d := range info.Shape {
			n *= d
		}
		if n != s.n {
			return fmt.Errorf("tensor %s has %d elements, want %d", s.name, n, s.n)
		}
	}
	return nil
}

// LoadGPUModel loads safetensors files from modelDir and transfers tensors to dev.
// It allocates no device memory unless the checkpoint has every tensor
// modelTensors lists, and it never invents a value for one it lacks.
func LoadGPUModel(dev *cuda.Device, modelDir string, cfg *QwenConfig) (*GPUModelWeights, error) {
	sw, err := safetensors.OpenSharded(modelDir)
	if err != nil {
		return nil, fmt.Errorf("open safetensors: %w", err)
	}
	defer sw.Close()

	lmHeadData, tied, err := lmHead(sw, cfg.TieWordEmbeddings)
	if err != nil {
		return nil, fmt.Errorf("load lm_head: %w", err)
	}
	specs := modelTensors(cfg)
	if err := checkTensors(sw, specs); err != nil {
		return nil, fmt.Errorf("load model: %w", err)
	}
	want := make(map[string]bool, len(specs)) // checked by checkTensors
	for _, s := range specs {
		want[s.name] = true
	}

	upload := func(data []float32) (cudamem.Slice[float32], error) {
		s, err := cudamem.Alloc[float32](dev, len(data))
		if err != nil {
			return cudamem.Slice[float32]{}, err
		}
		if err := s.CopyFromHost(data); err != nil {
			s.Free()
			return cudamem.Slice[float32]{}, err
		}
		return s, nil
	}
	var loadErr error
	getTensor := func(name string) cudamem.Slice[float32] {
		if loadErr != nil {
			return cudamem.Slice[float32]{}
		}
		if !want[name] {
			loadErr = fmt.Errorf("tensor %s is not in modelTensors", name)
			return cudamem.Slice[float32]{}
		}
		t, err := sw.Tensor(name)
		if err != nil {
			loadErr = err
			return cudamem.Slice[float32]{}
		}
		s, err := upload(decodeTensorToFloat32(t.Data, string(t.Dtype)))
		if err != nil {
			loadErr = fmt.Errorf("upload %s: %w", name, err)
		}
		return s
	}

	fmt.Printf("[Model Loader] Streaming %d layers into GPU VRAM...\n", cfg.NumHiddenLayers)
	mw := &GPUModelWeights{
		EmbedTokens: getTensor(embedName),
		Norm:        getTensor("model.norm.weight"),
		Layers:      make([]GPULayerWeights, cfg.NumHiddenLayers),
	}
	if tied {
		mw.LMHead, mw.tied = mw.EmbedTokens, true
	} else if loadErr == nil {
		if mw.LMHead, err = upload(lmHeadData); err != nil {
			loadErr = fmt.Errorf("upload %s: %w", lmHeadName, err)
		}
	}

	for i := 0; i < cfg.NumHiddenLayers && loadErr == nil; i++ {
		if (i+1)%16 == 0 || i == cfg.NumHiddenLayers-1 {
			fmt.Printf("  Transferred layer %d/%d to GPU\n", i+1, cfg.NumHiddenLayers)
		}
		prefix := fmt.Sprintf("model.layers.%d.", i)
		mw.Layers[i] = GPULayerWeights{
			InputNorm: getTensor(prefix + "input_layernorm.weight"),
			PostNorm:  getTensor(prefix + "post_attention_layernorm.weight"),
			WQ:        getTensor(prefix + "self_attn.q_proj.weight"),
			WK:        getTensor(prefix + "self_attn.k_proj.weight"),
			WV:        getTensor(prefix + "self_attn.v_proj.weight"),
			WO:        getTensor(prefix + "self_attn.o_proj.weight"),
			WGate:     getTensor(prefix + "mlp.gate_proj.weight"),
			WUp:       getTensor(prefix + "mlp.up_proj.weight"),
			WDown:     getTensor(prefix + "mlp.down_proj.weight"),
		}
	}
	if loadErr != nil {
		mw.Free()
		return nil, fmt.Errorf("load model: %w", loadErr)
	}
	return mw, nil
}

func decodeTensorToFloat32(raw []byte, dtype string) []float32 {
	switch dtype {
	case "BF16", "bfloat16":
		n := len(raw) / 2
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			bits := uint32(raw[i*2]) | uint32(raw[i*2+1])<<8
			floats[i] = math.Float32frombits(bits << 16)
		}
		return floats
	case "F16", "float16":
		n := len(raw) / 2
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			h := uint32(raw[i*2]) | uint32(raw[i*2+1])<<8
			sign := (h & 0x8000) << 16
			exp := (h & 0x7C00) >> 10
			mant := h & 0x03FF
			var fBits uint32
			if exp == 0 {
				if mant != 0 {
					for mant&0x0400 == 0 {
						mant <<= 1
						exp--
					}
					exp++
					mant &= 0x03FF
					fBits = sign | ((exp + 112) << 23) | (mant << 13)
				} else {
					fBits = sign
				}
			} else if exp == 31 {
				fBits = sign | (0xFF << 23) | (mant << 13)
			} else {
				fBits = sign | ((exp + 112) << 23) | (mant << 13)
			}
			floats[i] = math.Float32frombits(fBits)
		}
		return floats
	case "F32", "float32":
		fallthrough
	default:
		n := len(raw) / 4
		floats := make([]float32, n)
		for i := 0; i < n; i++ {
			bits := uint32(raw[i*4]) | uint32(raw[i*4+1])<<8 | uint32(raw[i*4+2])<<16 | uint32(raw[i*4+3])<<24
			floats[i] = math.Float32frombits(bits)
		}
		return floats
	}
}
