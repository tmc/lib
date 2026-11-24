//go:build !darwin && !tpu

package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// UploadRetainedModelToGPU uploads a model that was loaded in its source
// dtypes, storing float32 weights on the device.
//
// This is the reference upload, and it is what the engine uses unless a half
// mode is selected explicitly.
func UploadRetainedModelToGPU(dev *cuda.Device, tracker *cuda.Tracker, m *RetainedModel, cfg *ModelConfig) (*GPUModelWeights, error) {
	return UploadRetainedModelToGPUAs(dev, tracker, m, cfg, WeightF32)
}

// UploadRetainedModelToGPUAs uploads a retained model with its weights stored
// on the device in dtype d.
//
// A tensor whose checkpoint dtype already matches d is transferred as its
// source bytes, so a BF16 checkpoint uploaded as bf16 is never widened and
// never rounded: the bytes on the device are the bytes in the file. A tensor in
// any other dtype is widened once and rounded once here, at the upload
// boundary. Either way the device holds exactly d.Bytes() bytes per weight, and
// no float32 copy of the model is materialized for a half upload.
func UploadRetainedModelToGPUAs(dev *cuda.Device, tracker *cuda.Tracker, m *RetainedModel, cfg *ModelConfig, d WeightDType) (*GPUModelWeights, error) {
	return uploadRetainedModel(dev, tracker, m, cfg, d, nil)
}

func checkRetainedQKNorm(m *RetainedModel, cfg *ModelConfig, d WeightDType, kind string) error {
	if cfg == nil || !cfg.QKNorm {
		return nil
	}
	if d != WeightBF16 {
		return cfg.refuseQKNorm(fmt.Sprintf("cuda %s %s", d, kind))
	}
	var layers int
	if m != nil {
		layers = len(m.Layers)
	}
	if m == nil || layers != cfg.NumHiddenLayers {
		return fmt.Errorf("cuda %s: %d layers, config has %d", kind, layers, cfg.NumHiddenLayers)
	}
	hd := cfg.HeadDim()
	for i, l := range m.Layers {
		if l.QNorm == nil || l.KNorm == nil || l.QNorm.Elems() != hd || l.KNorm.Elems() != hd {
			return fmt.Errorf("cuda %s: layer %d: missing or mismatched q_norm/k_norm (want %d elements)", kind, i, hd)
		}
	}
	return nil
}

// uploadRetainedModel places every tensor of m on dev in dtype d. When place
// is not nil it is offered each tensor first, and a tensor it places (ok true)
// is not uploaded.
func uploadRetainedModel(dev *cuda.Device, tracker *cuda.Tracker, m *RetainedModel, cfg *ModelConfig, d WeightDType, place func(*RetainedTensor) (WeightSlice, bool, error)) (*GPUModelWeights, error) {
	if err := d.check(); err != nil {
		return nil, err
	}
	if err := checkRetainedQKNorm(m, cfg, d, "retained upload"); err != nil {
		return nil, err
	}
	arena := cuda.NewTrackedArena(dev, tracker)
	committed := false
	defer func() {
		if !committed {
			_ = arena.Close()
		}
	}()
	upload := func(name string, t *RetainedTensor) (WeightSlice, error) {
		if place != nil {
			s, ok, err := place(t)
			if err != nil {
				return WeightSlice{}, fmt.Errorf("place %s: %w", name, err)
			}
			if ok {
				return s, nil
			}
		}
		s, err := uploadRetainedWeights(arena, d, t)
		if err != nil {
			return WeightSlice{}, fmt.Errorf("upload %s: %w", name, err)
		}
		return s, nil
	}

	embed, err := upload("embed_tokens", m.EmbedTokens)
	if err != nil {
		return nil, err
	}
	norm, err := upload("norm", m.Norm)
	if err != nil {
		return nil, err
	}
	lmHead := embed
	if m.LMHead != m.EmbedTokens {
		if lmHead, err = upload("lm_head", m.LMHead); err != nil {
			return nil, err
		}
	}

	layers := make([]GPULayerWeights, len(m.Layers))
	for i := range m.Layers {
		l := &m.Layers[i]
		for _, f := range []struct {
			dst  *WeightSlice
			name string
			src  *RetainedTensor
		}{
			{&layers[i].InputNorm, "input_norm", l.InputNorm},
			{&layers[i].PostNorm, "post_norm", l.PostNorm},
			{&layers[i].QNorm, "q_norm", l.QNorm},
			{&layers[i].KNorm, "k_norm", l.KNorm},
			{&layers[i].QBias, "q_bias", l.QBias},
			{&layers[i].KBias, "k_bias", l.KBias},
			{&layers[i].VBias, "v_bias", l.VBias},
			{&layers[i].WO, "wo", l.WO},
			{&layers[i].WDown, "wdown", l.WDown},
		} {
			s, err := upload(fmt.Sprintf("layer %d %s", i, f.name), f.src)
			if err != nil {
				return nil, err
			}
			*f.dst = s
		}
		// The query, key and value weights share one allocation, and so
		// do gate and up, which the serving step reads in place.
		for _, g := range []struct {
			name string
			dst  []*WeightSlice
			src  []*RetainedTensor
		}{
			{"wq, wk, wv", []*WeightSlice{&layers[i].WQ, &layers[i].WK, &layers[i].WV}, []*RetainedTensor{l.WQ, l.WK, l.WV}},
			{"wgate, wup", []*WeightSlice{&layers[i].WGate, &layers[i].WUp}, []*RetainedTensor{l.WGate, l.WUp}},
		} {
			if err := uploadRetainedGroup(arena, d, g.dst, g.src); err != nil {
				return nil, fmt.Errorf("upload layer %d %s: %w", i, g.name, err)
			}
		}
	}

	committed = true
	return &GPUModelWeights{
		EmbedTokens: embed,
		Layers:      layers,
		Norm:        norm,
		LMHead:      lmHead,
		dtype:       d,
		arena:       arena,
	}, nil
}

// uploadRetainedGroup uploads src into dst, adjacently in one allocation
// when d is half precision and every tensor is present (see
// uploadAdjacent), and one allocation each otherwise.
func uploadRetainedGroup(arena *cuda.Arena, d WeightDType, dst []*WeightSlice, src []*RetainedTensor) error {
	adjacent := d != WeightF32
	for _, t := range src {
		adjacent = adjacent && t != nil && t.Elems() > 0
	}
	if !adjacent {
		for i, t := range src {
			s, err := uploadRetainedWeights(arena, d, t)
			if err != nil {
				return err
			}
			*dst[i] = s
		}
		return nil
	}
	parts := make([][]uint16, len(src))
	for i, t := range src {
		parts[i] = packRetained(d, t)
	}
	ws, err := uploadAdjacent(arena, d, parts...)
	if err != nil {
		return err
	}
	for i, w := range ws {
		*dst[i] = w
	}
	return nil
}
