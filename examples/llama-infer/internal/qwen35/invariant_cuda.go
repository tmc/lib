//go:build !darwin && !tpu

package qwen35

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func validateInvariantWeights(c *Config, m *GPUModelWeights) error {
	type projection struct {
		w          *GPUWeight
		name       string
		rows, cols int
	}
	check := func(p projection) error {
		w := p.w
		if w.Rows != p.rows || w.Cols != p.cols {
			return fmt.Errorf("qwen35: %s projection dimensions %dx%d, want %dx%d",
				p.name, w.Rows, w.Cols, p.rows, p.cols)
		}
		if w.Rows <= 0 || w.Cols <= 0 {
			return fmt.Errorf("qwen35: invalid %s projection dimensions %dx%d", p.name, w.Rows, w.Cols)
		}
		var tile int
		switch w.Format {
		case QuantFP8Block, QuantFP8Tensor, QuantNVFP4:
			tile = 128
		case QuantBF16:
			tile = 64
		default:
			return fmt.Errorf("qwen35: batch-invariant %s projection format %v unsupported", p.name, w.Format)
		}
		if w.Cols%tile != 0 {
			return fmt.Errorf("qwen35: %s projection width %d is not a multiple of %d", p.name, w.Cols, tile)
		}
		if w.Format == QuantFP8Block && (w.ScaleCols != w.Cols/128 ||
			w.BlockScales.Len() != (w.Rows+127)/128*w.ScaleCols) {
			return fmt.Errorf("qwen35: %s projection block scales do not match its dimensions", p.name)
		}
		if w.Format == QuantNVFP4 {
			if c.Quant.Method != "modelopt" {
				return fmt.Errorf("qwen35: batch-invariant NVFP4 %s projection requires a ModelOpt checkpoint", p.name)
			}
			if w.Data.Len() != w.Rows*(w.Cols/2) || w.FP4Scales.Len() != w.Rows*(w.Cols/16) {
				return fmt.Errorf("qwen35: %s projection values or group scales do not match its dimensions", p.name)
			}
		}
		return nil
	}
	h := c.HiddenSize
	if err := check(projection{&m.LMHead, "lm_head", c.VocabSize, h}); err != nil {
		return err
	}
	for i := range m.Layers {
		l := &m.Layers[i]
		weights := []projection{
			{&l.GateProj, "gate_proj", c.IntermediateSize, h},
			{&l.UpProj, "up_proj", c.IntermediateSize, h},
			{&l.DownProj, "down_proj", h, c.IntermediateSize},
		}
		if l.MoE != nil {
			weights = append(weights,
				projection{&l.MoE.router, "router", c.NumExperts, h},
				projection{&l.MoE.sharedGate, "shared_expert_gate", 1, h},
			)
		}
		if l.IsLinear {
			v := c.LinearValueDim()
			n := c.LinearNumValueHeads
			weights = append(weights,
				projection{&l.InProjQKV, "in_proj_qkv", c.LinearConvDim(), h},
				projection{&l.InProjZ, "in_proj_z", v, h},
				projection{&l.InProjA, "in_proj_a", n, h},
				projection{&l.InProjB, "in_proj_b", n, h},
				projection{&l.OutProj, "out_proj", h, v},
			)
		} else {
			q := c.NumAttentionHeads * c.HeadDim
			kv := c.NumKeyValueHeads * c.HeadDim
			weights = append(weights,
				projection{&l.QProj, "q_proj", 2 * q, h},
				projection{&l.KProj, "k_proj", kv, h},
				projection{&l.VProj, "v_proj", kv, h},
				projection{&l.OProj, "o_proj", h, q},
			)
		}
		for _, p := range weights {
			if err := check(p); err != nil {
				return fmt.Errorf("layer %d: %w", i, err)
			}
		}
	}
	return nil
}

func (e *Engine) prefillInvariantLinear(w *GPUWeight, x, y cuda.Slice[float32], rows int, reuse bool) error {
	if !reuse {
		n := ((rows + 7) &^ 7) * w.Cols
		if err := e.k.invPack.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			x.Ptr(), e.dInvariantX.Ptr(), int32(rows), int32(w.Cols),
		); err != nil {
			return err
		}
	}
	if w.Format == QuantBF16 && w.Rows <= 64 {
		return e.k.invSmall.Grid(uint32(w.Rows), uint32((rows+7)/8), 1).Block(256, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), e.dInvariantX.Ptr(), y.Ptr(), int32(w.Rows), int32(w.Cols), int32(rows),
		)
	}
	if w.Format == QuantNVFP4 {
		return e.k.invPrefillNVFP4.Grid(uint32((w.Rows+15)/16), uint32((rows+63)/64), 1).Block(256, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.FP4Scales.Ptr(), w.ScaleScalar, e.dInvariantX.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(rows),
		)
	}
	var format int32
	switch w.Format {
	case QuantFP8Block:
		format = 0
	case QuantFP8Tensor:
		format = 1
	case QuantBF16:
		format = 2
	default:
		return fmt.Errorf("qwen35: unsupported invariant projection format %v", w.Format)
	}
	return e.k.invPrefill.Grid(uint32((w.Rows+15)/16), uint32((rows+63)/64), 1).Block(256, 1, 1).On(e.stream).Launch(
		w.Data.Ptr(), w.BlockScales.Ptr(), w.ScaleScalar, e.dInvariantX.Ptr(), y.Ptr(),
		int32(w.Rows), int32(w.Cols), int32(rows), int32(w.ScaleCols), format,
	)
}
