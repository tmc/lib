//go:build !darwin && !tpu

package qwen35

import "fmt"

func validateInvariantWeights(m *GPUModelWeights) error {
	check := func(w *GPUWeight) error {
		if w.Rows <= 0 || w.Cols <= 0 {
			return fmt.Errorf("qwen35: invalid projection dimensions %dx%d", w.Rows, w.Cols)
		}
		var tile int
		switch w.Format {
		case QuantFP8Block, QuantFP8Tensor:
			tile = 128
		case QuantBF16:
			tile = 64
		default:
			return fmt.Errorf("qwen35: batch-invariant projection format %v unsupported", w.Format)
		}
		if w.Cols%tile != 0 {
			return fmt.Errorf("qwen35: projection width %d is not a multiple of %d", w.Cols, tile)
		}
		return nil
	}
	if err := check(&m.LMHead); err != nil {
		return fmt.Errorf("lm_head: %w", err)
	}
	for i := range m.Layers {
		l := &m.Layers[i]
		weights := []*GPUWeight{&l.GateProj, &l.UpProj, &l.DownProj}
		if l.IsLinear {
			weights = append(weights, &l.InProjQKV, &l.InProjZ, &l.InProjA, &l.InProjB, &l.OutProj)
		} else {
			weights = append(weights, &l.QProj, &l.KProj, &l.VProj, &l.OProj)
		}
		for _, w := range weights {
			if err := check(w); err != nil {
				return fmt.Errorf("layer %d: %w", i, err)
			}
		}
	}
	return nil
}
