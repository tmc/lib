//go:build !darwin && !tpu

package qwen35

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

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
