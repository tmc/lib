//go:build !darwin && !tpu

package qwen35

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func planNextLinear(dev *cuda.Device, cfg *Config, idx *SafetensorsIndex, prefix string, layer *GPULayerWeights,
	add func(string, func([]byte, LocatedTensor) error) error, total *int64,
) error {
	parts := nextLinearRows(cfg)
	dsts := [4]*GPUWeight{&layer.InProjQKV, &layer.InProjZ, &layer.InProjA, &layer.InProjB}
	cols := cfg.HiddenSize

	for _, ids := range [2][2]int{{0, 1}, {2, 3}} {
		first, second := parts[ids[0]], parts[ids[1]]
		name := prefix + first.name
		r := len(first.rows) + len(second.rows)
		blockFP8 := ids[0] == 0
		dtype, width, format := "BF16", cols*2, QuantBF16
		if blockFP8 {
			dtype, width, format = "F8_E4M3", cols, QuantFP8Block
		}
		loc := idx.Tensors[name+".weight"]
		if !hasShape(loc.Entry, dtype, r, cols) {
			return fmt.Errorf("qwen35: invalid fused tensor %s.weight", name)
		}
		for _, i := range ids {
			dsts[i].Rows, dsts[i].Cols, dsts[i].Format = len(parts[i].rows), cols, format
		}
		if err := add(name+".weight", func(raw []byte, _ LocatedTensor) error {
			for _, i := range ids {
				rows, dst := parts[i].rows, dsts[i]
				out := make([]byte, len(rows)*width)
				for j, from := range rows {
					copy(out[j*width:], raw[from*width:(from+1)*width])
				}
				buf, err := cuda.Alloc[byte](dev, len(out))
				if err != nil {
					return err
				}
				dst.Data = buf
				*total += int64(buf.SizeBytes())
				if err := buf.CopyFromHost(out); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			return err
		}
		if !blockFP8 {
			continue
		}
		scaleCols := cols / 128
		scales := idx.Tensors[name+".weight_scale_inv"]
		if !hasShape(scales.Entry, "BF16", r/128, scaleCols) {
			return fmt.Errorf("qwen35: invalid fused scale tensor %s.weight_scale_inv", name)
		}
		for _, i := range ids {
			dsts[i].ScaleCols = scaleCols
		}
		if err := add(name+".weight_scale_inv", func(raw []byte, loc LocatedTensor) error {
			vals, err := DecodeFloatSlice(loc.Entry.DType, raw)
			if err != nil {
				return err
			}
			for _, i := range ids {
				rows, dst := parts[i].rows, dsts[i]
				out := make([]float32, len(rows)/128*scaleCols)
				for j := 0; j < len(rows); j += 128 {
					from := rows[j] / 128 * scaleCols
					copy(out[j/128*scaleCols:], vals[from:from+scaleCols])
				}
				buf, err := cuda.Alloc[float32](dev, len(out))
				if err != nil {
					return err
				}
				dst.BlockScales = buf
				*total += int64(buf.SizeBytes())
				if err := buf.CopyFromHost(out); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			return err
		}
	}
	return nil
}

func hasShape(e SafetensorsEntry, dtype string, rows, cols int) bool {
	return e.DType == dtype && len(e.Shape) == 2 && e.Shape[0] == rows && e.Shape[1] == cols
}
