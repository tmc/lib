// SPDX-License-Identifier: Apache-2.0

package ckpt

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

// Tensors reads named tensors. [*safetensors.File] and
// [*safetensors.Sharded] implement it.
type Tensors interface {
	Tensor(name string) (safetensors.Tensor, error)
}

// An NVFP4Linear is a linear layer exported by ModelOpt as NVFP4.
type NVFP4Linear struct {
	// Weight holds weight (Packed), weight_scale (Scales) and
	// weight_scale_2 (TensorScale).
	Weight *nnquant.NVFP4Weight

	// InputScale is input_scale, the static global scale of the
	// activations for a kernel that also quantizes them (W4A4).
	InputScale float32
}

// ReadNVFP4Linear reads the NVFP4 linear layer whose tensors are named
// prefix+".weight", prefix+".weight_scale", prefix+".weight_scale_2" and
// prefix+".input_scale". It checks every dtype and shape, and rejects NaN or
// negative block scales and tensor or input scales that are not positive and
// finite. K must be a multiple of 64, as [nnquant.NVFP4Weight] requires.
func ReadNVFP4Linear(ts Tensors, prefix string) (*NVFP4Linear, error) {
	w, err := ts.Tensor(prefix + ".weight")
	if err != nil {
		return nil, fmt.Errorf("modelopt: %w", err)
	}
	if w.Dtype != safetensors.U8 || len(w.Shape) != 2 {
		return nil, fmt.Errorf("modelopt: %s.weight is %s %v, want U8 [N, K/2]", prefix, w.Dtype, w.Shape)
	}
	n, k := w.Shape[0], 2*w.Shape[1]
	if n <= 0 || k <= 0 || k%64 != 0 {
		return nil, fmt.Errorf("modelopt: %s.weight shape %v: K = %d is not a positive multiple of 64", prefix, w.Shape, k)
	}
	s, err := ts.Tensor(prefix + ".weight_scale")
	if err != nil {
		return nil, fmt.Errorf("modelopt: %w", err)
	}
	if want := []int{n, k / nnquant.NVFP4BlockElements}; s.Dtype != safetensors.F8E4M3 || !slices.Equal(s.Shape, want) {
		return nil, fmt.Errorf("modelopt: %s.weight_scale is %s %v, want F8_E4M3 %v", prefix, s.Dtype, s.Shape, want)
	}
	for i, code := range s.Data {
		if code&0x7f == 0x7f {
			return nil, fmt.Errorf("modelopt: %s.weight_scale[%d, %d] is NaN", prefix, i/(k/16), i%(k/16))
		}
		if code&0x80 != 0 && code != 0x80 {
			return nil, fmt.Errorf("modelopt: %s.weight_scale[%d, %d] = %#02x is negative", prefix, i/(k/16), i%(k/16), code)
		}
	}
	ws2, err := scalar(ts, prefix+".weight_scale_2")
	if err != nil {
		return nil, err
	}
	in, err := scalar(ts, prefix+".input_scale")
	if err != nil {
		return nil, err
	}
	return &NVFP4Linear{
		Weight:     &nnquant.NVFP4Weight{Rows: n, Cols: k, Packed: w.Data, Scales: s.Data, TensorScale: ws2},
		InputScale: in,
	}, nil
}

func scalar(ts Tensors, name string) (float32, error) {
	t, err := ts.Tensor(name)
	if err != nil {
		return 0, fmt.Errorf("modelopt: %w", err)
	}
	if t.Dtype != safetensors.F32 || len(t.Shape) != 0 || len(t.Data) != 4 {
		return 0, fmt.Errorf("modelopt: %s is %s %v, want an F32 scalar", name, t.Dtype, t.Shape)
	}
	v := math.Float32frombits(binary.LittleEndian.Uint32(t.Data))
	if !(v > 0) || math.IsInf(float64(v), 0) {
		return 0, fmt.Errorf("modelopt: %s = %v, want positive and finite", name, v)
	}
	return v, nil
}
