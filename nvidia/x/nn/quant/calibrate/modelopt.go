// SPDX-License-Identifier: Apache-2.0

package calibrate

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/nn/ckpt"
	"github.com/tmc/lib/nvidia/x/nn/quant"
)

// WriteModelOptNVFP4 exports calibrated NVFP4 linear layers to dir in the
// NVIDIA ModelOpt checkpoint layout: model.safetensors plus
// hf_quant_config.json. Every exported layer satisfies [ckpt.ReadNVFP4Linear]
// and hf_quant_config.json satisfies [ckpt.ParseQuantConfig].
//
// Each layer prefix emits:
//
//   - <prefix>.weight          U8      [OutFeatures, InFeatures/2]
//   - <prefix>.weight_scale    F8_E4M3 [OutFeatures, InFeatures/16]
//   - <prefix>.weight_scale_2  F32     []
//   - <prefix>.input_scale     F32     []
//
// When a layer carries per-channel AWQ or SmoothQuant scaling (InputScale),
// WriteModelOptNVFP4 also writes <prefix>.pre_quant_scale (F32, [InFeatures]).
func WriteModelOptNVFP4(dir string, layers map[string]*CalibratedLinear) error {
	if dir == "" {
		return errors.New("calibrate: output directory is empty")
	}
	if len(layers) == 0 {
		return errors.New("calibrate: no layers to export")
	}

	names := make([]string, 0, len(layers))
	for name := range layers {
		if name == "" {
			return errors.New("calibrate: empty layer prefix")
		}
		names = append(names, name)
	}
	slices.Sort(names)

	tensors := make([]safetensors.Tensor, 0, len(names)*5)
	for _, prefix := range names {
		cl := layers[prefix]
		if cl == nil {
			return fmt.Errorf("calibrate: layer %q is nil", prefix)
		}
		if cl.Format != FormatNVFP4 || cl.NVFP4 == nil {
			return fmt.Errorf("calibrate: layer %q has format %q, want nvfp4 for ModelOpt export", prefix, cl.Format)
		}
		w := cl.NVFP4
		if w.Rows <= 0 || w.Cols <= 0 || w.Cols%64 != 0 {
			return fmt.Errorf("calibrate: layer %q shape [%d, %d]: K must be a positive multiple of 64 for ModelOpt NVFP4", prefix, w.Rows, w.Cols)
		}
		if len(w.Packed) != w.Rows*w.Cols/2 {
			return fmt.Errorf("calibrate: layer %q Packed has %d bytes, want %d", prefix, len(w.Packed), w.Rows*w.Cols/2)
		}
		if len(w.Scales) != w.Rows*(w.Cols/quant.NVFP4BlockElements) {
			return fmt.Errorf("calibrate: layer %q Scales has %d bytes, want %d", prefix, len(w.Scales), w.Rows*(w.Cols/quant.NVFP4BlockElements))
		}
		for i, code := range w.Scales {
			if code&0x7f == 0x7f {
				return fmt.Errorf("calibrate: layer %q weight_scale[%d] is NaN (%#02x)", prefix, i, code)
			}
			if code&0x80 != 0 && code != 0x80 {
				return fmt.Errorf("calibrate: layer %q weight_scale[%d] is negative (%#02x)", prefix, i, code)
			}
		}
		if !(w.TensorScale > 0) || math.IsInf(float64(w.TensorScale), 0) {
			return fmt.Errorf("calibrate: layer %q weight_scale_2 = %v, want positive and finite", prefix, w.TensorScale)
		}
		inScale := cl.ActGlobalScale
		if inScale == 0 {
			inScale = 1.0
		}
		if !(inScale > 0) || math.IsInf(float64(inScale), 0) {
			return fmt.Errorf("calibrate: layer %q input_scale = %v, want positive and finite", prefix, inScale)
		}

		tensors = append(tensors,
			safetensors.Tensor{
				Name:  prefix + ".weight",
				Dtype: safetensors.U8,
				Shape: []int{w.Rows, w.Cols / 2},
				Data:  w.Packed,
			},
			safetensors.Tensor{
				Name:  prefix + ".weight_scale",
				Dtype: safetensors.F8E4M3,
				Shape: []int{w.Rows, w.Cols / quant.NVFP4BlockElements},
				Data:  w.Scales,
			},
			safetensors.Tensor{
				Name:  prefix + ".weight_scale_2",
				Dtype: safetensors.F32,
				Shape: []int{},
				Data:  encodeF32Scalar(w.TensorScale),
			},
			safetensors.Tensor{
				Name:  prefix + ".input_scale",
				Dtype: safetensors.F32,
				Shape: []int{},
				Data:  encodeF32Scalar(inScale),
			},
		)

		if len(cl.InputScale) > 0 {
			if len(cl.InputScale) != w.Cols {
				return fmt.Errorf("calibrate: layer %q InputScale length (%d) != K (%d)", prefix, len(cl.InputScale), w.Cols)
			}
			data, err := safetensors.EncodeFloat32(safetensors.F32, cl.InputScale)
			if err != nil {
				return fmt.Errorf("calibrate: encode %s.pre_quant_scale: %w", prefix, err)
			}
			tensors = append(tensors, safetensors.Tensor{
				Name:  prefix + ".pre_quant_scale",
				Dtype: safetensors.F32,
				Shape: []int{w.Cols},
				Data:  data,
			})
		}
	}

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("calibrate: create %s: %w", dir, err)
	}

	weightsPath := filepath.Join(dir, "model.safetensors")
	metadata := map[string]string{
		"format":     "pt",
		"quant_algo": "NVFP4",
	}
	if err := safetensors.WriteFile(weightsPath, tensors, metadata); err != nil {
		return fmt.Errorf("calibrate: write %s: %w", weightsPath, err)
	}

	var qc ckpt.QuantConfig
	qc.Producer.Name = "modelopt"
	qc.Producer.Version = "0.1"
	qc.Quantization.QuantAlgo = "NVFP4"
	qc.Quantization.GroupSize = quant.NVFP4BlockElements
	qc.Quantization.ExcludeModules = []string{}

	cfgBytes, err := json.MarshalIndent(qc, "", "  ")
	if err != nil {
		return fmt.Errorf("calibrate: encode %s: %w", ckpt.QuantConfigFile, err)
	}
	cfgPath := filepath.Join(dir, ckpt.QuantConfigFile)
	if err := os.WriteFile(cfgPath, append(cfgBytes, '\n'), 0o644); err != nil {
		return fmt.Errorf("calibrate: write %s: %w", cfgPath, err)
	}
	return nil
}

func encodeF32Scalar(v float32) []byte {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
	return b[:]
}
