// Package modelopt reads checkpoints exported by NVIDIA Model Optimizer
// (ModelOpt) in the Hugging Face layout.
//
// [ParseQuantConfig] decodes hf_quant_config.json and rejects fields it does
// not know. [QuantConfig.Excluded] reports whether a module was left
// unquantized by the exporter's exclude_modules patterns.
//
// [ReadNVFP4Linear] reads one NVFP4 linear layer, the four tensors ModelOpt
// writes under its module name:
//
//	weight          U8      [N, K/2]   two E2M1 codes per byte, element 2i in the low nibble
//	weight_scale    F8_E4M3 [N, K/16]  one unsigned scale per 16 elements of a row
//	weight_scale_2  F32     []         the tensor scale
//	input_scale     F32     []         the static activation scale, for W4A4
//
// The weight is returned as an [mxfp4.NVFP4Weight], whose layout is the same
// bytes, so [mxfp4.NVFP4Weight.Dequantize] is the host dequantization:
// element (r, c) is E2M1(code) * E4M3(weight_scale[r, c/16]) * weight_scale_2.
//
// Usage:
//
//	ckpt, err := safetensors.OpenSharded(dir)
//	lin, err := modelopt.ReadNVFP4Linear(ckpt, "model.layers.0.mlp.experts.0.gate_proj")
//	w, err := lin.Weight.Dequantize()
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package modelopt
