package main

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// f8E4M3 is the safetensors dtype of float8_e4m3fn, the encoding the fp8
// serving step's kernels write and its cuBLASLt plans read.
const f8E4M3 = "F8_E4M3"

// fp8ProjectionSuffixes name the linear projections the fp8 serving step
// holds in float8_e4m3fn. Embeddings, norms and the LM head stay in the
// checkpoint's half or float dtype; the step quantizes the LM head itself.
var fp8ProjectionSuffixes = []string{
	".self_attn.q_proj.weight",
	".self_attn.k_proj.weight",
	".self_attn.v_proj.weight",
	".self_attn.o_proj.weight",
	".mlp.gate_proj.weight",
	".mlp.up_proj.weight",
	".mlp.down_proj.weight",
}

// isFP8Projection reports whether name is a decoder layer projection weight.
func isFP8Projection(name string) bool {
	if !strings.HasPrefix(name, "model.layers.") {
		return false
	}
	for _, s := range fp8ProjectionSuffixes {
		if strings.HasSuffix(name, s) {
			return true
		}
	}
	return false
}

// auditFP8Checkpoint audits a checkpoint for the fp8 serving step. It
// accepts what auditCheckpoint accepts, and also projections stored as
// F8_E4M3 beside a weight_scale tensor in a layout fp8RowScales can map
// onto the step's per-row scales. A projection's input_scale is recorded as
// ignored: the step quantizes activations per row as it runs.
func auditFP8Checkpoint(cfg *ModelConfig, found map[string]checkpointTensor) (CheckpointReceipt, error) {
	return auditCheckpointFor(cfg, found, "BF16", true)
}

// auditFP8Tensor completes e, the entry for an expected tensor of the
// expected shape, and returns the problem with it, or "".
func auditFP8Tensor(e *TensorConsumption, found map[string]checkpointTensor) string {
	proj := isFP8Projection(e.Name)
	switch {
	case proj && e.DType == f8E4M3:
		scale, ok := found[strings.TrimSuffix(e.Name, ".weight")+".weight_scale"]
		if !ok {
			e.Action, e.Reason = "missing_scale", "F8_E4M3 weight without weight_scale"
			return "F8_E4M3 weight has no weight_scale"
		}
		kind, err := fp8ScaleKind(scale.DType, scale.Shape, e.Shape[0])
		if err != nil {
			e.Action, e.Reason = "wrong_scale", err.Error()
			return err.Error()
		}
		e.TargetType, e.Reason = f8E4M3, "pre-quantized, "+kind+" weight_scale"
	case e.DType != "F16" && e.DType != "BF16" && e.DType != "F32":
		e.Action, e.Reason = "wrong_dtype", "want F16, BF16, or F32"
		if proj {
			e.Reason = "want F8_E4M3 with weight_scale, F16, BF16, or F32"
		}
		return "dtype " + e.DType
	case proj:
		e.Action, e.TargetType, e.Reason = "converted", f8E4M3, "quantized per output row at load"
	default:
		e.TargetType = "BF16"
		if e.DType != "BF16" {
			e.Action = "converted"
		}
	}
	return ""
}

// auditFP8ScaleTensor completes e, the entry for a tensor the model does
// not expect, if it is the weight_scale or input_scale of a projection. It
// reports whether it was, and the problem with it, or "".
func auditFP8ScaleTensor(e *TensorConsumption, found map[string]checkpointTensor) (bool, string) {
	var weight string
	switch {
	case strings.HasSuffix(e.Name, ".weight_scale"):
		weight = strings.TrimSuffix(e.Name, "_scale")
	case strings.HasSuffix(e.Name, ".input_scale"):
		weight = strings.TrimSuffix(e.Name, ".input_scale") + ".weight"
	default:
		return false, ""
	}
	w, ok := found[weight]
	if !isFP8Projection(weight) || !ok {
		return false, ""
	}
	if w.DType != f8E4M3 {
		e.Action, e.Reason = "unused", "scale for a "+w.DType+" weight"
		return true, fmt.Sprintf("scale for %s, which is %s, not F8_E4M3", weight, w.DType)
	}
	if strings.HasSuffix(e.Name, ".weight_scale") {
		e.Action, e.TargetType, e.Reason = "loaded", "F32", "row scales of "+weight
		return true, ""
	}
	if n, err := elemCount(e.Shape); err != nil || n != 1 {
		e.Action, e.Reason = "wrong_scale", "want one per-tensor scale"
		return true, fmt.Sprintf("input_scale shape %v, want a per-tensor scale", e.Shape)
	}
	e.Action, e.Reason = "ignored", "activations are quantized per row at run time"
	return true, ""
}

// fp8ScaleKind reports how a weight_scale of dtype and shape maps onto a
// weight of rows output rows: "per-tensor" for one scale, "per-channel" for
// one per row. The step dequantizes row r of a projection by one float32
// scale, so any other layout, such as the block-wise scales of DeepSeek
// checkpoints or a scale per input column, is an error: converting it would
// mean requantizing the weight.
func fp8ScaleKind(dtype string, shape []int, rows int) (string, error) {
	switch dtype {
	case "F32", "BF16", "F16":
	default:
		return "", fmt.Errorf("weight_scale dtype %s, want F32, BF16, or F16", dtype)
	}
	n, err := elemCount(shape)
	if err != nil {
		return "", err
	}
	switch {
	case n == 1 && len(shape) <= 2:
		return "per-tensor", nil
	case len(shape) == 1 && shape[0] == rows, len(shape) == 2 && shape[0] == rows && shape[1] == 1:
		return "per-channel", nil
	}
	return "", fmt.Errorf("weight_scale shape %v for %d output rows: want [] or [1] per tensor, or [%d 1] per channel; block-wise and per-input-column scales are unsupported", shape, rows, rows)
}

// fp8RowScales returns the scale of each of a weight's rows output rows,
// given its weight_scale tensor: raw bytes in dtype with the given shape. A
// per-tensor scale is repeated for every row, which represents it exactly.
// Every scale must be positive and finite.
func fp8RowScales(dtype string, shape []int, raw []byte, rows int) ([]float32, error) {
	if _, err := fp8ScaleKind(dtype, shape, rows); err != nil {
		return nil, err
	}
	t, err := NewRetainedTensor(raw, dtype, shape)
	if err != nil {
		return nil, fmt.Errorf("weight_scale: %w", err)
	}
	v := t.DecodeFloat32()
	for i, s := range v {
		if !(s > 0) || math.IsInf(float64(s), 0) {
			return nil, fmt.Errorf("weight_scale %d is %g, want a positive finite value", i, s)
		}
	}
	if len(v) == rows {
		return v, nil
	}
	out := make([]float32, rows)
	for i := range out {
		out[i] = v[0]
	}
	return out, nil
}

// fp8CheckpointError reports whether err rejects a checkpoint for holding
// F8_E4M3 tensors, which only the fp8 serving step loads.
func fp8CheckpointError(err error) bool {
	var ce *CheckpointError
	if !errors.As(err, &ce) {
		return false
	}
	for _, t := range ce.Receipt.Tensors {
		if t.DType == f8E4M3 {
			return true
		}
	}
	return false
}
