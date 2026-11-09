package main

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

// fp8CheckpointFixture is checkpointFixture with every projection stored as
// F8_E4M3 beside a per-channel BF16 weight_scale, as the RedHat and
// neuralmagic FP8-dynamic checkpoints store them.
func fp8CheckpointFixture() (*ModelConfig, map[string]checkpointTensor) {
	cfg, found := checkpointFixture()
	for name, t := range found {
		if isFP8Projection(name) {
			found[name] = checkpointTensor{DType: f8E4M3, Shape: t.Shape}
			found[strings.TrimSuffix(name, ".weight")+".weight_scale"] = checkpointTensor{DType: "BF16", Shape: []int{t.Shape[0], 1}}
		}
	}
	return cfg, found
}

const fp8FixtureQ = "model.layers.0.self_attn.q_proj.weight"

func TestAuditFP8Checkpoint(t *testing.T) {
	cfg, found := fp8CheckpointFixture()
	found[strings.TrimSuffix(fp8FixtureQ, ".weight")+".input_scale"] = checkpointTensor{DType: "F32", Shape: []int{}}
	// A per-tensor scale, as AutoFP8 writes it.
	found["model.layers.0.mlp.down_proj.weight_scale"] = checkpointTensor{DType: "F32", Shape: []int{}}
	receipt, err := auditFP8Checkpoint(cfg, found)
	if err != nil {
		t.Fatal(err)
	}
	got := make(map[string]TensorConsumption)
	for _, e := range receipt.Tensors {
		got[e.Name] = e
	}
	for _, tc := range []struct{ name, action, target, reason string }{
		{fp8FixtureQ, "loaded", f8E4M3, "pre-quantized, per-channel weight_scale"},
		{"model.layers.0.mlp.down_proj.weight", "loaded", f8E4M3, "pre-quantized, per-tensor weight_scale"},
		{"model.layers.0.self_attn.q_proj.weight_scale", "loaded", "F32", "row scales of " + fp8FixtureQ},
		{"model.layers.0.self_attn.q_proj.input_scale", "ignored", "", "activations are quantized per row at run time"},
		{"model.embed_tokens.weight", "loaded", "BF16", ""},
	} {
		e := got[tc.name]
		if e.Action != tc.action || e.TargetType != tc.target || e.Reason != tc.reason {
			t.Errorf("%s: action %q target %q reason %q, want %q %q %q", tc.name, e.Action, e.TargetType, e.Reason, tc.action, tc.target, tc.reason)
		}
	}
}

// TestAuditCheckpointRejectsFP8 pins the default loaders: only the fp8
// serving step accepts F8_E4M3 tensors.
func TestAuditCheckpointRejectsFP8(t *testing.T) {
	cfg, found := fp8CheckpointFixture()
	_, err := auditCheckpoint(cfg, found, "F32")
	if err == nil || !strings.Contains(err.Error(), fp8FixtureQ+": dtype F8_E4M3") {
		t.Fatalf("auditCheckpoint = %v, want F8_E4M3 rejected", err)
	}
	if !fp8CheckpointError(err) {
		t.Errorf("fp8CheckpointError(%v) = false", err)
	}
	cfg, found = checkpointFixture()
	found["model.norm.weight"] = checkpointTensor{DType: "I32", Shape: []int{4}}
	if _, err := auditCheckpoint(cfg, found, "F32"); fp8CheckpointError(err) {
		t.Errorf("fp8CheckpointError(%v) = true for an I32 tensor", err)
	}
}

// TestAuditFP8CheckpointRejects plants one defect per case. Each must be
// rejected with the problem named.
func TestAuditFP8CheckpointRejects(t *testing.T) {
	const qs = "model.layers.0.self_attn.q_proj.weight_scale"
	for _, tc := range []struct {
		name string
		edit func(map[string]checkpointTensor)
		want string
	}{
		{"missing scale", func(m map[string]checkpointTensor) { delete(m, qs) }, "has no weight_scale"},
		// q_proj is [4 4]; a scale per input column is [1 4].
		{"per-input-column scale", func(m map[string]checkpointTensor) {
			m[qs] = checkpointTensor{DType: "BF16", Shape: []int{1, 4}}
		}, "weight_scale shape [1 4] for 4 output rows"},
		{"block-wise scale", func(m map[string]checkpointTensor) {
			m[qs] = checkpointTensor{DType: "F32", Shape: []int{2, 2}}
		}, "block-wise and per-input-column scales are unsupported"},
		// A group-wise scale, one per row and group of input columns.
		{"group-wise scale", func(m map[string]checkpointTensor) {
			m[qs] = checkpointTensor{DType: "BF16", Shape: []int{4, 2}}
		}, "weight_scale shape [4 2]"},
		{"scale for too few rows", func(m map[string]checkpointTensor) {
			m[qs] = checkpointTensor{DType: "BF16", Shape: []int{3, 1}}
		}, "weight_scale shape [3 1]"},
		{"integer scale", func(m map[string]checkpointTensor) {
			m[qs] = checkpointTensor{DType: "I32", Shape: []int{4, 1}}
		}, "weight_scale dtype I32"},
		{"E5M2 weight", func(m map[string]checkpointTensor) {
			m[fp8FixtureQ] = checkpointTensor{DType: "F8_E5M2", Shape: []int{4, 4}}
		}, "dtype F8_E5M2"},
		// A BF16 tag on fp8 bytes would be caught by the payload size;
		// one on a real BF16 weight beside a scale is ambiguous.
		{"scale beside a BF16 weight", func(m map[string]checkpointTensor) {
			m[fp8FixtureQ] = checkpointTensor{DType: "BF16", Shape: []int{4, 4}}
		}, "which is BF16, not F8_E4M3"},
		{"per-channel input scale", func(m map[string]checkpointTensor) {
			m["model.layers.0.self_attn.q_proj.input_scale"] = checkpointTensor{DType: "F32", Shape: []int{4}}
		}, "input_scale shape [4], want a per-tensor scale"},
		{"fp8 norm", func(m map[string]checkpointTensor) {
			m["model.norm.weight"] = checkpointTensor{DType: f8E4M3, Shape: []int{4}}
		}, "model.norm.weight: dtype F8_E4M3"},
		{"kv cache scale", func(m map[string]checkpointTensor) {
			m["model.layers.0.self_attn.k_scale"] = checkpointTensor{DType: "F32", Shape: []int{}}
		}, "k_scale: unused"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, found := fp8CheckpointFixture()
			tc.edit(found)
			receipt, err := auditFP8Checkpoint(cfg, found)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("auditFP8Checkpoint = %v, want %q", err, tc.want)
			}
			if receipt.Verdict != "rejected" {
				t.Fatalf("verdict %q", receipt.Verdict)
			}
		})
	}
}

func bf16Bytes(v ...float32) []byte {
	b := make([]byte, 2*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint16(b[2*i:], float32ToBfloat16(f))
	}
	return b
}

func TestFP8RowScales(t *testing.T) {
	f32 := make([]byte, 4)
	binary.LittleEndian.PutUint32(f32, math.Float32bits(0.25))
	for _, tc := range []struct {
		name  string
		dtype string
		shape []int
		raw   []byte
		want  []float32
	}{
		{"per-tensor scalar", "F32", []int{}, f32, []float32{0.25, 0.25, 0.25}},
		{"per-tensor [1]", "F32", []int{1}, f32, []float32{0.25, 0.25, 0.25}},
		{"per-channel [3 1]", "BF16", []int{3, 1}, bf16Bytes(1, 2, 0.5), []float32{1, 2, 0.5}},
		{"per-channel [3]", "BF16", []int{3}, bf16Bytes(1, 2, 0.5), []float32{1, 2, 0.5}},
	} {
		got, err := fp8RowScales(tc.dtype, tc.shape, tc.raw, 3)
		if err != nil {
			t.Errorf("%s: %v", tc.name, err)
			continue
		}
		for i := range tc.want {
			if got[i] != tc.want[i] {
				t.Errorf("%s: scales %v, want %v", tc.name, got, tc.want)
				break
			}
		}
	}
	for _, tc := range []struct {
		name  string
		shape []int
		raw   []byte
		want  string
	}{
		{"truncated", []int{3, 1}, bf16Bytes(1, 2), "needs 6 bytes, got 4"},
		{"zero", []int{3, 1}, bf16Bytes(1, 0, 1), "weight_scale 1 is 0"},
		{"negative", []int{3, 1}, bf16Bytes(1, -1, 1), "weight_scale 1 is -1"},
		{"nan", []int{3, 1}, bf16Bytes(1, float32(math.NaN()), 1), "weight_scale 1 is NaN"},
		{"inf", []int{3, 1}, bf16Bytes(float32(math.Inf(1)), 1, 1), "weight_scale 0 is +Inf"},
		{"transposed", []int{1, 3}, bf16Bytes(1, 2, 3), "weight_scale shape [1 3]"},
	} {
		if _, err := fp8RowScales("BF16", tc.shape, tc.raw, 3); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: fp8RowScales = %v, want %q", tc.name, err, tc.want)
		}
	}
}
