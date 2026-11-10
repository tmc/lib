//go:build !darwin && !tpu

package main

import (
	"strings"
	"testing"
)

// The CUDA paths without a QK-norm step refuse a QK-norm model, and the
// cudalayer epilogue refuses a query wider than hidden, before any of them
// touches a device.
func TestCUDAPathsRefuseQwen3Facts(t *testing.T) {
	model := qwen3Tiny()
	dir := writeTestCheckpoint(t, "BF16", model)
	cfg, err := LoadModelConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	const want = "qk_norm is not implemented"
	if _, _, err := loadFP8Weights(nil, nil, dir, cfg); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("loadFP8Weights: err = %v, want %q", err, want)
	}
	if _, err := UploadModelToGPUAs(nil, nil, GenerateDeterministicWeights(cfg), cfg, WeightF32); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("UploadModelToGPUAs: err = %v, want %q", err, want)
	}
	var r *cudalayerRuntime
	if err := r.ffn(nil, nil, nil, cfg, 1); err == nil || !strings.Contains(err.Error(), "query width 8 is not the hidden size 4") {
		t.Errorf("cudalayer ffn: err = %v, want the query width refusal", err)
	}
}
