//go:build !darwin && !tpu

package main

import (
	"path/filepath"
	"strings"
	"testing"
)

// The CUDA paths without a QK-norm step refuse a QK-norm model, bfloat16
// serving accepts a QK-norm model only when every layer holds head_dim QNorm
// and KNorm weights, and the cudalayer epilogue refuses a query wider than
// hidden, before any of them touches a device.
func TestCUDAPathsRefuseQwen3Facts(t *testing.T) {
	model := qwen3Tiny()
	dir := writeTestCheckpoint(t, "BF16", model)
	cfg, err := LoadModelConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	const want = "qk_norm is not implemented"
	if _, _, err := loadFP8Weights(nil, nil, dir, cfg); err == nil || !strings.Contains(err.Error(), "unsupported attention shape") {
		t.Errorf("loadFP8Weights(tiny QKNorm): err = %v, want unsupported attention shape", err)
	}
	if _, err := UploadModelToGPUAs(nil, nil, GenerateDeterministicWeights(cfg), cfg, WeightF32); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("UploadModelToGPUAs(WeightF32): err = %v, want %q", err, want)
	}
	retained, _, err := LoadRetainedModel(dir)
	if err != nil {
		t.Fatalf("LoadRetainedModel: %v", err)
	}
	if _, err := UploadRetainedModelToGPUAs(nil, nil, retained, cfg, WeightF32); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("UploadRetainedModelToGPUAs(WeightF32): err = %v, want %q", err, want)
	}
	missing := GenerateDeterministicWeights(cfg)
	missing.Layers[0].QNorm = nil
	if _, err := UploadModelToGPUAs(nil, nil, missing, cfg, WeightBF16); err == nil || !strings.Contains(err.Error(), "q_norm/k_norm") {
		t.Errorf("UploadModelToGPUAs(missing QNorm): err = %v, want q_norm/k_norm refusal", err)
	}
	retainedMissing := *retained
	retainedMissing.Layers = append([]RetainedLayer(nil), retained.Layers...)
	retainedMissing.Layers[0].KNorm = nil
	if _, err := UploadRetainedModelToGPUAs(nil, nil, &retainedMissing, cfg, WeightBF16); err == nil || !strings.Contains(err.Error(), "q_norm/k_norm") {
		t.Errorf("UploadRetainedModelToGPUAs(missing KNorm): err = %v, want q_norm/k_norm refusal", err)
	}
	// A mapped upload refuses a checkpoint none of whose tensors it can map
	// before it reads QK-norm facts, so the mapped calls read -mmap-pack
	// output stored in the precision they map.
	packed := func(dtype string) string {
		t.Helper()
		dst := filepath.Join(t.TempDir(), "packed")
		if err := writeAlignedCheckpoint(writeTestCheckpoint(t, dtype, model), dst); err != nil {
			t.Fatal(err)
		}
		return dst
	}
	mappedModel, mappedCfg, mc, err := loadMappedRetainedModel(packed("F16"))
	if err != nil {
		t.Fatalf("loadMappedRetainedModel: %v", err)
	}
	if _, err := uploadMappedRetainedModel(nil, nil, mappedModel, mappedCfg, mc, WeightF16); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("uploadMappedRetainedModel(WeightF16): err = %v, want %q", err, want)
	}
	mappedModel2, mappedCfg2, mc2, err := loadMappedRetainedModel(packed("BF16"))
	if err != nil {
		t.Fatalf("loadMappedRetainedModel(2): %v", err)
	}
	mappedModel2.Layers[0].KNorm = nil
	if _, err := uploadMappedRetainedModel(nil, nil, mappedModel2, mappedCfg2, mc2, WeightBF16); err == nil || !strings.Contains(err.Error(), "q_norm/k_norm") {
		t.Errorf("uploadMappedRetainedModel(missing KNorm): err = %v, want q_norm/k_norm refusal", err)
	}
	serveCfg := *cfg
	serveCfg.HiddenSize = 256
	serveCfg.IntermediateSize = 512
	serveCfg.NumAttentionHeads = 4
	serveCfg.NumKeyValueHeads = 2
	serveCfg.ExplicitHeadDim = 128
	if err := checkServeShape(serveCfg, false); err != nil {
		t.Errorf("checkServeShape(bf16 QKNorm): unexpected error: %v", err)
	}
	if err := checkServeShape(serveCfg, true); err != nil {
		t.Errorf("checkServeShape(fp8 QKNorm): unexpected error: %v", err)
	}
	gpuMissing := &GPUModelWeights{
		dtype:  WeightBF16,
		Layers: make([]GPULayerWeights, serveCfg.NumHiddenLayers),
	}
	if _, err := newServeStepWithSettings(nil, nil, gpuMissing, serveCfg, 1, nil); err == nil || !strings.Contains(err.Error(), "q_norm/k_norm length") {
		t.Errorf("newServeStepWithSettings(missing QNorm/KNorm): err = %v, want q_norm/k_norm length refusal", err)
	}
	var g decodeGraph
	if _, err := g.step(nil, cfg, nil, nil, nil, nil, nil, 0, 0, nil, nil); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("decodeGraph.step: err = %v, want %q", err, want)
	}
	var r *cudalayerRuntime
	if err := r.qkv(nil, nil, nil, cfg, 1); err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("cudalayer qkv: err = %v, want %q", err, want)
	}
	if err := r.ffn(nil, nil, nil, cfg, 1); err == nil || !strings.Contains(err.Error(), "query width 8 is not the hidden size 4") {
		t.Errorf("cudalayer ffn: err = %v, want the query width refusal", err)
	}
}
