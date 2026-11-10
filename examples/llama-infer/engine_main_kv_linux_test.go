//go:build linux && !tpu

package main

import "testing"

// TestEngineAllocatesMainKVOnFirstUse checks a dense engine allocates its
// single-stream KV cache only when a single-stream pass runs, and then
// exactly its float32 keys and values.
func TestEngineAllocatesMainKVOnFirstUse(t *testing.T) {
	requireCUDAHardware(t)
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	t.Setenv("LLAMA_INFER_FP8_KV", "")
	cfg := Config{Name: "LazyMainKV", Dim: 256, HiddenDim: 512, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 64, VocabSize: 256, MaxSeqLen: 64, Eps: 1e-5, RopeTheta: 10000, Precision: "bf16", TestMode: true}
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if eng.kvCache != nil {
		t.Fatal("engine allocated its single-stream KV cache at creation")
	}
	before, _ := eng.memory.Snapshot()
	if _, err := GPUForwardPassKV(eng, cfg, nil, 1, 0); err != nil {
		t.Fatal(err)
	}
	after, _ := eng.memory.Snapshot()
	want := uint64(2 * cfg.NumLayers * cfg.MaxSeqLen * cfg.NumKVHeads * cfg.HeadDim * 4)
	if eng.kvCache == nil || after-before != want {
		t.Errorf("first pass allocated %d bytes (cache %v), want %d", after-before, eng.kvCache != nil, want)
	}
}
