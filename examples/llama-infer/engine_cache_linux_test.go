//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"testing"
)

func TestCUDAEngineCacheKey(t *testing.T) {
	base := Llama3_2_1BConfig("model")
	tests := []struct {
		name string
		edit func(*Config)
	}{
		{"maximum sequence length", func(cfg *Config) { cfg.MaxSeqLen /= 2 }},
		{"model path", func(cfg *Config) { cfg.ModelPath = "other" }},
		{"precision f16", func(cfg *Config) { cfg.Precision = "f16" }},
		{"precision bf16", func(cfg *Config) { cfg.Precision = "bf16" }},
		{"precision fp8", func(cfg *Config) { cfg.Precision = "fp8" }},
		{"fusion", func(cfg *Config) { cfg.FuseEGraph = true }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			changed := base
			test.edit(&changed)
			if cudaEngineCacheKey(base) == cudaEngineCacheKey(changed) {
				t.Fatal("cache key aliases distinct engine configurations")
			}
		})
	}
	bf16 := base
	bf16.Precision = "bf16"
	fp8 := base
	fp8.Precision = "fp8"
	if cudaEngineCacheKey(bf16) == cudaEngineCacheKey(fp8) {
		t.Fatal("cache key aliases bf16 and fp8 engines")
	}
}

// TestCUDAEngineCacheKeyFP8Scale checks that the fp8 KV scale, which the
// engine reads once at compile time, separates engines, and that a dense
// engine ignores it.
func TestCUDAEngineCacheKeyFP8Scale(t *testing.T) {
	cfg := Llama3_2_1BConfig("model")
	key := func(fp8, scale string) cudaEngineKey {
		t.Setenv("LLAMA_INFER_FP8_KV", fp8)
		t.Setenv("LLAMA_INFER_FP8_KV_SCALE", scale)
		return cudaEngineCacheKey(cfg)
	}
	if key("1", "0.5") == key("1", "") {
		t.Error("cache key aliases fp8 engines compiled under scales 0.5 and 1")
	}
	if key("1", "x") == key("1", "y") {
		t.Error("cache key aliases two unparsable fp8 scales")
	}
	if key("1", "1") != key("1", "") {
		t.Error("cache key separates scale 1 from the default, which is 1")
	}
	if key("", "0.5") != key("", "") {
		t.Error("cache key separates dense engines by the fp8 scale")
	}
}

func TestCUDAEngineCacheKeyIgnoresRequestSettings(t *testing.T) {
	a := Llama3_2_1BConfig("model")
	b := a
	b.Prompt = "different request"
	b.GenTokens++
	if cudaEngineCacheKey(a) != cudaEngineCacheKey(b) {
		t.Fatal("cache key includes request-only settings")
	}
}

func TestCUDAEngineCacheKeyNormalizesPrecisionAliases(t *testing.T) {
	base := Llama3_2_1BConfig("model")
	groups := [][]string{
		{"", "f32", "F32", "float32"},
		{"f16", "F16", "float16", "half"},
		{"bf16", "BF16", "bfloat16"},
		{"fp8", "FP8"},
	}
	for _, group := range groups {
		first := base
		first.Precision = group[0]
		want := cudaEngineCacheKey(first)
		for _, alias := range group[1:] {
			cfg := base
			cfg.Precision = alias
			if got := cudaEngineCacheKey(cfg); got != want {
				t.Fatalf("cudaEngineCacheKey(%q) = %+v, want %+v (for %q)", alias, got, want, group[0])
			}
		}
	}

	for _, invalid := range []string{"Half", "fp32", "FLOAT32", "int8"} {
		bad := base
		bad.Precision = invalid
		badKey := cudaEngineCacheKey(bad)
		for _, group := range groups {
			valid := base
			valid.Precision = group[0]
			if badKey == cudaEngineCacheKey(valid) {
				t.Fatalf("invalid precision %q aliases valid precision %q", invalid, group[0])
			}
		}
	}
}

func TestCloseCUDAEngineIsolatesEntryAndMarksClosed(t *testing.T) {
	cudaEngineMu.Lock()
	saved := cudaEngineCache
	cudaEngineCache = make(map[cudaEngineKey]*ModelEngine)
	cudaEngineMu.Unlock()
	defer func() {
		cudaEngineMu.Lock()
		cudaEngineCache = saved
		cudaEngineMu.Unlock()
	}()

	cfgA := Llama3_2_1BConfig("model-a")
	cfgA.Precision = "f32"
	cfgB := Llama3_2_1BConfig("model-b")
	cfgB.Precision = "bf16"

	engA := &ModelEngine{}
	engB := &ModelEngine{}
	cudaEngineMu.Lock()
	cudaEngineCache[cudaEngineCacheKey(cfgA)] = engA
	cudaEngineCache[cudaEngineCacheKey(cfgB)] = engB
	cudaEngineMu.Unlock()

	aliasA := cfgA
	aliasA.Precision = "float32"
	if err := closeCUDAEngine(aliasA); err != nil {
		t.Fatalf("closeCUDAEngine: %v", err)
	}
	if !engA.closed {
		t.Fatal("closed engine was not marked closed")
	}
	if engB.closed {
		t.Fatal("unrelated cached engine was closed")
	}
	gotB, err := GetOrCompileCudaEngine(cfgB)
	if err != nil || gotB != engB {
		t.Fatalf("GetOrCompileCudaEngine(cfgB) = (%p, %v), want (%p, nil)", gotB, err, engB)
	}

	checks := []struct {
		name string
		call func() error
	}{
		{"NewSequenceKV", func() error { _, err := engA.NewSequenceKV(cfgA); return err }},
		{"ReadLogits", func() error { _, err := engA.ReadLogits(); return err }},
		{"ResetKV", func() error { return engA.ResetKV() }},
		{"MutateWeightForTest", func() error { _, err := engA.MutateWeightForTest(0, 0, 1); return err }},
		{"GPUPrefillPassKV", func() error { _, err := GPUPrefillPassKV(engA, cfgA, nil, []int32{1}); return err }},
		{"GPUForwardPassKV", func() error { _, err := GPUForwardPassKV(engA, cfgA, nil, 1, 0); return err }},
		{"GPUBatchedPrefillPassKV", func() error { _, err := GPUBatchedPrefillPassKV(engA, cfgA, nil, []int32{1}, 0); return err }},
		{"GPUForwardBatchKV", func() error {
			_, _, err := GPUForwardBatchKV(context.Background(), engA, nil, nil, nil, nil)
			return err
		}},
		{"Generate", func() error {
			return engA.Generate(context.Background(), cfgA, "hi", 1, func(int32, string) bool { return true })
		}},
		{"preparePrefillScratch", func() error { return engA.preparePrefillScratch() }},
		{"newPlatformServingBackend", func() error { _, err := newPlatformServingBackend(engA, cfgA, 1); return err }},
	}
	for _, check := range checks {
		if err := check.call(); !errors.Is(err, errCUDAEngineClosed) {
			t.Fatalf("%s on closed engine = %v, want %v", check.name, err, errCUDAEngineClosed)
		}
	}
}
