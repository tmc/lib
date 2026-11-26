//go:build linux && !tpu

package qwen35

import (
	"os"
	"slices"
	"testing"
)

func TestCUDAOptionsMTP(t *testing.T) {
	c := Config{
		ModelType: "qwen3_5_text", Quant: QuantConfig{Method: "fp8", WeightBlockSize: [2]int{128, 128}},
		MTPNumHiddenLayers: 1, AttnOutputGate: true, HeadDim: 256, LinearConvKernelDim: 4,
		LinearKeyHeadDim: 128, LinearValueHeadDim: 128, MaxPositionEmbeddings: 64,
		LayerTypes: []string{"linear_attention", "full_attention"},
	}
	opts := EngineOptions{MaxBatch: 1, MaxSeqLen: 32}
	if err := validateCUDAOptionsMTP(&c, opts); err != nil {
		t.Fatal(err)
	}
	moe := c
	moe.ModelType = "qwen3_5_moe_text"
	if err := validateCUDAOptionsMTP(&moe, opts); err == nil {
		t.Fatal("accepted routed draft")
	}
	for _, bad := range []EngineOptions{
		{MaxBatch: 2, MaxSeqLen: 32},
		{MaxBatch: 1, MaxSeqLen: 32, ExactReplay: true},
		{MaxBatch: 1, MaxSeqLen: 32, BatchInvariant: true},
	} {
		if err := validateCUDAOptionsMTP(&c, bad); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
}

// Run plain and mtp in separate processes under gpu-lock, checking host
// capacity before each load. Compare the printed token arrays across arms.
func TestNativeDenseMTP(t *testing.T) {
	model := os.Getenv("QWEN35_MTP_NATIVE_MODEL")
	if model == "" {
		t.Skip("set QWEN35_MTP_NATIVE_MODEL under gpu-lock")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("native MTP needs gpu-lock")
	}
	arm := os.Getenv("QWEN35_MTP_NATIVE_ARM")
	if arm != "plain" && arm != "mtp" {
		t.Fatal("set QWEN35_MTP_NATIVE_ARM to plain or mtp")
	}
	toks, err := LoadTokenizer(model)
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewEngine(model, EngineOptions{
		MaxBatch: 1, MaxSeqLen: 1024, UseCUDAGraph: true, MTP: arm == "mtp",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(e.Close)
	prompts := [][]int32{
		toks.Encode("The capital of France is"),
		toks.Encode("Explain how CUDA graphs reduce launch overhead:"),
		toks.Encode("Hello")[:1],
	}
	if os.Getenv("QWEN35_MTP_NATIVE_LONG") != "" {
		prompts = append(prompts, slices.Repeat(prompts[2], maxPrefillChunk+1))
	}
	const limit = 32
	for i, prompt := range prompts {
		first, _, err := e.Prefill(0, prompt, false)
		if err != nil {
			t.Fatal(err)
		}
		out := []int32{first}
		var pairs, single int
		for len(out) < limit {
			token := out[len(out)-1]
			pos := int32(len(prompt) + len(out) - 1)
			var next []int32
			if arm == "mtp" {
				next, err = e.ForwardMTP(token, 0, pos, len(out)+1 < limit)
			} else {
				next, _, err = e.ForwardBatch([]int32{token}, []int32{0}, []int32{pos}, false)
			}
			if err != nil {
				t.Fatalf("prompt %d, position %d: %v", i, pos, err)
			}
			if len(next) == 2 {
				pairs++
			} else {
				single++
			}
			out = append(out, next...)
		}
		t.Logf("arm=%s prompt=%d pairs=%d single=%d tokens=%v", arm, i, pairs, single, out)
	}
}
