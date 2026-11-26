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
		t.Fatal("accepted routed block-FP8 draft")
	}
	moe.Quant = QuantConfig{Method: "modelopt", Algo: "NVFP4"}
	if err := validateCUDAOptionsMTP(&moe, opts); err != nil {
		t.Fatalf("routed NVFP4 draft: %v", err)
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
	if arm != "plain" && arm != "mtp" && arm != "paired" {
		t.Fatal("set QWEN35_MTP_NATIVE_ARM to plain, mtp, or paired (supported dense checkpoints only)")
	}
	cfg, err := LoadConfig(model)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.IsMoE() {
		t.Fatal("native dense MTP requires a dense checkpoint")
	}
	toks, err := LoadTokenizer(model)
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewEngine(model, EngineOptions{
		MaxBatch: 1, MaxSeqLen: 1024, UseCUDAGraph: true, MTP: arm != "plain", MTPPair: arm == "paired",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(e.Close)
	t.Logf("checkpoint_quant_method=%s algo=%s paired_active=%t", cfg.Quant.Method, cfg.Quant.Algo, e.mtpPair != nil)
	prompts := [][]int32{
		toks.Encode("The capital of France is"),
		toks.Encode("Explain how CUDA graphs reduce launch overhead:"),
		toks.Encode("Hello")[:1],
	}
	if os.Getenv("QWEN35_MTP_NATIVE_LONG") != "" {
		prompts = append(prompts, slices.Repeat(prompts[2], maxPrefillChunk+1))
	}
	const limit = 32
	var totalAccepts int
	for i, prompt := range prompts {
		first, _, err := e.Prefill(0, prompt, false)
		if err != nil {
			t.Fatal(err)
		}
		out := []int32{first}
		var attempts, accepts, rejects, singles int
		for len(out) < limit {
			token := out[len(out)-1]
			pos := int32(len(prompt) + len(out) - 1)
			var next []int32
			eligible := arm != "plain" && len(out)+1 < limit
			if arm != "plain" {
				next, err = e.ForwardMTP(token, 0, pos, eligible)
			} else {
				next, _, err = e.ForwardBatch([]int32{token}, []int32{0}, []int32{pos}, false)
			}
			if err != nil {
				t.Fatalf("prompt %d, position %d: %v", i, pos, err)
			}
			switch {
			case eligible && len(next) == 2:
				attempts++
				accepts++
			case eligible && len(next) == 1:
				attempts++
				rejects++
			case !eligible && len(next) == 1:
				singles++
			default:
				t.Fatalf("prompt %d, position %d: eligible=%t got %d outputs", i, pos, eligible, len(next))
			}
			out = append(out, next...)
		}
		totalAccepts += accepts
		ordinary, paired := singles+attempts+accepts, 0
		if e.mtpPair != nil {
			ordinary, paired = singles, attempts
		}
		t.Logf("arm=%s prompt=%d pair_attempts=%d accepted=%d rejected=%d mandatory_singles=%d target_decode_steps=%d paired_target_steps=%d tokens=%v",
			arm, i, attempts, accepts, rejects, singles, ordinary, paired, out)
	}
	if arm == "paired" {
		if e.mtpPair == nil || totalAccepts == 0 {
			t.Fatal("paired target did not execute an accepted proposal")
		}
		t.Run("forced_reject", func(t *testing.T) {
			testNativeMTPPairedModelRollback(t, e, prompts[0])
		})
	}
}
