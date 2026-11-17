package main

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/eval"
)

// forwardDigest runs Forward over tokens from position 0 on synthetic
// weights and hashes the bits of every step's logits.
func forwardDigest(cfg *ModelConfig, tokens []int32) string {
	w := GenerateDeterministicWeights(cfg)
	kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
	h := sha256.New()
	for pos, tok := range tokens {
		for _, v := range Forward(w, cfg, kv, tok, pos) {
			h.Write(binary.LittleEndian.AppendUint32(nil, math.Float32bits(v)))
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

// llamaShapes are configurations whose query width is the hidden width, as
// in every Llama the engine served before Qwen3. Their digests were taken
// from Forward before head_dim, QK-norm and tied embeddings became facts,
// and retaken when RopeInvFreq began rounding like transformers (package
// rope); the reference must reproduce them bit for bit.
var llamaShapes = []struct {
	name   string
	cfg    func() ModelConfig
	digest string
}{
	{"default", DefaultModelConfig, "7aa3be2daa72da3432a785534ca99001d6c39cc6031c91bca84d9ff876e2f5e2"},
	{"explicit head_dim", func() ModelConfig {
		c := DefaultModelConfig()
		c.HiddenSize, c.NumAttentionHeads, c.NumKeyValueHeads, c.ExplicitHeadDim = 128, 8, 2, 16
		return c
	}, "e58f79a723e3bb134dfd0285e6046b270078a3e2479de1ab09e170b33067eab2"},
}

func TestForwardLlamaShapesUnchanged(t *testing.T) {
	for _, tt := range llamaShapes {
		t.Run(tt.name, func(t *testing.T) {
			cfg := tt.cfg()
			if got := forwardDigest(&cfg, []int32{1, 7, 42, 3, 200}); got != tt.digest {
				t.Errorf("logits digest %s, want %s", got, tt.digest)
			}
		})
	}
}

// TestQwen3HFLogits runs the host reference Forward on a Qwen3-0.6B
// checkpoint, the directory in LLAMA_INFER_QWEN3_DIR, and compares its
// logits with float32 eager Transformers on the same checkpoint
// (testdata/qwen3_0.6b_hf_logits.json, from qwen3_0.6b_hf_logits.py). It is
// the oracle for QK-norm placement and the query width: neither is visible
// in synthetic weights' logits alone.
func TestQwen3HFLogits(t *testing.T) {
	dir := os.Getenv("LLAMA_INFER_QWEN3_DIR")
	if dir == "" {
		t.Skip("LLAMA_INFER_QWEN3_DIR is not set")
	}
	f, err := os.Open("testdata/qwen3_0.6b_hf_logits.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	golden, err := eval.ReadHFLogits(f)
	if err != nil {
		t.Fatal(err)
	}
	w, cfg, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.QKNorm || cfg.QDim() == cfg.HiddenSize {
		t.Fatalf("%s: qk_norm %v, q width %d, hidden %d; want a Qwen3-0.6B checkpoint", dir, cfg.QKNorm, cfg.QDim(), cfg.HiddenSize)
	}
	kv := NewKVCacheState(cfg.NumHiddenLayers, len(golden.Tokens), cfg.NumKeyValueHeads*cfg.HeadDim())
	const tol = 2e-3 // float32 against float32, different summation orders
	var worst float64
	for _, step := range golden.Steps {
		logits := Forward(w, cfg, kv, golden.Tokens[step.Pos], step.Pos)
		if got := sampleArgmax(logits); got != step.Argmax {
			t.Errorf("position %d: argmax %d, want %d", step.Pos, got, step.Argmax)
		}
		for i, want := range step.Logits {
			d := math.Abs(float64(logits[i] - want))
			worst = max(worst, d)
			if d > tol*(1+math.Abs(float64(want))) {
				t.Errorf("position %d token %d: logit %g, want %g", step.Pos, i, logits[i], want)
			}
		}
	}
	t.Logf("%d positions, max |logit - hf| = %.3g", len(golden.Steps), worst)
}

// qwen3Tiny has Qwen3's facts at a size a test can write: a query width
// (2 heads of 4) twice the hidden size, QK-norm, tied embeddings, and no
// projection bias.
func qwen3Tiny() ModelConfig {
	f := false
	return ModelConfig{
		ModelType: "qwen3", HiddenSize: 4, IntermediateSize: 8, NumHiddenLayers: 2,
		NumAttentionHeads: 2, NumKeyValueHeads: 1, ExplicitHeadDim: 4, VocabSize: 16,
		RmsNormEps: 1e-6, RopeTheta: 1e6, MaxSeqLen: 8, TieWordEmbeddings: true,
		AttentionBias: &f, QKNorm: true,
	}
}

// The checkpoint, not config.json, says the model has QK-norm. The host
// reference loads and runs it; the retained loader, which feeds every
// device engine, refuses it by name.
func TestLoadQKNormCheckpoint(t *testing.T) {
	model := qwen3Tiny()
	dir := writeTestCheckpoint(t, "BF16", model)
	w, cfg, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.QKNorm || cfg.QDim() != 8 {
		t.Fatalf("qk_norm %v, q width %d; want true, 8", cfg.QKNorm, cfg.QDim())
	}
	if l := w.Layers[1]; len(l.QNorm) != 4 || len(l.KNorm) != 4 {
		t.Fatalf("layer 1 q_norm %d, k_norm %d entries; want 4", len(l.QNorm), len(l.KNorm))
	}
	if &w.LMHead[0] != &w.EmbedTokens[0] {
		t.Fatal("tied output head is not the embedding table")
	}
	if s := GenerateDeterministicWeights(cfg); &s.LMHead[0] != &s.EmbedTokens[0] {
		t.Fatal("tied synthetic output head is not the embedding table")
	}
	kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
	for pos, tok := range []int32{3, 1, 9} {
		for i, v := range Forward(w, cfg, kv, tok, pos) {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("position %d logit %d = %g", pos, i, v)
			}
		}
	}
	if _, _, err := LoadRetainedModel(dir); err == nil || !strings.Contains(err.Error(), "qk_norm is not implemented") {
		t.Fatalf("LoadRetainedModel: err = %v, want the qk_norm refusal", err)
	}
}

// QK-norm makes attention independent of the scale of the query and key
// projections, since each head is RMS-normalized before RoPE. Scaling W_Q
// and W_K leaves the logits unchanged with QK-norm and changes them
// without it.
func TestForwardQKNormScaleInvariant(t *testing.T) {
	for _, qkNorm := range []bool{true, false} {
		t.Run(fmt.Sprint("qk_norm=", qkNorm), func(t *testing.T) {
			cfg := qwen3Tiny()
			cfg.HiddenSize, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.ExplicitHeadDim = 16, 4, 2, 8
			cfg.VocabSize, cfg.IntermediateSize, cfg.QKNorm = 32, 32, qkNorm
			run := func(scale float32) []float32 {
				w := GenerateDeterministicWeights(&cfg)
				for i := range w.Layers {
					for _, m := range [][]float32{w.Layers[i].WQ, w.Layers[i].WK} {
						for j := range m {
							m[j] *= scale
						}
					}
				}
				kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
				var logits []float32
				for pos, tok := range []int32{3, 1, 9, 30} {
					logits = Forward(w, &cfg, kv, tok, pos)
				}
				return logits
			}
			base, scaled := run(1), run(40)
			var worst float64
			for i := range base {
				worst = max(worst, math.Abs(float64(base[i]-scaled[i])))
			}
			if qkNorm && worst > 1e-4 {
				t.Errorf("scaling W_Q and W_K moved logits by %g with qk_norm", worst)
			}
			if !qkNorm && worst < 1e-3 {
				t.Errorf("scaling W_Q and W_K moved logits by only %g without qk_norm; the test cannot see QK-norm", worst)
			}
		})
	}
}

// An untied checkpoint's output head is its lm_head, never the embedding.
func TestLoadUntiedCheckpoint(t *testing.T) {
	model := qwen3Tiny()
	model.TieWordEmbeddings = false
	w, _, err := LoadModel(writeTestCheckpoint(t, "F32", model))
	if err != nil {
		t.Fatal(err)
	}
	if &w.LMHead[0] == &w.EmbedTokens[0] {
		t.Fatal("untied output head is the embedding table")
	}
	if len(w.LMHead) != model.VocabSize*model.HiddenSize {
		t.Fatalf("lm_head has %d entries, want %d", len(w.LMHead), model.VocabSize*model.HiddenSize)
	}
}
