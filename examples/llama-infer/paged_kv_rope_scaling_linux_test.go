//go:build linux && !tpu

package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// pagedRoPEScalingTolerance bounds |paged - dense| over the logits of
// TestPagedKVEngineRoPEScalingMatchesDense. Both engines rotate by the same
// table with the same helpers and expressions, but the paged attention
// kernel reduces q·k across a warp and the dense one in a single thread, so
// the logits are not identical. Measured on a GB10 the difference is
// 3.6e-7, 9.5e-7 and 3.7e-6 at positions 3, 1000 and 8000; the paged
// store's former unscaled powf frequencies differed by 8.2e-5, 0.10 and
// 0.40.
const pagedRoPEScalingTolerance = 2e-5

// TestPagedKVEngineRoPEScalingMatchesDense compiles a dense and a paged
// engine from one checkpoint that declares Llama-3.2-1B's llama3
// rope_scaling and rotary parameters, prefills the same tokens on each, and
// requires the same logits, within pagedRoPEScalingTolerance, from each
// decode at positions 3 and 1000.
//
// The dense engine attends one row at a time with one thread per head, so
// its prefill time grows with the square of the position: reaching 8000
// takes about six minutes on a GB10. Setting LLAMA_INFER_LONG_CONTEXT=1
// adds position 8000.
func TestPagedKVEngineRoPEScalingMatchesDense(t *testing.T) {
	requireCUDAHardware(t)
	mcfg := ModelConfig{ModelType: "llama", HiddenSize: 128, IntermediateSize: 256, NumHiddenLayers: 2,
		NumAttentionHeads: 2, NumKeyValueHeads: 1, VocabSize: 256, MaxSeqLen: 8192, RmsNormEps: 1e-5, RopeTheta: 500000}
	rs := RopeScaling{RopeType: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}
	dir := t.TempDir()
	writeBF16Checkpoint(t, dir, mcfg)
	writeRoPEScaling(t, dir, rs)
	// The engine loads a tokenizer with the checkpoint; this test feeds
	// token ids and never encodes text.
	const tokJSON = `{"model": {"vocab": {"<unk>": 0, "<s>": 1, "</s>": 2}, "merges": []}, "added_tokens": [{"id": 0, "content": "<unk>"}, {"id": 1, "content": "<s>"}, {"id": 2, "content": "</s>"}]}`
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tokJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		Name: "PagedKVRoPEScalingTestModel", ModelPath: dir, Precision: "f32",
		Dim: mcfg.HiddenSize, HiddenDim: mcfg.IntermediateSize, NumLayers: mcfg.NumHiddenLayers,
		NumHeads: mcfg.NumAttentionHeads, NumKVHeads: mcfg.NumKeyValueHeads, HeadDim: 64,
		VocabSize: mcfg.VocabSize, MaxSeqLen: mcfg.MaxSeqLen, Eps: mcfg.RmsNormEps, RopeTheta: mcfg.RopeTheta,
	}
	t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	dense, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("dense engine: %v", err)
	}
	t.Setenv("LLAMA_INFER_PAGED_KV", "1")
	t.Setenv("LLAMA_INFER_PAGED_KV_SEQS", "1")
	paged, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("paged engine: %v", err)
	}
	if paged == dense || paged.paged == nil || dense.paged != nil {
		t.Fatal("did not get one dense and one paged engine")
	}
	if rs := paged.mCfg.RopeScaling; rs == nil || rs.RopeType != "llama3" {
		t.Fatalf("paged engine config has rope_scaling %+v, want llama3", paged.mCfg.RopeScaling)
	}

	positions := []int{3, 1000}
	if os.Getenv("LLAMA_INFER_LONG_CONTEXT") == "1" {
		positions = append(positions, 8000)
	}
	ids := make([]int32, positions[len(positions)-1]+1)
	for i := range ids {
		ids[i] = int32(3 + (i*37+i/11)%253)
	}
	decode := func(eng *ModelEngine) [][]float32 {
		t.Helper()
		if err := eng.ResetKV(); err != nil {
			t.Fatal(err)
		}
		var out [][]float32
		done := 0
		for _, p := range positions {
			if p > done {
				if _, err := GPUBatchedPrefillPassKV(eng, cfg, nil, ids[done:p], done); err != nil {
					t.Fatalf("prefill %d..%d: %v", done, p-1, err)
				}
			}
			if _, err := GPUForwardPassKV(eng, cfg, nil, ids[p], p); err != nil {
				t.Fatalf("decode at %d: %v", p, err)
			}
			done = p + 1
			l, err := eng.ReadLogits()
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, l)
		}
		return out
	}
	want := decode(dense)
	got := decode(paged)
	if err := paged.paged.CheckStatus(); err != nil {
		t.Fatal(err)
	}
	for i, p := range positions {
		var worst float64
		same := 0
		for j := range want[i] {
			d := math.Abs(float64(got[i][j]) - float64(want[i][j]))
			if math.IsNaN(d) {
				t.Fatalf("pos %d: logit %d is %g, want %g", p, j, got[i][j], want[i][j])
			}
			worst = max(worst, d)
			if got[i][j] == want[i][j] {
				same++
			}
		}
		t.Logf("pos %d: max |paged - dense| %.3g, %d of %d logits equal", p, worst, same, len(want[i]))
		if worst > pagedRoPEScalingTolerance {
			t.Errorf("pos %d: paged logits differ from dense by %.3g > %g", p, worst, pagedRoPEScalingTolerance)
		}
	}
}

// writeRoPEScaling adds rs to the config.json in dir.
func writeRoPEScaling(t *testing.T, dir string, rs RopeScaling) {
	t.Helper()
	path := filepath.Join(dir, "config.json")
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]any
	if err := json.Unmarshal(src, &raw); err != nil {
		t.Fatal(err)
	}
	raw["rope_scaling"] = rs
	data, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}
