// Copyright 2026 The Authors. All rights reserved.

package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/swepretrain/ckpt"
	"github.com/tmc/lib/nvidia/x/swepretrain/qwen3"
	"github.com/tmc/lib/nvidia/x/swepretrain/score"
)

func writeByteLevelTestTokenizer(t *testing.T, path string) int {
	t.Helper()
	// Build standard GPT-2 / Llama-3 byte-level 256-token vocab + 5 chat special tokens.
	used := [256]bool{}
	b2r := [256]rune{}
	for b := 33; b <= 126; b++ {
		b2r[b] = rune(b)
		used[b] = true
	}
	for b := 161; b <= 172; b++ {
		b2r[b] = rune(b)
		used[b] = true
	}
	for b := 174; b <= 255; b++ {
		b2r[b] = rune(b)
		used[b] = true
	}
	next := rune(256)
	for b := 0; b < 256; b++ {
		if !used[b] {
			b2r[b] = next
			next++
		}
	}
	vocab := make(map[string]int, 256)
	for b := 0; b < 256; b++ {
		vocab[string(b2r[b])] = b
	}
	specials := []string{
		"<|begin_of_text|>",
		"<|end_of_text|>",
		"<|start_header_id|>",
		"<|end_header_id|>",
		"<|eot_id|>",
	}
	type addedTok struct {
		ID      int    `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	}
	added := make([]addedTok, len(specials))
	for i, s := range specials {
		added[i] = addedTok{ID: 256 + i, Content: s, Special: true}
	}
	doc := map[string]any{
		"added_tokens":  added,
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  vocab,
			"merges": []any{},
		},
	}
	b, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return 256 + len(specials)
}

func TestSWEScoreEndToEndCPU(t *testing.T) {
	dir := t.TempDir()
	ckptDir := filepath.Join(dir, "ckpt")
	if err := os.MkdirAll(ckptDir, 0o755); err != nil {
		t.Fatal(err)
	}

	vocabSize := writeByteLevelTestTokenizer(t, filepath.Join(ckptDir, "tokenizer.json"))
	cfg := qwen3.Config{
		Vocab:     vocabSize,
		Hidden:    32,
		Inter:     64,
		Layers:    2,
		Heads:     4,
		KVHeads:   4,
		HeadDim:   8,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    128,
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("cfg.Validate: %v", err)
	}
	cfgJSON, err := json.Marshal(map[string]any{"model": cfg})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ckptDir, "config.json"), cfgJSON, 0o644); err != nil {
		t.Fatal(err)
	}

	w, err := qwen3.NewWeights(cfg)
	if err != nil {
		t.Fatalf("NewWeights: %v", err)
	}
	// Deterministic small non-zero weights so logits are non-trivial.
	tensors := make(map[string]ckpt.Float32Tensor)
	for si, spec := range qwen3.TensorSpecs(cfg) {
		sl, ok := w.Tensor(spec.Name)
		if !ok {
			t.Fatalf("missing %q", spec.Name)
		}
		if spec.NDim == 2 {
			for i := range sl {
				sl[i] = float32(((i+si)%11)-5) * 0.02
			}
			tensors[spec.Name] = ckpt.Float32Tensor{Shape: []int{spec.Rows, spec.Cols}, Data: sl}
		} else {
			tensors[spec.Name] = ckpt.Float32Tensor{Shape: []int{spec.Rows}, Data: sl}
		}
	}
	if _, err := ckpt.SaveFloat32(ckptDir, "weights.bin", tensors, nil); err != nil {
		t.Fatalf("SaveFloat32: %v", err)
	}

	// Write 2 synthetic multi-turn sessions in .jsonl.gz.
	H := func(r string) string { return "<|start_header_id|>" + r + "<|end_header_id|>\n" }
	const E = "<|eot_id|>"
	sessPath := filepath.Join(dir, "sessions.jsonl.gz")
	f, err := os.Create(sessPath)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	sessions := []score.Session{
		{
			ID: "s1",
			Text: "<|begin_of_text|>" + H("user") + "run ls" + E +
				H("assistant") + "<think>check</think>\n" +
				"<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"cmd\": \"ls\"}}\n</tool_call>" + E,
		},
		{
			ID:   "s2",
			Text: "<|begin_of_text|>" + H("user") + "hi" + E + H("assistant") + "ok" + E,
		},
	}
	for _, s := range sessions {
		b, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := gz.Write(append(b, '\n')); err != nil {
			t.Fatal(err)
		}
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	outJSON := filepath.Join(dir, "dev_score.json")
	perSessJSONL := filepath.Join(dir, "per_session.jsonl")
	var stdout, stderr bytes.Buffer
	res, err := run(runConfig{
		ckptDir:       ckptDir,
		sessPath:      sessPath,
		outPath:       outJSON,
		perSessionOut: perSessJSONL,
		maxWindow:     score.DefaultMaxWindow,
		device:        "cpu",
		progress:      true,
		stdout:        &stdout,
		stderr:        &stderr,
	})
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if res.Sessions != 2 {
		t.Fatalf("sessions = %d, want 2", res.Sessions)
	}
	if !res.RoundtripCheck || !res.OffsetsCheck || !res.CausalCheck {
		t.Fatalf("checks failed: rt=%v off=%v causal=%v (max_diff=%v)",
			res.RoundtripCheck, res.OffsetsCheck, res.CausalCheck, res.Causal)
	}
	if math.IsNaN(res.BPBToolArgs) || res.BPBToolArgs <= 0 || res.BytesToolArgs != len(`{"cmd": "ls"}`) {
		t.Fatalf("unexpected BPBToolArgs=%v BytesToolArgs=%d", res.BPBToolArgs, res.BytesToolArgs)
	}

	raw, err := os.ReadFile(outJSON)
	if err != nil {
		t.Fatalf("read outJSON: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal dev_score.json: %v", err)
	}
	for _, key := range []string{"bpb", "bpb_tool_args", "bpb_tool_call", "bpb_reply", "bpb_all", "roundtrip_check", "offsets_check", "causal_check"} {
		if _, ok := decoded[key]; !ok {
			t.Errorf("dev_score.json missing key %q", key)
		}
	}

	psRaw, err := os.ReadFile(perSessJSONL)
	if err != nil {
		t.Fatalf("read perSessionOut: %v", err)
	}
	lines := bytes.Split(bytes.TrimSpace(psRaw), []byte{'\n'})
	if len(lines) != 2 {
		t.Fatalf("per_session.jsonl lines = %d, want 2", len(lines))
	}
	var sumBitsArgs, sumBits, sumBitsCall, sumBitsReply, sumBitsAll float64
	var sumBytesArgs, sumBytes, sumBytesCall, sumBytesReply, sumBytesAll, sumToks, sumScored, sumModel int
	for i, line := range lines {
		var row struct {
			ID            string   `json:"id"`
			BPBToolArgs   *float64 `json:"bpb_tool_args"`
			BitsToolArgs  float64  `json:"bits_tool_args"`
			BytesToolArgs int      `json:"bytes_tool_args"`
			Bits          float64  `json:"bits"`
			Bytes         int      `json:"bytes"`
			BitsToolCall  float64  `json:"bits_tool_call"`
			BytesToolCall int      `json:"bytes_tool_call"`
			BitsReply     float64  `json:"bits_reply"`
			BytesReply    int      `json:"bytes_reply"`
			BitsAll       float64  `json:"bits_all"`
			BytesAll      int      `json:"bytes_all"`
			Tokens        int      `json:"tokens"`
			ScoredTokens  int      `json:"scored_tokens"`
			ModelTokens   int      `json:"model_tokens"`
		}
		if err := json.Unmarshal(line, &row); err != nil {
			t.Fatalf("unmarshal per_session line %d: %v", i, err)
		}
		if row.ID != sessions[i].ID {
			t.Errorf("line %d id = %q, want %q", i, row.ID, sessions[i].ID)
		}
		if i == 0 && row.BPBToolArgs == nil {
			t.Errorf("line 0 bpb_tool_args = nil, want non-nil")
		}
		if i == 1 && row.BPBToolArgs != nil {
			t.Errorf("line 1 bpb_tool_args = %v, want nil (0 tool_args bytes)", *row.BPBToolArgs)
		}
		sumBitsArgs += row.BitsToolArgs
		sumBytesArgs += row.BytesToolArgs
		sumBits += row.Bits
		sumBytes += row.Bytes
		sumBitsCall += row.BitsToolCall
		sumBytesCall += row.BytesToolCall
		sumBitsReply += row.BitsReply
		sumBytesReply += row.BytesReply
		sumBitsAll += row.BitsAll
		sumBytesAll += row.BytesAll
		sumToks += row.Tokens
		sumScored += row.ScoredTokens
		sumModel += row.ModelTokens
	}
	if math.Abs(sumBitsArgs-res.BitsToolArgs) > 1e-9 || sumBytesArgs != res.BytesToolArgs {
		t.Errorf("tool_args sum=(%v,%d) != aggregate=(%v,%d)", sumBitsArgs, sumBytesArgs, res.BitsToolArgs, res.BytesToolArgs)
	}
	if math.Abs(sumBits-res.Bits) > 1e-9 || sumBytes != res.Bytes {
		t.Errorf("asst sum=(%v,%d) != aggregate=(%v,%d)", sumBits, sumBytes, res.Bits, res.Bytes)
	}
	if math.Abs(sumBitsCall-res.BitsToolCall) > 1e-9 || sumBytesCall != res.BytesToolCall {
		t.Errorf("tool_call sum=(%v,%d) != aggregate=(%v,%d)", sumBitsCall, sumBytesCall, res.BitsToolCall, res.BytesToolCall)
	}
	if math.Abs(sumBitsReply-res.BitsReply) > 1e-9 || sumBytesReply != res.BytesReply {
		t.Errorf("reply sum=(%v,%d) != aggregate=(%v,%d)", sumBitsReply, sumBytesReply, res.BitsReply, res.BytesReply)
	}
	if math.Abs(sumBitsAll-res.BitsAll) > 1e-9 || sumBytesAll != res.BytesAll {
		t.Errorf("all sum=(%v,%d) != aggregate=(%v,%d)", sumBitsAll, sumBytesAll, res.BitsAll, res.BytesAll)
	}
	if sumToks != res.Tokens || sumScored != res.ScoredTokens || sumModel != res.ModelTokens {
		t.Errorf("token sums=(%d,%d,%d) != aggregate=(%d,%d,%d)", sumToks, sumScored, sumModel, res.Tokens, res.ScoredTokens, res.ModelTokens)
	}

	// Verify --limit 1 works.
	res1, err := run(runConfig{
		ckptDir:   ckptDir,
		sessPath:  sessPath,
		limit:     1,
		maxWindow: score.DefaultMaxWindow,
		noCausal:  true,
		device:    "cpu",
	})
	if err != nil {
		t.Fatalf("run(limit=1): %v", err)
	}
	if res1.Sessions != 1 {
		t.Fatalf("limit=1 sessions = %d, want 1", res1.Sessions)
	}

	// Verify --copy-cache runs cleanly and preserves causality and integrity checks.
	resCC, err := run(runConfig{
		ckptDir:            ckptDir,
		sessPath:           sessPath,
		maxWindow:          score.DefaultMaxWindow,
		copyCache:          true,
		copyCacheMaxLambda: 0.65,
		copyCacheMinMatch:  3,
		device:             "cpu",
	})
	if err != nil {
		t.Fatalf("run(copyCache=true): %v", err)
	}
	if !resCC.RoundtripCheck || !resCC.OffsetsCheck || !resCC.CausalCheck {
		t.Fatalf("copyCache checks failed: rt=%v off=%v causal=%v",
			resCC.RoundtripCheck, resCC.OffsetsCheck, resCC.CausalCheck)
	}
}
