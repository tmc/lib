package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// writeIDsReference writes the files ids_reference.py writes.
func writeIDsReference(t *testing.T, dir string, prompt, generated []int32, rows [][]float32) {
	t.Helper()
	tok, _ := json.Marshal(map[string]any{"prompt": prompt, "generated": generated})
	meta, _ := json.Marshal(map[string]any{"checkpoint_revision": "rev1", "vocab": len(rows[0]), "rows": len(rows)})
	os.WriteFile(filepath.Join(dir, "tokens.json"), tok, 0o644)
	os.WriteFile(filepath.Join(dir, "meta.json"), meta, 0o644)
	f, err := os.Create(filepath.Join(dir, "logits.f32"))
	if err != nil {
		t.Fatal(err)
	}
	if err := llmbench.WriteLogits(f, rows); err != nil {
		t.Fatal(err)
	}
	f.Close()
}

func TestLoadIDsReference(t *testing.T) {
	dir := t.TempDir()
	rows := [][]float32{{0, 3, 1, 2.95}, {5, 1, 2, 0}}
	writeIDsReference(t, dir, []int32{7, 8}, []int32{1, 0}, rows)
	ref, err := LoadParityReferenceFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if ref.NewTokens != 2 || ref.Model != "rev1" || len(ref.Prompts) != 1 {
		t.Fatalf("reference = %+v", ref)
	}
	p := ref.Prompts[0]
	if len(p.IDs) != 2 || len(p.BFloat16) != 0 {
		t.Errorf("prompt = %+v", p)
	}
	if len(p.Float32Margin) != 2 || math.Abs(p.Float32Margin[0]-0.05) > 1e-6 || p.Float32Margin[1] != 3 {
		t.Errorf("margins = %v, want [0.05 3]", p.Float32Margin)
	}

	// A generated token that is not its row's argmax is refused.
	writeIDsReference(t, dir, []int32{7, 8}, []int32{3, 0}, rows)
	if _, err := LoadParityReferenceFile(dir); err == nil || !strings.Contains(err.Error(), "argmax") {
		t.Errorf("mismatched argmax: err = %v", err)
	}
}

func TestGate1NeedsReference(t *testing.T) {
	if _, err := LoadParityReferenceFile(""); err == nil {
		t.Error(`LoadParityReferenceFile("") = nil error`)
	}
	if DefaultPromotionGateConfig().ParityReferencePath != "" {
		t.Error("DefaultPromotionGateConfig names a parity reference; it must come from the caller")
	}
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatal(err)
	}
	engine, err := NewBatchEngine(DefaultBatchEngineConfig(topo))
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	r, err := RunGate1GreedyParity(context.Background(), engine, DefaultPromotionGateConfig())
	if err == nil || r.Passed {
		t.Errorf("Gate 1 without a reference = %+v, %v; want an error", r, err)
	}
}

func TestCheckGreedyParity(t *testing.T) {
	p := ParityPromptReference{Float32: []int32{5, 6, 7, 8}, Float32Margin: []float64{2, 0.05, 2, 2}}
	tests := []struct {
		name    string
		got     []int32
		wantDiv int
		fails   bool
	}{
		{"exact", []int32{5, 6, 7, 8}, -1, false},
		{"near tie", []int32{5, 9, 1, 1}, 1, false},
		{"clear divergence", []int32{5, 6, 9, 8}, 2, true},
		{"short", []int32{5, 6}, 2, true},
	}
	for _, tt := range tests {
		div, reason := checkGreedyParity(p, tt.got, 4, DefaultTop2LogitTieMargin)
		if div != tt.wantDiv || (reason != "") != tt.fails {
			t.Errorf("%s: div %d, reason %q; want div %d, fails %v", tt.name, div, reason, tt.wantDiv, tt.fails)
		}
	}
}

func TestCheckDeviceParity(t *testing.T) {
	ref := &ParityReferenceFile{Model: "rev1", NewTokens: 3,
		Prompts: []ParityPromptReference{{Float32: []int32{5, 6, 7}, Float32Margin: []float64{2, 2, 2}}}}
	run := func(toks ...int) llmbench.Run { return llmbench.Run{Tokens: toks} }
	if d := checkDeviceParity(nil, &llmbench.Process{Warm: []llmbench.Run{run(5, 6, 7)}}, 3); d.Qualification != QualSyntheticKernel || d.Passed {
		t.Errorf("no reference: %+v, want unverified", d)
	}
	if d := checkDeviceParity(ref, &llmbench.Process{Warm: []llmbench.Run{run(5, 6, 7), run(5, 6, 7)}}, 3); d.Qualification != QualNativeVerified || !d.Passed {
		t.Errorf("matching runs: %+v, want verified", d)
	}
	d := checkDeviceParity(ref, &llmbench.Process{Warm: []llmbench.Run{run(5, 6, 7), run(5, 9, 7)}}, 3)
	if d.Qualification != QualSyntheticKernel || d.Passed || !strings.Contains(d.FailureReason, "run 1") {
		t.Errorf("second run diverges: %+v, want unverified naming run 1", d)
	}
}

func TestCheckReferenceDigests(t *testing.T) {
	dir := t.TempDir()
	blobs := t.TempDir()
	blob := strings.Repeat("ab", 32)
	os.WriteFile(filepath.Join(blobs, blob), []byte("weights"), 0o644)
	if err := os.Symlink(filepath.Join(blobs, blob), filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{}`), 0o644)
	sum := sha256.Sum256([]byte(`{}`))
	ref := func() *ParityReferenceFile {
		return &ParityReferenceFile{
			CheckpointDigests:       map[string]string{"config.json": hex.EncodeToString(sum[:]), "model.safetensors": blob},
			CheckpointDigestSources: map[string]string{"config.json": "sha256_content", "model.safetensors": "hf_cache_blob_name"},
		}
	}
	if err := checkReferenceDigests(dir, ref()); err != nil {
		t.Fatalf("matching checkpoint: %v", err)
	}
	r := ref()
	r.CheckpointDigests["config.json"] = strings.Repeat("0", 64)
	if err := checkReferenceDigests(dir, r); err == nil || !strings.Contains(err.Error(), "another checkpoint") {
		t.Errorf("changed config: err = %v", err)
	}
	r = ref()
	delete(r.CheckpointDigests, "model.safetensors")
	if err := checkReferenceDigests(dir, r); err == nil || !strings.Contains(err.Error(), "no digest for model.safetensors") {
		t.Errorf("shard without digest: err = %v", err)
	}
	if err := checkReferenceDigests(dir, &ParityReferenceFile{}); err == nil {
		t.Error("reference without digests: nil error")
	}
	// A copied file is not the cache blob the reference names.
	os.Remove(filepath.Join(dir, "model.safetensors"))
	os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("weights"), 0o644)
	if err := checkReferenceDigests(dir, ref()); err == nil {
		t.Error("blob-named shard that is not a link: nil error")
	}
}

func TestLoadDeviceParityReferenceRefusals(t *testing.T) {
	refDir, model := t.TempDir(), t.TempDir()
	os.WriteFile(filepath.Join(model, "config.json"), []byte(`{}`), 0o644)
	os.WriteFile(filepath.Join(model, "model.safetensors"), []byte("w"), 0o644)
	writeIDsReference(t, refDir, []int32{7, 8}, []int32{1, 0}, [][]float32{{0, 3}, {5, 1}})
	cfg, w := sha256.Sum256([]byte(`{}`)), sha256.Sum256([]byte("w"))
	meta, _ := json.Marshal(map[string]any{"checkpoint_revision": "rev1", "vocab": 2, "rows": 2,
		"checkpoint_digests":        map[string]string{"config.json": hex.EncodeToString(cfg[:]), "model.safetensors": hex.EncodeToString(w[:])},
		"checkpoint_digest_sources": map[string]string{"config.json": "sha256_content", "model.safetensors": "sha256_content"}})
	os.WriteFile(filepath.Join(refDir, "meta.json"), meta, 0o644)
	ok := deviceInferFlags{model: model, parityRef: refDir, ignoreEOS: true, maxTokens: 2}
	if _, prompt, err := loadDeviceParityReference(ok, nil, false); err != nil || !slices.Equal(prompt, []int32{7, 8}) {
		t.Fatalf("valid reference: prompt %v, err %v", prompt, err)
	}
	tests := []struct {
		name      string
		f         deviceInferFlags
		prompt    []int32
		promptSet bool
		want      string
	}{
		{"other prompt ids", ok, []int32{7, 9}, false, "differ"},
		{"prompt text", ok, nil, true, "-prompt cannot"},
		{"stops at eos", deviceInferFlags{model: model, parityRef: refDir, maxTokens: 2}, nil, false, "-ignore-eos"},
		{"too many tokens", deviceInferFlags{model: model, parityRef: refDir, ignoreEOS: true, maxTokens: 3}, nil, false, "exceeds"},
		{"other checkpoint", deviceInferFlags{model: refDir, parityRef: refDir, ignoreEOS: true, maxTokens: 2}, nil, false, "parity reference"},
	}
	for _, tt := range tests {
		if _, _, err := loadDeviceParityReference(tt.f, tt.prompt, tt.promptSet); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want it to contain %q", tt.name, err, tt.want)
		}
	}
}

func TestServeStepQualification(t *testing.T) {
	for _, tt := range []struct {
		verified, corrupted bool
		want                string
	}{
		{false, false, QualSyntheticKernel},
		{true, false, QualNativeVerified},
		{false, true, QualSimulated},
		{true, true, QualSimulated},
	} {
		if got := serveStepQualification(tt.verified, tt.corrupted); got != tt.want {
			t.Errorf("serveStepQualification(verified %v, corrupted %v) = %s, want %s", tt.verified, tt.corrupted, got, tt.want)
		}
	}
}
