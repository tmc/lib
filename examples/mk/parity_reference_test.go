package main

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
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
