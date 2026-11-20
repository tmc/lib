package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestNativeServeStepF32Parity runs the float32-compute step on the 1B
// parity checkpoint and requires its greedy tokens to equal the
// Transformers float32 reference until the first position whose top-2
// margin is a tie. The bfloat16 step is held to the same rule by
// TestNativeServeGreedyParity; float32 compute should agree further.
func TestNativeServeStepF32Parity(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	dir := resolveParityCheckpointDir(t)
	b, err := os.ReadFile(filepath.Join("testdata", "serve_parity_ref_1b.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref serveParityReference
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}
	topo := mustCheckpointTopology(t, dir)
	step, err := newCheckpointServeStep(dir, topo, 1, 2048, serveStepOptions{computeF32: true})
	if err != nil {
		t.Fatal(err)
	}
	defer step.Close()
	var bf16Agree, f32Agree int
	for i, p := range ref.Prompts {
		run, err := deviceDecode(context.Background(), step, topo, p.IDs, ref.NewTokens, true, nil)
		if err != nil {
			t.Fatalf("prompt %d: %v", i, err)
		}
		got := make([]int32, len(run.Tokens))
		for j, tok := range run.Tokens {
			got[j] = int32(tok)
		}
		d := commonTokenPrefix(got, p.Float32)
		f32Agree += d
		bf16Agree += commonTokenPrefix(p.BFloat16, p.Float32)
		if d < len(p.Float32) && d < len(got) && p.Float32Margin[d] >= serveTieMargin {
			t.Errorf("prompt %d: diverges from float32 at token %d (got %d, want %d), margin %.4f >= %.2f",
				i, d, got[d], p.Float32[d], p.Float32Margin[d], serveTieMargin)
		}
	}
	t.Logf("tokens agreeing with the float32 reference before divergence: f32 step %d, reference bfloat16 run %d", f32Agree, bf16Agree)
}
