//go:build linux && !tpu

package main

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// TestServeAttentionSplitsOverride checks that an override replaces the
// split heuristic but never exceeds the partial results a step holds. It
// needs no GPU.
func TestServeAttentionSplitsOverride(t *testing.T) {
	s := &serveStep{serveShared: serveShared{cfg: ModelConfig{NumKeyValueHeads: 8}}}
	for _, tt := range []struct {
		override, m, want int
	}{
		{0, 1, 16}, {0, 4, 16}, {0, 8, 8}, {0, 64, 1}, {0, 256, 1},
		{1, 1, 1}, {2, 1, 2}, {8, 1, 8}, {16, 1, 16},
		{8, 16, 4}, {16, 8, 8}, {4, 64, 1},
	} {
		s.splitsOverride = tt.override
		if got := s.attentionSplits(tt.m); got != tt.want {
			t.Errorf("override %d, %d rows: %d splits, want %d", tt.override, tt.m, got, tt.want)
		}
	}
	for override := range serveMaxSplits + 1 {
		s.splitsOverride = override
		for m := 1; m <= 512; m++ {
			if n := s.attentionSplits(m); n > 1 && s.cfg.NumKeyValueHeads*m*n > serveSplitBlocks {
				t.Fatalf("override %d, %d rows: %d splits need %d partial blocks of %d", override, m, n, s.cfg.NumKeyValueHeads*m*n, serveSplitBlocks)
			}
		}
	}
	s.fp8, s.splitsOverride = true, 8
	if got := s.attentionSplits(1); got != 1 {
		t.Errorf("fp8 step with override 8: %d splits, want 1", got)
	}
}

// TestServeContinualAutotuneClosedLoop runs one autotune round against a
// deliberately poor incumbent (8 splits) with a slow mutant (1 split at
// 1024 tokens of context) and a parity mutant (a combine that drops a
// split) among the candidates. The slow mutant must fail the ABBA gate and
// the parity mutant the parity gate, before any timing. A sequence decoded
// across a swap must match one decoded without it, and a promoted champion
// must beat the original incumbent again in a fresh ABBA run. It writes
// the lineage JSONL to LLAMA_SERVE_CONTINUAL_AUTOTUNE_OUT, or a temporary file.
//
// It runs with LLAMA_MODEL_PATH and LLAMA_SERVE_CONTINUAL_AUTOTUNE=1 set,
// under the GPU lock.
func TestServeContinualAutotuneClosedLoop(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_CONTINUAL_AUTOTUNE") != "1" {
		t.Skip("LLAMA_MODEL_PATH is empty or LLAMA_SERVE_CONTINUAL_AUTOTUNE is not 1")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()

	live, err := newServeStep(eng.dev, eng.memory, eng.weights, eng.mCfg, 2)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { live.close() })
	var liveMu sync.Mutex
	work := serveAutotuneWorkload{Rows: 1, Context: 1024, Steps: 8, ParityTokens: 16}
	tuner, err := newServeAutotuneCUDA(eng, live, &liveMu, work)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tuner.close() })

	inc := serveAutotuneCandidate{ID: "splits-8", Splits: 8}
	if err := live.setAttentionVariant(inc.Splits, false); err != nil {
		t.Fatal(err)
	}
	slow := serveAutotuneCandidate{ID: "splits-1-slow-mutant", Splits: 1}
	broken := serveAutotuneCandidate{ID: "splits-8-combine-mutant", Splits: 8, combineMutant: true}
	cands := []serveAutotuneCandidate{slow, broken, {ID: "splits-2", Splits: 2}, {ID: "splits-4", Splits: 4}, {ID: "splits-16", Splits: 16}}

	// A sequence on the live step, decoded before the round: the reference
	// for the swap check below.
	prompt := make([]serveRow, 300)
	for i := range prompt {
		prompt[i] = serveRow{token: int32(2000 + i), slot: 0, pos: i}
	}
	decode := func(first int32, from, n int) []int32 {
		t.Helper()
		var out []int32
		tok := first
		for i := range n {
			liveMu.Lock()
			got, err := live.run(ctx, []serveRow{{token: tok, slot: 0, pos: from + i}}, []int{0})
			liveMu.Unlock()
			if err != nil {
				t.Fatal(err)
			}
			tok = got[0]
			out = append(out, tok)
		}
		return out
	}
	prefill := func() int32 {
		t.Helper()
		got, err := live.run(ctx, prompt, []int{len(prompt) - 1})
		if err != nil {
			t.Fatal(err)
		}
		return got[0]
	}
	first := prefill()
	want := decode(first, len(prompt), 32)

	round, err := runServeAutotune(ctx, tuner, inc, cands, serveAutotuneOptions{})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("a/a control: ratio %.4f, %d wins, %d losses, p %.4g, noise %.2f%%", round.Control.Ratio, round.Control.Wins, round.Control.Losses, round.Control.SignP, round.NoisePct)
	gates := map[string]string{}
	for _, tr := range round.Trials {
		gates[tr.Candidate.ID] = tr.Gate
		t.Logf("%s vs %s: gate %q, ratio %.4f, %d wins, %d losses, p %.4g: %v",
			tr.Candidate.ID, tr.Parent, tr.Gate, tr.ABBA.Ratio, tr.ABBA.Wins, tr.ABBA.Losses, tr.ABBA.SignP, tr.Err)
	}
	if gates[slow.ID] != serveAutotuneGateABBA {
		t.Errorf("slow mutant: gate %q, want %q", gates[slow.ID], serveAutotuneGateABBA)
	}
	if gates[broken.ID] != serveAutotuneGateParity {
		t.Errorf("parity mutant: gate %q, want %q", gates[broken.ID], serveAutotuneGateParity)
	}
	t.Logf("champion %s", round.Champion.ID)

	out := os.Getenv("LLAMA_SERVE_CONTINUAL_AUTOTUNE_OUT")
	if out == "" {
		out = filepath.Join(t.TempDir(), "autotune.jsonl")
	}
	if err := writeServeAutotuneLineage(out, round, round.Trials[0].Start); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) < len(cands) {
		t.Fatalf("%s holds %d lineage spans, want at least %d", out, len(spans), len(cands))
	}

	// Swap mid-sequence: decode half the reference, swap the live step to
	// the champion, or else the first candidate that passed parity, and
	// decode the rest. The tokens must not change.
	other := round.Champion
	for _, tr := range round.Trials {
		if other.ID != inc.ID {
			break
		}
		if tr.Gate != serveAutotuneGateStatic && tr.Gate != serveAutotuneGateParity {
			other = tr.Candidate
		}
	}
	if other.ID == inc.ID {
		t.Fatal("no candidate passed parity")
	}
	if err := live.setAttentionVariant(inc.Splits, false); err != nil {
		t.Fatal(err)
	}
	first = prefill()
	got := decode(first, len(prompt), 16)
	if err := tuner.Swap(ctx, other); err != nil {
		t.Fatal(err)
	}
	got = append(got, decode(got[15], len(prompt)+16, 16)...)
	if !slices.Equal(got, want) {
		t.Errorf("tokens across a swap to %s:\n got %v\nwant %v", other.ID, got, want)
	}

	if round.Champion.ID == inc.ID {
		t.Logf("no candidate was promoted; the post-swap ABBA check does not apply")
		return
	}
	s, err := serveAutotuneABBA(ctx, tuner, inc, round.Champion, 12)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("post-swap: %s vs %s: ratio %.4f, %d wins, %d losses, p %.4g", round.Champion.ID, inc.ID, s.Ratio, s.Wins, s.Losses, s.SignP)
	if s.Ratio <= 1 || s.SignP >= 0.05 {
		t.Errorf("champion %s does not beat %s again: ratio %.4f, p %.4g", round.Champion.ID, inc.ID, s.Ratio, s.SignP)
	}
}
