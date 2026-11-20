//go:build linux && !tpu

package main

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

// TestServeSelfConsistency runs the generator self-consistency checks on
// the bf16 serve step: each pair of paths should compute the same
// log-probabilities for the same tokens. Every check reports the
// zero-difference result and the |Δ log p| summary; the test fails on a
// missing position or a difference over 1 nat, and otherwise reports,
// since bf16 kernels need not be invariant to batch shape.
//
//   - repeat: two clean prefills of the same tokens on fresh slots;
//   - batched: forced decode alone vs alongside three other sequences;
//   - prefill-decode: one clean prefill vs a forced decode, token by token;
//   - rebuilt: decoding on after a cache built by prefill+decode vs a
//     cache rebuilt by one prefill of all the tokens so far;
//   - multiturn: prefill, decode, a tool-result span read as a prefill on
//     the same slot, decode, vs one clean prefill of the whole sequence.
func TestServeSelfConsistency(t *testing.T) {
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_DTYPE", "bf16")
	step, err := newTestServeStep(t, dev, tracker, weights, cfg, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(7, 8))
	toks := make([]int32, 96)
	for i := range toks {
		toks[i] = int32(1 + rng.IntN(cfg.VocabSize-1))
	}
	sc := logprob.Scorer{Vocab: cfg.VocabSize, Mode: "raw"}
	next := 0 // next fresh slot
	fresh := func() int { next++; return next - 1 }
	score := func(slot, start int, tokens []int32, from, chunk int, batch []serveRow) []logprob.Position {
		t.Helper()
		pos, err := step.teacherForce(ctx, slot, start, tokens, from, chunk, batch, sc)
		if err != nil {
			t.Fatal(err)
		}
		return pos
	}
	rec := func(pos []logprob.Position) *logprob.Record {
		return &logprob.Record{Schema: logprob.Schema, Mode: "raw", Sequence: logprob.Sequence{ID: "s", TokenIDs: toks}, Pos: pos}
	}
	// shift moves positions of a suffix scored from offset into toks'.
	shift := func(pos []logprob.Position, offset int) []logprob.Position {
		for i := range pos {
			pos[i].Pos += offset
		}
		return pos
	}
	compare := func(name string, a, b []logprob.Position) {
		t.Helper()
		al, err := logprob.Align(rec(a), rec(b))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		z := logprob.ZeroDiff(al)
		v, p := al.AbsDeltas()
		s := logprob.Summarize(v, p, 0)
		fd := logprob.FirstDiv(al, 0)
		t.Logf("%-14s N=%d zerodiff=%v (%d unequal) mean %.3g p99 %.3g max %.3g first %s at %d",
			name, s.N, z.Pass, z.Unequal, s.Mean, s.P99, s.Max, fd.Pattern, fd.Pos)
		if len(al.Missing) > 0 || !(s.Max <= 1) {
			t.Errorf("%s: missing %v, max |Δ| %v", name, al.Missing, s.Max)
		}
	}

	// repeat
	compare("repeat", score(fresh(), 0, toks, 1, 64, nil), score(fresh(), 0, toks, 1, 64, nil))

	// batched: three other sequences, each with its own cache, decode
	// alongside. Their rows stay at position 0 of their slots.
	var batch []serveRow
	for i := range 3 {
		batch = append(batch, serveRow{token: toks[i], slot: fresh(), pos: 0})
	}
	alone := score(fresh(), 0, toks, 1, 1, nil)
	compare("batched", alone, score(fresh(), 0, toks, 1, 1, batch))

	// prefill-decode
	compare("prefill-decode", score(fresh(), 0, toks, 1, 64, nil), alone)

	// rebuilt: prefill 32, decode to 64, then continue to the end on that
	// cache; vs prefill 64 on a fresh slot and continue.
	const k, m = 32, 64
	cont := fresh()
	score(cont, 0, toks[:k+1], 1, 64, nil)
	score(cont, k, toks[k:m+1], 1, 1, nil)
	continuing := shift(score(cont, m, toks[m:], 1, 1, nil), m)
	reb := fresh()
	score(reb, 0, toks[:m+1], 1, 64, nil)
	rebuilt := shift(score(reb, m, toks[m:], 1, 1, nil), m)
	compare("rebuilt", rebuilt, continuing)

	// multiturn: turn 1 prompt [0,24), generated [24,40), tool span
	// [40,72) read as a prefill on the same slot, then decode [72,96).
	mt := fresh()
	a := score(mt, 0, toks[:25], 1, 64, nil)
	a = append(a, shift(score(mt, 24, toks[24:41], 1, 1, nil), 24)...)
	a = append(a, shift(score(mt, 40, toks[40:73], 1, 64, nil), 40)...)
	a = append(a, shift(score(mt, 72, toks[72:], 1, 1, nil), 72)...)
	clean := score(fresh(), 0, toks, 1, 64, nil)
	compare("multiturn", clean, a)
}
