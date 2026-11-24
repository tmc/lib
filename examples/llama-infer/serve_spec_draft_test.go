//go:build !tpu

package main

import (
	"context"
	"fmt"
	"slices"
	"testing"
)

// fakeModelKV simulates a deterministic autoregressive model with an explicit
// KV cache (kv[pos] = token written at pos) and verifies that every forward
// step attends to the exact committed prefix without stale KV leakage.
type fakeModelKV struct {
	kv      map[int]int32
	predict func(history []int32) int32
}

func newFakeModelKV(predict func(history []int32) int32) *fakeModelKV {
	return &fakeModelKV{kv: make(map[int]int32), predict: predict}
}

// runRows executes consecutive rows starting at rows[0].pos, writes each row's
// token into kv[pos], and returns the greedy argmax token for each row based on
// kv[0 .. pos]. This detects any KV rollback bug immediately because a stale
// entry at any position <= pos would corrupt the history fed to predict.
func (m *fakeModelKV) runRows(tokens []int32, startPos int) ([]int32, error) {
	out := make([]int32, len(tokens))
	for i, tok := range tokens {
		m.kv[startPos+i] = tok
	}
	for i := range tokens {
		pos := startPos + i
		hist := make([]int32, pos+1)
		for p := 0; p <= pos; p++ {
			v, ok := m.kv[p]
			if !ok {
				return nil, fmt.Errorf("missing KV entry at pos %d while attending from pos %d", p, pos)
			}
			hist[p] = v
		}
		out[i] = m.predict(hist)
	}
	return out, nil
}

// Step implements draftStepper on top of fakeModelKV.
func (m *fakeModelKV) Step(_ context.Context, tokens []int32, startPos int) (int32, error) {
	out, err := m.runRows(tokens, startPos)
	if err != nil {
		return 0, err
	}
	return out[len(out)-1], nil
}

// runTargetOnly runs plain autoregressive decoding on target.
func runTargetOnly(t *testing.T, target *fakeModelKV, prompt []int32, maxTokens, minTokens int, isEOS func(int32) bool) []int32 {
	t.Helper()
	out, err := target.runRows(prompt, 0)
	if err != nil {
		t.Fatalf("target prefill: %v", err)
	}
	cur := out[len(out)-1]
	pos := len(prompt)
	generated := []int32{cur}
	if isEOS(cur) && len(generated) >= minTokens {
		return generated
	}
	for len(generated) < maxTokens {
		next, err := target.runRows([]int32{cur}, pos)
		if err != nil {
			t.Fatalf("target decode at %d: %v", pos, err)
		}
		cur = next[0]
		pos++
		generated = append(generated, cur)
		if isEOS(cur) && len(generated) >= minTokens {
			break
		}
	}
	return generated
}

// runSpeculative runs draft->verify speculative decoding using draftModelDrafter
// and verifies both KV cache invariants on every step.
func runSpeculative(t *testing.T, target, draft *fakeModelKV, drafter *draftModelDrafter, slot int, gen uint64, prompt []int32, maxTokens, minTokens int, isEOS func(int32) bool) []int32 {
	t.Helper()
	// Prefill target and report rows via Ran(rows, false).
	prefillRows := make([]serveRow, len(prompt))
	for i, tok := range prompt {
		prefillRows[i] = serveRow{token: tok, slot: slot, pos: i, seq: gen}
	}
	out, err := target.runRows(prompt, 0)
	if err != nil {
		t.Fatalf("spec target prefill: %v", err)
	}
	drafter.Ran(prefillRows, false)

	cur := out[len(out)-1]
	pos := len(prompt)
	generated := []int32{cur}
	if isEOS(cur) && len(generated) >= minTokens {
		return generated
	}

	for len(generated) < maxTokens {
		remaining := maxTokens - len(generated)
		maxK := min(serveVerifyRows-1, remaining-1)
		var proposed []int32
		if maxK > 0 {
			proposed = drafter.Draft(slot, gen, cur, pos, maxK)
		}
		if len(proposed) == 0 {
			// Fall back to single-token target decode.
			next, err := target.runRows([]int32{cur}, pos)
			if err != nil {
				t.Fatalf("spec fallback decode at %d: %v", pos, err)
			}
			drafter.Ran([]serveRow{{token: cur, slot: slot, pos: pos, seq: gen}}, false)
			cur = next[0]
			pos++
			generated = append(generated, cur)
			if isEOS(cur) && len(generated) >= minTokens {
				break
			}
			continue
		}

		verifyTokens := make([]int32, len(proposed)+1)
		verifyTokens[0] = cur
		copy(verifyTokens[1:], proposed)

		verifyRows := make([]serveRow, len(verifyTokens))
		for i, tok := range verifyTokens {
			verifyRows[i] = serveRow{token: tok, slot: slot, pos: pos + i, seq: gen}
		}
		targetOut, err := target.runRows(verifyTokens, pos)
		if err != nil {
			t.Fatalf("spec target verify at %d: %v", pos, err)
		}
		drafter.Ran(verifyRows, true)

		ids, stats, done, err := finishServeDraft(nil, targetOut, proposed, len(generated), minTokens, isEOS)
		if err != nil {
			t.Fatalf("finishServeDraft: %v", err)
		}
		drafter.Verified(slot, gen, stats.AcceptedTokens)

		// Verify KV rollback invariant on continuing steps: draft KV positions
		// [0 .. DraftKVPos()-1] must exactly match target's committed history.
		if !done {
			committed := append(append([]int32(nil), prompt...), generated...)
			committed = append(committed, ids[:len(ids)-1]...) // ids[last] is next cur, not yet in target KV
			if drafter.DraftKVPos() > len(committed) {
				t.Fatalf("draftKVPos=%d exceeds committed=%d", drafter.DraftKVPos(), len(committed))
			}
			for p := 0; p < drafter.DraftKVPos(); p++ {
				if got := draft.kv[p]; got != committed[p] {
					t.Fatalf("draft KV mismatch at pos %d: got %d, want %d", p, got, committed[p])
				}
			}
			for p := 0; p < len(committed); p++ {
				if got := target.kv[p]; got != committed[p] {
					t.Fatalf("target KV mismatch at pos %d: got %d, want %d", p, got, committed[p])
				}
			}
		}

		generated = append(generated, ids...)
		pos += len(ids)
		cur = ids[len(ids)-1]
		if done {
			break
		}
	}
	return generated
}

func TestDraftModelGreedyBitExactParity(t *testing.T) {
	// Deterministic history-dependent hash so any single-position KV corruption
	// changes all subsequent outputs.
	targetPredict := func(hist []int32) int32 {
		var h uint64 = 1469598103934665603
		for _, tok := range hist {
			h ^= uint64(tok) + 0x9e3779b97f4a7c15
			h *= 1099511628211
		}
		return int32(h%1000) + 10
	}

	cases := []struct {
		name         string
		draftPredict func([]int32) int32
		wantMinAcc   float64
		wantMaxAcc   float64
	}{
		{
			name:         "perfect_agreement_full_accept_catchup",
			draftPredict: targetPredict,
			wantMinAcc:   1.0,
			wantMaxAcc:   1.0,
		},
		{
			name: "zero_agreement_full_rollback",
			draftPredict: func(hist []int32) int32 {
				return targetPredict(hist) + 1
			},
			wantMinAcc: 0.0,
			wantMaxAcc: 0.0,
		},
		{
			name: "mixed_partial_agreement",
			draftPredict: func(hist []int32) int32 {
				tok := targetPredict(hist)
				// Disagree pseudo-randomly (~1/3 of positions) so accepted count varies across 0..K.
				if tok%3 == 0 {
					return tok + 7
				}
				return tok
			},
			wantMinAcc: 0.2,
			wantMaxAcc: 0.9,
		},
	}

	prompt := []int32{1, 42, 7, 19, 88, 3, 55}
	noEOS := func(int32) bool { return false }

	for _, tc := range cases {
		for _, k := range []int{1, 2, 4, 5, 8} {
			t.Run(fmt.Sprintf("%s/K=%d", tc.name, k), func(t *testing.T) {
				refTarget := newFakeModelKV(targetPredict)
				want := runTargetOnly(t, refTarget, prompt, 64, 0, noEOS)

				specTarget := newFakeModelKV(targetPredict)
				specDraft := newFakeModelKV(tc.draftPredict)
				drafter := newDraftModelDrafter(specDraft, k)

				got := runSpeculative(t, specTarget, specDraft, drafter, 0, 1, prompt, 64, 0, noEOS)
				if !slices.Equal(got, want) {
					t.Fatalf("greedy parity mismatch:\ngot  = %v\nwant = %v", got, want)
				}
				st := drafter.Stats()
				if st.Steps == 0 || st.Drafted == 0 {
					t.Fatalf("expected speculative steps, got %+v", st)
				}
				if rate := st.AcceptanceRate(); rate < tc.wantMinAcc || rate > tc.wantMaxAcc {
					t.Fatalf("acceptance rate %.3f outside [%.2f, %.2f] (%+v)", rate, tc.wantMinAcc, tc.wantMaxAcc, st)
				}
			})
		}
	}
}

func TestDraftModelEOSAndMultiRequestReset(t *testing.T) {
	// Predict a deterministic sequence that hits EOS=999 at output index 17.
	targetPredict := func(hist []int32) int32 {
		if len(hist) == 22 {
			return 999
		}
		return int32(len(hist)*13+int(hist[len(hist)-1]))%500 + 1
	}
	draftPredict := func(hist []int32) int32 {
		tok := targetPredict(hist)
		if len(hist)%5 == 0 {
			return tok + 3
		}
		return tok
	}
	isEOS := func(id int32) bool { return id == 999 }

	prompts := [][]int32{
		{1, 2, 3, 4, 5},
		{10, 20, 30, 40, 50, 60},
	}

	specTarget := newFakeModelKV(targetPredict)
	specDraft := newFakeModelKV(draftPredict)
	drafter := newDraftModelDrafter(specDraft, 4)

	for i, prompt := range prompts {
		refTarget := newFakeModelKV(targetPredict)
		want := runTargetOnly(t, refTarget, prompt, 64, 0, isEOS)

		// Reuse the same drafter across sequential requests (pos == 0 resets).
		got := runSpeculative(t, specTarget, specDraft, drafter, 0, uint64(i+1), prompt, 64, 0, isEOS)
		if !slices.Equal(got, want) {
			t.Fatalf("request %d EOS parity mismatch:\ngot  = %v\nwant = %v", i, got, want)
		}
	}
}
