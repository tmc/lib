package main

import (
	"bytes"
	"io"
	"slices"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/sampler"
)

func TestDSparkIncomingGreedyMatchesOrdinary(t *testing.T) {
	const vocab = 8
	tok := newSyntheticTokenizer(vocab)
	prompt := []int{1, 2}
	for _, tc := range []struct {
		name                             string
		budget                           int
		firstDraft                       []int
		accepted, drafted, groups, calls int
	}{
		{"full_and_terminal", 4, []int{4, 5}, 2, 2, 1, 1},
		{"partial", 4, []int{4, 6}, 1, 2, 1, 2},
		{"decline", 2, nil, 0, 0, 0, 1},
		{"stop_filtered", 3, []int{vocab - 1, 5}, 0, 0, 0, 2},
		{"no_room", 1, nil, 0, 0, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logits := func(history []int, _ uint64, n int) []float32 {
				row := make([]float32, n)
				row[(len(history)+1)%(vocab-1)] = 1
				return row
			}
			newState := func(grouped bool) (*syntheticSpecBackend, *session) {
				t.Helper()
				b := newSyntheticSpecBackend(vocab, grouped, logits)
				s, err := newSession(b, len(prompt)+tc.budget, tok.stops)
				if err != nil {
					t.Fatal(err)
				}
				if err := s.Sync(prompt); err != nil {
					t.Fatal(err)
				}
				return b, s
			}
			wantBackend, wantState := newState(false)
			var want []int
			for range tc.budget {
				id := sampler.Argmax(wantState.logits)
				want = append(want, id)
				if stopped, err := wantState.Accept(id); stopped || err != nil {
					t.Fatalf("ordinary token %d: stop %t, %v", id, stopped, err)
				}
			}
			targetBackend, target := newState(true)
			calls := 0
			ctrl := &dsparkCLIController{
				verifier:  targetBackend,
				drafter:   &syntheticScriptedDrafter{},
				maxDrafts: 4,
				incoming: func(history []int, seed, max int) ([]int, error) {
					calls++
					if !slices.Equal(history, targetBackend.kv) || seed != sampler.Argmax(targetBackend.logits) || max < 1 {
						t.Fatal("proposal did not see the committed frontier and the selected uncommitted seed")
					}
					if calls == 1 {
						return tc.firstDraft[:min(max, len(tc.firstDraft))], nil
					}
					return nil, nil
				},
			}
			cfg := config{tokens: tc.budget, thinkMode: ThinkHigh}
			rng := sampler.RNG{State: 123}
			var text textAssembler
			n, got, stats, err := runSpeculativeDecode(target, ctrl, cfg, tok, sampler.New(vocab), &rng, nil, &text, &bytes.Buffer{}, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			if n != tc.budget || !slices.Equal(got, want) || rng.State != 123 ||
				!slices.Equal(target.tokens, wantState.tokens) || !slices.Equal(targetBackend.kv, wantBackend.kv) ||
				!slices.Equal(target.logits, wantState.logits) || targetBackend.compressor != wantBackend.compressor {
				t.Fatalf("incoming %v differs from ordinary %v", got, want)
			}
			if calls != tc.calls || stats.Accepted != tc.accepted || stats.Drafted != tc.drafted || targetBackend.batchCalls != tc.groups {
				t.Fatalf("incoming coverage: calls=%d groups=%d stats=%+v", calls, targetBackend.batchCalls, stats)
			}
		})
	}
}
