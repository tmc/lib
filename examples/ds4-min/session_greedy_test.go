package main

import (
	"slices"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/sampler"
)

type fakeGreedyBackend struct {
	evals       int
	greedyEvals int
	logitsCalls int
	logits      []float32
}

func (b *fakeGreedyBackend) Reset() error {
	b.logits = nil
	return nil
}

func (b *fakeGreedyBackend) Eval(token, position int) error {
	b.evals++
	b.logits = []float32{0.1, float32(token + position + 1), 0.2, 0.3}
	return nil
}

func (b *fakeGreedyBackend) EvalGreedy(token, position int) (int, error) {
	b.greedyEvals++
	b.logits = []float32{0.1, 0.2, float32(token + position + 2), 0.3}
	return sampler.Argmax(b.logits), nil
}

func (b *fakeGreedyBackend) Logits() []float32 {
	b.logitsCalls++
	return b.logits
}

func TestSessionAcceptGreedySkipsLogitsUntilSync(t *testing.T) {
	b := &fakeGreedyBackend{}
	s, err := newSession(b, 16, stopSet{99: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Sync([]int{1, 2}); err != nil {
		t.Fatal(err)
	}
	if b.logitsCalls != 1 {
		t.Fatalf("after Sync: logitsCalls = %d, want 1", b.logitsCalls)
	}

	next, stop, err := s.AcceptGreedy(3)
	if err != nil || stop {
		t.Fatalf("AcceptGreedy(3): next=%d stop=%v err=%v", next, stop, err)
	}
	if next != 2 {
		t.Fatalf("AcceptGreedy(3): next = %d, want 2", next)
	}
	if b.greedyEvals != 1 || b.logitsCalls != 1 {
		t.Fatalf("AcceptGreedy should not call Logits: greedyEvals=%d logitsCalls=%d", b.greedyEvals, b.logitsCalls)
	}
	if !slices.Equal(s.tokens, []int{1, 2, 3}) {
		t.Fatalf("tokens = %v, want [1 2 3]", s.tokens)
	}

	s.SyncLogits()
	if b.logitsCalls != 2 || len(s.logits) != 4 || s.logits[2] != 7 {
		t.Fatalf("after SyncLogits: logitsCalls=%d logits=%v", b.logitsCalls, s.logits)
	}
}
