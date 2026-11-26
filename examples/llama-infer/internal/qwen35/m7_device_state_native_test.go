//go:build linux && !tpu

package qwen35

import (
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func newM7DevicePairState(t *testing.T, e *Engine) *m7DevicePairState {
	t.Helper()
	s, err := allocM7DevicePairState(e)
	invariantCheck(t, err)
	t.Cleanup(s.close)
	return s
}

// runM7CheckedDevicePair runs the independent, host-audited parity path and
// the timed device-state path from the same exact initial checkpoint state.
func runM7CheckedDevicePair(t *testing.T, e, p1 *Engine, fp8, head *cuda.Kernel, s *m7DevicePairState,
	slots, tokens, positions, proposal []int32,
) m7CheckpointOutcome {
	t.Helper()
	initial := m7ReadCheckpointState(t, e)
	want := runM7CheckpointPair(t, e, p1, fp8, head, slots, tokens, positions, proposal)
	committed := m7ReadCheckpointState(t, e)
	wantLogits, wantHidden := [2][]float32{}, [2][]float32{}
	both := []*Engine{e, p1}
	for i, wave := range both {
		wantLogits[i] = m7HybridRead(t, wave.dLogits.Slice(0, 7*e.cfg.VocabSize))
		wantHidden[i] = m7HybridRead(t, wave.dNormed.Slice(0, 7*e.cfg.HiddenSize))
	}

	initial.upload(t, e)
	start := time.Now()
	decision, err := s.step(e, p1, fp8, head, slots, tokens, positions, proposal, nil)
	invariantCheck(t, err)
	got := m7CheckpointOutcome{decision.tokens, decision.positions, decision.extra, time.Since(start), want.ordinary}
	if got.accepted != want.accepted || !slices.Equal(got.tokens, want.tokens) || !slices.Equal(got.positions, want.positions) {
		t.Fatalf("device-state decision differs: accepted=%v tokens=%v positions=%v", got.accepted, got.tokens, got.positions)
	}
	for i, wave := range both {
		m7CompareCheckpointBits(t, "device-state wave logits", m7HybridRead(t, wave.dLogits.Slice(0, 7*e.cfg.VocabSize)), wantLogits[i])
		m7CompareCheckpointBits(t, "device-state wave hidden", m7HybridRead(t, wave.dNormed.Slice(0, 7*e.cfg.HiddenSize)), wantHidden[i])
	}
	m7ReadCheckpointState(t, e).require(t, "device-state mixed commit", committed)
	return got
}
