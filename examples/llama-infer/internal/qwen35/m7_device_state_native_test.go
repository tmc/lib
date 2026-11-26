//go:build linux && !tpu

package qwen35

import (
	"context"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// m7DevicePairState holds first-wave state and the KV rows at the tentative
// offsets. Both logical waves use the same live target state.
type m7DevicePairState struct {
	conv cuda.Slice[float32]
	ssm  cuda.Slice[byte]
	k, v cuda.Slice[uint16]
}

func newM7DevicePairState(t *testing.T, e *Engine) *m7DevicePairState {
	t.Helper()
	kv := e.cfg.NumKeyValueHeads * e.cfg.HeadDim
	n := e.opts.MaxBatch * e.cfg.NumFullAttnLayers() * kv
	return &m7DevicePairState{
		conv: invariantAllocation[float32](t, e.dev, e.dConvState.Len()),
		ssm:  invariantAllocation[byte](t, e.dev, e.dSSMState.Len()),
		k:    invariantAllocation[uint16](t, e.dev, n),
		v:    invariantAllocation[uint16](t, e.dev, n),
	}
}

func (s *m7DevicePairState) bytes() int {
	return int(s.conv.SizeBytes() + s.ssm.SizeBytes() + s.k.SizeBytes() + s.v.SizeBytes())
}

func (s *m7DevicePairState) run(t *testing.T, e, p1 *Engine, fp8, head *cuda.Kernel, slots, tokens, positions, proposal []int32) m7CheckpointOutcome {
	t.Helper()
	const batch = 7
	stream := e.stream
	nLin, nFull := e.cfg.NumLinearAttnLayers(), e.cfg.NumFullAttnLayers()
	kv, seq := e.cfg.NumKeyValueHeads*e.cfg.HeadDim, e.opts.MaxSeqLen
	tentative := make([]int32, batch)
	for row, pos := range positions {
		tentative[row] = pos + 1
	}
	copyKV := func(layer, slot int, pos int32, restore bool) {
		row := (slot*nFull + layer) * kv
		at := (row/kv*seq + int(pos)) * kv
		for _, buffers := range [][2]cuda.Slice[uint16]{{s.k, e.dKCache}, {s.v, e.dVCache}} {
			saved, live := buffers[0].Slice(row, row+kv), buffers[1].Slice(at, at+kv)
			if restore {
				invariantCheck(t, live.CopyDeviceToDeviceAsync(saved, stream))
			} else {
				invariantCheck(t, saved.CopyDeviceToDeviceAsync(live, stream))
			}
		}
	}
	start := time.Now()
	pairedM7Hybrid(t, e, p1, fp8, head, tokens, proposal, positions, tentative,
		func(layer int) {
			cw, sw := e.convSlotStride/nLin, e.ssmSlotBytes/nLin
			for _, id := range slots {
				at := int(id)*nLin + layer
				a, b := at*cw, at*sw
				invariantCheck(t, s.conv.Slice(a, a+cw).CopyDeviceToDeviceAsync(e.dConvState.Slice(a, a+cw), stream))
				invariantCheck(t, s.ssm.Slice(b, b+sw).CopyDeviceToDeviceAsync(e.dSSMState.Slice(b, b+sw), stream))
			}
		},
		func(layer int) {
			for row, id := range slots {
				copyKV(layer, int(id), tentative[row], false)
			}
		},
	)
	first := m7HybridRead(t, e.dOutTokens.Slice(0, batch))
	second := m7HybridRead(t, p1.dOutTokens.Slice(0, batch))
	out := m7CheckpointOutcome{tokens: first, positions: tentative}
	for row, id := range slots {
		if first[row] == proposal[row] {
			out.accepted[row] = true
			out.tokens[row] = second[row]
			out.positions[row]++
			continue
		}
		slot := int(id)
		lo, hi := slot*e.convSlotStride, (slot+1)*e.convSlotStride
		invariantCheck(t, e.dConvState.Slice(lo, hi).CopyDeviceToDeviceAsync(s.conv.Slice(lo, hi), stream))
		lo, hi = slot*e.ssmSlotBytes, (slot+1)*e.ssmSlotBytes
		invariantCheck(t, e.dSSMState.Slice(lo, hi).CopyDeviceToDeviceAsync(s.ssm.Slice(lo, hi), stream))
		for layer := 0; layer < nFull; layer++ {
			copyKV(layer, slot, tentative[row], true)
		}
	}
	invariantCheck(t, stream.Synchronize(context.Background()))
	out.attempt = time.Since(start)
	return out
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
	got := s.run(t, e, p1, fp8, head, slots, tokens, positions, proposal)
	got.ordinary = want.ordinary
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
