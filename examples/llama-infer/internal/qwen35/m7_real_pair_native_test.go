//go:build linux && !tpu

package qwen35

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestM7RealDraftPairedCheckpoint(t *testing.T) {
	testM7RealDraftPairedCheckpoint(t, os.Getenv("QWEN35_M7_REAL_PAIR_CHECKPOINT"), false)
}

func TestM7RealDraftDeviceState(t *testing.T) {
	testM7RealDraftPairedCheckpoint(t, os.Getenv("QWEN35_M7_DEVICE_STATE_CHECKPOINT"), true)
}

func testM7RealDraftPairedCheckpoint(t *testing.T, model string, deviceState bool) {
	t.Helper()
	if model == "" {
		t.Skip("set the matching M7 checkpoint variable inside the GPU lease")
	}
	const batch, rounds = 7, 8
	ctx := context.Background()
	f := newM7DraftFixture(t, model)
	e, draft := f.target, f.draft
	dev, stream, cfg := e.dev, e.stream, e.cfg
	h, kv, seq := cfg.HiddenSize, cfg.NumKeyValueHeads*cfg.HeadDim, e.opts.MaxSeqLen

	code, err := nvrtc.Compile(KernelSourceCUDA+m7DualFP8ProbeCUDA+m7DualBF16HeadProbeCUDA,
		nvrtc.WithName("qwen35_m7_real_pair.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	fp8, err := mod.Function("qwen35_m7_dual_fp8_probe")
	invariantCheck(t, err)
	head, err := mod.Function("qwen35_m7_dual_bf16_head_probe")
	invariantCheck(t, err)
	p1 := &Engine{dev: dev, stream: stream, cfg: cfg, opts: e.opts, weights: e.weights, k: e.k,
		dConvState: e.dConvState, dSSMState: e.dSSMState, dKCache: e.dKCache, dVCache: e.dVCache,
		convSlotStride: e.convSlotStride, ssmSlotBytes: e.ssmSlotBytes}
	scratch := m7CheckpointScratch(t, p1, e)
	t.Logf("target pair extra scratch=%d bytes", scratch)
	for _, dst := range []*Engine{e, p1} {
		invariantCheck(t, dst.dSlotIDs.Slice(0, batch).CopyFromHost(f.slots))
	}
	var saved *m7DevicePairState
	if deviceState {
		saved = newM7DevicePairState(t, e)
		t.Logf("device-state save bank=%d bytes", saved.bytes())
	}
	positions := make([]int32, batch)
	for row, n := range f.lengths {
		positions[row] = int32(n)
	}
	var ready packedDraftPositions
	if !ready.seed(f.slots, positions) {
		t.Fatal("failed to bind the rebuilt draft sequence positions")
	}
	tokens := f.tokens
	type sample struct{ draft, pair, commit, ordinary time.Duration }
	stats := make([]sample, 0, rounds)
	var hits [batch]int
	mixed := 0
	cache := [2]cuda.Slice[uint16]{draft.dKCache, draft.dVCache}
	snapshot := func() [2][]uint16 {
		return [2][]uint16{m7HybridRead(t, cache[0]), m7HybridRead(t, cache[1])}
	}
	checkWrites := func(before [2][]uint16, positions []int32, mask [batch]bool) {
		t.Helper()
		after := snapshot()
		for j := range cache {
			for row, keep := range mask {
				if !keep {
					continue
				}
				lo := (int(f.slots[row])*seq + int(positions[row])) * kv
				hi := lo + kv
				if slices.Equal(before[j][lo:hi], after[j][lo:hi]) {
					t.Fatalf("slot %d position %d: draft buffer %d did not append", f.slots[row], positions[row], j)
				}
				copy(before[j][lo:hi], after[j][lo:hi])
			}
			if !slices.Equal(before[j], after[j]) {
				t.Fatalf("draft buffer %d changed outside committed positions", j)
			}
		}
	}
	for round := range rounds {
		if !ready.ready(f.slots, positions) {
			t.Fatal("stale draft positions before pair")
		}
		draftPos := make([]int32, batch)
		for row, pos := range positions {
			draftPos[row] = pos - 1
		}
		beforeDraft := snapshot()
		start := time.Now()
		f.advance(tokens, draftPos, true)
		invariantCheck(t, stream.Synchronize(ctx))
		proposal := m7HybridRead(t, draft.dOutTokens.Slice(0, batch))
		draftTime := time.Since(start)
		checkWrites(beforeDraft, draftPos, [batch]bool{true, true, true, true, true, true, true})

		var out m7CheckpointOutcome
		if saved == nil {
			out = runM7CheckpointPair(t, e, p1, fp8, head, f.slots, tokens, positions, proposal)
		} else {
			out = runM7CheckedDevicePair(t, e, p1, fp8, head, saved, f.slots, tokens, positions, proposal)
		}
		accepted := 0
		beforeCommit := snapshot()
		for row, slot := range f.slots {
			i := (int(slot)*seq + int(positions[row])) * kv
			for _, v := range beforeCommit {
				if slices.ContainsFunc(v[i:i+kv], func(x uint16) bool { return x != 0 }) {
					t.Fatalf("round %d slot %d draft already wrote the tentative KV row", round, slot)
				}
			}
		}
		storePos := make([]int32, batch)
		start = time.Now()
		for row := range batch {
			a, b := row*h, (row+1)*h
			invariantCheck(t, f.previous.Slice(a, b).CopyDeviceToDeviceAsync(e.dNormed.Slice(a, b), stream))
			storePos[row] = int32(seq - 1)
			if out.accepted[row] {
				accepted++
				hits[row]++
				storePos[row] = positions[row]
			}
		}
		if accepted != 0 {
			f.advance(proposal, storePos, false)
		}
		for row, slot := range f.slots {
			if out.accepted[row] {
				a, b := row*h, (row+1)*h
				invariantCheck(t, f.previous.Slice(a, b).CopyDeviceToDeviceAsync(p1.dNormed.Slice(a, b), stream))
			} else if accepted != 0 {
				// Keep the packed width for the accepted append without
				// changing a rejected slot's real history.
				last := (int(slot)*seq + seq - 1) * kv
				invariantCheck(t, draft.dKCache.Slice(last, last+kv).MemsetAsync(0, stream))
				invariantCheck(t, draft.dVCache.Slice(last, last+kv).MemsetAsync(0, stream))
			}
		}
		f.remember()
		invariantCheck(t, stream.Synchronize(ctx))
		commitTime := time.Since(start)
		checkWrites(beforeCommit, positions, out.accepted)
		if accepted > 0 && accepted < batch {
			mixed++
		}
		if !ready.advance(f.slots, positions, out.accepted) || !ready.ready(f.slots, out.positions) {
			t.Fatal("mixed commit left draft and target positions misaligned")
		}
		tokens, positions = out.tokens, out.positions
		stats = append(stats, sample{draftTime, out.attempt, commitTime, out.ordinary})
		t.Logf("round=%d accepted=%v next-pos=%v draft=%s checked-pair=%s draft-commit=%s ordinary=%s",
			round, out.accepted, positions, draftTime, out.attempt, commitTime, out.ordinary)
	}
	if mixed < 2 {
		t.Fatalf("fixture needs repeated actual mixed acceptance, got %d mixed attempts", mixed)
	}
	var attempt, ordinary []time.Duration
	total := 0
	for _, x := range hits {
		total += x
	}
	for _, x := range stats[1:] {
		attempt = append(attempt, x.draft+x.pair+x.commit)
		ordinary = append(ordinary, x.ordinary)
	}
	slices.Sort(attempt)
	slices.Sort(ordinary)
	t.Logf("real M7 attempts=%d accepted=%d rejected=%d mixed-rounds=%d per-slot=%v warm diagnostic-attempt=%s ordinary=%s device-state=%t",
		rounds*batch, total, rounds*batch-total, mixed, hits, attempt[len(attempt)/2], ordinary[len(ordinary)/2], deviceState)
}
