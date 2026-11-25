//go:build !tpu

package main

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
)

// fakeBatchModelKV simulates a deterministic multi-slot autoregressive model
// with per-slot KV caches (kv[slot][pos] = token). Every forward pass verifies
// that all attended positions [0..pos] exist and have no stale KV leakage.
type fakeBatchModelKV struct {
	kv      map[int]map[int]int32
	predict func(slot int, history []int32) int32
}

func newFakeBatchModelKV(predict func(slot int, history []int32) int32) *fakeBatchModelKV {
	return &fakeBatchModelKV{
		kv:      make(map[int]map[int]int32),
		predict: predict,
	}
}

func (m *fakeBatchModelKV) slotKV(slot int) map[int]int32 {
	skv := m.kv[slot]
	if skv == nil {
		skv = make(map[int]int32)
		m.kv[slot] = skv
	}
	return skv
}

// Step implements draftStepper on slot 0.
func (m *fakeBatchModelKV) Step(ctx context.Context, tokens []int32, startPos int) (int32, error) {
	rows := make([]serveRow, len(tokens))
	for i, tok := range tokens {
		rows[i] = serveRow{token: tok, slot: 0, pos: startPos + i}
	}
	out, err := m.StepBatch(ctx, rows, []int{len(rows) - 1})
	if err != nil {
		return 0, err
	}
	return out[0], nil
}

// StepBatch implements batchDraftStepper with exact causal attention across
// arbitrary multi-slot row batches (RoPEStore for all rows, then attention).
func (m *fakeBatchModelKV) StepBatch(_ context.Context, rows []serveRow, outputs []int) ([]int32, error) {
	for _, r := range rows {
		m.slotKV(r.slot)[r.pos] = r.token
	}
	if len(outputs) == 0 {
		return nil, nil
	}
	out := make([]int32, len(outputs))
	for oi, rowIdx := range outputs {
		r := rows[rowIdx]
		skv := m.slotKV(r.slot)
		hist := make([]int32, r.pos+1)
		for p := 0; p <= r.pos; p++ {
			v, ok := skv[p]
			if !ok {
				return nil, fmt.Errorf("slot %d missing KV at pos %d while attending from %d", r.slot, p, r.pos)
			}
			hist[p] = v
		}
		out[oi] = m.predict(r.slot, hist)
	}
	return out, nil
}

// runBatchedSpecSim drives B concurrent sequences through draftModelDrafter.DraftBatch
// and multi-slot target verification, verifying KV rollback invariants on every step.
func runBatchedSpecSim(
	t *testing.T,
	target *fakeBatchModelKV,
	draft *fakeBatchModelKV,
	drafter *draftModelDrafter,
	targetSlots []int,
	gens []uint64,
	prompts [][]int32,
	maxTokens int,
	isEOS func(int32) bool,
) [][]int32 {
	t.Helper()
	B := len(prompts)
	type seqState struct {
		slot      int
		gen       uint64
		prompt    []int32
		pos       int
		cur       int32
		generated []int32
		done      bool
	}
	seqs := make([]*seqState, B)
	for i := range B {
		prefillRows := make([]serveRow, len(prompts[i]))
		for j, tok := range prompts[i] {
			prefillRows[j] = serveRow{token: tok, slot: targetSlots[i], pos: j, seq: gens[i]}
		}
		out, err := target.StepBatch(context.Background(), prefillRows, []int{len(prefillRows) - 1})
		if err != nil {
			t.Fatalf("slot %d prefill: %v", targetSlots[i], err)
		}
		drafter.Ran(prefillRows, false)
		seqs[i] = &seqState{
			slot:      targetSlots[i],
			gen:       gens[i],
			prompt:    prompts[i],
			pos:       len(prompts[i]),
			cur:       out[0],
			generated: []int32{out[0]},
			done:      isEOS(out[0]) || maxTokens <= 1,
		}
		if seqs[i].done {
			drafter.Release(seqs[i].slot, seqs[i].gen)
		}
	}

	for {
		var active []*seqState
		for _, s := range seqs {
			if !s.done && len(s.generated) < maxTokens {
				active = append(active, s)
			}
		}
		if len(active) == 0 {
			break
		}

		reqs := make([]draftBatchReq, len(active))
		for i, s := range active {
			reqs[i] = draftBatchReq{
				slot:    s.slot,
				gen:     s.gen,
				current: s.cur,
				pos:     s.pos,
				maxK:    min(serveVerifyRows-1, maxTokens-len(s.generated)-1),
			}
		}
		drafts := drafter.DraftBatch(reqs)
		totalDrafted := 0
		for _, d := range drafts {
			totalDrafted += len(d)
		}
		if len(drafts) != len(active) || totalDrafted == 0 {
			// Fallback: ordinary 1-token-per-slot decode.
			rows := make([]serveRow, len(active))
			outs := make([]int, len(active))
			for i, s := range active {
				rows[i] = serveRow{token: s.cur, slot: s.slot, pos: s.pos, seq: s.gen}
				outs[i] = i
			}
			next, err := target.StepBatch(context.Background(), rows, outs)
			if err != nil {
				t.Fatalf("fallback decode: %v", err)
			}
			drafter.Ran(rows, false)
			for i, s := range active {
				s.cur = next[i]
				s.pos++
				s.generated = append(s.generated, s.cur)
				if isEOS(s.cur) || len(s.generated) >= maxTokens {
					s.done = true
					drafter.Release(s.slot, s.gen)
				}
			}
			continue
		}

		// Pack multi-slot verify rows and execute in chunks <= serveBatchVerifyRows.
		var rows []serveRow
		offsets := make([]int, len(active))
		counts := make([]int, len(active))
		for i, s := range active {
			offsets[i] = len(rows)
			n := len(drafts[i]) + 1
			counts[i] = n
			for j := range n {
				tok := s.cur
				if j > 0 {
					tok = drafts[i][j-1]
				}
				rows = append(rows, serveRow{token: tok, slot: s.slot, pos: s.pos + j, seq: s.gen})
			}
		}
		targetOut := make([]int32, len(rows))
		for _, ch := range planBatchVerifyChunks(counts, serveBatchVerifyRows) {
			rs := offsets[ch.slotStart]
			re := offsets[ch.slotEnd-1] + counts[ch.slotEnd-1]
			outs := make([]int, re-rs)
			for j := range outs {
				outs[j] = j
			}
			out, err := target.StepBatch(context.Background(), rows[rs:re], outs)
			if err != nil {
				t.Fatalf("batched target verify chunk %+v: %v", ch, err)
			}
			drafter.Ran(rows[rs:re], true)
			copy(targetOut[rs:re], out)
		}

		for i, s := range active {
			slotTarget := targetOut[offsets[i] : offsets[i]+counts[i]]
			ids, stats, done, err := finishServeDraft(nil, slotTarget, drafts[i], len(s.generated), 0, isEOS)
			if err != nil {
				t.Fatalf("slot %d finishServeDraft: %v", s.slot, err)
			}
			if len(drafts[i]) > 0 {
				drafter.Verified(s.slot, s.gen, stats.AcceptedTokens)
			}
			// Verify KV rollback invariant for continuing slots.
			if !done && len(s.generated)+len(ids) < maxTokens {
				committed := append(append([]int32(nil), s.prompt...), s.generated...)
				committed = append(committed, ids[:len(ids)-1]...)
				kvPos := drafter.DraftKVPosFor(s.slot)
				if kvPos > len(committed) {
					t.Fatalf("slot %d draftKVPos=%d > committed=%d", s.slot, kvPos, len(committed))
				}
				ds := drafter.slots[s.slot].draftSlot
				for p := 0; p < kvPos; p++ {
					if got := draft.slotKV(ds)[p]; got != committed[p] {
						t.Fatalf("slot %d (draftSlot %d) KV mismatch at pos %d: got %d, want %d", s.slot, ds, p, got, committed[p])
					}
				}
				for p := 0; p < len(committed); p++ {
					if got := target.slotKV(s.slot)[p]; got != committed[p] {
						t.Fatalf("slot %d target KV mismatch at pos %d: got %d, want %d", s.slot, p, got, committed[p])
					}
				}
			}
			s.generated = append(s.generated, ids...)
			s.pos += len(ids)
			s.cur = ids[len(ids)-1]
			if done || len(s.generated) >= maxTokens {
				s.done = true
				drafter.Release(s.slot, s.gen)
			}
		}
	}

	out := make([][]int32, B)
	for i, s := range seqs {
		out[i] = s.generated
	}
	return out
}

func TestBatchedSpecGreedyBitExactParity(t *testing.T) {
	// History-dependent hash so any single-position KV corruption alters every
	// subsequent token.
	targetPredict := func(_ int, hist []int32) int32 {
		var h uint64 = 1469598103934665603
		for _, tok := range hist {
			h ^= uint64(tok) + 0x9e3779b97f4a7c15
			h *= 1099511628211
		}
		return int32(h%1000) + 10
	}

	// Heterogeneous per-slot draft agreement within the same batch:
	// - slot%4 == 0: 100% agreement (full accept + 2-row catch-up)
	// - slot%4 == 1: 0% agreement (full rollback every step)
	// - slot%4 == 2: ~67% agreement (partial acceptance)
	// - slot%4 == 3: ~33% agreement (frequent rollback)
	heteroDraftPredict := func(slot int, hist []int32) int32 {
		tok := targetPredict(slot, hist)
		switch slot % 4 {
		case 0:
			return tok
		case 1:
			return tok + 1
		case 2:
			if tok%3 == 0 {
				return tok + 5
			}
			return tok
		default:
			if tok%3 != 0 {
				return tok + 9
			}
			return tok
		}
	}

	noEOS := func(int32) bool { return false }

	for _, B := range []int{1, 2, 4, 8} {
		for _, K := range []int{1, 2, 4, 5, 8} {
			t.Run(fmt.Sprintf("B=%d/K=%d", B, K), func(t *testing.T) {
				prompts := make([][]int32, B)
				slots := make([]int, B)
				gens := make([]uint64, B)
				want := make([][]int32, B)
				for i := range B {
					// Vary prompt lengths across slots to exercise asymmetric catch-up.
					plen := 4 + (i * 3)
					p := make([]int32, plen)
					for j := range plen {
						p[j] = int32((i+1)*37 + j*11 + 1)
					}
					prompts[i] = p
					slots[i] = i
					gens[i] = uint64(i + 1)

					ref := newFakeModelKV(func(hist []int32) int32 { return targetPredict(i, hist) })
					want[i] = runTargetOnly(t, ref, p, 48, 0, noEOS)
				}

				specTarget := newFakeBatchModelKV(targetPredict)
				specDraft := newFakeBatchModelKV(heteroDraftPredict)
				drafter := newBatchDraftModelDrafter(specDraft, specDraft, K, serveBatchedSpecMaxSlots)

				got := runBatchedSpecSim(t, specTarget, specDraft, drafter, slots, gens, prompts, 48, noEOS)
				for i := range B {
					if !slices.Equal(got[i], want[i]) {
						t.Fatalf("B=%d K=%d slot %d greedy parity mismatch:\ngot  = %v\nwant = %v", B, K, i, got[i], want[i])
					}
				}
				st := drafter.Stats()
				if st.Steps == 0 || st.Drafted == 0 {
					t.Fatalf("expected speculative steps for B=%d K=%d, got %+v", B, K, st)
				}
			})
		}
	}
}

func TestBatchedSpecEOSMidBatchAndSlotReuse(t *testing.T) {
	const eosTok int32 = 999
	// Make each prompt hit EOS at a different length based on its first token.
	targetPredict := func(_ int, hist []int32) int32 {
		eosAt := 10 + int(hist[0]%7)*3
		if len(hist) >= eosAt {
			return eosTok
		}
		var h uint64 = 0xcbf29ce484222325
		for _, tok := range hist {
			h ^= uint64(tok)
			h *= 1099511628211
		}
		return int32(h%500) + 1
	}
	draftPredict := func(_ int, hist []int32) int32 {
		tok := targetPredict(0, hist)
		if len(hist)%4 == 0 {
			return tok + 2
		}
		return tok
	}
	isEOS := func(id int32) bool { return id == eosTok }

	specTarget := newFakeBatchModelKV(targetPredict)
	specDraft := newFakeBatchModelKV(draftPredict)
	// Draft has maxSlots=8 while target uses high slot IDs (8..15 in wave 2).
	drafter := newBatchDraftModelDrafter(specDraft, specDraft, 4, serveBatchedSpecMaxSlots)

	for wave := range 2 {
		B := 8
		prompts := make([][]int32, B)
		slots := make([]int, B)
		gens := make([]uint64, B)
		want := make([][]int32, B)
		for i := range B {
			p := []int32{int32(wave*10 + i + 1), 11, 22, 33, int32(i + 5)}
			prompts[i] = p
			slots[i] = wave*8 + i // wave 0: slots 0..7, wave 1: slots 8..15
			gens[i] = uint64(wave*100 + i + 1)

			ref := newFakeModelKV(func(hist []int32) int32 { return targetPredict(0, hist) })
			want[i] = runTargetOnly(t, ref, p, 40, 0, isEOS)
		}
		got := runBatchedSpecSim(t, specTarget, specDraft, drafter, slots, gens, prompts, 40, isEOS)
		for i := range B {
			if !slices.Equal(got[i], want[i]) {
				t.Fatalf("wave %d slot %d EOS parity mismatch:\ngot  = %v\nwant = %v", wave, slots[i], got[i], want[i])
			}
		}
	}
}

func TestBatchedSpecChunkedVerifyAndWarmShapes(t *testing.T) {
	// B=8, K=8 -> 8*9 = 72 rows > 64 -> must split cleanly into 2 chunks: 7 slots (63 rows) + 1 slot (9 rows).
	counts := []int{9, 9, 9, 9, 9, 9, 9, 9}
	chunks := planBatchVerifyChunks(counts, serveBatchVerifyRows)
	if len(chunks) != 2 || chunks[0] != (batchVerifyChunk{0, 7, 63}) || chunks[1] != (batchVerifyChunk{7, 8, 9}) {
		t.Fatalf("planBatchVerifyChunks(8x9, 64) = %+v, want [{0 7 63} {7 8 9}]", chunks)
	}

	// B=8, K=4 -> 8*5 = 40 rows <= 64 -> single chunk.
	counts4 := []int{5, 5, 5, 5, 5, 5, 5, 5}
	chunks4 := planBatchVerifyChunks(counts4, serveBatchVerifyRows)
	if len(chunks4) != 1 || chunks4[0] != (batchVerifyChunk{0, 8, 40}) {
		t.Fatalf("planBatchVerifyChunks(8x5, 64) = %+v, want [{0 8 40}]", chunks4)
	}

	// Every batched verify shape must be covered by fp8DecodeWarmShapes().
	warm := make(map[serveShape]bool)
	for _, sh := range fp8DecodeWarmShapes() {
		warm[sh] = true
	}
	for _, slots := range []int{1, 2, 4, 8} {
		for _, k := range []int{1, 2, 4, 8, serveVerifyRows - 1} {
			for _, sh := range specBatchVerifyShapes(k, slots) {
				if !warm[sh] {
					t.Fatalf("fp8DecodeWarmShapes missing batched verify shape %+v (slots=%d, k=%d)", sh, slots, k)
				}
			}
		}
	}

	// Draft settings bootstrap enables unified M8/QK-norm megakernel for both BF16 and FP8.
	for _, prec := range []string{"bf16", "fp8"} {
		mgr, err := servesettings.New(servesettings.Options{
			Bootstrap: specDraftSettingsBootstrap(prec, serveBatchedSpecMaxSlots),
		})
		if err != nil {
			t.Fatalf("servesettings.New(%s): %v", prec, err)
		}
		snap := mgr.Snapshot()
		if snap.Model.WeightDType != prec {
			t.Fatalf("WeightDType = %q, want %q", snap.Model.WeightDType, prec)
		}
		if !snap.Compiler.Megakernel || !snap.Compiler.MegakernelHead {
			t.Fatalf("precision %s: expected draft Megakernel=true MegakernelHead=true, got %v/%v", prec, snap.Compiler.Megakernel, snap.Compiler.MegakernelHead)
		}
	}
}

func TestBatchedSpecConcurrentReleaseRace(t *testing.T) {
	predict := func(_ int, hist []int32) int32 {
		return int32(len(hist)%50) + 1
	}
	draft := newFakeBatchModelKV(predict)
	drafter := newBatchDraftModelDrafter(draft, draft, 4, serveBatchedSpecMaxSlots)

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := range 200 {
			drafter.Release(i%8, uint64(i+1))
		}
	}()
	for step := range 100 {
		slot := step % 8
		gen := uint64(step + 1)
		drafter.Ran([]serveRow{{token: 1, slot: slot, pos: 0, seq: gen}}, false)
		_ = drafter.DraftBatch([]draftBatchReq{{slot: slot, gen: gen, current: 2, pos: 1, maxK: 4}})
		drafter.Verified(slot, gen, 2)
		_ = drafter.Stats()
	}
	wg.Wait()
}
