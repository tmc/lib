//go:build !tpu

package main

import (
	"context"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/nn/sample"
)

func TestPrefixCacheHitMissEvictionAndRace(t *testing.T) {
	t.Run("snapshot cache LRU eviction overwrite and zero-cap", func(t *testing.T) {
		// Zero-capacity cache must never store or panic.
		zero := newPrefixCache(0, 0)
		zero.store([]int32{1, 2, 3}, &prefixSnapshot{tokens: 3, bytes: 16})
		if _, _, ok := zero.load([]int32{1, 2, 3}); ok {
			t.Fatal("zero-capacity cache unexpectedly returned a hit")
		}

		// Capacity 2: store A, B; access A (makes B LRU); store C -> B evicted, A and C remain.
		c := newPrefixCache(1024, 2)
		a := []int32{1, 2, 3, 4}
		b := []int32{5, 6, 7, 8}
		d := []int32{9, 10, 11, 12}
		c.store(a, &prefixSnapshot{tokens: 4, bytes: 64})
		c.store(b, &prefixSnapshot{tokens: 4, bytes: 64})
		if _, matched, ok := c.load(append(slices.Clone(a), 99)); !ok || matched != 4 {
			t.Fatalf("load(A+99) = (%d, %v), want (4, true)", matched, ok)
		}
		// Overwriting A at full capacity must NOT evict B.
		c.store(a, &prefixSnapshot{tokens: 4, bytes: 64})
		if got := c.metrics().Entries; got != 2 {
			t.Fatalf("entries after overwrite at capacity = %d, want 2", got)
		}
		// Storing D must evict B (LRU) and keep A.
		c.store(d, &prefixSnapshot{tokens: 4, bytes: 64})
		if _, _, ok := c.load(b); ok {
			t.Fatal("expected B to be evicted by LRU")
		}
		if _, matched, ok := c.load(a); !ok || matched != 4 {
			t.Fatalf("expected A to remain after eviction, got (%d, %v)", matched, ok)
		}
	})

	t.Run("block cache LRU pressure and concurrent race", func(t *testing.T) {
		// Pool holds 8 blocks (128 tokens). Insert 12 distinct blocks across
		// prompts to force LRU eviction under concurrent readers/writers.
		state := newServePrefixCacheState(8, 4096)
		sys := makeServePrefixTokens(64, 100) // 4 blocks
		state.storeBlocks(sys, len(sys))

		var wg sync.WaitGroup
		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				for iter := 0; iter < 40; iter++ {
					turn := makeServePrefixTokens(48, int32(1000+id*100+iter))
					prompt := append(slices.Clone(sys), turn...)
					cached, _, match := state.observePromptWithSlot(prompt, 0, true)
					if cached >= len(prompt) {
						t.Errorf("cached=%d >= len(prompt)=%d violates suffix invariant", cached, len(prompt))
					}
					if match.CachedTokens%servePrefixBlockTokens != 0 {
						t.Errorf("unaligned cached tokens: %d", match.CachedTokens)
					}
					state.storeBlocks(prompt, len(prompt))
					_ = state.prefixCacheMetrics()
					_, _, _ = state.counters()
				}
			}(g)
		}
		wg.Wait()

		pm := state.prefixCacheMetrics()
		if pm.Entries > 8 {
			t.Fatalf("entries = %d exceeds capacity 8", pm.Entries)
		}
		if pm.Hits == 0 {
			t.Fatalf("expected non-zero prefix hits under shared system prompt, got %+v", pm)
		}
	})
}

// fakePrefixStepDevice simulates slot KV memory and an L2 16-token block pool
// so greedy token outputs depend on the exact sequence of tokens written into
// each slot's KV positions [0..pos]. Any prefix corruption or misalignment
// produces a different greedy token.
type fakePrefixTransfer struct {
	slot  int
	pairs []int32
}

type fakePrefixStepDevice struct {
	mu           sync.Mutex
	snapshot     *servesettings.Snapshot
	prefixOn     bool
	state        *servePrefixCacheState
	slotKV       [][]int32 // per-slot simulated KV token history
	poolKV       [][]int32 // per-pool-slot 16-token block KV
	pendingRest  []fakePrefixTransfer
	pendingStore []fakePrefixTransfer
	steps        [][]serveRow
	reasons      []string
}

func newFakePrefixStepDevice(slots, maxSeq, poolBlocks int, prefixOn bool) *fakePrefixStepDevice {
	snapCopy := *defaultServeSettingsSnapshot()
	snap := &snapCopy
	snap.Prefill.PrefixCache = prefixOn
	slotKV := make([][]int32, slots)
	for i := range slotKV {
		slotKV[i] = make([]int32, maxSeq)
	}
	poolKV := make([][]int32, poolBlocks)
	for i := range poolKV {
		poolKV[i] = make([]int32, servePrefixBlockTokens)
	}
	return &fakePrefixStepDevice{
		snapshot: snap,
		prefixOn: prefixOn,
		state:    newServePrefixCacheState(poolBlocks, 4096),
		slotKV:   slotKV,
		poolKV:   poolKV,
	}
}

func (d *fakePrefixStepDevice) begin(context.Context, int) *servesettings.Snapshot { return d.snapshot }
func (d *fakePrefixStepDevice) label(stepLabel)                                    {}
func (d *fakePrefixStepDevice) promptRows(limit int) int                           { return limit }
func (d *fakePrefixStepDevice) prefixCache() bool                                  { return d.prefixOn }
func (d *fakePrefixStepDevice) endPrompt(*servePrompt)                             {}
func (d *fakePrefixStepDevice) timed() bool                                        { return false }
func (d *fakePrefixStepDevice) exec() (*serveStepExecStats, serveGraphWarmStats) {
	return nil, serveGraphWarmStats{}
}
func (d *fakePrefixStepDevice) noteHost(int, time.Duration, time.Duration, time.Duration) {}
func (d *fakePrefixStepDevice) logStep(*serveStepRecord)                                  {}
func (d *fakePrefixStepDevice) speculate(context.Context, []*continuousbatch.State, []continuousbatch.Result, []int, time.Time, time.Duration) bool {
	return false
}

func (d *fakePrefixStepDevice) preparePromptLocked(p *servePrompt, enabled bool) {
	p.prefixChecked = true
	if !enabled {
		p.slotMatched = 0
		return
	}
	cached, usePool, match := d.state.observePromptWithSlot(p.tokens, p.slotMatched, true)
	if cached <= 0 {
		p.slotMatched = 0
		return
	}
	if !usePool {
		p.next = cached
		return
	}
	p.slotMatched = 0
	pairs := make([]int32, 0, 2*len(match.Blocks))
	for seqBlk, poolBlk := range match.Blocks {
		pairs = append(pairs, int32(seqBlk), int32(poolBlk))
	}
	d.mu.Lock()
	d.pendingRest = append(d.pendingRest, fakePrefixTransfer{slot: p.seq.slot, pairs: pairs})
	d.mu.Unlock()
	p.next = match.SuffixStart
}

func (d *fakePrefixStepDevice) queuePrefixStores(p *servePrompt, enabled bool) {
	if !enabled {
		return
	}
	writes := d.state.storeBlocks(p.tokens, p.next)
	if len(writes) == 0 {
		return
	}
	pairs := make([]int32, 0, 2*len(writes))
	for _, w := range writes {
		pairs = append(pairs, int32(w.BlockIndex), int32(w.PoolSlot))
	}
	d.mu.Lock()
	d.pendingStore = append(d.pendingStore, fakePrefixTransfer{slot: p.seq.slot, pairs: pairs})
	d.mu.Unlock()
}

func (d *fakePrefixStepDevice) run(_ context.Context, rows []serveRow, outputs []int, _ []sample.SampleRowParams, _ *serveStepTrace) ([]int32, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.steps = append(d.steps, slices.Clone(rows))

	// 1. Flush restores (pool -> slot) BEFORE prefill rows run.
	for _, tr := range d.pendingRest {
		for i := 0; i+1 < len(tr.pairs); i += 2 {
			seqBlk, poolBlk := int(tr.pairs[i]), int(tr.pairs[i+1])
			copy(d.slotKV[tr.slot][seqBlk*servePrefixBlockTokens:(seqBlk+1)*servePrefixBlockTokens], d.poolKV[poolBlk])
		}
	}
	d.pendingRest = d.pendingRest[:0]

	// 2. Write each row's token into its slot KV position.
	for _, r := range rows {
		d.slotKV[r.slot][r.pos] = r.token
	}

	// 3. Flush stores (slot -> pool) AFTER prefill rows run.
	for _, tr := range d.pendingStore {
		for i := 0; i+1 < len(tr.pairs); i += 2 {
			seqBlk, poolBlk := int(tr.pairs[i]), int(tr.pairs[i+1])
			copy(d.poolKV[poolBlk], d.slotKV[tr.slot][seqBlk*servePrefixBlockTokens:(seqBlk+1)*servePrefixBlockTokens])
		}
	}
	d.pendingStore = d.pendingStore[:0]

	// 4. Compute deterministic greedy next token from full KV prefix [0..pos].
	next := make([]int32, len(outputs))
	for i, o := range outputs {
		r := rows[o]
		h := cudakv.HashTokenBlock(uint64(r.pos+1), d.slotKV[r.slot][:r.pos+1])
		next[i] = int32(h%32000) + 1
	}
	return next, nil
}

func TestPrefixCacheGreedyParity(t *testing.T) {
	const (
		sysLen  = 256 // 16 blocks
		turnLen = 40
		genToks = 6
		maxSeq  = 512
	)
	sys := makeServePrefixTokens(sysLen, 100)
	prompts := make([][]int32, 8)
	for i := range prompts {
		prompts[i] = append(slices.Clone(sys), makeServePrefixTokens(turnLen, int32(5000+i*200))...)
	}

	runMode := func(prefixOn bool, chunk int, poolBlocks int) ([][]int32, uint64) {
		dev := newFakePrefixStepDevice(4, maxSeq, poolBlocks, prefixOn)
		l := &serveLoop{
			maxSeqLen:    maxSeq,
			prefillChunk: chunk,
			eos:          func(int32) bool { return false },
			promptTokens: func(st *continuousbatch.State) ([]int32, error) { return slices.Clone(st.PromptTokenIDs), nil },
		}
		l.initLoop(dev, 4)
		defer l.stop()

		out := make([][]int32, len(prompts))
		for i, p := range prompts {
			st := &continuousbatch.State{ID: "req", PromptTokenIDs: p}
			tok, err := l.Prefill(context.Background(), st)
			if err != nil {
				t.Fatalf("prefill[%d] (prefix=%v chunk=%d): %v", i, prefixOn, chunk, err)
			}
			seq := []int32{tok.ID}
			st.Current = tok.ID
			for g := 1; g < genToks; g++ {
				res := l.DecodeBatch(context.Background(), []*continuousbatch.State{st})
				if res[0].Err != nil {
					t.Fatalf("decode[%d][%d]: %v", i, g, res[0].Err)
				}
				st.Current = res[0].Token.ID
				st.Position++
				seq = append(seq, res[0].Token.ID)
			}
			l.Release(st)
			out[i] = seq
		}
		hits, _, _ := dev.state.counters()
		return out, hits
	}

	uncached, _ := runMode(false, 0, 64)
	cachedFull, hitsFull := runMode(true, 0, 64)
	cachedChunked, hitsChunked := runMode(true, 64, 64)
	cachedPressure, hitsPressure := runMode(true, 64, 20) // tighter than total distinct blocks across 8 turns

	if hitsFull == 0 || hitsChunked == 0 || hitsPressure == 0 {
		t.Fatalf("expected non-zero prefix hits: full=%d chunked=%d pressure=%d", hitsFull, hitsChunked, hitsPressure)
	}
	for i := range prompts {
		if !slices.Equal(uncached[i], cachedFull[i]) {
			t.Errorf("turn %d cached parity mismatch: got %v, want %v", i, cachedFull[i], uncached[i])
		}
		if !slices.Equal(uncached[i], cachedChunked[i]) {
			t.Errorf("turn %d cached+chunked parity mismatch: got %v, want %v", i, cachedChunked[i], uncached[i])
		}
		if !slices.Equal(uncached[i], cachedPressure[i]) {
			t.Errorf("turn %d cached+pressure parity mismatch: got %v, want %v", i, cachedPressure[i], uncached[i])
		}
	}
}

func TestChunkedPrefillScheduling(t *testing.T) {
	t.Run("applyPrefillChunkLimit table", func(t *testing.T) {
		tests := []struct {
			name       string
			limit      int
			reason     string
			chunk      int
			decodeRows int
			wantLimit  int
			wantReason string
		}{
			{"default 0 preserves admission", 2048, "capacity", 0, 0, 2048, "capacity"},
			{"caps prefill-only burst", 2048, "capacity", 512, 0, 512, "prefill_chunk"},
			{"caps mixed step", 500, "capacity", 128, 4, 128, "prefill_chunk"},
			{"does not raise smaller limit", 64, "step_budget", 512, 4, 64, "step_budget"},
			{"appends chunk tag to non-capacity reason", 500, "step_budget", 128, 4, 128, "step_budget:chunk"},
			{"zero limit unchanged", 0, "capacity", 512, 4, 0, "capacity"},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				gotL, gotR := applyPrefillChunkLimit(tc.limit, tc.reason, tc.chunk, tc.decodeRows)
				if gotL != tc.wantLimit || gotR != tc.wantReason {
					t.Errorf("applyPrefillChunkLimit(%d, %q, %d, %d) = (%d, %q), want (%d, %q)",
						tc.limit, tc.reason, tc.chunk, tc.decodeRows, gotL, gotR, tc.wantLimit, tc.wantReason)
				}
			})
		}
	})

	t.Run("interleaves long prefill chunks with active decode slots", func(t *testing.T) {
		dev := newFakeStepDevice()
		l := newFakeServeLoop(t, 4, dev)
		l.maxSeqLen = 512
		l.prefillChunk = 64

		// First prefill a short sequence so it is actively decoding.
		active := &continuousbatch.State{ID: "decode-1", PromptTokenIDs: promptOf(10, 4)}
		tok, err := l.Prefill(context.Background(), active)
		if err != nil {
			t.Fatalf("active prefill: %v", err)
		}
		active.Current = tok.ID

		// Enqueue a 200-token prompt while active is decoding.
		longState := &continuousbatch.State{ID: "long-prefill", PromptTokenIDs: promptOf(1000, 200)}
		longCh := make(chan continuousbatch.Result, 1)
		l.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: longState}}, func(_ int, r continuousbatch.Result) {
			longCh <- r
		})

		// Drive 4 decode steps: 64 + 64 + 64 + 8 = 200 prompt rows, interleaved
		// with active's decode row in EVERY step.
		for step := 0; step < 4; step++ {
			res := l.DecodeBatch(context.Background(), []*continuousbatch.State{active})
			if res[0].Err != nil {
				t.Fatalf("decode step %d: %v", step, res[0].Err)
			}
			active.Current = res[0].Token.ID
			active.Position++
		}
		r := waitResult(t, longCh, "long-prefill")
		if r.Err != nil || r.Token.ID != 1200 {
			t.Fatalf("long-prefill result = %+v, want token 1200", r)
		}

		steps := dev.stepRows()
		// steps[0] is active's initial 4-token prefill; steps[1..4] are the 4 mixed steps.
		if len(steps) != 5 {
			t.Fatalf("len(steps) = %d, want 5", len(steps))
		}
		wantPromptChunks := []int{64, 64, 64, 8}
		for i, wantPrompt := range wantPromptChunks {
			s := steps[i+1]
			decodeCnt, promptCnt := 0, 0
			for _, row := range s {
				if row.prompt {
					promptCnt++
				} else {
					decodeCnt++
				}
			}
			if decodeCnt != 1 || promptCnt != wantPrompt {
				t.Errorf("mixed step %d: decode=%d prompt=%d, want decode=1 prompt=%d", i, decodeCnt, promptCnt, wantPrompt)
			}
		}
	})
}
