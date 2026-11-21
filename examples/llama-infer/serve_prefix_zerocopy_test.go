//go:build !tpu

package main

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

func TestZeroCopyPrefixC8ConcurrentRefcounting(t *testing.T) {
	const (
		numSlots      = 8
		maxSeqLen     = 4096
		prefixBlocks  = 128 // 2048 tokens
		prefixTokens  = prefixBlocks * servePrefixBlockTokens
		bytesPerBlock = int64(2 * 32 * 16 * 1024 * 2) // Llama-3-8B BF16 per 16-token block
	)

	state := newServePrefixCacheState(servePrefixPoolBlocks, bytesPerBlock)
	bt := newServeZeroCopyBlockTable(numSlots, maxSeqLen, servePrefixBlockTokens, bytesPerBlock)

	prefix := makeServePrefixTokens(prefixTokens, 100)
	writes := state.storeBlocks(prefix, len(prefix))
	if len(writes) != prefixBlocks {
		t.Fatalf("storeBlocks wrote %d blocks, want %d", len(writes), prefixBlocks)
	}

	// Simulate C=8 concurrent slots hitting the same 2048-token prefix.
	var wg sync.WaitGroup
	for slot := 0; slot < numSlots; slot++ {
		wg.Add(1)
		go func(slot int) {
			defer wg.Done()
			prompt := append(append([]int32(nil), prefix...), makeServePrefixTokens(32, int32(5000+slot*100))...)
			cached, usePool, match := state.observePromptZeroCopyWithSlot(prompt, 0, true)
			if !usePool || cached != prefixTokens || len(match.Blocks) != prefixBlocks {
				t.Errorf("slot %d: observePromptZeroCopyWithSlot = (cached=%d, usePool=%v, blocks=%d), want (%d, true, %d)",
					slot, cached, usePool, len(match.Blocks), prefixTokens, prefixBlocks)
				return
			}
			shared, avoided, prev := bt.mapPrefix(slot, match.Blocks, nil)
			if len(prev) != 0 {
				t.Errorf("slot %d: unexpected prev pinned %v", slot, prev)
			}
			if shared != prefixBlocks || avoided != int64(prefixBlocks)*bytesPerBlock {
				t.Errorf("slot %d: mapPrefix = (%d, %d), want (%d, %d)",
					slot, shared, avoided, prefixBlocks, int64(prefixBlocks)*bytesPerBlock)
			}
			state.recordZeroCopyHit(shared, avoided)
		}(slot)
	}
	wg.Wait()

	if got := bt.activeMappings(); got != numSlots*prefixBlocks {
		t.Fatalf("activeMappings = %d, want %d", got, numSlots*prefixBlocks)
	}
	if got := state.cache.PinnedSlots(); got != prefixBlocks {
		t.Fatalf("PinnedSlots = %d, want %d", got, prefixBlocks)
	}
	for b := 0; b < prefixBlocks; b++ {
		if refs := state.cache.ActiveRefs(b); refs != numSlots {
			t.Fatalf("pool block %d ActiveRefs = %d, want %d", b, refs, numSlots)
		}
	}

	zcBlocks, zcBytes := state.zeroCopyCounters()
	wantBlocks := uint64(numSlots * prefixBlocks)
	wantBytes := wantBlocks * uint64(bytesPerBlock)
	if zcBlocks != wantBlocks || zcBytes != wantBytes {
		t.Fatalf("zeroCopyCounters = (%d, %d), want (%d, %d)", zcBlocks, zcBytes, wantBlocks, wantBytes)
	}

	// Verify snapshotIfDirty copies all 8 slots' block tables and clears dirty.
	snap := make([]int32, bt.tableLen())
	if !bt.snapshotIfDirty(snap) {
		t.Fatal("snapshotIfDirty = false, want true after mapping")
	}
	if bt.snapshotIfDirty(snap) {
		t.Fatal("second snapshotIfDirty = true, want false when clean")
	}
	for slot := 0; slot < numSlots; slot++ {
		for b := 0; b < prefixBlocks; b++ {
			if got := snap[slot*bt.maxBlocksPerSeq+b]; got != int32(b) {
				t.Fatalf("snap[slot=%d][blk=%d] = %d, want %d", slot, b, got, b)
			}
		}
		if got := snap[slot*bt.maxBlocksPerSeq+prefixBlocks]; got != -1 {
			t.Fatalf("snap[slot=%d][suffix blk %d] = %d, want -1", slot, prefixBlocks, got)
		}
	}

	// Concurrently release all 8 slots under -race.
	for slot := 0; slot < numSlots; slot++ {
		wg.Add(1)
		go func(slot int) {
			defer wg.Done()
			released := bt.releaseSlot(slot)
			if len(released) != prefixBlocks {
				t.Errorf("slot %d: releaseSlot returned %d blocks, want %d", slot, len(released), prefixBlocks)
			}
			state.unpinBlocks(released)
		}(slot)
	}
	wg.Wait()

	if got := bt.activeMappings(); got != 0 {
		t.Fatalf("after release: activeMappings = %d, want 0", got)
	}
	if got := state.cache.PinnedSlots(); got != 0 {
		t.Fatalf("after release: PinnedSlots = %d, want 0", got)
	}
	// Cached entries must remain resident in LRU cache for future turns.
	if got := state.cache.Entries(); got != prefixBlocks {
		t.Fatalf("after release: cache Entries = %d, want %d", got, prefixBlocks)
	}
}

func TestZeroCopyPrefixCopyOnWritePartialBlock(t *testing.T) {
	const (
		numSlots      = 2
		maxSeqLen     = 512
		prefixBlocks  = 8
		bytesPerBlock = int64(4096)
	)
	state := newServePrefixCacheState(32, bytesPerBlock)
	bt := newServeZeroCopyBlockTable(numSlots, maxSeqLen, servePrefixBlockTokens, bytesPerBlock)

	prefix := makeServePrefixTokens(prefixBlocks*servePrefixBlockTokens, 200)
	state.storeBlocks(prefix, len(prefix))

	for slot := 0; slot < numSlots; slot++ {
		prompt := append(append([]int32(nil), prefix...), makeServePrefixTokens(16, int32(4000+slot*50))...)
		_, usePool, match := state.observePromptZeroCopyWithSlot(prompt, 0, true)
		if !usePool || len(match.Blocks) != prefixBlocks {
			t.Fatalf("slot %d: unexpected match %+v", slot, match)
		}
		bt.mapPrefix(slot, match.Blocks, nil)
	}
	if got := state.cache.ActiveRefs(prefixBlocks - 1); got != 2 {
		t.Fatalf("tail block ActiveRefs = %d, want 2", got)
	}

	// Copy-on-write trailing block for slot 1 only.
	oldBlk, cow := bt.copyOnWritePartialBlock(1, prefixBlocks-1)
	if !cow || oldBlk != prefixBlocks-1 {
		t.Fatalf("copyOnWritePartialBlock = (%d, %v), want (%d, true)", oldBlk, cow, prefixBlocks-1)
	}
	state.unpinBlocks([]int{oldBlk})

	if bt.isMapped(1, prefixBlocks-1) {
		t.Fatal("slot 1 trailing block still mapped after COW")
	}
	if got := bt.blockAt(1, prefixBlocks-1); got != -1 {
		t.Fatalf("slot 1 trailing block = %d, want -1 (private writable)", got)
	}
	if !bt.isMapped(0, prefixBlocks-1) {
		t.Fatal("slot 0 trailing block was disturbed by slot 1 COW")
	}
	if got := state.cache.ActiveRefs(prefixBlocks - 1); got != 1 {
		t.Fatalf("tail block ActiveRefs after slot 1 COW = %d, want 1", got)
	}

	// Second COW on same block is a clean no-op.
	if _, cow2 := bt.copyOnWritePartialBlock(1, prefixBlocks-1); cow2 {
		t.Fatal("repeated copyOnWritePartialBlock returned true, want false")
	}

	// Release both slots and verify zero leaks.
	state.unpinBlocks(bt.releaseSlot(0))
	state.unpinBlocks(bt.releaseSlot(1))
	if bt.activeMappings() != 0 || state.cache.PinnedSlots() != 0 {
		t.Fatalf("leaked refs after release: activeMappings=%d PinnedSlots=%d", bt.activeMappings(), state.cache.PinnedSlots())
	}
}

func TestZeroCopyPrefixLRUEvictionWithActiveRefs(t *testing.T) {
	const (
		capacity      = 12
		bytesPerBlock = int64(4096)
	)
	state := newServePrefixCacheState(capacity, bytesPerBlock)
	bt := newServeZeroCopyBlockTable(4, 512, servePrefixBlockTokens, bytesPerBlock)

	prefixA := makeServePrefixTokens(8*servePrefixBlockTokens, 100) // 8 blocks
	prefixB := makeServePrefixTokens(8*servePrefixBlockTokens, 900) // 8 blocks

	writesA := state.storeBlocks(prefixA, len(prefixA))
	if len(writesA) != 8 {
		t.Fatalf("storeBlocks(A) = %d, want 8", len(writesA))
	}

	// Pin prefixA on two active slots.
	for slot := 0; slot < 2; slot++ {
		prompt := append(append([]int32(nil), prefixA...), makeServePrefixTokens(16, int32(3000+slot))...)
		_, usePool, match := state.observePromptZeroCopyWithSlot(prompt, 0, true)
		if !usePool || len(match.Blocks) != 8 {
			t.Fatalf("slot %d: expected 8-block hit on prefixA, got %+v", slot, match)
		}
		bt.mapPrefix(slot, match.Blocks, nil)
	}

	// Store prefixB while prefixA is pinned: only 4 unpinned slots (8..11) exist.
	writesB := state.storeBlocks(prefixB, len(prefixB))
	if len(writesB) != 4 {
		t.Fatalf("storeBlocks(B) while A pinned = %d writes, want 4", len(writesB))
	}
	for _, w := range writesB {
		if w.PoolSlot < 8 {
			t.Fatalf("storeBlocks(B) evicted pinned pool slot %d belonging to active prefixA", w.PoolSlot)
		}
	}

	// Release slot 0: slot 1 still pins prefixA (ActiveRefs == 1), so eviction must still spare A.
	state.unpinBlocks(bt.releaseSlot(0))
	prefixC := makeServePrefixTokens(8*servePrefixBlockTokens, 1700)
	writesC := state.storeBlocks(prefixC, len(prefixC))
	for _, w := range writesC {
		if w.PoolSlot < 8 {
			t.Fatalf("storeBlocks(C) evicted pool slot %d while slot 1 still holds ref", w.PoolSlot)
		}
	}

	// Release slot 1: prefixA is now unpinned (ActiveRefs == 0) and evictable by LRU.
	state.unpinBlocks(bt.releaseSlot(1))
	if state.cache.PinnedSlots() != 0 {
		t.Fatalf("PinnedSlots after all releases = %d, want 0", state.cache.PinnedSlots())
	}
	writesBFull := state.storeBlocks(prefixB, len(prefixB))
	if len(writesBFull) != 8 {
		t.Fatalf("storeBlocks(B) after unpinning A = %d writes, want 8", len(writesBFull))
	}
	// Verify prefixB now matches all 8 blocks cleanly.
	promptB := append(append([]int32(nil), prefixB...), makeServePrefixTokens(16, 8000)...)
	_, usePool, matchB := state.observePromptZeroCopyWithSlot(promptB, 0, true)
	if !usePool || len(matchB.Blocks) != 8 {
		t.Fatalf("match(B) after LRU eviction = (usePool=%v, blocks=%d), want (true, 8)", usePool, len(matchB.Blocks))
	}
	state.unpinBlocks(matchB.Blocks)
	if state.cache.PinnedSlots() != 0 {
		t.Fatalf("PinnedSlots after cleanup = %d, want 0", state.cache.PinnedSlots())
	}
}

// zeroCopySimDevice is a deterministic host-side stepDevice that simulates
// kCache/vCache + shared read-only kPool/vPool addressed through
// serveZeroCopyBlockTable, with ZERO pool->slot copies on prefix hits.
type zeroCopySimDevice struct {
	mu           sync.Mutex
	prefixOn     bool
	state        *servePrefixCacheState
	bt           *serveZeroCopyBlockTable
	slotKV       *serveSlotKV
	slots        int
	maxSeq       int
	kCache       [][]uint64 // [slot][pos]
	kPool        [][]uint64 // [poolBlk][posInBlk]
	poolToSlotCp int        // must stay 0 in zero-copy mode
	pendingStore []struct {
		slot    int
		seqBlk  int
		poolBlk int
	}
	failNext bool
	snapshot *servesettings.Snapshot
}

func newZeroCopySimDevice(t *testing.T, slots, maxSeq, poolCap int, prefixOn bool) *zeroCopySimDevice {
	t.Helper()
	mgr, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.slots":        slots,
		"serve.max_active":   slots,
		"serve.prefix_cache": prefixOn,
	}})
	if err != nil {
		t.Fatalf("servesettings.New: %v", err)
	}
	kCache := make([][]uint64, slots)
	for i := range kCache {
		kCache[i] = make([]uint64, maxSeq)
	}
	kPool := make([][]uint64, poolCap)
	for i := range kPool {
		kPool[i] = make([]uint64, servePrefixBlockTokens)
	}
	const bytesPerBlock = int64(2 * 32 * 16 * 1024 * 2)
	return &zeroCopySimDevice{
		prefixOn: prefixOn,
		state:    newServePrefixCacheState(poolCap, bytesPerBlock),
		bt:       newServeZeroCopyBlockTable(slots, maxSeq, servePrefixBlockTokens, bytesPerBlock),
		slotKV:   newServeSlotKV(slots),
		slots:    slots,
		maxSeq:   maxSeq,
		kCache:   kCache,
		kPool:    kPool,
		snapshot: mgr.Snapshot(),
	}
}

func (d *zeroCopySimDevice) begin(context.Context, int) *servesettings.Snapshot { return d.snapshot }
func (d *zeroCopySimDevice) label(stepLabel)                                    {}
func (d *zeroCopySimDevice) promptRows(limit int) int                           { return limit }
func (d *zeroCopySimDevice) prefixCache() bool                                  { return d.prefixOn }
func (d *zeroCopySimDevice) endPrompt(*servePrompt)                             {}
func (d *zeroCopySimDevice) timed() bool                                        { return false }
func (d *zeroCopySimDevice) exec() (*serveStepExecStats, serveGraphWarmStats) {
	return nil, serveGraphWarmStats{}
}
func (d *zeroCopySimDevice) noteHost(int, time.Duration, time.Duration, time.Duration) {}
func (d *zeroCopySimDevice) logStep(*serveStepRecord)                                  {}
func (d *zeroCopySimDevice) speculate(context.Context, []*continuousbatch.State, []continuousbatch.Result, []int, time.Time, time.Duration) bool {
	return false
}

func (d *zeroCopySimDevice) releaseSlot(slot int) {
	if released := d.bt.releaseSlot(slot); len(released) > 0 {
		d.state.unpinBlocks(released)
	}
}

func (d *zeroCopySimDevice) preparePromptLocked(p *servePrompt, enabled bool) {
	p.prefixChecked = true
	p.usedZeroCopyPrefix = false
	if stale := d.bt.releaseSlot(p.seq.slot); len(stale) > 0 {
		d.state.unpinBlocks(stale)
	}
	if !enabled {
		p.slotMatched = 0
		return
	}
	// Force L2 zero-copy path (slotCached = 0) to exercise shared prefix pages.
	cached, usePool, match := d.state.observePromptZeroCopyWithSlot(p.tokens, 0, true)
	if cached <= 0 || !usePool {
		p.slotMatched = 0
		return
	}
	p.slotMatched = 0
	p.usedZeroCopyPrefix = true
	shared, avoided, prev := d.bt.mapPrefix(p.seq.slot, match.Blocks, nil)
	if len(prev) > 0 {
		d.state.unpinBlocks(prev)
	}
	d.state.recordZeroCopyHit(shared, avoided)
	p.next = match.SuffixStart
}

func (d *zeroCopySimDevice) queuePrefixStores(p *servePrompt, enabled bool) {
	if !enabled {
		return
	}
	writes := d.state.storeBlocks(p.tokens, p.next)
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, w := range writes {
		if d.bt.isMapped(p.seq.slot, w.BlockIndex) {
			continue
		}
		d.pendingStore = append(d.pendingStore, struct {
			slot    int
			seqBlk  int
			poolBlk int
		}{slot: p.seq.slot, seqBlk: w.BlockIndex, poolBlk: w.PoolSlot})
	}
}

func simTokenKV(tok int32, pos int) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	binary.LittleEndian.PutUint32(buf[0:4], uint32(tok))
	binary.LittleEndian.PutUint32(buf[4:8], uint32(pos))
	_, _ = h.Write(buf[:])
	return h.Sum64()
}

func (d *zeroCopySimDevice) run(_ context.Context, rows []serveRow, outputs []int, _ []cudasample.SampleRowParams, _ *serveStepTrace) ([]int32, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.failNext {
		d.failNext = false
		d.pendingStore = d.pendingStore[:0]
		return nil, errors.New("injected step error")
	}

	// Stage 1: RoPEStore writes new KV into private slot kCache.
	for _, r := range rows {
		if d.bt.isMapped(r.slot, r.pos/servePrefixBlockTokens) {
			return nil, fmt.Errorf("bug: write to read-only shared prefix block (slot=%d pos=%d)", r.slot, r.pos)
		}
		d.kCache[r.slot][r.pos] = simTokenKV(r.token, r.pos)
	}

	// Stage 2: Causal attention reads positions 0..pos through blockTable
	// (shared read-only kPool when blockTable[slot][t>>4] >= 0, else kCache[slot][t]).
	out := make([]int32, len(outputs))
	for oi, rowIdx := range outputs {
		r := rows[rowIdx]
		h := fnv.New64a()
		var buf [8]byte
		for t := 0; t <= r.pos; t++ {
			var kvVal uint64
			if poolBlk := d.bt.blockAt(r.slot, t/servePrefixBlockTokens); poolBlk >= 0 {
				kvVal = d.kPool[poolBlk][t%servePrefixBlockTokens]
			} else {
				kvVal = d.kCache[r.slot][t]
			}
			binary.LittleEndian.PutUint64(buf[:], kvVal)
			_, _ = h.Write(buf[:])
		}
		out[oi] = int32(h.Sum64()%30000) + 1
	}

	// Stage 3: flushPrefixStores copies newly computed complete blocks slot->pool.
	for _, st := range d.pendingStore {
		base := st.seqBlk * servePrefixBlockTokens
		copy(d.kPool[st.poolBlk], d.kCache[st.slot][base:base+servePrefixBlockTokens])
	}
	d.pendingStore = d.pendingStore[:0]
	return out, nil
}

func TestZeroCopyPrefixGreedyParityAndMetrics(t *testing.T) {
	const (
		numSlots   = 8
		maxSeq     = 512
		poolCap    = 64
		prefixLen  = 48 // 3 full blocks
		suffixLen  = 12 // partial trailing block (< 16)
		decodeStep = 8
	)
	prefix := makeServePrefixTokens(prefixLen, 100)
	prompts := make([][]int32, numSlots)
	for i := 0; i < numSlots; i++ {
		prompts[i] = append(append([]int32(nil), prefix...), makeServePrefixTokens(suffixLen, int32(2000+i*73))...)
	}

	runArm := func(prefixOn bool) ([][]int32, *zeroCopySimDevice) {
		dev := newZeroCopySimDevice(t, numSlots, maxSeq, poolCap, prefixOn)
		var loop serveLoop
		loop.initLoop(dev, numSlots)
		loop.maxSeqLen = maxSeq
		loop.eos = func(int32) bool { return false }
		loop.promptTokens = func(st *continuousbatch.State) ([]int32, error) { return st.PromptTokenIDs, nil }

		// Turn 0: warm the prefix with prompt 0, decode, release.
		warm := &continuousbatch.State{ID: "warm-0", PromptTokenIDs: prompts[0]}
		tok0, err := loop.Prefill(context.Background(), warm)
		if err != nil {
			t.Fatalf("warm Prefill(prefixOn=%v): %v", prefixOn, err)
		}
		warm.Current = tok0.ID
		warm.Generated = 1
		loop.Release(warm)

		// Turn 1: run C=8 concurrent requests sharing the same 128-token prefix!
		reqs := make([]continuousbatch.PrefillRequest, numSlots)
		states := make([]*continuousbatch.State, numSlots)
		seqs := make([][]int32, numSlots)
		for i := 0; i < numSlots; i++ {
			states[i] = &continuousbatch.State{ID: fmt.Sprintf("c8-%d", i), PromptTokenIDs: prompts[i]}
			reqs[i] = continuousbatch.PrefillRequest{Context: context.Background(), State: states[i]}
		}
		res := loop.PrefillBatch(reqs)
		for i, r := range res {
			if r.Err != nil {
				t.Fatalf("PrefillBatch(prefixOn=%v)[%d]: %v", prefixOn, i, r.Err)
			}
			states[i].Current = r.Token.ID
			states[i].Generated = 1
			seqs[i] = append(seqs[i], r.Token.ID)
		}

		// Decode 8 steps with all 8 slots active concurrently!
		for step := 0; step < decodeStep; step++ {
			dec := loop.DecodeBatch(context.Background(), states)
			for i, r := range dec {
				if r.Err != nil {
					t.Fatalf("DecodeBatch(prefixOn=%v, step=%d)[%d]: %v", prefixOn, step, i, r.Err)
				}
				states[i].Current = r.Token.ID
				states[i].Generated++
				seqs[i] = append(seqs[i], r.Token.ID)
			}
		}

		if prefixOn {
			// While all 8 slots are active, every shared prefix block must have refCount == 8.
			for b := 0; b < prefixLen/servePrefixBlockTokens; b++ {
				if refs := dev.state.cache.ActiveRefs(b); refs != numSlots {
					t.Fatalf("during C=8 decode: pool block %d ActiveRefs = %d, want %d", b, refs, numSlots)
				}
			}
		}

		for _, st := range states {
			loop.Release(st)
		}
		if dev.bt.activeMappings() != 0 || dev.state.cache.PinnedSlots() != 0 {
			t.Fatalf("prefixOn=%v: leaked refs after Release: activeMappings=%d PinnedSlots=%d",
				prefixOn, dev.bt.activeMappings(), dev.state.cache.PinnedSlots())
		}
		return seqs, dev
	}

	wantSeqs, _ := runArm(false)
	gotSeqs, zcDev := runArm(true)

	if !reflect.DeepEqual(wantSeqs, gotSeqs) {
		t.Fatalf("bit-exact greedy parity mismatch:\n  uncached: %v\n  zerocopy: %v", wantSeqs, gotSeqs)
	}
	if zcDev.poolToSlotCp != 0 {
		t.Fatalf("poolToSlotCp = %d, want 0", zcDev.poolToSlotCp)
	}
	zcBlocks, zcBytes := zcDev.state.zeroCopyCounters()
	wantBlocks := uint64(numSlots * (prefixLen / servePrefixBlockTokens))
	if zcBlocks < wantBlocks {
		t.Fatalf("zerocopyBlocksShared = %d, want >= %d", zcBlocks, wantBlocks)
	}
	if zcBytes != zcBlocks*uint64(zcDev.state.bytesPerBlock) {
		t.Fatalf("copyBytesAvoided = %d, want %d", zcBytes, zcBlocks*uint64(zcDev.state.bytesPerBlock))
	}

	// Verify /metrics exposes prefix_cache_zerocopy_blocks_shared and prefix_cache_copy_bytes_avoided.
	srv := NewTelemetryServer(nil, Config{AdminToken: "secret", MaxSeqLen: 2048})
	defer srv.Close()
	// The zero-copy backend accepts the prefix-cache transition.
	srv.settings.SetTransition(func(_ context.Context, _, _ *servesettings.Snapshot, activate func()) error {
		activate()
		return nil
	})
	if res := srv.settings.Apply(context.Background(), servesettings.Update{
		Layer:   "admin",
		Version: "enable-prefix-cache",
		Values:  map[string]any{"serve.prefix_cache": true},
	}); !res.ACK {
		t.Fatalf("enable serve.prefix_cache: %+v", res)
	}
	srv.prefixState.recordZeroCopyHit(int(zcBlocks), int64(zcBytes))

	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", rec.Code)
	}
	parsed := map[string]float64{}
	for _, line := range strings.Split(rec.Body.String(), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 2 {
			t.Fatalf("unexpected /metrics line %q", line)
		}
		v, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			t.Fatalf("parse %q: %v", line, err)
		}
		parsed[fields[0]] = v
	}
	if math.Abs(parsed["prefix_cache_zerocopy_blocks_shared"]-float64(zcBlocks)) > 1e-6 {
		t.Fatalf("prefix_cache_zerocopy_blocks_shared = %v, want %d", parsed["prefix_cache_zerocopy_blocks_shared"], zcBlocks)
	}
	if math.Abs(parsed["prefix_cache_copy_bytes_avoided"]-float64(zcBytes)) > 1e-6 {
		t.Fatalf("prefix_cache_copy_bytes_avoided = %v, want %d", parsed["prefix_cache_copy_bytes_avoided"], zcBytes)
	}
}

func TestZeroCopyPrefixZeroLeakOnErrorAndCancel(t *testing.T) {
	const (
		numSlots  = 4
		maxSeq    = 256
		poolCap   = 32
		prefixLen = 64
	)
	dev := newZeroCopySimDevice(t, numSlots, maxSeq, poolCap, true)
	var loop serveLoop
	loop.initLoop(dev, numSlots)
	loop.maxSeqLen = maxSeq
	loop.eos = func(int32) bool { return false }
	loop.promptTokens = func(st *continuousbatch.State) ([]int32, error) { return st.PromptTokenIDs, nil }

	prefix := makeServePrefixTokens(prefixLen, 50)
	warm := &continuousbatch.State{ID: "warm", PromptTokenIDs: append(append([]int32(nil), prefix...), 1, 2, 3, 4)}
	if _, err := loop.Prefill(context.Background(), warm); err != nil {
		t.Fatalf("warm Prefill: %v", err)
	}
	loop.Release(warm)

	// 1. Injected step error during prefill after zero-copy mapping must release pinned blocks.
	dev.mu.Lock()
	dev.failNext = true
	dev.mu.Unlock()
	errSt := &continuousbatch.State{ID: "err-req", PromptTokenIDs: append(append([]int32(nil), prefix...), 9, 8, 7, 6)}
	if _, err := loop.Prefill(context.Background(), errSt); err == nil {
		t.Fatal("expected injected error from Prefill, got nil")
	}
	if dev.bt.activeMappings() != 0 || dev.state.cache.PinnedSlots() != 0 {
		t.Fatalf("leaked refs after prefill error: activeMappings=%d PinnedSlots=%d",
			dev.bt.activeMappings(), dev.state.cache.PinnedSlots())
	}

	// 2. Canceled request must not leak pinned blocks.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	cancelSt := &continuousbatch.State{ID: "cancel-req", PromptTokenIDs: append(append([]int32(nil), prefix...), 5, 4, 3, 2)}
	if _, err := loop.Prefill(ctx, cancelSt); err == nil {
		t.Fatal("expected cancel error from Prefill, got nil")
	}
	if dev.bt.activeMappings() != 0 || dev.state.cache.PinnedSlots() != 0 {
		t.Fatalf("leaked refs after cancel: activeMappings=%d PinnedSlots=%d",
			dev.bt.activeMappings(), dev.state.cache.PinnedSlots())
	}
}
