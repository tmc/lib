//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

const serveCopyKVBlocksCUDA = `
typedef unsigned short bf16;

extern "C" __global__ void ServeCopyKVBlocks(bf16* __restrict__ k_cache,
    bf16* __restrict__ v_cache, bf16* __restrict__ k_pool,
    bf16* __restrict__ v_pool, const int2* __restrict__ block_pairs,
    int slot, int layers, int max_seq, int kv_dim, int to_pool) {
    int2 pair = block_pairs[blockIdx.x];
    int seq_blk = pair.x, pool_blk = pair.y, layer = blockIdx.y;
    long long slot_off = (((long long)slot * layers + layer) * max_seq + (long long)seq_blk * 16) * kv_dim;
    long long pool_off = (((long long)pool_blk * layers + layer) * 16) * kv_dim;
    int n8 = (16 * kv_dim) / 8;
    if (to_pool) {
        const uint4* ks = reinterpret_cast<const uint4*>(k_cache + slot_off);
        const uint4* vs = reinterpret_cast<const uint4*>(v_cache + slot_off);
        uint4* kd = reinterpret_cast<uint4*>(k_pool + pool_off);
        uint4* vd = reinterpret_cast<uint4*>(v_pool + pool_off);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            kd[i] = ks[i];
            vd[i] = vs[i];
        }
    } else {
        const uint4* ks = reinterpret_cast<const uint4*>(k_pool + pool_off);
        const uint4* vs = reinterpret_cast<const uint4*>(v_pool + pool_off);
        uint4* kd = reinterpret_cast<uint4*>(k_cache + slot_off);
        uint4* vd = reinterpret_cast<uint4*>(v_cache + slot_off);
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            kd[i] = ks[i];
            vd[i] = vs[i];
        }
    }
}
`

type servePrefixBlockTransfer struct {
	slot  int
	off   int
	count int
	pairs []int32
}

// servePrefixGPU manages the device-resident 16-token KV block pool and the
// per-step restore/store transfer queues for serveStep.
//
// Stream-ordering invariant:
// Both preparePromptPrefixLocked (which records pendingRestores) and
// queuePromptPrefixStores (which records pendingStores and may evict LRU pool
// slots in state.storeBlocks) run on the host before any GPU kernel for the
// step is launched. Within a single step, queuePromptPrefixStores can assign a
// newly stored block to the same poolSlot that an earlier prompt in the same
// step is restoring from, or overwrite a poolSlot after its previous occupant
// was matched. This is safe if and only if:
//  1. flushPrefixRestoresAsync launches all pool->slot ServeCopyKVBlocks
//     kernels on s.stream BEFORE the prefill attention kernels run;
//  2. flushPrefixStoresAsync launches all slot->pool ServeCopyKVBlocks
//     kernels on that SAME s.stream AFTER the prefill attention kernels have
//     populated s.kCache and s.vCache; and
//  3. pendingRestores and pendingStores use disjoint halves of pg.pairs /
//     pg.hostPairs ([0, 2*maxPairsPerHalf) for restores and
//     [2*maxPairsPerHalf, 4*maxPairsPerHalf) for stores) so the host->device
//     pair copies on s.stream never alias within a step.
//
// Do not move restores and stores onto separate CUDA streams or reorder
// flushPrefixRestoresAsync / flushPrefixStoresAsync relative to the layer loop
// without adding explicit cross-stream event synchronization.
type servePrefixGPU struct {
	state            *servePrefixCacheState
	tracker          *cuda.Tracker
	arena            *cuda.Arena
	mod              *cuda.Module
	copyKernel       *cuda.Kernel
	poolBlocks       int
	layers           int
	maxSeq           int
	kvDim            int
	maxPairsPerHalf  int
	allocated        bool
	remapRestoreSlot map[int]int

	kPool          cuda.Slice[uint16]
	vPool          cuda.Slice[uint16]
	pairs          cuda.Slice[int32]
	hostPairs      []int32
	blockTable     *serveZeroCopyBlockTable
	devBlockTable  cuda.Slice[int32]
	hostBlockTable []int32

	pendingRestores []servePrefixBlockTransfer
	pendingStores   []servePrefixBlockTransfer
}

// initPrefixCache sets up the prefix cache's host state, evicting in the
// named order (see setEvictionOrder). The device pool is allocated on
// first use.
func (s *serveStep) initPrefixCache(tracker *cuda.Tracker, eviction string) error {
	hd := s.cfg.HeadDim()
	kvDim := s.cfg.NumKeyValueHeads * hd
	// A pipeline stage's KV cache holds only its layers.
	layers := s.kvLayout.Layers
	bytesPerBlock := int64(2) * int64(layers) * int64(servePrefixBlockTokens) * int64(kvDim) * 2
	maxBlocksPerSeq := max(1, (s.cfg.MaxSeqLen+servePrefixBlockTokens-1)/servePrefixBlockTokens)
	maxPairsPerHalf := max(servePrefixPoolBlocks, s.slots*maxBlocksPerSeq)
	s.prefixGPU = &servePrefixGPU{
		state:           newServePrefixCacheState(servePrefixPoolBlocks, bytesPerBlock),
		tracker:         tracker,
		poolBlocks:      servePrefixPoolBlocks,
		layers:          layers,
		maxSeq:          s.cfg.MaxSeqLen,
		kvDim:           kvDim,
		maxPairsPerHalf: maxPairsPerHalf,
		blockTable:      newServeZeroCopyBlockTable(s.slots, s.cfg.MaxSeqLen, servePrefixBlockTokens, bytesPerBlock),
	}
	if err := s.prefixGPU.state.setEvictionOrder(eviction); err != nil {
		return fmt.Errorf("kv.prefix_eviction: %w", err)
	}
	return nil
}

func (s *serveStep) ensurePrefixPool() error {
	pg := s.prefixGPU
	if pg == nil || pg.allocated {
		return nil
	}
	compiled, err := nvrtc.Compile(
		serveCopyKVBlocksCUDA,
		nvrtc.WithName("serve_prefix_copy.cu"),
		nvrtc.WithDeviceArch(s.dev),
	)
	if err != nil {
		return fmt.Errorf("compile prefix copy kernel: %w", err)
	}
	mod, err := loadCUDAProgram(s.dev, compiled)
	if err != nil {
		return fmt.Errorf("load prefix copy module: %w", err)
	}
	fn, err := mod.Function("ServeCopyKVBlocks")
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("lookup ServeCopyKVBlocks: %w", err)
	}
	a := cuda.NewTrackedArena(s.dev, pg.tracker)
	poolElems := pg.poolBlocks * pg.layers * servePrefixBlockTokens * pg.kvDim
	totalPairInts := 4 * pg.maxPairsPerHalf
	btLen := pg.blockTable.tableLen()
	pg.kPool = cuda.AllocIn[uint16](a, "serve-k-prefix-pool", poolElems)
	pg.vPool = cuda.AllocIn[uint16](a, "serve-v-prefix-pool", poolElems)
	pg.pairs = cuda.AllocIn[int32](a, "serve-prefix-pairs", totalPairInts)
	pg.devBlockTable = cuda.AllocIn[int32](a, "serve-prefix-block-table", btLen)
	if err := a.Err(); err != nil {
		_ = a.Close()
		_ = mod.Close()
		return fmt.Errorf("allocate prefix cache pool: %w", err)
	}
	hostBT := make([]int32, btLen)
	for i := range hostBT {
		hostBT[i] = -1
	}
	if err := pg.devBlockTable.CopyFromHost(hostBT); err != nil {
		_ = a.Close()
		_ = mod.Close()
		return fmt.Errorf("init prefix block table: %w", err)
	}
	pg.mod = mod
	pg.copyKernel = fn
	pg.arena = a
	pg.hostPairs = make([]int32, totalPairInts)
	pg.hostBlockTable = hostBT
	pg.allocated = true
	// Any CUDA graph captured before the prefix pool existed froze nil pool
	// pointers; invalidate them so subsequent launches capture live pointers.
	if err := s.invalidateCapturedGraphs(); err != nil {
		return fmt.Errorf("invalidate graphs after prefix pool alloc: %w", err)
	}
	return nil
}

func (s *serveStep) ensurePrefixPoolIfNeeded() error {
	pg := s.prefixGPU
	if pg == nil || pg.allocated {
		return nil
	}
	if len(pg.pendingRestores) > 0 || len(pg.pendingStores) > 0 || (pg.blockTable != nil && pg.blockTable.hasAnyMapped()) {
		return s.ensurePrefixPool()
	}
	return nil
}

// prefixPoolArgs returns the device pointers and per-slot table width passed
// to ServeAttention, ServePrefillAttention, and ServePersistentDecodeMegakernel
// for zero-copy shared prefix KV reads.
func (s *serveStep) prefixPoolArgs() (kPool, vPool, blockTable driver.DevicePtr, maxBlocks int32) {
	pg := s.prefixGPU
	if pg == nil || !pg.allocated || pg.blockTable == nil {
		return 0, 0, 0, 0
	}
	return pg.kPool.Ptr(), pg.vPool.Ptr(), pg.devBlockTable.Ptr(), int32(pg.blockTable.maxBlocksPerSeq)
}

func (s *serveStep) closePrefixCache() error {
	if s == nil || s.prefixGPU == nil {
		return nil
	}
	var err error
	if s.prefixGPU.arena != nil {
		err = errors.Join(err, s.prefixGPU.arena.Close())
		s.prefixGPU.arena = nil
	}
	if s.prefixGPU.mod != nil {
		err = errors.Join(err, s.prefixGPU.mod.Close())
		s.prefixGPU.mod = nil
		s.prefixGPU.copyKernel = nil
	}
	s.prefixGPU.allocated = false
	return err
}

func (s *serveStep) abortPrefixStep() {
	if s == nil || s.prefixGPU == nil {
		return
	}
	s.prefixGPU.pendingRestores = s.prefixGPU.pendingRestores[:0]
	if len(s.prefixGPU.pendingStores) > 0 {
		s.prefixGPU.pendingStores = s.prefixGPU.pendingStores[:0]
		s.prefixGPU.state.reset()
	}
}

// flushPrefixRestoresAsync uploads any updated zero-copy prefix block table
// mappings onto s.stream before prefill/decode attention runs, and launches
// any legacy pendingRestores transfers if queued. Zero-copy hits populate the
// block table without queueing any pool->slot copy kernels.
func (s *serveStep) flushPrefixRestoresAsync() error {
	pg := s.prefixGPU
	if pg == nil {
		return nil
	}
	if pg.blockTable != nil && pg.blockTable.hasAnyMapped() {
		if err := s.ensurePrefixPool(); err != nil {
			return err
		}
	}
	if pg.allocated && pg.blockTable != nil && pg.blockTable.snapshotIfDirty(pg.hostBlockTable) {
		if err := pg.devBlockTable.CopyFromHostAsync(pg.hostBlockTable, s.stream); err != nil {
			return fmt.Errorf("copy prefix block table: %w", err)
		}
	}
	if len(pg.pendingRestores) == 0 {
		return nil
	}
	defer func() { pg.pendingRestores = pg.pendingRestores[:0] }()
	if err := s.ensurePrefixPool(); err != nil {
		return err
	}
	if s.repro != nil {
		for _, tr := range pg.pendingRestores {
			for i := 0; i+1 < len(tr.pairs); i += 2 {
				lo := int(tr.pairs[i]) * servePrefixBlockTokens
				s.repro.shadow.Forget(tr.slot, lo, lo+servePrefixBlockTokens)
			}
		}
	}
	return s.launchPrefixTransfersAsync(pg.pendingRestores, 0, 0)
}

// flushPrefixStoresAsync copies newly computed complete 16-token KV blocks
// from active sequence slots into the device pool on s.stream after all layer
// attention kernels complete. See the servePrefixGPU doc comment for the
// one-stream restore-before-store ordering invariant.
//
// On error it resets the pool's host state: storeBlocks has already
// published the step's blocks, evicting older ones to make room, and any
// of the copies may not have run.
func (s *serveStep) flushPrefixStoresAsync() (err error) {
	pg := s.prefixGPU
	if pg == nil || len(pg.pendingStores) == 0 {
		return nil
	}
	defer func() {
		pg.pendingStores = pg.pendingStores[:0]
		if err != nil {
			pg.state.reset()
		}
	}()
	if err := s.ensurePrefixPool(); err != nil {
		return err
	}
	halfOffset := 2 * pg.maxPairsPerHalf
	return s.launchPrefixTransfersAsync(pg.pendingStores, halfOffset, 1)
}

func (s *serveStep) launchPrefixTransfersAsync(transfers []servePrefixBlockTransfer, baseIntOffset int, toPool int32) error {
	pg := s.prefixGPU
	offset := 0
	for i := range transfers {
		tr := &transfers[i]
		if offset+len(tr.pairs) > 2*pg.maxPairsPerHalf {
			return fmt.Errorf("prefix transfer pairs %d exceed buffer capacity %d", (offset+len(tr.pairs))/2, pg.maxPairsPerHalf)
		}
		tr.off = baseIntOffset + offset
		tr.count = len(tr.pairs) / 2
		copy(pg.hostPairs[tr.off:tr.off+len(tr.pairs)], tr.pairs)
		offset += len(tr.pairs)
	}
	if offset == 0 {
		return nil
	}
	if err := pg.pairs.Slice(baseIntOffset, baseIntOffset+offset).CopyFromHostAsync(pg.hostPairs[baseIntOffset:baseIntOffset+offset], s.stream); err != nil {
		return fmt.Errorf("copy prefix block pairs: %w", err)
	}
	for i := range transfers {
		tr := transfers[i]
		if tr.count == 0 {
			continue
		}
		pairSlice := pg.pairs.Slice(tr.off, tr.off+2*tr.count)
		err := cuda.OwnedKernel(pg.copyKernel).On(s.stream).
			Grid(uint32(tr.count), uint32(pg.layers), 1).
			Block(256, 1, 1).
			Launch(
				s.kCache, s.vCache,
				pg.kPool, pg.vPool,
				pairSlice,
				int32(tr.slot), int32(pg.layers), int32(pg.maxSeq), int32(pg.kvDim), toPool,
			)
		if err != nil {
			return fmt.Errorf("launch ServeCopyKVBlocks(toPool=%d): %w", toPool, err)
		}
	}
	return nil
}

func (b *serveBackend) preparePromptPrefixLocked(p *servePrompt, enabled bool) {
	p.prefixChecked = true
	p.usedZeroCopyPrefix = false
	if b.step != nil && b.step.prefixGPU != nil && b.step.prefixGPU.blockTable != nil {
		if stale := b.step.prefixGPU.blockTable.releaseSlot(p.seq.slot); len(stale) > 0 {
			b.step.prefixGPU.state.unpinBlocks(stale)
		}
	}
	if !enabled || b.step == nil || b.step.prefixGPU == nil {
		p.slotMatched = 0
		b.slotKV.invalidateSlot(p.seq.slot)
		return
	}
	pg := b.step.prefixGPU
	pg.state.attachBranch(p.ctx, p.tokens)
	slotCached := min(p.slotMatched, b.slotKV.matchedPrefix(p.seq.slot, p.tokens))
	cachedTokens, usePool, match := pg.state.observePromptZeroCopyWithSlot(p.tokens, slotCached, true)
	p.cachedTokens, p.cachedKnown = max(cachedTokens, 0), true
	if cachedTokens <= 0 {
		p.slotMatched = 0
		b.slotKV.invalidateSlot(p.seq.slot)
		return
	}
	if !usePool {
		p.slotMatched = cachedTokens
		p.next = cachedTokens
		return
	}
	// Zero-copy shared prefix KV pages: bind matched physical pool block IDs
	// directly into the slot's block table without copying KV data.
	p.slotMatched = 0
	p.usedZeroCopyPrefix = true
	b.slotKV.invalidateSlot(p.seq.slot)
	shared, bytesAvoided, prevPinned := pg.blockTable.mapPrefix(p.seq.slot, match.Blocks, pg.remapRestoreSlot)
	if len(prevPinned) > 0 {
		pg.state.unpinBlocks(prevPinned)
	}
	pg.state.recordZeroCopyHit(shared, bytesAvoided)
	if b.step.repro != nil {
		b.step.repro.shadow.Forget(p.seq.slot, 0, shared*servePrefixBlockTokens)
	}
	p.next = match.SuffixStart
}

func (b *serveBackend) releaseZeroCopySlot(slot int) {
	if b == nil || b.step == nil || b.step.prefixGPU == nil || b.step.prefixGPU.blockTable == nil {
		return
	}
	if released := b.step.prefixGPU.blockTable.releaseSlot(slot); len(released) > 0 {
		b.step.prefixGPU.state.unpinBlocks(released)
	}
}

func (b *serveBackend) queuePromptPrefixStores(p *servePrompt, enabled bool) {
	if !enabled || b.step == nil || b.step.prefixGPU == nil {
		return
	}
	pg := b.step.prefixGPU
	writes := pg.state.storeBlocks(p.tokens, p.next)
	if len(writes) == 0 {
		return
	}
	pairs := make([]int32, 0, 2*len(writes))
	for _, w := range writes {
		if pg.blockTable != nil && pg.blockTable.isMapped(p.seq.slot, w.BlockIndex) {
			continue
		}
		pairs = append(pairs, int32(w.BlockIndex), int32(w.PoolSlot))
	}
	if len(pairs) == 0 {
		return
	}
	pg.pendingStores = append(pg.pendingStores, servePrefixBlockTransfer{
		slot:  p.seq.slot,
		pairs: pairs,
	})
}

func (b *serveBackend) prefixCacheEnabled() bool {
	if b == nil {
		return false
	}
	if snap := b.stepSnapshot(context.Background()); snap != nil {
		return snap.Prefill.PrefixCache
	}
	if b.step != nil && b.step.runtimeSnapshot != nil {
		return b.step.runtimeSnapshot.Prefill.PrefixCache
	}
	return false
}

func (b *serveBackend) prefixCacheMetrics() (PrefixCacheMetrics, bool) {
	if b == nil || b.step == nil || b.step.prefixGPU == nil || !b.prefixCacheEnabled() {
		return PrefixCacheMetrics{}, false
	}
	return b.step.prefixGPU.state.prefixCacheMetrics(), true
}

func (b *serveBackend) servePrefixTokenCounters() (hitsTokens, totalTokens uint64, hitRate float64) {
	if b == nil || b.step == nil || b.step.prefixGPU == nil {
		return 0, 0, 0
	}
	return b.step.prefixGPU.state.counters()
}

func (b *serveBackend) servePrefixZeroCopyCounters() (blocksShared, copyBytesAvoided uint64) {
	if b == nil || b.step == nil || b.step.prefixGPU == nil {
		return 0, 0
	}
	return b.step.prefixGPU.state.zeroCopyCounters()
}

func (b *serveBackend) servePrefixTierCounters() (slotTokens, poolTokens uint64) {
	if b == nil || b.step == nil || b.step.prefixGPU == nil {
		return 0, 0
	}
	return b.step.prefixGPU.state.tierCounters()
}

// corruptPrefixPoolSlotKV overwrites the GPU KV data stored in poolSlot with
// non-zero garbage without updating the host hash index, for negative-control
// parity testing.
func (b *serveBackend) corruptPrefixPoolSlotKV(poolSlot int) error {
	if b == nil || b.step == nil || b.step.prefixGPU == nil {
		return fmt.Errorf("prefix cache unavailable")
	}
	pg := b.step.prefixGPU
	if !pg.allocated || poolSlot < 0 || poolSlot >= pg.poolBlocks {
		return fmt.Errorf("pool slot %d not allocated", poolSlot)
	}
	blockElems := pg.layers * servePrefixBlockTokens * pg.kvDim
	start := poolSlot * blockElems
	garbage := make([]uint16, blockElems)
	for i := range garbage {
		if i%2 == 0 {
			garbage[i] = 0x4200
		} else {
			garbage[i] = 0xc200
		}
	}
	return b.step.dev.WithContext(func() error {
		if err := pg.kPool.Slice(start, start+blockElems).CopyFromHost(garbage); err != nil {
			return err
		}
		return pg.vPool.Slice(start, start+blockElems).CopyFromHost(garbage)
	})
}

// corruptSlotKV overwrites the first 16-token block of slot's resident GPU KV
// cache across all layers with non-zero garbage without updating the host
// slotKV ledger, for positive-control parity testing.
func (b *serveBackend) corruptSlotKV(slot int) error {
	if b == nil || b.step == nil || b.step.prefixGPU == nil {
		return fmt.Errorf("serve step unavailable")
	}
	pg := b.step.prefixGPU
	if slot < 0 || slot >= b.step.slots {
		return fmt.Errorf("slot %d out of range [0, %d)", slot, b.step.slots)
	}
	blockElems := servePrefixBlockTokens * pg.kvDim
	garbage := make([]uint16, blockElems)
	for i := range garbage {
		if i%2 == 0 {
			garbage[i] = 0x4200
		} else {
			garbage[i] = 0xc200
		}
	}
	return b.step.dev.WithContext(func() error {
		for layer := 0; layer < pg.layers; layer++ {
			off64, err := b.step.kvLayout.Index(slot, layer, 0, 0)
			if err != nil {
				return err
			}
			off := int(off64)
			if err := b.step.kCache.Slice(off, off+blockElems).CopyFromHost(garbage); err != nil {
				return err
			}
			if err := b.step.vCache.Slice(off, off+blockElems).CopyFromHost(garbage); err != nil {
				return err
			}
		}
		return nil
	})
}

func (b *serveBackend) resetSlotKV() {
	if b == nil {
		return
	}
	b.mu.Lock()
	b.slotKV.reset()
	b.mu.Unlock()
}

func (b *serveBackend) invalidateSlotKV(slot int) {
	if b == nil {
		return
	}
	b.mu.Lock()
	b.slotKV.invalidateSlot(slot)
	b.mu.Unlock()
}
