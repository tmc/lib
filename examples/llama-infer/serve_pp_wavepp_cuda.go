//go:build !darwin && !tpu

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type servePPBlockTransfer struct {
	slot  int
	off   int
	count int
	pairs []int32
}

// servePPStageKVPool manages one pipeline stage's device-resident 16-token KV
// block pool, sized for that stage's layer count (st.kvLayout.Layers) rather
// than the full model's layers. Physical pool block indices correspond 1-to-1
// with block IDs allocated by WavePP's per-stage kv.BlockAllocator.
//
// Stream-ordering invariant: flushRestoresAsync runs on st.stream BEFORE the
// stage's attention kernels, and flushStoresAsync runs on st.stream AFTER the
// stage's attention kernels (and BEFORE recording the hand-off event to the
// next stage). Restore and store pair buffers occupy disjoint halves of pairs.
type servePPStageKVPool struct {
	tracker         *cuda.Tracker
	arena           *cuda.Arena
	mod             *cuda.Module
	copyKernel      *cuda.Kernel
	poolBlocks      int
	layers          int
	maxSeq          int
	kvDim           int
	maxPairsPerHalf int
	allocated       bool

	kPool     cuda.Slice[uint16]
	vPool     cuda.Slice[uint16]
	pairs     cuda.Slice[int32]
	hostPairs []int32

	pendingRestores []servePPBlockTransfer
	pendingStores   []servePPBlockTransfer
}

func newServePPStageKVPool(st *serveStep, tracker *cuda.Tracker, poolBlocks int) *servePPStageKVPool {
	hd := st.cfg.HeadDim()
	kvDim := st.cfg.NumKeyValueHeads * hd
	maxBlocksPerSeq := max(1, st.cfg.MaxSeqLen/servePrefixBlockTokens)
	maxPairsPerHalf := max(poolBlocks, st.slots*maxBlocksPerSeq)
	return &servePPStageKVPool{
		tracker:         tracker,
		poolBlocks:      poolBlocks,
		layers:          st.kvLayout.Layers,
		maxSeq:          st.cfg.MaxSeqLen,
		kvDim:           kvDim,
		maxPairsPerHalf: maxPairsPerHalf,
	}
}

func (p *servePPStageKVPool) ensureAllocated(st *serveStep) error {
	if p == nil || p.allocated {
		return nil
	}
	compiled, err := nvrtc.Compile(
		serveCopyKVBlocksCUDA,
		nvrtc.WithName("serve_pp_prefix_copy.cu"),
		nvrtc.WithDeviceArch(st.dev),
	)
	if err != nil {
		return fmt.Errorf("serve pp pool: compile copy kernel: %w", err)
	}
	mod, err := loadCUDAProgram(st.dev, compiled)
	if err != nil {
		return fmt.Errorf("serve pp pool: load copy module: %w", err)
	}
	fn, err := mod.Function("ServeCopyKVBlocks")
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("serve pp pool: lookup ServeCopyKVBlocks: %w", err)
	}
	a := cuda.NewTrackedArena(st.dev, p.tracker)
	poolElems := p.poolBlocks * p.layers * servePrefixBlockTokens * p.kvDim
	totalPairInts := 4 * p.maxPairsPerHalf
	p.kPool = cuda.AllocIn[uint16](a, "serve-pp-k-prefix-pool", poolElems)
	p.vPool = cuda.AllocIn[uint16](a, "serve-pp-v-prefix-pool", poolElems)
	p.pairs = cuda.AllocIn[int32](a, "serve-pp-prefix-pairs", totalPairInts)
	if err := a.Err(); err != nil {
		_ = a.Close()
		_ = mod.Close()
		return fmt.Errorf("serve pp pool: allocate stage pool (%d blocks, %d layers): %w", p.poolBlocks, p.layers, err)
	}
	p.mod = mod
	p.copyKernel = fn
	p.arena = a
	p.hostPairs = make([]int32, totalPairInts)
	p.allocated = true
	return nil
}

func (p *servePPStageKVPool) enqueueRestore(slot int, pairs []int32) {
	if p == nil || len(pairs) == 0 {
		return
	}
	p.pendingRestores = append(p.pendingRestores, servePPBlockTransfer{slot: slot, pairs: pairs})
}

func (p *servePPStageKVPool) enqueueStore(slot int, pairs []int32) {
	if p == nil || len(pairs) == 0 {
		return
	}
	p.pendingStores = append(p.pendingStores, servePPBlockTransfer{slot: slot, pairs: pairs})
}

func (p *servePPStageKVPool) abortPending() {
	if p == nil {
		return
	}
	p.pendingRestores = p.pendingRestores[:0]
	p.pendingStores = p.pendingStores[:0]
}

// flushRestoresAsync copies matched KV blocks from this stage's pool into
// active sequence slots on st.stream before layer attention kernels run.
func (p *servePPStageKVPool) flushRestoresAsync(st *serveStep) error {
	if p == nil || len(p.pendingRestores) == 0 {
		return nil
	}
	defer func() { p.pendingRestores = p.pendingRestores[:0] }()
	if err := p.ensureAllocated(st); err != nil {
		return err
	}
	return p.launchTransfersAsync(st, p.pendingRestores, 0, 0)
}

// flushStoresAsync copies newly computed complete 16-token KV blocks from
// active sequence slots into this stage's pool on st.stream after layer
// attention kernels complete.
func (p *servePPStageKVPool) flushStoresAsync(st *serveStep) error {
	if p == nil || len(p.pendingStores) == 0 {
		return nil
	}
	defer func() { p.pendingStores = p.pendingStores[:0] }()
	if err := p.ensureAllocated(st); err != nil {
		return err
	}
	return p.launchTransfersAsync(st, p.pendingStores, 2*p.maxPairsPerHalf, 1)
}

func (p *servePPStageKVPool) launchTransfersAsync(st *serveStep, transfers []servePPBlockTransfer, baseIntOffset int, toPool int32) error {
	offset := 0
	for i := range transfers {
		tr := &transfers[i]
		if offset+len(tr.pairs) > 2*p.maxPairsPerHalf {
			return fmt.Errorf("serve pp pool: transfer pairs %d exceed buffer capacity %d", (offset+len(tr.pairs))/2, p.maxPairsPerHalf)
		}
		tr.off = baseIntOffset + offset
		tr.count = len(tr.pairs) / 2
		copy(p.hostPairs[tr.off:tr.off+len(tr.pairs)], tr.pairs)
		offset += len(tr.pairs)
	}
	if offset == 0 {
		return nil
	}
	if err := p.pairs.Slice(baseIntOffset, baseIntOffset+offset).CopyFromHostAsync(p.hostPairs[baseIntOffset:baseIntOffset+offset], st.stream); err != nil {
		return fmt.Errorf("serve pp pool: copy block pairs: %w", err)
	}
	for i := range transfers {
		tr := transfers[i]
		if tr.count == 0 {
			continue
		}
		pairSlice := p.pairs.Slice(tr.off, tr.off+2*tr.count)
		err := cuda.OwnedKernel(p.copyKernel).On(st.stream).
			Grid(uint32(tr.count), uint32(p.layers), 1).
			Block(256, 1, 1).
			Launch(
				st.kCache, st.vCache,
				p.kPool, p.vPool,
				pairSlice,
				int32(tr.slot), int32(p.layers), int32(p.maxSeq), int32(p.kvDim), toPool,
			)
		if err != nil {
			return fmt.Errorf("serve pp pool: launch ServeCopyKVBlocks(toPool=%d): %w", toPool, err)
		}
	}
	return nil
}

// corruptPoolBlock overwrites one physical KV block in this stage's GPU pool
// with non-zero bf16 garbage, for negative-control parity testing.
func (p *servePPStageKVPool) corruptPoolBlock(st *serveStep, poolBlk int) error {
	if p == nil || !p.allocated || poolBlk < 0 || poolBlk >= p.poolBlocks {
		return fmt.Errorf("serve pp pool: pool block %d not allocated", poolBlk)
	}
	blockElems := p.layers * servePrefixBlockTokens * p.kvDim
	start := poolBlk * blockElems
	garbage := make([]uint16, blockElems)
	for i := range garbage {
		if i%2 == 0 {
			garbage[i] = 0x4200
		} else {
			garbage[i] = 0xc200
		}
	}
	return st.dev.WithContext(func() error {
		if err := p.kPool.Slice(start, start+blockElems).CopyFromHost(garbage); err != nil {
			return err
		}
		return p.vPool.Slice(start, start+blockElems).CopyFromHost(garbage)
	})
}

func (p *servePPStageKVPool) close() error {
	if p == nil {
		return nil
	}
	var err error
	if p.arena != nil {
		err = errors.Join(err, p.arena.Close())
		p.arena = nil
	}
	if p.mod != nil {
		err = errors.Join(err, p.mod.Close())
		p.mod = nil
		p.copyKernel = nil
	}
	p.allocated = false
	return err
}

// enableWavePP attaches a WavePP multi-stage admission coordinator and
// independent per-stage GPU KV block pools to pp. Each stage's pool stores only
// that stage's [lo, hi) layers at 16-token block granularity.
func (pp *servePPStep) enableWavePP(tracker *cuda.Tracker, cfg servePPWavePPConfig) error {
	if pp == nil || len(pp.stages) < 2 {
		return errors.New("serve pp wavepp: pipeline not initialized")
	}
	ranges := make([]serveLayerRange, len(pp.stages))
	for i, st := range pp.stages {
		ranges[i] = st.layerRange
	}
	w, err := newServePPWavePP(ranges, cfg)
	if err != nil {
		return err
	}
	pools := make([]*servePPStageKVPool, len(pp.stages))
	for i, st := range pp.stages {
		var tr *cuda.Tracker
		if st.dev.Ordinal() == pp.stages[0].dev.Ordinal() {
			tr = tracker
		}
		pools[i] = newServePPStageKVPool(st, tr, w.coord.Allocator(i).TotalBlocks())
	}
	pp.mu.Lock()
	pp.wavepp = w
	pp.waveppPools = pools
	pp.mu.Unlock()
	return nil
}

func (pp *servePPStep) waveppPreparePromptLocked(p *servePrompt, enabled bool) {
	pp.mu.Lock()
	defer pp.mu.Unlock()
	if pp.wavepp == nil {
		return
	}
	p.prefixChecked = true
	p.slotMatched = 0
	if !enabled {
		return
	}
	cachedTokens, restorePairs, err := pp.wavepp.preparePrompt(int64(p.seq.gen), p.seq.slot, p.tokens)
	if err != nil {
		// Record admission failure so the subsequent step rejects rather than
		// silently running an unadmitted prompt without escrow.
		pp.waveppAdmitErr = errors.Join(pp.waveppAdmitErr, err)
		return
	}
	for s, pairs := range restorePairs {
		pp.waveppPools[s].enqueueRestore(p.seq.slot, pairs)
	}
	p.next = cachedTokens
}

func (pp *servePPStep) waveppQueueStores(p *servePrompt, enabled bool) {
	pp.mu.Lock()
	defer pp.mu.Unlock()
	if !enabled || pp.wavepp == nil {
		return
	}
	storePairs := pp.wavepp.queueStores(int64(p.seq.gen), p.next)
	for s, pairs := range storePairs {
		pp.waveppPools[s].enqueueStore(p.seq.slot, pairs)
	}
}

func (pp *servePPStep) waveppEndPrompt(p *servePrompt) {
	pp.mu.Lock()
	defer pp.mu.Unlock()
	if pp.wavepp == nil {
		return
	}
	completed := p.ctx.Err() == nil && p.next == len(p.tokens) && pp.lastStepErr == nil
	if err := pp.wavepp.endPrompt(int64(p.seq.gen), completed); err != nil {
		pp.waveppAdmitErr = errors.Join(pp.waveppAdmitErr, err)
	}
}

// waveppNoteStepCompleted must be called with pp.mu held.
func (pp *servePPStep) waveppNoteStepCompleted(rows []serveRow) error {
	if pp.wavepp == nil {
		return nil
	}
	seen := make(map[int64]struct{})
	var ids []int64
	for _, r := range rows {
		if !r.prompt || r.seq == 0 {
			continue
		}
		id := int64(r.seq)
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		ids = append(ids, id)
	}
	if len(ids) == 0 {
		return nil
	}
	return pp.wavepp.onStepCompleted(ids)
}
