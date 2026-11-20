//go:build !tpu

package main

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/examples/internal/wavepp"
)

// servePPWavePPConfig configures WavePP multi-stage prefix-cache admission over
// a pipeline-parallel servePPStep. Each stage gets its own physical KV block
// pool sized for that stage's layer slice [lo, hi).
//
// Claim scope: single-GB10 P=2 runs validate serving correctness (greedy parity
// judged against P=1 A/A spread, prefix reuse, mid-wave cancellation, live
// invariant checks, and zero-leak drain) alongside pdsim-modelled cost. A
// single GB10 cannot show WavePP's multi-GPU throughput; no speedup claim is
// made.
type servePPWavePPConfig struct {
	StageBlocks     []int
	StageFloors     []int
	BlockSize       int
	MaxNodes        int
	MultiBlockNodes bool
	DebugInvariants bool
	Ledger          wavepp.Ledger
}

type servePPWavePPReq struct {
	reqID        int64
	slot         int
	promptTokens int
	wholeBlocks  int
	endpoint     int
	storedBlocks int
	tables       [][]int
}

// servePPWavePP bridges examples/internal/wavepp's Coordinator to servePPStep's
// per-stage GPU KV block pools and serveLoop's prompt lifecycle callbacks.
type servePPWavePP struct {
	coord      *wavepp.Coordinator
	blockSize  int
	numStages  int
	debugCheck bool

	mu                  sync.Mutex
	reqs                map[int64]*servePPWavePPReq
	invariantErr        error
	restoreOffsetMutant int // set only by tests: shifts last stage's restored pool block indices

	hitsTokens     atomic.Uint64
	totalTokens    atomic.Uint64
	hitsPrompts    atomic.Uint64
	missPrompts    atomic.Uint64
	restoredBlocks atomic.Uint64
	storedBlocks   atomic.Uint64
	finishedReqs   atomic.Uint64
	cancelledReqs  atomic.Uint64
}

func newServePPWavePP(ranges []serveLayerRange, cfg servePPWavePPConfig) (*servePPWavePP, error) {
	p := len(ranges)
	if p < 2 {
		return nil, fmt.Errorf("serve pp wavepp: need at least 2 stages, got %d", p)
	}
	blockSize := cfg.BlockSize
	if blockSize <= 0 {
		blockSize = servePrefixBlockTokens
	}
	stages := make([]wavepp.StageConfig, p)
	for s, r := range ranges {
		blocks := servePrefixPoolBlocks
		if s < len(cfg.StageBlocks) && cfg.StageBlocks[s] > 0 {
			blocks = cfg.StageBlocks[s]
		}
		floor := 0
		if s < len(cfg.StageFloors) && cfg.StageFloors[s] >= 0 {
			floor = cfg.StageFloors[s]
		}
		stages[s] = wavepp.StageConfig{
			Layers:        r.count(),
			TotalBlocks:   blocks,
			CapacityFloor: floor,
		}
	}
	coord, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize:       blockSize,
		Stages:          stages,
		MaxNodes:        cfg.MaxNodes,
		Ledger:          cfg.Ledger,
		MultiBlockNodes: cfg.MultiBlockNodes,
	})
	if err != nil {
		return nil, err
	}
	return &servePPWavePP{
		coord:      coord,
		blockSize:  blockSize,
		numStages:  p,
		debugCheck: cfg.DebugInvariants || waveppDebugBuild,
		reqs:       make(map[int64]*servePPWavePPReq),
	}, nil
}

func (w *servePPWavePP) checkInvariantsLocked(where string) error {
	if !w.debugCheck {
		return nil
	}
	if err := w.coord.CheckInvariants(); err != nil {
		wrapped := fmt.Errorf("serve pp wavepp (%s): %w", where, err)
		if w.invariantErr == nil {
			w.invariantErr = wrapped
		}
		return wrapped
	}
	return nil
}

// preparePrompt admits reqID across all P stages, materializes each stage's
// physical block table, and returns the reconciled cached token count plus
// per-stage (seqBlk, poolBlk) restore pairs.
func (w *servePPWavePP) preparePrompt(reqID int64, slot int, tokens []int32) (cachedTokens int, restorePairs [][]int32, err error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if len(tokens) == 0 {
		return 0, nil, nil
	}
	adm, err := w.coord.Admit(reqID, tokens)
	if err != nil {
		return 0, nil, err
	}
	if err := w.checkInvariantsLocked("after Admit"); err != nil {
		_ = w.coord.Cancel(reqID)
		return 0, nil, err
	}

	tables := make([][]int, w.numStages)
	restorePairs = make([][]int32, w.numStages)
	for s := range w.numStages {
		tbl, merr := w.coord.MaterializeStage(reqID, s)
		if merr != nil {
			_ = w.coord.Cancel(reqID)
			return 0, nil, merr
		}
		tables[s] = tbl
		if err := w.checkInvariantsLocked(fmt.Sprintf("after MaterializeStage(%d)", s)); err != nil {
			_ = w.coord.Cancel(reqID)
			return 0, nil, err
		}
		if adm.Endpoint > 0 {
			totalBlocks := w.coord.Allocator(s).TotalBlocks()
			offset := 0
			if s == w.numStages-1 && w.restoreOffsetMutant != 0 && totalBlocks > 0 {
				offset = w.restoreOffsetMutant
			}
			pairs := make([]int32, 0, 2*adm.Endpoint)
			for b := range adm.Endpoint {
				poolBlk := tbl[b]
				if offset != 0 {
					poolBlk = shiftPoolBlock(poolBlk, offset, totalBlocks)
				}
				pairs = append(pairs, int32(b), int32(poolBlk))
			}
			restorePairs[s] = pairs
		}
	}

	cachedTokens = adm.Endpoint * w.blockSize
	w.totalTokens.Add(uint64(len(tokens)))
	if cachedTokens > 0 {
		w.hitsTokens.Add(uint64(cachedTokens))
		w.hitsPrompts.Add(1)
		w.restoredBlocks.Add(uint64(adm.Endpoint))
	} else {
		w.missPrompts.Add(1)
	}

	w.reqs[reqID] = &servePPWavePPReq{
		reqID:        reqID,
		slot:         slot,
		promptTokens: len(tokens),
		wholeBlocks:  len(tokens) / w.blockSize,
		endpoint:     adm.Endpoint,
		storedBlocks: adm.Endpoint,
		tables:       tables,
	}
	return cachedTokens, restorePairs, nil
}

// queueStores returns per-stage (seqBlk, poolBlk) store pairs for newly
// completed whole blocks up to nextPos for reqID.
func (w *servePPWavePP) queueStores(reqID int64, nextPos int) [][]int32 {
	w.mu.Lock()
	defer w.mu.Unlock()

	req := w.reqs[reqID]
	if req == nil {
		return nil
	}
	upTo := min(nextPos/w.blockSize, req.wholeBlocks)
	if upTo <= req.storedBlocks {
		return nil
	}
	count := upTo - req.storedBlocks
	storePairs := make([][]int32, w.numStages)
	for s := range w.numStages {
		pairs := make([]int32, 0, 2*count)
		for b := req.storedBlocks; b < upTo; b++ {
			pairs = append(pairs, int32(b), int32(req.tables[s][b]))
		}
		storePairs[s] = pairs
	}
	req.storedBlocks = upTo
	w.storedBlocks.Add(uint64(count))
	return storePairs
}

// onStepCompleted advances each participating prompt request's pipeline wave
// across all stages and runs live invariant checks when enabled.
func (w *servePPWavePP) onStepCompleted(promptReqIDs []int64) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	for _, id := range promptReqIDs {
		if _, ok := w.reqs[id]; !ok {
			continue
		}
		for s := range w.numStages {
			if _, err := w.coord.AdvanceWave(id, s); err != nil {
				return err
			}
		}
	}
	return w.checkInvariantsLocked("after AdvanceWave")
}

// endPrompt finishes or cancels reqID depending on completed. Calling endPrompt
// for an unknown reqID (e.g., a prompt cancelled before preparePrompt ran) is a
// no-op.
func (w *servePPWavePP) endPrompt(reqID int64, completed bool) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	req := w.reqs[reqID]
	if req == nil {
		return nil
	}
	delete(w.reqs, reqID)

	if completed && req.storedBlocks == req.wholeBlocks {
		if err := w.coord.Finish(reqID); err != nil {
			return err
		}
		w.finishedReqs.Add(1)
		return w.checkInvariantsLocked("after Finish")
	}
	if err := w.coord.Cancel(reqID); err != nil && !errors.Is(err, wavepp.ErrRequestNotFound) {
		return err
	}
	w.cancelledReqs.Add(1)
	return w.checkInvariantsLocked("after Cancel")
}

// counters returns cumulative WavePP prefix-cache hit statistics.
func (w *servePPWavePP) counters() (hitsTokens, totalTokens uint64, hitRate float64) {
	if w == nil {
		return 0, 0, 0
	}
	hitsTokens = w.hitsTokens.Load()
	totalTokens = w.totalTokens.Load()
	if totalTokens > 0 {
		hitRate = float64(hitsTokens) / float64(totalTokens)
	}
	return hitsTokens, totalTokens, hitRate
}

// firstCachedPoolBlock returns the physical pool block ID of the first cached
// block for prefix tokens on stage, for negative-control testing.
func (w *servePPWavePP) firstCachedPoolBlock(stage int, tokens []int32) (int, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if stage < 0 || stage >= w.numStages || len(tokens) < w.blockSize {
		return -1, false
	}
	adm, err := w.coord.Admit(-999999, tokens)
	if err != nil {
		return -1, false
	}
	defer func() { _ = w.coord.Cancel(-999999) }()
	if adm.Endpoint == 0 {
		return -1, false
	}
	tbl, err := w.coord.MaterializeStage(-999999, stage)
	if err != nil || len(tbl) == 0 {
		return -1, false
	}
	return tbl[0], true
}

// drainAndVerify cancels any remaining live requests, evicts the shared
// RadixTree and all per-stage caches, and verifies zero leaked pins, zero
// leaked physical blocks, and zero live invariant errors.
func (w *servePPWavePP) drainAndVerify() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	var err error
	for id := range w.reqs {
		err = errors.Join(err, w.coord.Cancel(id))
		delete(w.reqs, id)
	}
	if _, e := w.coord.EvictTree(w.coord.Tree().Len() + 16); e != nil {
		err = errors.Join(err, e)
	}
	for s := range w.numStages {
		if _, e := w.coord.EvictStage(s, w.coord.Allocator(s).TotalBlocks()); e != nil {
			err = errors.Join(err, e)
		}
	}
	if e := w.coord.CheckInvariants(); e != nil {
		err = errors.Join(err, e)
	}
	if got := w.coord.Tree().Len(); got != 0 {
		err = errors.Join(err, fmt.Errorf("serve pp wavepp drain: RadixTree.Len() = %d, want 0", got))
	}
	for s := range w.numStages {
		a := w.coord.Allocator(s)
		if a.NumFreeBlocks() != a.TotalBlocks() {
			err = errors.Join(err, fmt.Errorf("serve pp wavepp drain: stage %d NumFreeBlocks() = %d, want %d", s, a.NumFreeBlocks(), a.TotalBlocks()))
		}
	}
	if w.invariantErr != nil {
		err = errors.Join(err, w.invariantErr)
	}
	return err
}
