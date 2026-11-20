// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/budget"
	"github.com/tmc/fuzztape/sched"
	"github.com/tmc/fuzztape/stats"

	"github.com/tmc/lib/examples/internal/wavepp"
)

// sharedPromptRoots builds deterministic prefix roots so fuzztape inputs
// frequently trigger prefix reuse, partial matches, victim substitution, and
// cross-stage reconciliation.
func sharedPromptRoots(blockSize int) [][]int32 {
	return [][]int32{
		makeTokens(1, blockSize*2),
		makeTokens(2, blockSize*2),
		makeTokens(3, blockSize),
	}
}

func drawPrompt(t *fuzztape.Tape, blockSize int, roots [][]int32) []int32 {
	var p []int32
	if t.IntN(4) != 0 {
		r := fuzztape.Pick(t, roots)
		maxBlocks := len(r) / blockSize
		takeBlocks := 1 + t.IntN(maxBlocks)
		p = append(p, r[:takeBlocks*blockSize]...)
	}
	extra := 1 + t.IntN(blockSize*3)
	base := int32(100 + t.IntN(6)*10)
	for i := range extra {
		p = append(p, base+int32(i))
	}
	return p
}

func drawStagesConfig(t *fuzztape.Tape) (int, []wavepp.StageConfig) {
	p := 2 + t.IntN(3) // P in {2, 3, 4}
	blockSize := fuzztape.Pick(t, []int{2, 4, 8})
	layers := make([]int, p)
	for i := range p {
		layers[i] = 4 + (i+1)*3 // unequal per-stage layer counts
	}
	caps, err := wavepp.StageBlocksFromMemory(layers, 1200, 10)
	if err != nil {
		panic(err)
	}
	stages := make([]wavepp.StageConfig, p)
	for i := range p {
		total := max(6, caps[i]/2)
		floor := t.IntN(2)
		if floor >= total-2 {
			floor = 0
		}
		stages[i] = wavepp.StageConfig{
			Layers:        layers[i],
			TotalBlocks:   total,
			CapacityFloor: floor,
		}
	}
	return blockSize, stages
}

type machineReq struct {
	id     int64
	mat    []bool
	waves  []int
	maxWav int
}

type machineState struct {
	coord     *wavepp.Coordinator
	ledger    *budget.Ledger
	p         int
	blockSize int
	roots     [][]int32
	live      []*machineReq
	nextID    int64
}

func (s *machineState) removeLive(idx int) {
	s.live[idx] = s.live[len(s.live)-1]
	s.live = s.live[:len(s.live)-1]
}

func (s *machineState) allMaterialized(r *machineReq) bool {
	for stage := range s.p {
		if !r.mat[stage] {
			return false
		}
	}
	return true
}

func (s *machineState) checkLedger(t *fuzztape.T) {
	t.Helper()
	snaps := s.coord.Snapshot()
	var wantFreeEsc, wantVictimEsc, wantCached, wantSeqs int
	for _, sn := range snaps {
		wantFreeEsc += sn.FreeEscrowed
		wantVictimEsc += sn.VictimEscrows
		wantCached += sn.CachedBlocks
		wantSeqs += sn.ActiveSeqs
	}
	if got := s.ledger.Outstanding("escrow-free"); got != wantFreeEsc {
		t.Fatalf("ledger escrow-free=%d, want %d", got, wantFreeEsc)
	}
	if got := s.ledger.Outstanding("escrow-victim"); got != wantVictimEsc {
		t.Fatalf("ledger escrow-victim=%d, want %d", got, wantVictimEsc)
	}
	if got := s.ledger.Outstanding("cache-pin"); got != wantCached {
		t.Fatalf("ledger cache-pin=%d, want %d", got, wantCached)
	}
	if got := s.ledger.Outstanding("seq-alloc"); got != wantSeqs {
		t.Fatalf("ledger seq-alloc=%d, want %d", got, wantSeqs)
	}
}

func (s *machineState) drain(t *fuzztape.T) {
	t.Helper()
	for len(s.live) > 0 {
		r := s.live[len(s.live)-1]
		s.live = s.live[:len(s.live)-1]
		if err := s.coord.Cancel(r.id); err != nil {
			t.Errorf("drain Cancel(%d): %v", r.id, err)
		}
	}
	if _, err := s.coord.EvictTree(s.coord.Tree().Len() + 16); err != nil {
		t.Errorf("drain EvictTree: %v", err)
	}
	for stage := range s.p {
		if _, err := s.coord.EvictStage(stage, s.coord.Allocator(stage).TotalBlocks()); err != nil {
			t.Errorf("drain EvictStage(%d): %v", stage, err)
		}
	}
	if err := s.coord.CheckInvariants(); err != nil {
		t.Errorf("drain CheckInvariants: %v", err)
	}
	if got := s.coord.Tree().Len(); got != 0 {
		t.Errorf("drain RadixTree.Len() = %d, want 0", got)
	}
	for stage := range s.p {
		a := s.coord.Allocator(stage)
		if a.NumFreeBlocks() != a.TotalBlocks() {
			t.Errorf("drain stage %d NumFreeBlocks() = %d, want %d", stage, a.NumFreeBlocks(), a.TotalBlocks())
		}
	}
}

func hasCachedBlocks(c *wavepp.Coordinator) bool {
	for _, sn := range c.Snapshot() {
		if sn.CachedBlocks > 0 {
			return true
		}
	}
	return false
}

// waveppMachine builds the sequential fuzztape.Machine over admit, cancel,
// evict, finish, and wave-advance (plus stage materialization) with
// budget.Ledger tracking leases, escrows, and pins.
func waveppMachine() fuzztape.Machine[*machineState] {
	return waveppMachineWithMode("FuzzWavePPMachine", false)
}

func waveppMachineWithMode(name string, multiBlock bool) fuzztape.Machine[*machineState] {
	return fuzztape.Machine[*machineState]{
		Name:   name,
		MaxOps: 96,
		Init: func(t *fuzztape.T) *machineState {
			blockSize, stages := drawStagesConfig(t.Tape)
			ledger := new(budget.Ledger)
			c, err := wavepp.NewCoordinator(wavepp.Config{
				BlockSize:       blockSize,
				Stages:          stages,
				MaxNodes:        128,
				Ledger:          ledger,
				MultiBlockNodes: multiBlock,
			})
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			st := &machineState{
				coord:     c,
				ledger:    ledger,
				p:         len(stages),
				blockSize: blockSize,
				roots:     sharedPromptRoots(blockSize),
				nextID:    1,
			}
			// LIFO cleanups: Balanced runs LAST, after drain finishes.
			ledger.Balanced(t)
			t.Cleanup(func() { st.drain(t) })
			return st
		},
		Ops: []fuzztape.Op[*machineState]{
			{
				Name:   "admit",
				Weight: 3,
				Apply: func(t *fuzztape.T, s *machineState) {
					id := s.nextID
					s.nextID++
					tokens := drawPrompt(t.Tape, s.blockSize, s.roots)
					if _, err := s.coord.Admit(id, tokens); err != nil {
						if errors.Is(err, wavepp.ErrInsufficientCapacity) ||
							errors.Is(err, wavepp.ErrCapacityFloor) ||
							errors.Is(err, wavepp.ErrNoVictimReplacement) ||
							errors.Is(err, wavepp.ErrAdmissionCap) {
							t.Reject("admit rejected: %v", err)
						}
						t.Fatalf("Admit(%d) unexpected error: %v", id, err)
					}
					s.live = append(s.live, &machineReq{
						id:     id,
						mat:    make([]bool, s.p),
						waves:  make([]int, s.p),
						maxWav: 1 + t.IntN(2),
					})
				},
			},
			{
				Name:   "wave-advance",
				Weight: 6,
				When:   func(s *machineState) bool { return len(s.live) > 0 },
				Apply: func(t *fuzztape.T, s *machineState) {
					r := fuzztape.Pick(t.Tape, s.live)
					var unmat []int
					for st := range s.p {
						if !r.mat[st] {
							unmat = append(unmat, st)
						}
					}
					var waveElig []int
					for st := range s.p {
						if r.mat[st] && r.waves[st] < r.maxWav && (st == 0 || r.waves[st-1] > r.waves[st]) {
							waveElig = append(waveElig, st)
						}
					}
					if len(unmat) == 0 && len(waveElig) == 0 {
						t.Reject("request %d completed all waves", r.id)
					}
					if len(unmat) > 0 && (len(waveElig) == 0 || t.Bool()) {
						stage := fuzztape.Pick(t.Tape, unmat)
						if _, err := s.coord.MaterializeStage(r.id, stage); err != nil {
							t.Fatalf("MaterializeStage(%d, %d) failed (admitted must not OOM): %v", r.id, stage, err)
						}
						r.mat[stage] = true
						return
					}
					stage := fuzztape.Pick(t.Tape, waveElig)
					w, err := s.coord.AdvanceWave(r.id, stage)
					if err != nil {
						t.Fatalf("AdvanceWave(%d, %d): %v", r.id, stage, err)
					}
					r.waves[stage] = w
				},
			},
			{
				Name:   "finish",
				Weight: 4,
				When: func(s *machineState) bool {
					for _, r := range s.live {
						if s.allMaterialized(r) {
							return true
						}
					}
					return false
				},
				Apply: func(t *fuzztape.T, s *machineState) {
					var ready []int
					for i, r := range s.live {
						if s.allMaterialized(r) {
							ready = append(ready, i)
						}
					}
					idx := fuzztape.Pick(t.Tape, ready)
					id := s.live[idx].id
					if err := s.coord.Finish(id); err != nil {
						t.Fatalf("Finish(%d): %v", id, err)
					}
					s.removeLive(idx)
				},
			},
			{
				Name:   "cancel",
				Weight: 1,
				When:   func(s *machineState) bool { return len(s.live) > 0 },
				Apply: func(t *fuzztape.T, s *machineState) {
					idx := t.IntN(len(s.live))
					id := s.live[idx].id
					if err := s.coord.Cancel(id); err != nil {
						t.Fatalf("Cancel(%d): %v", id, err)
					}
					s.removeLive(idx)
				},
			},
			{
				Name:   "evict",
				Weight: 2,
				When:   func(s *machineState) bool { return hasCachedBlocks(s.coord) },
				Apply: func(t *fuzztape.T, s *machineState) {
					n := 1 + t.IntN(3)
					if t.Bool() {
						stage := t.IntN(s.p)
						ev, err := s.coord.EvictStage(stage, n)
						if err != nil {
							t.Fatalf("EvictStage(%d, %d): %v", stage, n, err)
						}
						if ev == 0 {
							t.Reject("stage %d had no evictable blocks", stage)
						}
					} else {
						ev, err := s.coord.EvictTree(n)
						if err != nil {
							t.Fatalf("EvictTree(%d): %v", n, err)
						}
						if ev == 0 {
							t.Reject("shared tree had no evictable leaves")
						}
					}
				},
			},
		},
		Check: func(t *fuzztape.T, s *machineState) {
			if err := s.coord.CheckInvariants(); err != nil {
				t.Fatalf("invariant violation: %v", err)
			}
			s.checkLedger(t)
		},
	}
}

func TestWavePPMachine(t *testing.T) {
	m := waveppMachine()
	wrapped, rep := stats.Wrap(m.Ops)
	m.Ops = wrapped
	m.Run(t, 200)
	rep.Log(t)
	if missing := rep.Missing(); len(missing) > 0 {
		t.Fatalf("fuzztape machine never applied ops: %v", missing)
	}
}

// TestWavePPMachineMultiBlock runs the full fuzztape Machine with
// Config.MultiBlockNodes enabled (matching llama-infer/prefix_cache_paged.go
// multi-block RadixTree segment granularity), verifying all WavePP invariants
// and zero resource leaks across node splits and multi-block leaf evictions.
func TestWavePPMachineMultiBlock(t *testing.T) {
	m := waveppMachineWithMode("", true)
	wrapped, rep := stats.Wrap(m.Ops)
	m.Ops = wrapped
	m.Run(t, 200)
	rep.Log(t)
	if missing := rep.Missing(); len(missing) > 0 {
		t.Fatalf("multi-block fuzztape machine never applied ops: %v", missing)
	}
}

func FuzzWavePPMachine(f *testing.F) {
	waveppMachine().Fuzz(f)
}

// schedState drives concurrent goroutine interleavings under fuzztape/sched
// inside a testing/synctest bubble (Machine.Bubble = true).
type schedState struct {
	coord     *wavepp.Coordinator
	ledger    *budget.Ledger
	sc        *sched.Scheduler
	p         int
	blockSize int
	roots     [][]int32

	mu       sync.Mutex
	nextID   int64
	active   map[int64]*schedReq
	activeID []int64
}

type schedReq struct {
	id         int64
	committed  bool
	mat        []bool
	waves      []int
	maxWav     int
	waveSpawn  bool
	terminated bool
}

func (s *schedState) trackAdd(id int64, maxWav int) *schedReq {
	s.mu.Lock()
	defer s.mu.Unlock()
	r := &schedReq{
		id:     id,
		mat:    make([]bool, s.p),
		waves:  make([]int, s.p),
		maxWav: maxWav,
	}
	s.active[id] = r
	s.activeID = append(s.activeID, id)
	return r
}

func (s *schedState) trackRemove(id int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if r, ok := s.active[id]; ok {
		r.terminated = true
		delete(s.active, id)
	}
	for i, x := range s.activeID {
		if x == id {
			s.activeID[i] = s.activeID[len(s.activeID)-1]
			s.activeID = s.activeID[:len(s.activeID)-1]
			break
		}
	}
}

func (s *schedState) snapshotIDs(pred func(*schedReq) bool) []int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []int64
	for _, id := range s.activeID {
		if r := s.active[id]; r != nil && !r.terminated && pred(r) {
			out = append(out, id)
		}
	}
	return out
}

func (s *schedState) drain(t *fuzztape.T) {
	t.Helper()
	ids := s.snapshotIDs(func(*schedReq) bool { return true })
	for _, id := range ids {
		if err := s.coord.Cancel(id); err != nil && !errors.Is(err, wavepp.ErrRequestNotFound) {
			t.Errorf("sched drain Cancel(%d): %v", id, err)
		}
		s.trackRemove(id)
	}
	if _, err := s.coord.EvictTree(s.coord.Tree().Len() + 16); err != nil {
		t.Errorf("sched drain EvictTree: %v", err)
	}
	for stage := range s.p {
		if _, err := s.coord.EvictStage(stage, s.coord.Allocator(stage).TotalBlocks()); err != nil {
			t.Errorf("sched drain EvictStage(%d): %v", stage, err)
		}
	}
	if err := s.coord.CheckInvariants(); err != nil {
		t.Errorf("sched drain CheckInvariants: %v", err)
	}
	if got := s.coord.Tree().Len(); got != 0 {
		t.Errorf("sched drain RadixTree.Len() = %d, want 0", got)
	}
	for stage := range s.p {
		a := s.coord.Allocator(stage)
		if a.NumFreeBlocks() != a.TotalBlocks() {
			t.Errorf("sched drain stage %d NumFreeBlocks() = %d, want %d", stage, a.NumFreeBlocks(), a.TotalBlocks())
		}
	}
}

// waveppSchedMachine uses fuzztape/sched + Machine.Bubble to deterministically
// interleave concurrent staged-admission goroutines, pipeline wave-advance
// goroutines, cancellations, evictions, and finishes.
func waveppSchedMachine() fuzztape.Machine[*schedState] {
	stepOp := sched.StepOp("sched-step", func(s *schedState) *sched.Scheduler { return s.sc })
	stepOp.Weight = 12

	return fuzztape.Machine[*schedState]{
		Name:   "FuzzWavePPSched",
		Bubble: true,
		MaxOps: 120,
		Init: func(t *fuzztape.T) *schedState {
			blockSize, stages := drawStagesConfig(t.Tape)
			ledger := new(budget.Ledger)
			c, err := wavepp.NewCoordinator(wavepp.Config{
				BlockSize: blockSize,
				Stages:    stages,
				MaxNodes:  128,
				Ledger:    ledger,
			})
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			st := &schedState{
				coord:     c,
				ledger:    ledger,
				p:         len(stages),
				blockSize: blockSize,
				roots:     sharedPromptRoots(blockSize),
				nextID:    1,
				active:    make(map[int64]*schedReq),
			}
			// Optionally warm the prefix cache deterministically from the tape
			// so concurrent admits, evictions, victim substitutions, and
			// cross-stage reconciliations fire even on short inputs.
			if t.Bool() {
				seedID := st.nextID
				st.nextID++
				seedToks := append(slices.Clone(st.roots[0]), int32(77))
				if _, err := c.Admit(seedID, seedToks); err == nil {
					for stage := range st.p {
						if _, err := c.MaterializeStage(seedID, stage); err != nil {
							t.Fatalf("warm MaterializeStage(%d, %d): %v", seedID, stage, err)
						}
					}
					if err := c.Finish(seedID); err != nil {
						t.Fatalf("warm Finish(%d): %v", seedID, err)
					}
				}
			}
			// LIFO cleanup order:
			//  1. sc.Settle() runs FIRST (registered last by sched.New)
			//  2. st.drain(t) runs SECOND (after all goroutines settled)
			//  3. ledger.Balanced(t) runs LAST (verifies zero leaked leases/escrows/pins)
			ledger.Balanced(t)
			t.Cleanup(func() { st.drain(t) })
			st.sc = sched.New(t)
			return st
		},
		Ops: []fuzztape.Op[*schedState]{
			{
				Name:   "admit",
				Weight: 3,
				When:   func(s *schedState) bool { return s.sc.Parked() < 4 },
				Apply: func(t *fuzztape.T, s *schedState) {
					s.mu.Lock()
					id := s.nextID
					s.nextID++
					s.mu.Unlock()
					tokens := drawPrompt(t.Tape, s.blockSize, s.roots)
					if _, err := s.coord.BeginAdmit(id, tokens); err != nil {
						t.Reject("BeginAdmit(%d): %v", id, err)
					}
					maxWav := 1 + t.IntN(2)
					req := s.trackAdd(id, maxWav)

					// Spawn a scheduled goroutine that yields at the key cross-stage
					// boundaries (between stage 0 lease and downstream lease, and
					// between escrow and commit) so cancel/evict/admit/wave interleave.
					s.sc.Go(fmt.Sprintf("admit-%d", id), func() {
						bMax := wavepp.MaxReuseBlocks(len(tokens), s.blockSize)
						converged := false
						for range bMax + 1 {
							for stage := range s.p {
								if _, err := s.coord.LeaseStage(id, stage); err != nil {
									if !errors.Is(err, wavepp.ErrRequestNotFound) {
										_ = s.coord.AbortAdmit(id)
									}
									s.trackRemove(id)
									return
								}
								if stage == 0 {
									s.sc.Yield()
								}
							}
							_, done, err := s.coord.ReconcileRound(id)
							if err != nil {
								if !errors.Is(err, wavepp.ErrRequestNotFound) {
									_ = s.coord.AbortAdmit(id)
								}
								s.trackRemove(id)
								return
							}
							if done {
								converged = true
								break
							}
							s.sc.Yield()
						}
						if !converged {
							_ = s.coord.AbortAdmit(id)
							s.trackRemove(id)
							return
						}
						for stage := range s.p {
							if err := s.coord.EscrowStage(id, stage); err != nil {
								if !errors.Is(err, wavepp.ErrRequestNotFound) {
									_ = s.coord.AbortAdmit(id)
								}
								s.trackRemove(id)
								return
							}
						}
						s.sc.Yield()
						if _, err := s.coord.CommitAdmit(id); err != nil {
							s.trackRemove(id)
							return
						}
						s.mu.Lock()
						if !req.terminated {
							req.committed = true
						}
						s.mu.Unlock()
					})
				},
			},
			{
				Name:   "wave-advance",
				Weight: 5,
				When: func(s *schedState) bool {
					return len(s.snapshotIDs(func(r *schedReq) bool { return r.committed && !r.waveSpawn })) > 0
				},
				Apply: func(t *fuzztape.T, s *schedState) {
					ids := s.snapshotIDs(func(r *schedReq) bool { return r.committed && !r.waveSpawn })
					id := fuzztape.Pick(t.Tape, ids)
					s.mu.Lock()
					req := s.active[id]
					if req == nil || req.terminated || req.waveSpawn {
						s.mu.Unlock()
						t.Reject("request %d no longer eligible for wave worker", id)
					}
					req.waveSpawn = true
					s.mu.Unlock()

					// Spawn pipeline worker yielding between stage materializations and waves.
					s.sc.Go(fmt.Sprintf("wave-%d", id), func() {
						for stage := range s.p {
							if _, err := s.coord.MaterializeStage(id, stage); err != nil {
								if errors.Is(err, wavepp.ErrRequestNotFound) {
									return // cancelled mid-wave
								}
								t.Errorf("MaterializeStage(%d, %d) unexpected error: %v", id, stage, err)
								return
							}
							s.mu.Lock()
							req.mat[stage] = true
							s.mu.Unlock()
							s.sc.Yield()
						}
						for w := range req.maxWav {
							for stage := range s.p {
								if _, err := s.coord.AdvanceWave(id, stage); err != nil {
									if errors.Is(err, wavepp.ErrRequestNotFound) {
										return // cancelled mid-wave
									}
									t.Errorf("AdvanceWave(%d, %d) wave %d error: %v", id, stage, w+1, err)
									return
								}
								s.mu.Lock()
								req.waves[stage] = w + 1
								s.mu.Unlock()
							}
							s.sc.Yield()
						}
					})
				},
			},
			{
				Name:   "cancel",
				Weight: 1,
				When: func(s *schedState) bool {
					return len(s.snapshotIDs(func(*schedReq) bool { return true })) > 0
				},
				Apply: func(t *fuzztape.T, s *schedState) {
					ids := s.snapshotIDs(func(*schedReq) bool { return true })
					id := fuzztape.Pick(t.Tape, ids)
					if err := s.coord.Cancel(id); err != nil {
						if errors.Is(err, wavepp.ErrRequestNotFound) {
							t.Reject("request %d already gone", id)
						}
						t.Fatalf("Cancel(%d): %v", id, err)
					}
					s.trackRemove(id)
				},
			},
			{
				Name:   "finish",
				Weight: 6,
				When: func(s *schedState) bool {
					return len(s.snapshotIDs(func(r *schedReq) bool {
						for st := range s.p {
							if !r.mat[st] {
								return false
							}
						}
						return r.committed
					})) > 0
				},
				Apply: func(t *fuzztape.T, s *schedState) {
					ids := s.snapshotIDs(func(r *schedReq) bool {
						for st := range s.p {
							if !r.mat[st] {
								return false
							}
						}
						return r.committed
					})
					id := fuzztape.Pick(t.Tape, ids)
					if err := s.coord.Finish(id); err != nil {
						if errors.Is(err, wavepp.ErrRequestNotFound) {
							t.Reject("request %d already gone", id)
						}
						t.Fatalf("Finish(%d): %v", id, err)
					}
					s.trackRemove(id)
				},
			},
			{
				Name:   "evict",
				Weight: 4,
				When:   func(s *schedState) bool { return hasCachedBlocks(s.coord) },
				Apply: func(t *fuzztape.T, s *schedState) {
					n := 1 + t.IntN(3)
					if t.Bool() {
						var cachedStages []int
						for _, sn := range s.coord.Snapshot() {
							if sn.CachedBlocks > 0 {
								cachedStages = append(cachedStages, sn.Stage)
							}
						}
						if len(cachedStages) == 0 {
							t.Reject("no stage has cached blocks")
						}
						stage := fuzztape.Pick(t.Tape, cachedStages)
						ev, err := s.coord.EvictStage(stage, n)
						if err != nil {
							t.Fatalf("EvictStage(%d, %d): %v", stage, n, err)
						}
						if ev == 0 {
							t.Reject("stage %d no evictable blocks", stage)
						}
					} else {
						ev, err := s.coord.EvictTree(n)
						if err != nil {
							t.Fatalf("EvictTree(%d): %v", n, err)
						}
						if ev == 0 {
							t.Reject("tree no evictable leaves")
						}
					}
				},
			},
			stepOp,
		},
		Check: func(t *fuzztape.T, s *schedState) {
			if err := s.coord.CheckInvariants(); err != nil {
				t.Fatalf("invariant violation under schedule [%s]: %v", s.sc.String(), err)
			}
		},
	}
}

func TestWavePPSchedInterleaving(t *testing.T) {
	m := waveppSchedMachine()
	wrapped, rep := stats.Wrap(m.Ops)
	m.Ops = wrapped
	m.Run(t, 200)
	rep.Log(t)
	if missing := rep.Missing(); len(missing) > 0 {
		t.Fatalf("sched machine never applied ops: %v", missing)
	}
}

// TestWavePPSchedReplayDeterministic verifies that under fuzztape v0.3.0,
// replaying the same input in 100 fresh synctest bubbles yields the exact same
// goroutine schedule and post-settle coordinator state 100/100 times (covering
// the v0.2.0 spawn-order nondeterminism fix when multiple goroutines park in
// the same quiescent interval).
func TestWavePPSchedReplayDeterministic(t *testing.T) {
	const runs = 100

	t.Run("machine-replay", func(t *testing.T) {
		input := []byte{
			1, 1, 0, 1, // P=3, blockSize=4, floor=0, warm=true
			0, 1, 0, 1, 4, 2, 0, // admit-2
			0, 1, 1, 1, 3, 1, 0, // admit-3 (both parked concurrently before stepping)
			0, 2, 0, 1, 5, 3, 1, // admit-4
			18, 1, 18, 0, 18, 2, 18, 1, 18, 0, 18, 1, 18, 0, 18, 0,
			5, 0, 18, 1, 18, 0, 18, 1, 18, 0,
			12, 1, 1, 1, 18, 0, 18, 0, 18, 0, 18, 0,
			8, 0, 10, 0, 18, 0, 18, 0, 18, 0, 18, 0,
			18, 0, 18, 0, 18, 0, 18, 0, 18, 0, 18, 0,
		}
		seenSched := make(map[string]int)
		seenState := make(map[string]int)
		var firstOrder []string
		for range runs {
			var gotOrder []string
			var gotState string
			m := waveppSchedMachine()
			origInit := m.Init
			m.Init = func(ft *fuzztape.T) *schedState {
				// Register capture cleanup BEFORE origInit; wait — origInit registers
				// drain then Settle. So register capture INSIDE a wrapper right after
				// drain is registered by capturing post-drain Stats + Schedule!
				var st *schedState
				ft.Cleanup(func() {
					gotOrder = st.sc.Order()
					gotState = fmt.Sprintf("%+v|%v", st.coord.Stats(), st.coord.Snapshot())
				})
				st = origInit(ft)
				return st
			}
			if !m.Replay(t, input) {
				t.Fatalf("replay failed")
			}
			if firstOrder == nil {
				firstOrder = gotOrder
			}
			seenSched[strings.Join(gotOrder, " ")]++
			seenState[gotState]++
		}
		if len(firstOrder) < 6 {
			t.Fatalf("schedule too short (%d steps: %v); test must exercise multi-goroutine interleaving", len(firstOrder), firstOrder)
		}
		if len(seenSched) != 1 {
			t.Fatalf("1 input produced %d distinct schedules in %d bubbles, want 1: %v", len(seenSched), runs, seenSched)
		}
		if len(seenState) != 1 {
			t.Fatalf("1 input produced %d distinct final states in %d bubbles, want 1: %v", len(seenState), runs, seenState)
		}
		t.Logf("100/100 identical schedules (%d steps): %s", len(firstOrder), strings.Join(firstOrder, " "))
	})

	t.Run("simultaneous-admit-burst", func(t *testing.T) {
		// Spawn 6 concurrent admission goroutines in Init before any Step runs,
		// directly testing fuzztape v0.3.0's spawn-order tie-breaking when all 6
		// goroutines race to park in the same quiescent interval.
		input := []byte{0, 5, 0, 2, 0, 4, 0, 1, 0, 3, 0, 0, 0, 4, 0, 2, 0, 1, 0, 3, 0, 0, 0, 2, 0, 1, 0, 0}
		seenSched := make(map[string]int)
		seenEvents := make(map[string]int)
		var sample string
		for range runs {
			var events []string
			var gotSched string
			m := fuzztape.Machine[*sched.Scheduler]{
				Bubble: true,
				Init: func(ft *fuzztape.T) *sched.Scheduler {
					ledger := new(budget.Ledger)
					c, err := wavepp.NewCoordinator(wavepp.Config{
						BlockSize: 4,
						Ledger:    ledger,
						Stages: []wavepp.StageConfig{
							{Layers: 6, TotalBlocks: 16, CapacityFloor: 1},
							{Layers: 10, TotalBlocks: 12, CapacityFloor: 1},
							{Layers: 16, TotalBlocks: 10, CapacityFloor: 1},
						},
					})
					if err != nil {
						ft.Fatalf("NewCoordinator: %v", err)
					}
					// Seed shared prefix so all 6 burst admissions compete for reuse + escrow.
					seedToks := makeTokens(1, 9)
					if _, err := c.Admit(1, seedToks); err != nil {
						ft.Fatalf("seed Admit: %v", err)
					}
					for s := range 3 {
						if _, err := c.MaterializeStage(1, s); err != nil {
							ft.Fatalf("seed MaterializeStage: %v", err)
						}
					}
					if err := c.Finish(1); err != nil {
						ft.Fatalf("seed Finish: %v", err)
					}

					var sc *sched.Scheduler
					ledger.Balanced(ft)
					ft.Cleanup(func() {
						gotSched = sc.String()
						for id := int64(2); id <= 7; id++ {
							_ = c.Cancel(id)
						}
						_, _ = c.EvictTree(c.Tree().Len() + 16)
						for s := range 3 {
							_, _ = c.EvictStage(s, c.Allocator(s).TotalBlocks())
						}
						if err := c.CheckInvariants(); err != nil {
							ft.Errorf("drain CheckInvariants: %v", err)
						}
					})
					sc = sched.New(ft)

					for i := range 6 {
						id := int64(2 + i)
						toks := append(makeTokens(1, 8), int32(50+i), int32(60+i))
						if _, err := c.BeginAdmit(id, toks); err != nil {
							ft.Fatalf("BeginAdmit(%d): %v", id, err)
						}
						sc.Go(fmt.Sprintf("admit-%d", id), func() {
							events = append(events, fmt.Sprintf("start-%d", id))
							for s := range 3 {
								if _, err := c.LeaseStage(id, s); err != nil {
									_ = c.AbortAdmit(id)
									events = append(events, fmt.Sprintf("abort-lease-%d", id))
									return
								}
								if s == 0 {
									sc.Yield()
								}
							}
							if _, done, err := c.ReconcileRound(id); err != nil || !done {
								_ = c.AbortAdmit(id)
								events = append(events, fmt.Sprintf("abort-rec-%d", id))
								return
							}
							sc.Yield()
							for s := range 3 {
								if err := c.EscrowStage(id, s); err != nil {
									_ = c.AbortAdmit(id)
									events = append(events, fmt.Sprintf("abort-esc-%d", id))
									return
								}
							}
							if _, err := c.CommitAdmit(id); err != nil {
								events = append(events, fmt.Sprintf("abort-commit-%d", id))
								return
							}
							events = append(events, fmt.Sprintf("commit-%d", id))
						})
					}
					return sc
				},
				Ops: []fuzztape.Op[*sched.Scheduler]{
					sched.StepOp("step", func(s *sched.Scheduler) *sched.Scheduler { return s }),
				},
			}
			if !m.Replay(t, input) {
				t.Fatalf("burst replay failed")
			}
			evKey := strings.Join(events, " ")
			if sample == "" {
				sample = gotSched
			}
			seenSched[gotSched]++
			seenEvents[evKey]++
		}
		if len(seenSched) != 1 {
			t.Fatalf("burst input produced %d distinct schedules in %d bubbles, want 1: %v", len(seenSched), runs, seenSched)
		}
		if len(seenEvents) != 1 {
			t.Fatalf("burst input produced %d distinct event traces in %d bubbles, want 1: %v", len(seenEvents), runs, seenEvents)
		}
		t.Logf("100/100 identical burst schedules: %s", sample)
	})
}

func FuzzWavePPSched(f *testing.F) {
	waveppSchedMachine().Fuzz(f)
}

// TestConcurrentRaceStress exercises Coordinator concurrently across real OS
// goroutines (without fuzztape/sched serialization) so `go test -race` verifies
// synchronization alongside the deterministic sched interleavings.
func TestConcurrentRaceStress(t *testing.T) {
	ledger := new(budget.Ledger)
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Ledger:    ledger,
		Stages: []wavepp.StageConfig{
			{Layers: 6, TotalBlocks: 16},
			{Layers: 10, TotalBlocks: 12},
			{Layers: 16, TotalBlocks: 8},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	const workers = 6
	const iters = 30
	var wg sync.WaitGroup
	errCh := make(chan error, workers*4)

	for w := range workers {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := range iters {
				id := int64(worker*1000 + i + 1)
				toks := makeTokens(int32(i%3+1), 9)
				if _, err := c.Admit(id, toks); err != nil {
					continue
				}
				if i%4 == 0 {
					// Cancel mid-wave after stage 0.
					_, _ = c.MaterializeStage(id, 0)
					if err := c.Cancel(id); err != nil {
						errCh <- fmt.Errorf("Cancel(%d): %w", id, err)
						return
					}
					continue
				}
				for s := range 3 {
					if _, err := c.MaterializeStage(id, s); err != nil {
						errCh <- fmt.Errorf("MaterializeStage(%d,%d): %w", id, s, err)
						return
					}
					if _, err := c.AdvanceWave(id, s); err != nil {
						errCh <- fmt.Errorf("AdvanceWave(%d,%d): %w", id, s, err)
						return
					}
				}
				if err := c.Finish(id); err != nil {
					errCh <- fmt.Errorf("Finish(%d): %w", id, err)
					return
				}
				if i%5 == 0 {
					_, _ = c.EvictStage(worker%3, 1)
					_, _ = c.EvictTree(1)
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
	for _, res := range []string{"tree-pin", "stage-lease", "escrow-free", "escrow-victim", "cache-pin", "seq-alloc"} {
		if got := ledger.Outstanding(res); got != 0 {
			t.Fatalf("after concurrent drain ledger %q outstanding=%d, want 0", res, got)
		}
	}
}

func TestWavePPMachineHintIndex(t *testing.T) {
	for _, multi := range []bool{false, true} {
		name := "single-block"
		if multi {
			name = "multi-block"
		}
		t.Run(name, func(t *testing.T) {
			m := fuzztape.Machine[*machineState]{
				Name:   "FuzzWavePPMachineHint-" + name,
				MaxOps: 96,
				Init: func(t *fuzztape.T) *machineState {
					blockSize, stages := drawStagesConfig(t.Tape)
					led := new(budget.Ledger)
					c, err := wavepp.NewCoordinator(wavepp.Config{
						BlockSize:       blockSize,
						Stages:          stages,
						MaxNodes:        128,
						Ledger:          led,
						MultiBlockNodes: multi,
						HintShards:      16,
						HintSalt:        0x5a5a,
					})
					if err != nil {
						t.Fatalf("NewCoordinator: %v", err)
					}
					st := &machineState{
						coord:     c,
						ledger:    led,
						p:         len(stages),
						blockSize: blockSize,
						roots:     sharedPromptRoots(blockSize),
						nextID:    1,
					}
					if t.Bool() {
						seedID := st.nextID
						st.nextID++
						seedToks := append(slices.Clone(st.roots[0]), int32(77))
						if _, err := c.Admit(seedID, seedToks); err == nil {
							for stage := range st.p {
								if _, err := c.MaterializeStage(seedID, stage); err != nil {
									t.Fatalf("warm MaterializeStage(%d, %d): %v", seedID, stage, err)
								}
							}
							if err := c.Finish(seedID); err != nil {
								t.Fatalf("warm Finish(%d): %v", seedID, err)
							}
						}
					}
					led.Balanced(t)
					t.Cleanup(func() {
						st.drain(t)
						for stage := range st.p {
							if n := st.coord.HintIndexLen(stage); n != 0 {
								t.Errorf("stage %d leaked %d hint index entries after drain", stage, n)
							}
						}
					})
					return st
				},
				Ops: []fuzztape.Op[*machineState]{
					{
						Name:   "admit-hint",
						Weight: 3,
						Apply: func(t *fuzztape.T, s *machineState) {
							toks := drawPrompt(t.Tape, s.blockSize, s.roots)
							id := s.nextID
							s.nextID++
							hint, _ := s.coord.HintEndpoint(toks)
							// Deliberately inject stale over-estimates and under-estimates on 50% of calls.
							switch t.Tape.IntN(4) {
							case 0:
								hint += 1 + t.Tape.IntN(3)
							case 1:
								if hint > 0 {
									hint--
								}
							}
							adm, err := s.coord.AdmitWithHint(id, toks, hint)
							if err != nil {
								if errors.Is(err, wavepp.ErrInsufficientCapacity) || errors.Is(err, wavepp.ErrNoVictimReplacement) || errors.Is(err, wavepp.ErrCapacityFloor) || errors.Is(err, wavepp.ErrAdmissionCap) {
									t.Reject("admit-hint rejected: %v", err)
								}
								t.Fatalf("AdmitWithHint(%d, hint=%d) unexpected err: %v", id, hint, err)
							}
							if adm.Endpoint > hint {
								t.Fatalf("AdmitWithHint(%d) endpoint=%d exceeded hint bound %d", id, adm.Endpoint, hint)
							}
							s.live = append(s.live, &machineReq{
								id:     id,
								mat:    make([]bool, s.p),
								waves:  make([]int, s.p),
								maxWav: 1 + t.Tape.IntN(2),
							})
						},
					},
					{
						Name:   "wave-advance",
						Weight: 6,
						When:   func(s *machineState) bool { return len(s.live) > 0 },
						Apply: func(t *fuzztape.T, s *machineState) {
							r := fuzztape.Pick(t.Tape, s.live)
							var unmat []int
							for stage := range s.p {
								if !r.mat[stage] {
									unmat = append(unmat, stage)
								}
							}
							var waveElig []int
							for stage := range s.p {
								if r.mat[stage] && r.waves[stage] < r.maxWav && (stage == 0 || r.waves[stage-1] > r.waves[stage]) {
									waveElig = append(waveElig, stage)
								}
							}
							if len(unmat) == 0 && len(waveElig) == 0 {
								t.Reject("request %d completed all waves", r.id)
							}
							if len(unmat) > 0 && (len(waveElig) == 0 || t.Bool()) {
								stage := fuzztape.Pick(t.Tape, unmat)
								if _, err := s.coord.MaterializeStage(r.id, stage); err != nil {
									t.Fatalf("MaterializeStage(%d,%d): %v", r.id, stage, err)
								}
								r.mat[stage] = true
								return
							}
							stage := fuzztape.Pick(t.Tape, waveElig)
							w, err := s.coord.AdvanceWave(r.id, stage)
							if err != nil {
								t.Fatalf("AdvanceWave(%d,%d): %v", r.id, stage, err)
							}
							r.waves[stage] = w
						},
					},
					{
						Name:   "finish",
						Weight: 3,
						When: func(s *machineState) bool {
							for _, r := range s.live {
								if s.allMaterialized(r) {
									return true
								}
							}
							return false
						},
						Apply: func(t *fuzztape.T, s *machineState) {
							for i, r := range s.live {
								if s.allMaterialized(r) {
									if err := s.coord.Finish(r.id); err != nil {
										t.Fatalf("Finish(%d): %v", r.id, err)
									}
									s.removeLive(i)
									return
								}
							}
						},
					},
					{
						Name:   "cancel",
						Weight: 2,
						When:   func(s *machineState) bool { return len(s.live) > 0 },
						Apply: func(t *fuzztape.T, s *machineState) {
							idx := t.Tape.IntN(len(s.live))
							r := s.live[idx]
							if err := s.coord.Cancel(r.id); err != nil {
								t.Fatalf("Cancel(%d): %v", r.id, err)
							}
							s.removeLive(idx)
						},
					},
					{
						Name:   "evict",
						Weight: 2,
						When:   func(s *machineState) bool { return hasCachedBlocks(s.coord) },
						Apply: func(t *fuzztape.T, s *machineState) {
							if t.Tape.IntN(2) == 0 {
								stage := t.Tape.IntN(s.p)
								if _, err := s.coord.EvictStage(stage, 1+t.Tape.IntN(3)); err != nil {
									t.Fatalf("EvictStage(%d): %v", stage, err)
								}
							} else {
								if _, err := s.coord.EvictTree(1 + t.Tape.IntN(2)); err != nil {
									t.Fatalf("EvictTree: %v", err)
								}
							}
						},
					},
				},
				Check: func(t *fuzztape.T, s *machineState) {
					if err := s.coord.CheckInvariants(); err != nil {
						t.Fatalf("CheckInvariants: %v", err)
					}
					s.checkLedger(t)
				},
			}
			wrapped, rep := stats.Wrap(m.Ops)
			m.Ops = wrapped
			m.Run(t, 200)
			rep.Log(t)
			if missing := rep.Missing(); len(missing) > 0 {
				t.Fatalf("hint-index fuzztape machine (%s) had missing ops: %v", name, missing)
			}
		})
	}
}
