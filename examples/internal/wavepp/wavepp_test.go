// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/examples/internal/wavepp"
	"github.com/tmc/lib/nvidia/x/nn/kv"
)

// makeTokens returns n deterministic tokens with prefix seed.
func makeTokens(tag int32, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = tag*1000 + int32(i)
	}
	return out
}

// mustCheck calls CheckInvariants and fails the test with context on violation.
func mustCheck(t *testing.T, c *wavepp.Coordinator, step string) {
	t.Helper()
	if err := c.CheckInvariants(); err != nil {
		t.Fatalf("after %s: %v", step, err)
	}
}

// drainAndVerifyNoLeaks evicts all cached entries from a drained coordinator
// and verifies that every stage returned 100% of its blocks to free and the
// shared RadixTree has zero remaining nodes.
func drainAndVerifyNoLeaks(t *testing.T, c *wavepp.Coordinator) {
	t.Helper()
	mustCheck(t, c, "before drain")
	if _, err := c.EvictTree(c.Tree().Len() + 16); err != nil {
		t.Fatalf("EvictTree drain: %v", err)
	}
	for s := range c.NumStages() {
		if _, err := c.EvictStage(s, c.Allocator(s).TotalBlocks()); err != nil {
			t.Fatalf("EvictStage(%d) drain: %v", s, err)
		}
	}
	mustCheck(t, c, "after drain")
	if got := c.Tree().Len(); got != 0 {
		t.Fatalf("after full drain RadixTree.Len() = %d, want 0 (leaked RadixTree pin)", got)
	}
	for s := range c.NumStages() {
		a := c.Allocator(s)
		if a.NumFreeBlocks() != a.TotalBlocks() {
			t.Fatalf("after full drain stage %d NumFreeBlocks() = %d, want TotalBlocks() = %d (leaked BlockAllocator pin)",
				s, a.NumFreeBlocks(), a.TotalBlocks())
		}
	}
}

// schedOp is one step of the deterministic interleaving scheduler.
type schedOp struct {
	kind    string // admit, begin, lease, reconcile, escrow, commit, abort, materialize, wave, cancel, finish, evictStage, evictTree
	reqID   int64
	stage   int
	tokens  []int32
	n       int
	wantErr error
	wantEnd int // checked when >= 0 on admit/commit/reconcile
}

func runSchedule(t *testing.T, c *wavepp.Coordinator, ops []schedOp) {
	t.Helper()
	for i, op := range ops {
		label := fmt.Sprintf("step[%d]=%s(req=%d,stage=%d)", i, op.kind, op.reqID, op.stage)
		var err error
		switch op.kind {
		case "admit":
			var adm *wavepp.Admission
			adm, err = c.Admit(op.reqID, op.tokens)
			if err == nil && op.wantEnd >= 0 && adm.Endpoint != op.wantEnd {
				t.Fatalf("%s: endpoint=%d, want %d", label, adm.Endpoint, op.wantEnd)
			}
		case "begin":
			var cand int
			cand, err = c.BeginAdmit(op.reqID, op.tokens)
			if err == nil && op.wantEnd >= 0 && cand != op.wantEnd {
				t.Fatalf("%s: cand=%d, want %d", label, cand, op.wantEnd)
			}
		case "lease":
			var e int
			e, err = c.LeaseStage(op.reqID, op.stage)
			if err == nil && op.wantEnd >= 0 && e != op.wantEnd {
				t.Fatalf("%s: e_s=%d, want %d", label, e, op.wantEnd)
			}
		case "reconcile":
			var e int
			e, _, err = c.ReconcileRound(op.reqID)
			if err == nil && op.wantEnd >= 0 && e != op.wantEnd {
				t.Fatalf("%s: reconciled=%d, want %d", label, e, op.wantEnd)
			}
		case "escrow":
			err = c.EscrowStage(op.reqID, op.stage)
		case "commit":
			var adm *wavepp.Admission
			adm, err = c.CommitAdmit(op.reqID)
			if err == nil && op.wantEnd >= 0 && adm.Endpoint != op.wantEnd {
				t.Fatalf("%s: committed endpoint=%d, want %d", label, adm.Endpoint, op.wantEnd)
			}
		case "abort":
			err = c.AbortAdmit(op.reqID)
		case "materialize":
			_, err = c.MaterializeStage(op.reqID, op.stage)
		case "wave":
			_, err = c.AdvanceWave(op.reqID, op.stage)
		case "cancel":
			err = c.Cancel(op.reqID)
		case "finish":
			err = c.Finish(op.reqID)
		case "evictStage":
			_, err = c.EvictStage(op.stage, op.n)
		case "evictTree":
			_, err = c.EvictTree(op.n)
		default:
			t.Fatalf("%s: unknown op %q", label, op.kind)
		}

		if op.wantErr != nil {
			if !errors.Is(err, op.wantErr) {
				t.Fatalf("%s: err=%v, want %v", label, err, op.wantErr)
			}
		} else if err != nil {
			t.Fatalf("%s: unexpected error: %v", label, err)
		}
		mustCheck(t, c, label)
	}
}

func TestSuffixAndMaxReuseBlocks(t *testing.T) {
	tests := []struct {
		tokens, endpoint, blockSize int
		wantSuf, wantMax            int
	}{
		{0, 0, 4, 0, 0},
		{1, 0, 4, 1, 0},
		{4, 0, 4, 1, 0},
		{5, 0, 4, 2, 1},
		{5, 1, 4, 1, 1},
		{8, 1, 4, 1, 1},
		{9, 2, 4, 1, 2},
		{16, 0, 16, 1, 0},
		{17, 1, 16, 1, 1},
		{32, 1, 16, 1, 1},
		{33, 2, 16, 1, 2},
		{33, 0, 16, 3, 2},
	}
	for _, tt := range tests {
		if got := wavepp.SuffixBlocks(tt.tokens, tt.endpoint, tt.blockSize); got != tt.wantSuf {
			t.Errorf("SuffixBlocks(%d,%d,%d)=%d, want %d", tt.tokens, tt.endpoint, tt.blockSize, got, tt.wantSuf)
		}
		if got := wavepp.MaxReuseBlocks(tt.tokens, tt.blockSize); got != tt.wantMax {
			t.Errorf("MaxReuseBlocks(%d,%d)=%d, want %d", tt.tokens, tt.blockSize, got, tt.wantMax)
		}
	}
}

func TestReconcileLoopConvergence(t *testing.T) {
	tests := []struct {
		name       string
		bMax, e0   int
		report     func(e int) []int
		wantEnd    int
		wantRounds int
		wantErr    bool
	}{
		{
			name:       "immediate-agreement",
			bMax:       4,
			e0:         4,
			report:     func(e int) []int { return []int{e, e, e} },
			wantEnd:    4,
			wantRounds: 1,
		},
		{
			name: "one-mismatch-round",
			bMax: 5,
			e0:   5,
			report: func(e int) []int {
				return []int{e, min(e, 3)}
			},
			wantEnd:    3,
			wantRounds: 2,
		},
		{
			// Stage 0 checkpoints at even {0,2,4,6}; Stage 1 at multiples of 3 {0,3}.
			// 6 -> min(6,3)=3 -> min(2,3)=2 -> min(2,0)=0 -> min(0,0)=0 (4 rounds <= 7).
			name: "multi-round-sparse-checkpoints",
			bMax: 6,
			e0:   6,
			report: func(e int) []int {
				s0 := (e / 2) * 2
				s1 := min(3, (e/3)*3)
				return []int{s0, s1}
			},
			wantEnd:    0,
			wantRounds: 4,
		},
		{
			// Worst-case step-down by 1 per round: takes exactly bMax + 1 rounds.
			name: "worst-case-bmax-plus-one",
			bMax: 5,
			e0:   5,
			report: func(e int) []int {
				if e == 0 {
					return []int{0, 0}
				}
				return []int{e, e - 1}
			},
			wantEnd:    0,
			wantRounds: 6,
		},
		{
			name: "non-monotone-stage-rejected",
			bMax: 4,
			e0:   2,
			report: func(e int) []int {
				return []int{e + 1, e}
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotEnd, gotRounds, err := wavepp.ReconcileLoop(tt.bMax, tt.e0, tt.report)
			if (err != nil) != tt.wantErr {
				t.Fatalf("err=%v, wantErr=%v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if gotEnd != tt.wantEnd || gotRounds != tt.wantRounds {
				t.Fatalf("got (end=%d, rounds=%d), want (%d, %d)", gotEnd, gotRounds, tt.wantEnd, tt.wantRounds)
			}
			if gotRounds > tt.bMax+1 {
				t.Fatalf("rounds %d exceeded B_max+1=%d", gotRounds, tt.bMax+1)
			}
		})
	}
}

func TestDeterministicInterleavingScenarios(t *testing.T) {
	// Shared prefix blocks (B=4):
	// pA = 2 full blocks + 1 tail token (9 tokens -> 3 total blocks, caches 2 blocks)
	// pB = shares 2 blocks with pA, distinct tail (9 tokens -> e=2, N_suf=1)
	// pC = completely disjoint (9 tokens -> 3 total blocks, caches 2 blocks)
	pA := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	pB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}
	pC := []int32{10, 11, 12, 13, 14, 15, 16, 17, 18}
	pD := []int32{20, 21, 22, 23, 24, 25, 26, 27, 28}

	tests := []struct {
		name string
		cfg  wavepp.Config
		ops  []schedOp
	}{
		{
			name: "cross-stage-toctou-lease-holds-across-waves",
			cfg: wavepp.Config{
				BlockSize: 4,
				Stages: []wavepp.StageConfig{
					{Layers: 8, TotalBlocks: 6},
					{Layers: 16, TotalBlocks: 4},
				},
			},
			ops: []schedOp{
				// Seed prefix pA (2 cached blocks on both stages).
				{kind: "admit", reqID: 1, tokens: pA, wantEnd: 0},
				{kind: "materialize", reqID: 1, stage: 0},
				{kind: "materialize", reqID: 1, stage: 1},
				{kind: "finish", reqID: 1},
				// Req 2 matches pA (e=2, N_suf=1). Materializes on stage 0 ONLY.
				{kind: "admit", reqID: 2, tokens: pB, wantEnd: 2},
				{kind: "materialize", reqID: 2, stage: 0},
				{kind: "wave", reqID: 2, stage: 0},
				// Before stage 1 materializes req 2, try to evict on stage 1 and shared tree.
				// Pinned blocks MUST survive!
				{kind: "evictStage", stage: 1, n: 10},
				{kind: "evictTree", n: 10},
				// Stage 1 now materializes req 2 cleanly using still-pinned blocks!
				{kind: "materialize", reqID: 2, stage: 1},
				{kind: "wave", reqID: 2, stage: 1},
				{kind: "finish", reqID: 2},
			},
		},
		{
			name: "escrow-shortfall-fails-all-stages-cleanly",
			cfg: wavepp.Config{
				BlockSize: 4,
				Stages: []wavepp.StageConfig{
					{Layers: 8, TotalBlocks: 8},
					{Layers: 16, TotalBlocks: 3, CapacityFloor: 1}, // only 2 usable blocks!
				},
			},
			ops: []schedOp{
				// pA needs 3 suffix blocks: fits on stage 0 (8) but NOT stage 1 (3-1=2).
				{kind: "admit", reqID: 1, tokens: pA, wantErr: wavepp.ErrInsufficientCapacity, wantEnd: -1},
				// Smaller request (5 tokens = 2 blocks) fits on both stages.
				{kind: "admit", reqID: 2, tokens: pA[:5], wantEnd: 0},
				{kind: "materialize", reqID: 2, stage: 0},
				{kind: "materialize", reqID: 2, stage: 1},
				{kind: "finish", reqID: 2},
			},
		},
		{
			name: "victim-substitution-acquire-before-release",
			cfg: wavepp.Config{
				BlockSize: 4,
				Stages: []wavepp.StageConfig{
					{Layers: 8, TotalBlocks: 6},
					{Layers: 16, TotalBlocks: 5},
				},
			},
			ops: []schedOp{
				// Seed pA (2 blocks cached) and pC (2 blocks cached).
				// Stage 1 (5 total): 4 cached, 1 free.
				{kind: "admit", reqID: 1, tokens: pA, wantEnd: 0},
				{kind: "materialize", reqID: 1, stage: 0},
				{kind: "materialize", reqID: 1, stage: 1},
				{kind: "finish", reqID: 1},
				{kind: "admit", reqID: 2, tokens: pC, wantEnd: 0},
				{kind: "materialize", reqID: 2, stage: 0},
				{kind: "materialize", reqID: 2, stage: 1},
				{kind: "finish", reqID: 2},
				// Req 3 is disjoint (pD, N_suf=3): on stage 1 (1 free, 4 cached),
				// takes 1 free + escrows 2 LRU victims from pA!
				{kind: "admit", reqID: 3, tokens: pD, wantEnd: 0},
				// Now Req 4 matches pA (e=2, N_suf=1) BEFORE Req 3 materializes!
				// Req 4 collides with Req 3's escrowed victims from pA -> substitutes
				// them with pC's 2 cached blocks (acquire v' before release v!),
				// wait: after substitution, Stage 1 has 2 leased (pA) + 2 victims (pC) + 1 free (Req 3) = 5 blocks,
				// so Req 4's own N_suf=1 has 0 blocks left -> Req 4 cleanly fails with ErrInsufficientCapacity,
				// leaving Req 3 fully covered and valid!
				{kind: "admit", reqID: 4, tokens: pB, wantErr: wavepp.ErrInsufficientCapacity, wantEnd: -1},
				// Req 3 still materializes cleanly without OOM!
				{kind: "materialize", reqID: 3, stage: 0},
				{kind: "materialize", reqID: 3, stage: 1},
				{kind: "finish", reqID: 3},
			},
		},
		{
			name: "victim-substitution-succeeds-and-both-materialize",
			cfg: wavepp.Config{
				BlockSize: 4,
				Stages: []wavepp.StageConfig{
					{Layers: 8, TotalBlocks: 7},
					{Layers: 16, TotalBlocks: 6}, // 1 extra block so Req 4 also fits!
				},
			},
			ops: []schedOp{
				{kind: "admit", reqID: 1, tokens: pA, wantEnd: 0},
				{kind: "materialize", reqID: 1, stage: 0},
				{kind: "materialize", reqID: 1, stage: 1},
				{kind: "finish", reqID: 1},
				{kind: "admit", reqID: 2, tokens: pC, wantEnd: 0},
				{kind: "materialize", reqID: 2, stage: 0},
				{kind: "materialize", reqID: 2, stage: 1},
				{kind: "finish", reqID: 2},
				// Stage 1 (6 total): 4 cached (pA:2, pC:2), 2 free.
				// Req 3 (pD, N_suf=3): takes 2 free + escrows 1 victim (from pA).
				{kind: "admit", reqID: 3, tokens: pD, wantEnd: 0},
				// Req 4 (pB, e=2 on pA, N_suf=1): substitutes Req 3's pA victim with a pC block,
				// then escrows the other pC block for Req 4's own N_suf=1! Both fit!
				{kind: "admit", reqID: 4, tokens: pB, wantEnd: 2},
				// Interleave: materialize Req 4 on stage 1 FIRST, Req 3 on stage 0, etc.
				{kind: "materialize", reqID: 4, stage: 1},
				{kind: "materialize", reqID: 3, stage: 0},
				{kind: "materialize", reqID: 4, stage: 0},
				{kind: "materialize", reqID: 3, stage: 1},
				{kind: "finish", reqID: 3},
				{kind: "finish", reqID: 4},
			},
		},
		{
			name: "monotone-reconciliation-unequal-stage-eviction",
			cfg: wavepp.Config{
				BlockSize: 4,
				Stages: []wavepp.StageConfig{
					{Layers: 8, TotalBlocks: 8},
					{Layers: 16, TotalBlocks: 4},
				},
			},
			ops: []schedOp{
				// Seed pA (2 blocks cached on both stages).
				{kind: "admit", reqID: 1, tokens: pA, wantEnd: 0},
				{kind: "materialize", reqID: 1, stage: 0},
				{kind: "materialize", reqID: 1, stage: 1},
				{kind: "finish", reqID: 1},
				// Stage 1 locally evicts 1 leaf block (block 1 of pA); Stage 0 keeps both!
				{kind: "evictStage", stage: 1, n: 1},
				// Step-by-step admission of pB:
				// Shared tree hints e_cand=2; stage 0 leases e_0=2; stage 1 leases e_1=1;
				// reconcile trims stage 0 and tree pin to e'=1; both escrow N_suf(1)=2 and commit!
				{kind: "begin", reqID: 2, tokens: pB, wantEnd: 2},
				{kind: "lease", reqID: 2, stage: 0, wantEnd: 2},
				{kind: "lease", reqID: 2, stage: 1, wantEnd: 1},
				{kind: "reconcile", reqID: 2, wantEnd: 1},
				{kind: "lease", reqID: 2, stage: 0, wantEnd: 1},
				{kind: "lease", reqID: 2, stage: 1, wantEnd: 1},
				{kind: "reconcile", reqID: 2, wantEnd: 1},
				{kind: "escrow", reqID: 2, stage: 0},
				{kind: "escrow", reqID: 2, stage: 1},
				{kind: "commit", reqID: 2, wantEnd: 1},
				{kind: "materialize", reqID: 2, stage: 0},
				{kind: "materialize", reqID: 2, stage: 1},
				{kind: "finish", reqID: 2},
			},
		},
		{
			name: "cancellation-mid-wave-and-pending",
			cfg: wavepp.Config{
				BlockSize: 4,
				Stages: []wavepp.StageConfig{
					{Layers: 8, TotalBlocks: 6},
					{Layers: 12, TotalBlocks: 5},
					{Layers: 16, TotalBlocks: 4},
				},
			},
			ops: []schedOp{
				{kind: "admit", reqID: 1, tokens: pA, wantEnd: 0},
				{kind: "materialize", reqID: 1, stage: 0},
				{kind: "materialize", reqID: 1, stage: 1},
				{kind: "materialize", reqID: 1, stage: 2},
				{kind: "finish", reqID: 1},
				// Cancel while pending (after begin + stage 0 lease).
				{kind: "begin", reqID: 2, tokens: pB, wantEnd: 2},
				{kind: "lease", reqID: 2, stage: 0, wantEnd: 2},
				{kind: "cancel", reqID: 2},
				// Cancel after admit before any stage materializes.
				{kind: "admit", reqID: 3, tokens: pB, wantEnd: 2},
				{kind: "cancel", reqID: 3},
				// Cancel mid-wave: stage 0 materialized, stages 1 & 2 still leased+escrowed.
				{kind: "admit", reqID: 4, tokens: pB, wantEnd: 2},
				{kind: "materialize", reqID: 4, stage: 0},
				{kind: "wave", reqID: 4, stage: 0},
				{kind: "cancel", reqID: 4},
				// Cancel after all stages materialized.
				{kind: "admit", reqID: 5, tokens: pB, wantEnd: 2},
				{kind: "materialize", reqID: 5, stage: 0},
				{kind: "materialize", reqID: 5, stage: 1},
				{kind: "materialize", reqID: 5, stage: 2},
				{kind: "cancel", reqID: 5},
			},
		},
		{
			name: "evict-tree-converts-escrowed-victim-to-free-escrow",
			cfg: wavepp.Config{
				BlockSize: 4,
				Stages: []wavepp.StageConfig{
					{Layers: 8, TotalBlocks: 4},
					{Layers: 8, TotalBlocks: 4},
				},
			},
			ops: []schedOp{
				// Seed pA (2 cached blocks, 2 free on both stages).
				{kind: "admit", reqID: 1, tokens: pA, wantEnd: 0},
				{kind: "materialize", reqID: 1, stage: 0},
				{kind: "materialize", reqID: 1, stage: 1},
				{kind: "finish", reqID: 1},
				// Req 2 (pC, N_suf=3): takes 2 free + escrows 1 victim from pA.
				{kind: "admit", reqID: 2, tokens: pC, wantEnd: 0},
				// External tree eviction evicts pA's leaf (which is Req 2's escrowed victim!).
				// Victim atomically converts to freeEscrow; Req 2 materializes cleanly!
				{kind: "evictTree", n: 2},
				{kind: "materialize", reqID: 2, stage: 0},
				{kind: "materialize", reqID: 2, stage: 1},
				{kind: "finish", reqID: 2},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := wavepp.NewCoordinator(tt.cfg)
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			runSchedule(t, c, tt.ops)
			drainAndVerifyNoLeaks(t, c)
		})
	}
}

func TestMultiRoundReconciliationWithSparseCheckpoints(t *testing.T) {
	// 6 cached blocks (B=2, 13 tokens).
	// Stage 0 checkpoints at even blocks {0,2,4,6}.
	// Stage 1 checkpoints at multiples of 3 capped at 3 {0,3}.
	// 6 -> min(6,3)=3 -> min(2,3)=2 -> min(2,0)=0 -> converged in 4 rounds!
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 2,
		Stages: []wavepp.StageConfig{
			{
				Layers:      8,
				TotalBlocks: 16,
				MaxEndpoint: func(_ int64, cand int) int { return (cand / 2) * 2 },
			},
			{
				Layers:      16,
				TotalBlocks: 16,
				MaxEndpoint: func(_ int64, cand int) int { return min(3, (cand/3)*3) },
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Seed 6 blocks (13 tokens) with a fresh request.
	seed := makeTokens(1, 13)
	if _, err := c.Admit(1, seed); err != nil {
		t.Fatal(err)
	}
	for s := range 2 {
		if _, err := c.MaterializeStage(1, s); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.Finish(1); err != nil {
		t.Fatal(err)
	}
	mustCheck(t, c, "after seed")

	// Second request matches all 6 blocks in RadixTree, reconciles down to 0 in 4 rounds.
	q := append([]int32(nil), seed...)
	q[len(q)-1] = 9999
	adm, err := c.Admit(2, q)
	if err != nil {
		t.Fatalf("Admit(2): %v", err)
	}
	if adm.Endpoint != 0 || adm.Rounds != 4 {
		t.Fatalf("Admit(2) = %+v, want Endpoint=0 Rounds=4", adm)
	}
	mustCheck(t, c, "after multi-round reconcile")
	if err := c.Cancel(2); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}

func TestAdmissionCapAndOversizedBypass(t *testing.T) {
	// P=2, M=4 -> headroom = 2*P*M = 16 tokens.
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize:           4,
		MaxConcurrentLeases: 2,
		WaveTokenBudget:     4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 16},
			{Layers: 8, TotalBlocks: 16},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Oversized prompt (24 tokens > 16 headroom) succeeds when system is idle (bypass!).
	big := makeTokens(1, 24)
	if _, err := c.Admit(1, big); err != nil {
		t.Fatalf("idle oversized request rejected: %v", err)
	}
	if c.Stats().OversizedBypasses != 1 {
		t.Fatalf("OversizedBypasses = %d, want 1", c.Stats().OversizedBypasses)
	}
	// While big is active, another request exceeds headroom and is rejected.
	small := makeTokens(2, 5)
	if _, err := c.Admit(2, small); !errors.Is(err, wavepp.ErrAdmissionCap) {
		t.Fatalf("Admit while over headroom: err=%v, want ErrAdmissionCap", err)
	}
	if err := c.Cancel(1); err != nil {
		t.Fatal(err)
	}

	// Now test MaxConcurrentLeases = 2.
	if _, err := c.Admit(10, small); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Admit(11, makeTokens(3, 5)); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Admit(12, makeTokens(4, 5)); !errors.Is(err, wavepp.ErrAdmissionCap) {
		t.Fatalf("3rd concurrent lease: err=%v, want ErrAdmissionCap", err)
	}
	for _, id := range []int64{10, 11} {
		if err := c.Cancel(id); err != nil {
			t.Fatal(err)
		}
	}
	drainAndVerifyNoLeaks(t, c)
}

func TestStageBlocksFromMemoryAndEvictionOrder(t *testing.T) {
	blocks, err := wavepp.StageBlocksFromMemory([]int{6, 10, 16}, 1600, 10)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{26, 16, 10}
	for i := range want {
		if blocks[i] != want[i] {
			t.Fatalf("blocks[%d]=%d, want %d", i, blocks[i], want[i])
		}
	}

	// Verify BranchLRUOrder can be passed cleanly through StageConfig.
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 6, TotalBlocks: blocks[0], EvictionOrder: kv.BranchLRUOrder{}},
			{Layers: 10, TotalBlocks: blocks[1], EvictionOrder: kv.LRUOrder{}},
			{Layers: 16, TotalBlocks: blocks[2], EvictionOrder: kv.PredictedReturnOrder{}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Admit(1, makeTokens(1, 13)); err != nil {
		t.Fatal(err)
	}
	for s := range 3 {
		if _, err := c.MaterializeStage(1, s); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.Finish(1); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}
