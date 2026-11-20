// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"errors"
	"fmt"
	"math/bits"
	"sync"
	"testing"

	"github.com/tmc/lib/examples/internal/wavepp"
)

func ExampleShardedHintIndex() {
	idx := wavepp.NewShardedHintIndex(16)
	tokens := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	hashes := wavepp.ChainPrefixHashes(tokens, 4, 0, 0)
	for _, h := range hashes[:2] {
		idx.Add(wavepp.HintWindowAttention, h)
	}
	ep, probes := idx.ProbeAttention(hashes)
	fmt.Printf("endpoint=%d probes=%d\n", ep, probes)
	// Output:
	// endpoint=2 probes=3
}

func TestChainBlockHashDeterminismAndAvalanche(t *testing.T) {
	tokA := makeTokens(10, 64)
	tokB := makeTokens(10, 64)
	tokB[0] ^= 1 // flip 1 bit in block 0

	hA1 := wavepp.ChainAllBlockHashes(tokA, 16, 0, 0)
	hA2 := wavepp.ChainAllBlockHashes(tokA, 16, 0, 0)
	if len(hA1) != 4 {
		t.Fatalf("len=%d, want 4", len(hA1))
	}
	for i := range hA1 {
		if hA1[i] != hA2[i] {
			t.Fatalf("non-deterministic hash at block %d: %+v != %+v", i, hA1[i], hA2[i])
		}
	}

	// Changing block 0 must propagate through every chained successor block.
	hB := wavepp.ChainAllBlockHashes(tokB, 16, 0, 0)
	for i := range hA1 {
		if hA1[i] == hB[i] {
			t.Fatalf("chained hash did not change at block %d after flipping block 0", i)
		}
		diffBits := bits.OnesCount64(hA1[i].Hi^hB[i].Hi) + bits.OnesCount64(hA1[i].Lo^hB[i].Lo)
		if diffBits < 32 {
			t.Fatalf("poor avalanche at block %d: only %d/128 differing bits", i, diffBits)
		}
	}

	// Different salt and extraKey must produce distinct hashes.
	hSalt := wavepp.ChainAllBlockHashes(tokA, 16, 0, 42)
	hExtra := wavepp.ChainAllBlockHashes(tokA, 16, 7, 0)
	if hSalt[0] == hA1[0] || hExtra[0] == hA1[0] || hSalt[0] == hExtra[0] {
		t.Fatalf("salt/extraKey did not separate hashes: base=%+v salt=%+v extra=%+v", hA1[0], hSalt[0], hExtra[0])
	}

	// ChainPrefixHashes leaves at least 1 suffix token (matches MaxReuseBlocks).
	exact := wavepp.ChainPrefixHashes(tokA, 16, 0, 0)
	if len(exact) != 3 {
		t.Fatalf("ChainPrefixHashes(64, 16) len=%d, want 3", len(exact))
	}
	for i := range exact {
		if exact[i] != hA1[i] {
			t.Fatalf("prefix hash mismatch at %d", i)
		}
	}
}

func TestShardedHintIndexGallopBisect(t *testing.T) {
	// Exhaustively check every true endpoint e in [0, N] for small/medium N.
	for _, n := range []int{1, 2, 3, 7, 10, 16, 33, 64} {
		tokens := makeTokens(1, n*4+1)
		hashes := wavepp.ChainPrefixHashes(tokens, 4, 0, 0)
		if len(hashes) != n {
			t.Fatalf("n=%d: got %d hashes", n, len(hashes))
		}
		for want := 0; want <= n; want++ {
			idx := wavepp.NewShardedHintIndex(16)
			for i := range want {
				idx.Add(wavepp.HintWindowAttention, hashes[i])
			}
			got, probes := idx.ProbeAttention(hashes)
			if got != want {
				t.Fatalf("n=%d want=%d: got endpoint %d (probes=%d)", n, want, got, probes)
			}
			maxProbes := 2*bits.Len(uint(n)) + 2
			if probes > maxProbes {
				t.Fatalf("n=%d want=%d: probes=%d exceeds O(log N) bound %d", n, want, probes, maxProbes)
			}
		}
	}

	// 200K-token prompt (N = 12,500 blocks at B=16): verify O(log N) probes.
	const nBlocks = 12500
	tokens := makeTokens(100, nBlocks*16+1)
	hashes := wavepp.ChainPrefixHashes(tokens, 16, 0, 0)
	if len(hashes) != nBlocks {
		t.Fatalf("len(hashes)=%d, want %d", len(hashes), nBlocks)
	}
	idx := wavepp.NewShardedHintIndex(64)
	for _, want := range []int{0, 1, 7, 2048, 7777, 12499, 12500} {
		// Re-populate cleanly to exact prefix length want.
		idx = wavepp.NewShardedHintIndex(64)
		for i := range want {
			idx.Add(wavepp.HintWindowAttention, hashes[i])
		}
		got, probes := idx.ProbeAttention(hashes)
		if got != want {
			t.Fatalf("200K want=%d: got=%d (probes=%d)", want, got, probes)
		}
		if probes > 30 {
			t.Fatalf("200K want=%d: probes=%d exceeds 30 (expected O(log 12500))", want, probes)
		}
	}
}

func TestShardedHintIndexRecurrentScanAndRefcounts(t *testing.T) {
	// Reproduce WavePP Fig. 4: attention gallop+bisect finds 7 blocks, reverse
	// sparse recurrent scan lowers local candidate to 6.
	tokens := makeTokens(5, 10*4+1)
	hashes := wavepp.ChainPrefixHashes(tokens, 4, 0, 0)
	idx := wavepp.NewShardedHintIndex(8)
	for i := range 7 {
		idx.Add(wavepp.HintWindowAttention, hashes[i])
	}
	idx.Add(wavepp.HintWindowRecurrent, hashes[2]) // depth 3
	idx.Add(wavepp.HintWindowRecurrent, hashes[5]) // depth 6

	attnEp, attnProbes := idx.ProbeAttention(hashes)
	if attnEp != 7 {
		t.Fatalf("attn endpoint=%d, want 7 (probes=%d)", attnEp, attnProbes)
	}
	stageEp, totalProbes := idx.ProbeStage(hashes, true)
	if stageEp != 6 {
		t.Fatalf("stage recurrent endpoint=%d, want 6 (probes=%d)", stageEp, totalProbes)
	}
	if totalProbes != attnProbes+2 { // probes depth 7 (miss), depth 6 (hit)
		t.Fatalf("totalProbes=%d, want %d", totalProbes, attnProbes+2)
	}

	// Refcount behavior: duplicate Add requires two Removes before disappearing.
	idx.Add(wavepp.HintWindowAttention, hashes[0])
	idx.Remove(wavepp.HintWindowAttention, hashes[0])
	if !idx.Has(wavepp.HintWindowAttention, hashes[0]) {
		t.Fatal("entry vanished after 1 of 2 removes")
	}
	idx.Remove(wavepp.HintWindowAttention, hashes[0])
	if idx.Has(wavepp.HintWindowAttention, hashes[0]) {
		t.Fatal("entry remained after 2 of 2 removes")
	}
}

func TestShardedHintIndexNilAndZeroSafe(t *testing.T) {
	hashes := wavepp.ChainPrefixHashes(makeTokens(1, 17), 4, 0, 0)
	for _, tc := range []struct {
		name string
		idx  *wavepp.ShardedHintIndex
	}{
		{"nil", nil},
		{"zero", &wavepp.ShardedHintIndex{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.idx.Add(wavepp.HintWindowAttention, hashes[0])
			tc.idx.Remove(wavepp.HintWindowAttention, hashes[0])
			if tc.idx.Has(wavepp.HintWindowAttention, hashes[0]) {
				t.Fatal("Has returned true")
			}
			if got := tc.idx.NumShards(); got != 0 {
				t.Fatalf("NumShards=%d, want 0", got)
			}
			if got := tc.idx.Len(); got != 0 {
				t.Fatalf("Len=%d, want 0", got)
			}
			if got := tc.idx.TotalCount(wavepp.HintWindowAttention); got != 0 {
				t.Fatalf("TotalCount=%d, want 0", got)
			}
			if ep, p := tc.idx.ProbeAttention(hashes); ep != 0 || p != 0 {
				t.Fatalf("ProbeAttention=(%d,%d), want (0,0)", ep, p)
			}
			if ep, p := tc.idx.ProbeRecurrent(hashes, len(hashes)); ep != 0 || p != 0 {
				t.Fatalf("ProbeRecurrent=(%d,%d), want (0,0)", ep, p)
			}
			if ep, p := tc.idx.ProbeStage(hashes, true); ep != 0 || p != 0 {
				t.Fatalf("ProbeStage=(%d,%d), want (0,0)", ep, p)
			}
		})
	}
}

func TestCoordinatorHintEndpointAndMultiStageCap(t *testing.T) {
	for _, multi := range []bool{false, true} {
		name := "single-block"
		if multi {
			name = "multi-block"
		}
		t.Run(name, func(t *testing.T) {
			c, err := wavepp.NewCoordinator(wavepp.Config{
				BlockSize:       4,
				MultiBlockNodes: multi,
				HintShards:      16,
				HintSalt:        0x1234,
				Stages: []wavepp.StageConfig{
					{Layers: 4, TotalBlocks: 24},
					{Layers: 8, TotalBlocks: 24},
					{Layers: 16, TotalBlocks: 24},
				},
			})
			if err != nil {
				t.Fatal(err)
			}

			// Warm 10-block prefix on all 3 stages.
			p1 := makeTokens(1, 10*4+1)
			if _, err := c.Admit(1, p1); err != nil {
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
			mustCheck(t, c, "after warm finish")

			// Evict 6 blocks on stage 2 so stages hold (10, 10, 4).
			ev, err := c.EvictStage(2, 6)
			if err != nil || ev != 6 {
				t.Fatalf("EvictStage(2,6) = (%d, %v), want (6, nil)", ev, err)
			}
			mustCheck(t, c, "after stage 2 evict")

			p2 := append(makeTokens(1, 10*4), 999)
			hint, probes := c.HintEndpoint(p2)
			if hint != 4 || probes == 0 {
				t.Fatalf("HintEndpoint = (%d, %d), want (4, >0)", hint, probes)
			}

			// AdmitWithHint bounds the authoritative walk to 4 blocks.
			adm, err := c.AdmitWithHint(2, p2, hint)
			if err != nil {
				t.Fatalf("AdmitWithHint: %v", err)
			}
			if adm.Endpoint != 4 || adm.SuffixBlocks != 7 {
				t.Fatalf("adm = %+v, want Endpoint=4 SuffixBlocks=7", adm)
			}
			mustCheck(t, c, "after AdmitWithHint")

			for s := range 3 {
				if _, err := c.MaterializeStage(2, s); err != nil {
					t.Fatal(err)
				}
			}
			if err := c.Cancel(2); err != nil {
				t.Fatal(err)
			}
			drainAndVerifyNoLeaks(t, c)
			for s := range 3 {
				if n := c.HintIndexLen(s); n != 0 {
					t.Fatalf("stage %d leaked %d hint index entries after drain", s, n)
				}
			}
		})
	}
}

func TestCoordinatorHintRecurrentCheckpoints(t *testing.T) {
	// WavePP §4.4 example: stage 0 has recurrent checkpoints at {4, 6, 8};
	// stage 1 has checkpoints at {4, 7}. All-rank hint lowers to 6, then
	// authoritative reconciliation converges to 4.
	stage0Pts := map[int]bool{4: true, 6: true, 8: true}
	stage1Pts := map[int]bool{4: true, 7: true}
	nearest := func(pts map[int]bool) func(int64, int) int {
		return func(_ int64, cand int) int {
			for d := cand; d >= 1; d-- {
				if pts[d] {
					return d
				}
			}
			return 0
		}
	}

	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize:  4,
		HintShards: 8,
		Stages: []wavepp.StageConfig{
			{
				Layers:               8,
				TotalBlocks:          20,
				RecurrentCheckpoints: func(d int) bool { return stage0Pts[d] },
				MaxEndpoint:          nearest(stage0Pts),
			},
			{
				Layers:               8,
				TotalBlocks:          20,
				RecurrentCheckpoints: func(d int) bool { return stage1Pts[d] },
				MaxEndpoint:          nearest(stage1Pts),
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	p1 := makeTokens(1, 8*4+1)
	if _, err := c.Admit(1, p1); err != nil {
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
	mustCheck(t, c, "after recurrent warm finish")

	p2 := append(makeTokens(1, 8*4), 777)
	// Stage 0 hint finds depth 8; stage 1 probes hashes[:8] -> finds 7 -> min=7?
	// Wait: stage 0 probes 8 (hit), stage 1 probes 8 -> recurrent scan finds 7.
	// Now evict depth 8 on stage 0 so stage 0's highest checkpoint is 6, stage 1 has 7.
	if _, err := c.EvictStage(0, 1); err != nil {
		t.Fatal(err)
	}
	hint, _ := c.HintEndpoint(p2)
	// Stage 0 finds 6; stage 1 caps search to hashes[:6] and scans back to 4!
	if hint != 4 {
		t.Fatalf("HintEndpoint with stage0={4,6} stage1={4,7}: got %d, want 4", hint)
	}

	// Even if a caller passes stale hint=7, authoritative AdmitWithHint reconciles to 4.
	adm, err := c.AdmitWithHint(2, p2, 7)
	if err != nil {
		t.Fatalf("AdmitWithHint(stale=7): %v", err)
	}
	if adm.Endpoint != 4 {
		t.Fatalf("AdmitWithHint endpoint=%d, want 4", adm.Endpoint)
	}
	if c.Stats().HintStaleOver != 1 {
		t.Fatalf("HintStaleOver=%d, want 1", c.Stats().HintStaleOver)
	}
	mustCheck(t, c, "after stale recurrent reconcile")
	if err := c.Cancel(2); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}

func TestCoordinatorHintConcurrentRace(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize:  4,
		HintShards: 32,
		Stages: []wavepp.StageConfig{
			{Layers: 4, TotalBlocks: 32, CapacityFloor: 1},
			{Layers: 8, TotalBlocks: 24, CapacityFloor: 1},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	roots := [][]int32{
		makeTokens(1, 16),
		makeTokens(2, 16),
		makeTokens(3, 12),
	}
	// Seed cache.
	for i, r := range roots {
		p := append(append([]int32(nil), r...), int32(500+i))
		if _, err := c.Admit(int64(i+1), p); err != nil {
			t.Fatal(err)
		}
		for s := range 2 {
			if _, err := c.MaterializeStage(int64(i+1), s); err != nil {
				t.Fatal(err)
			}
		}
		if err := c.Finish(int64(i + 1)); err != nil {
			t.Fatal(err)
		}
	}

	const readers = 8
	const writers = 4
	const iters = 40
	stop := make(chan struct{})
	var rwg sync.WaitGroup
	for g := range readers {
		rwg.Go(func() {
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				r := roots[(g+i)%len(roots)]
				p := append(append([]int32(nil), r...), int32(1000+g*100+i))
				ep, _ := c.HintEndpoint(p)
				if ep < 0 || ep > wavepp.MaxReuseBlocks(len(p), 4) {
					t.Errorf("invalid hint endpoint %d", ep)
					return
				}
			}
		})
	}

	var wwg sync.WaitGroup
	for w := range writers {
		wwg.Go(func() {
			for i := range iters {
				id := int64(100 + w*1000 + i)
				r := roots[(w+i)%len(roots)]
				p := append(append([]int32(nil), r...), int32(2000+w*100+i))
				hint, _ := c.HintEndpoint(p)
				// Occasionally inject stale over-estimate (+2) to exercise reconciliation under race.
				if i%3 == 0 {
					hint += 2
				}
				adm, err := c.AdmitWithHint(id, p, hint)
				if err != nil {
					if !errors.Is(err, wavepp.ErrInsufficientCapacity) && !errors.Is(err, wavepp.ErrNoVictimReplacement) && !errors.Is(err, wavepp.ErrCapacityFloor) {
						t.Errorf("unexpected AdmitWithHint error: %v", err)
						return
					}
					_, _ = c.EvictStage(i%2, 2)
					continue
				}
				if i%4 == 0 {
					if err := c.Cancel(adm.ReqID); err != nil {
						t.Errorf("Cancel(%d): %v", adm.ReqID, err)
						return
					}
					continue
				}
				for s := range 2 {
					if _, err := c.MaterializeStage(adm.ReqID, s); err != nil {
						t.Errorf("MaterializeStage(%d,%d): %v", adm.ReqID, s, err)
						return
					}
				}
				if err := c.Finish(adm.ReqID); err != nil {
					t.Errorf("Finish(%d): %v", adm.ReqID, err)
					return
				}
				if i%5 == 0 {
					_, _ = c.EvictStage(1, 2)
				}
			}
		})
	}

	wwg.Wait()
	close(stop)
	rwg.Wait()

	mustCheck(t, c, "after concurrent hint race")
	drainAndVerifyNoLeaks(t, c)
	for s := range 2 {
		if n := c.HintIndexLen(s); n != 0 {
			t.Fatalf("stage %d leaked %d hint entries after concurrent race", s, n)
		}
	}
}
