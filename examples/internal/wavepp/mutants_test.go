// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/wavepp"
)

// Each TestMutant* below tests one §3 G.3 property and catches the
// corresponding planted mutant in mutants.tsv.

// TestMutantReleaseBeforeAcquire catches M1: victim substitution must acquire
// replacement v' before releasing original victim v and must leave prior
// reservations intact if replacement fails.
func TestMutantReleaseBeforeAcquire(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 7},
			{Layers: 16, TotalBlocks: 6},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var events []wavepp.SubstitutionEvent
	c.SetSubstitutionObserver(func(ev wavepp.SubstitutionEvent) {
		events = append(events, ev)
	})

	pA := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	pB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}
	pC := []int32{10, 11, 12, 13, 14, 15, 16, 17, 18}
	pD := []int32{20, 21, 22, 23, 24, 25, 26, 27, 28}

	// Populate pA (2 blocks) and pC (2 blocks). Stage 1 has 4 cached, 2 free.
	for _, tc := range []struct {
		id  int64
		tok []int32
	}{{1, pA}, {2, pC}} {
		if _, err := c.Admit(tc.id, tc.tok); err != nil {
			t.Fatal(err)
		}
		for s := range 2 {
			if _, err := c.MaterializeStage(tc.id, s); err != nil {
				t.Fatal(err)
			}
		}
		if err := c.Finish(tc.id); err != nil {
			t.Fatal(err)
		}
	}

	// Req 3 needs 3 suffix blocks -> takes 2 free + 1 victim from pA on stage 1.
	if _, err := c.Admit(3, pD); err != nil {
		t.Fatal(err)
	}
	mustCheck(t, c, "after req 3 admit")

	// Req 4 matches pA -> triggers victim substitution on stage 1.
	if _, err := c.Admit(4, pB); err != nil {
		t.Fatalf("Admit(4): %v", err)
	}
	mustCheck(t, c, "after substitution")

	// Verify observer saw acquire BEFORE release, and coverage never dipped below Required.
	sawAcquire, sawRelease := false, false
	for _, ev := range events {
		if ev.Coverage < ev.Required {
			t.Fatalf("substitution coverage dipped below required: %+v", ev)
		}
		if ev.Kind == "acquire" {
			if sawRelease {
				t.Fatalf("acquire happened after release: %+v", events)
			}
			sawAcquire = true
		}
		if ev.Kind == "release" {
			if !sawAcquire {
				t.Fatalf("release happened before acquire: %+v", events)
			}
			sawRelease = true
		}
	}
	if !sawAcquire || !sawRelease {
		t.Fatalf("expected substitution acquire+release events, got %+v", events)
	}

	for _, id := range []int64{3, 4} {
		for s := range 2 {
			if _, err := c.MaterializeStage(id, s); err != nil {
				t.Fatalf("MaterializeStage(%d,%d): %v", id, s, err)
			}
		}
		if err := c.Finish(id); err != nil {
			t.Fatal(err)
		}
	}
	drainAndVerifyNoLeaks(t, c)
}

// TestMutantLeaseWithoutEscrow catches M2: admitting without capacity escrow
// over-commits the pool and causes livelock/OOM at materialization.
func TestMutantLeaseWithoutEscrow(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 6},
			{Layers: 16, TotalBlocks: 4},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	p1 := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}      // 3 blocks
	p2 := []int32{10, 11, 12, 13, 14, 15, 16, 17} // 2 blocks

	// Req 1 takes 3 of 4 blocks on stage 1.
	if _, err := c.Admit(1, p1); err != nil {
		t.Fatal(err)
	}
	mustCheck(t, c, "after req 1")

	// Req 2 needs 2 blocks on stage 1, but only 1 free block remains -> MUST fail.
	if _, err := c.Admit(2, p2); !errors.Is(err, wavepp.ErrInsufficientCapacity) {
		t.Fatalf("over-committed Admit(2): err=%v, want ErrInsufficientCapacity", err)
	}
	mustCheck(t, c, "after rejected req 2")

	// Req 1 materializes cleanly without OOM.
	for s := range 2 {
		if _, err := c.MaterializeStage(1, s); err != nil {
			t.Fatalf("MaterializeStage(1,%d): %v", s, err)
		}
	}
	if err := c.Finish(1); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}

// TestMutantMatchWithoutPin catches M3: matching without retaining blocks in
// BlockAllocator leaves a TOCTOU window where eviction reclaims the prefix
// before materialization.
func TestMutantMatchWithoutPin(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 6},
			{Layers: 16, TotalBlocks: 6},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	pA := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	pB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}

	if _, err := c.Admit(1, pA); err != nil {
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

	// Req 2 matches and leases pA's 2 blocks.
	adm, err := c.Admit(2, pB)
	if err != nil {
		t.Fatal(err)
	}
	if adm.Endpoint != 2 {
		t.Fatalf("Endpoint=%d, want 2", adm.Endpoint)
	}
	mustCheck(t, c, "after req 2 lease")

	// Aggressive eviction attempts before materialization must NOT evict pinned blocks.
	if ev, err := c.EvictStage(0, 10); err != nil || ev != 0 {
		t.Fatalf("EvictStage(0) evicted %d (err=%v) while pinned, want 0", ev, err)
	}
	if ev, err := c.EvictStage(1, 10); err != nil || ev != 0 {
		t.Fatalf("EvictStage(1) evicted %d (err=%v) while pinned, want 0", ev, err)
	}
	mustCheck(t, c, "after evict attempts")

	for s := range 2 {
		if _, err := c.MaterializeStage(2, s); err != nil {
			t.Fatalf("MaterializeStage(2,%d) failed after eviction attempt: %v", s, err)
		}
	}
	if err := c.Finish(2); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}

// TestMutantCancelLeaksPin catches M4: cancelling an admitted request must
// release escrow first and then release its lease pins on every stage and on
// the shared RadixTree.
func TestMutantCancelLeaksPin(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 6},
			{Layers: 16, TotalBlocks: 6},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	pA := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	pB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}

	if _, err := c.Admit(1, pA); err != nil {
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

	if _, err := c.Admit(2, pB); err != nil {
		t.Fatal(err)
	}
	mustCheck(t, c, "after req 2 admit")

	if err := c.Cancel(2); err != nil {
		t.Fatal(err)
	}
	mustCheck(t, c, "after req 2 cancel")
	drainAndVerifyNoLeaks(t, c)
}

// TestMutantAsymmetricStageRelease catches M5: stage 0 completing
// materialization for wave k must NOT release stage 1's lease or the shared
// RadixTree pin while stage 1 still awaits wave k.
func TestMutantAsymmetricStageRelease(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 6},
			{Layers: 16, TotalBlocks: 6},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	pA := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	pB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}

	if _, err := c.Admit(1, pA); err != nil {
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

	if _, err := c.Admit(2, pB); err != nil {
		t.Fatal(err)
	}
	// Stage 0 materializes wave 0 while stage 1 still awaits wave 0.
	if _, err := c.MaterializeStage(2, 0); err != nil {
		t.Fatal(err)
	}
	mustCheck(t, c, "after stage 0 materialize (stage 1 still leased)")

	// Cross-stage TOCTOU attack: wave k+1 / eviction tries to evict stage 1's
	// still-leased prefix blocks before stage 1 materializes wave k!
	if ev, err := c.EvictStage(1, 10); err != nil || ev != 0 {
		t.Fatalf("EvictStage(1) evicted %d blocks (err=%v) while stage 1 still awaits wave k", ev, err)
	}
	if ev, err := c.EvictTree(10); err != nil || ev != 0 {
		t.Fatalf("EvictTree evicted %d blocks (err=%v) while stage 1 still awaits wave k", ev, err)
	}
	mustCheck(t, c, "after cross-stage eviction attempts")

	if _, err := c.MaterializeStage(2, 1); err != nil {
		t.Fatalf("MaterializeStage(2, 1) failed: %v", err)
	}
	if err := c.Finish(2); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}

// TestMutantUnreconciledEndpoint catches M6: when stage 0 has e_0 > e_1,
// monotone reconciliation must trim stage 0 down to e' = min(e_0, e_1) and
// escrow the difference; committing or executing with e_0 != e_1 must fail.
func TestMutantUnreconciledEndpoint(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize: 4,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 8},
			{Layers: 16, TotalBlocks: 4},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	pA := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	pB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}

	if _, err := c.Admit(1, pA); err != nil {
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

	// Evict 1 block locally on stage 1 so e_0=2 while e_1=1.
	ev, err := c.EvictStage(1, 1)
	if err != nil || ev != 1 {
		t.Fatalf("EvictStage(1,1) = (%d, %v), want (1, nil)", ev, err)
	}

	adm, err := c.Admit(2, pB)
	if err != nil {
		t.Fatalf("Admit(2) failed to reconcile e_0=2, e_1=1: %v", err)
	}
	if adm.Endpoint != 1 || adm.SuffixBlocks != 2 {
		t.Fatalf("Admit(2) = %+v, want Endpoint=1 SuffixBlocks=2", adm)
	}
	mustCheck(t, c, "after reconciled admit")

	for s := range 2 {
		if _, err := c.MaterializeStage(2, s); err != nil {
			t.Fatalf("MaterializeStage(2,%d): %v", s, err)
		}
	}
	if err := c.Finish(2); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}

// TestMutantStaleHintBypass catches M7: an advisory hintEndpoint from
// ShardedHintIndex can become stale after concurrent eviction; AdmitWithHint
// must still run authoritative per-stage leasing, monotone reconciliation, and
// capacity escrow for the reconciled endpoint rather than trusting the stale
// hint.
func TestMutantStaleHintBypass(t *testing.T) {
	c, err := wavepp.NewCoordinator(wavepp.Config{
		BlockSize:  4,
		HintShards: 8,
		Stages: []wavepp.StageConfig{
			{Layers: 8, TotalBlocks: 8},
			{Layers: 16, TotalBlocks: 4},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	pA := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	pB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 99}
	pC := []int32{20, 21, 22, 23, 24, 25, 26, 27} // 2 blocks

	// Populate 2 cached blocks on both stages.
	if _, err := c.Admit(1, pA); err != nil {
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

	// Obtain advisory hint BEFORE concurrent eviction (hint == 2).
	staleHint, _ := c.HintEndpoint(pB)
	if staleHint != 2 {
		t.Fatalf("HintEndpoint(pB) = %d, want 2", staleHint)
	}

	// Concurrent stage-1 eviction invalidates block 2 on stage 1 while stage 0
	// still holds 2 blocks; staleHint == 2 is now an over-estimate.
	if ev, err := c.EvictStage(1, 1); err != nil || ev != 1 {
		t.Fatalf("EvictStage(1,1) = (%d, %v), want (1, nil)", ev, err)
	}

	// 1. Honest AdmitWithHint must reconcile staleHint=2 down to Endpoint=1 and
	// escrow SuffixBlocks=2 (never trusting staleHint=2).
	adm, err := c.AdmitWithHint(2, pB, staleHint)
	if err != nil {
		t.Fatalf("AdmitWithHint with stale over-estimate failed: %v", err)
	}
	if adm.Endpoint != 1 || adm.SuffixBlocks != 2 {
		t.Fatalf("AdmitWithHint = %+v, want Endpoint=1 SuffixBlocks=2", adm)
	}
	if c.Stats().HintStaleOver != 1 {
		t.Fatalf("HintStaleOver=%d, want 1", c.Stats().HintStaleOver)
	}
	mustCheck(t, c, "after stale-hint reconciled admit")

	for s := range 2 {
		if _, err := c.MaterializeStage(2, s); err != nil {
			t.Fatalf("MaterializeStage(2,%d): %v", s, err)
		}
	}
	if err := c.Cancel(2); err != nil {
		t.Fatal(err)
	}

	// 2. Capacity-tight stale-hint rejection: occupy 2 free blocks on stage 1 so
	// only 1 free block remains (enough for stale N_suf(2)=1, NOT enough for
	// true N_suf(1)=2, and the 1 cached block is pinned by req 4's prefix).
	if _, err := c.Admit(3, pC); err != nil {
		t.Fatalf("Admit(3): %v", err)
	}
	if _, err := c.AdmitWithHint(4, pB, staleHint); !errors.Is(err, wavepp.ErrInsufficientCapacity) {
		t.Fatalf("capacity-tight stale AdmitWithHint(4): err=%v, want ErrInsufficientCapacity", err)
	}
	mustCheck(t, c, "after capacity-tight stale-hint reject")
	if err := c.Cancel(3); err != nil {
		t.Fatal(err)
	}

	// 3. Stale under-estimate (hint=0 when 1 block is cached) stays safe.
	adm5, err := c.AdmitWithHint(5, pB, 0)
	if err != nil {
		t.Fatalf("AdmitWithHint(under=0): %v", err)
	}
	if adm5.Endpoint != 0 || adm5.SuffixBlocks != 3 {
		t.Fatalf("AdmitWithHint(under=0) = %+v, want Endpoint=0 SuffixBlocks=3", adm5)
	}
	mustCheck(t, c, "after under-estimate hint admit")
	if err := c.Cancel(5); err != nil {
		t.Fatal(err)
	}
	drainAndVerifyNoLeaks(t, c)
}

// TestRunPlantedMutants applies every planted mutant in mutants.tsv to a
// temporary copy in t.TempDir() and runs its named test via `go test -overlay`
// so working-tree source files are never modified in place, verifying that
// every mutant compiles and causes its named test to FAIL.
//
// Opt-in via WAVEPP_RUN_MUTANTS=1 so ordinary `go test ./...` stays fast.
func TestRunPlantedMutants(t *testing.T) {
	if os.Getenv("WAVEPP_RUN_MUTANTS") != "1" {
		t.Skip("set WAVEPP_RUN_MUTANTS=1 to run source-level planted mutant verification")
	}

	raw, err := os.ReadFile("mutants.tsv")
	if err != nil {
		t.Fatalf("read mutants.tsv: %v", err)
	}
	unesc := func(s string) string {
		s = strings.ReplaceAll(s, `\n`, "\n")
		s = strings.ReplaceAll(s, `\t`, "\t")
		return s
	}

	type mutant struct {
		name, file, testName, oldStr, newStr string
	}
	var mutants []mutant
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		cols := strings.Split(line, "\t")
		if len(cols) != 5 {
			t.Fatalf("bad mutants.tsv row (%d cols): %q", len(cols), line)
		}
		mutants = append(mutants, mutant{
			name:     cols[0],
			file:     cols[1],
			testName: cols[2],
			oldStr:   unesc(cols[3]),
			newStr:   unesc(cols[4]),
		})
	}
	if len(mutants) != 7 {
		t.Fatalf("expected 7 planted mutants in mutants.tsv, got %d", len(mutants))
	}

	for _, m := range mutants {
		t.Run(m.name, func(t *testing.T) {
			orig, err := os.ReadFile(m.file)
			if err != nil {
				t.Fatalf("read %s: %v", m.file, err)
			}

			s := string(orig)
			if count := strings.Count(s, m.oldStr); count != 1 {
				t.Fatalf("mutant %s target in %s matched %d times, want 1", m.name, m.file, count)
			}
			mutated := strings.Replace(s, m.oldStr, m.newStr, 1)

			tmpDir := t.TempDir()
			mutPath := filepath.Join(tmpDir, filepath.Base(m.file))
			if err := os.WriteFile(mutPath, []byte(mutated), 0o644); err != nil {
				t.Fatalf("write mutated copy %s: %v", mutPath, err)
			}
			overlayPath := filepath.Join(tmpDir, "overlay.json")
			overlayJSON, err := json.Marshal(struct {
				Replace map[string]string
			}{
				Replace: map[string]string{m.file: mutPath},
			})
			if err != nil {
				t.Fatalf("marshal overlay: %v", err)
			}
			if err := os.WriteFile(overlayPath, overlayJSON, 0o644); err != nil {
				t.Fatalf("write overlay %s: %v", overlayPath, err)
			}

			cmd := exec.Command("go", "test", "-overlay", overlayPath, "-count=1", "-run", "^"+m.testName+"$", ".")
			out, err := cmd.CombinedOutput()
			if err == nil {
				t.Fatalf("MUTANT SURVIVED: %s passed %s!\n%s", m.name, m.testName, out)
			}
			if !strings.Contains(string(out), "--- FAIL: "+m.testName) {
				t.Fatalf("mutant %s failed without running %s (build/overlay error?):\n%s", m.name, m.testName, out)
			}
			t.Logf("KILLED %s by %s:\n%s", m.name, m.testName, strings.TrimSpace(string(out)))
		})
	}
}
