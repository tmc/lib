package model

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/specdecode"
)

// TestContinuousBatchSharesOnlyWrittenPages admits sequences whose prompts
// share a prefix with a sequence that is still prefilling. A sequence may
// share only the pages its predecessor has already scheduled writes for,
// it must still compute the last token of a prompt that is wholly cached,
// and no row may write a page that another live sequence maps.
func TestContinuousBatchSharesOnlyWrittenPages(t *testing.T) {
	tree, err := NewRadixKVTree(16, 4)
	if err != nil {
		t.Fatal(err)
	}
	table, err := specdecode.NewMultiBucketMegakernelTable(specdecode.MultiBucketTableConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatal(err)
	}
	sched, err := NewContinuousBatchScheduler(tree, table, 8)
	if err != nil {
		t.Fatal(err)
	}
	var live []*InFlightSequence
	admit := func(seq *InFlightSequence) {
		t.Helper()
		if err := sched.Admit(seq); err != nil {
			t.Fatal(err)
		}
		live = append(live, seq)
	}
	shared := func(a, b *InFlightSequence) int {
		n := 0
		for _, p := range b.PageIDs {
			if slices.Contains(a.PageIDs, p) {
				n++
			}
		}
		return n
	}
	step := func() {
		t.Helper()
		st, err := sched.ScheduleStep(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range st.Rows[:st.ActiveTokens] {
			if !r.WriteKV {
				continue
			}
			for _, other := range live {
				if other.ID != r.SeqID && slices.Contains(other.PageIDs, r.KVPageID) {
					t.Errorf("%s writes position %d into page %d, which %s also maps", r.SeqID, r.TokenPos, r.KVPageID, other.ID)
				}
			}
		}
	}

	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
	a := &InFlightSequence{ID: "a", Phase: PhaseChunkedPrefill, PromptTokens: prompt, ChunkBudget: 4}
	b := &InFlightSequence{ID: "b", Phase: PhaseChunkedPrefill, PromptTokens: append(slices.Clone(prompt), 9), ChunkBudget: 4}
	admit(a)
	admit(b)
	// a has written nothing yet, so b has nothing to share.
	if n := shared(a, b); n != 0 || b.PrefillOffset != 0 {
		t.Errorf("b shares %d of a's unwritten pages, prefill offset %d; want 0, 0", n, b.PrefillOffset)
	}
	step() // a writes positions 0-3, b positions 0-3

	c := &InFlightSequence{ID: "c", Phase: PhaseChunkedPrefill, PromptTokens: append(slices.Clone(prompt), 9, 9), ChunkBudget: 4}
	admit(c)
	if n := shared(a, c); n != 1 || c.PrefillOffset != 4 {
		t.Errorf("c shares %d of a's pages, prefill offset %d; want 1 (the written page), 4", n, c.PrefillOffset)
	}
	for range 3 {
		step()
	}

	// a has written its whole prompt. d's prompt is exactly a's, but d
	// must compute its last token, so it shares only the first page.
	d := &InFlightSequence{ID: "d", Phase: PhaseChunkedPrefill, PromptTokens: slices.Clone(prompt)}
	admit(d)
	if n := shared(a, d); n != 1 || d.PrefillOffset != 4 {
		t.Errorf("d shares %d of a's pages, prefill offset %d; want 1, 4", n, d.PrefillOffset)
	}
	step()
}

// checkedScheduler returns a scheduler whose sequence "a" has written its
// 8-token prompt and decoded once, "b" shares a's first page and is still
// prefilling, and "c" holds a 6-token prompt: one full page and one partly
// filled. Check passes after every step.
func checkedScheduler(t *testing.T) (*ContinuousBatchScheduler, map[string]*InFlightSequence) {
	t.Helper()
	tree, err := NewRadixKVTree(16, 4)
	if err != nil {
		t.Fatal(err)
	}
	table, err := specdecode.NewMultiBucketMegakernelTable(specdecode.MultiBucketTableConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatal(err)
	}
	sched, err := NewContinuousBatchScheduler(tree, table, 8)
	if err != nil {
		t.Fatal(err)
	}
	seqs := map[string]*InFlightSequence{
		"a": {ID: "a", Phase: PhaseChunkedPrefill, PromptTokens: []int{1, 2, 3, 4, 5, 6, 7, 8}},
		"b": {ID: "b", Phase: PhaseChunkedPrefill, PromptTokens: []int{1, 2, 3, 4, 9, 9, 9, 9, 9}, ChunkBudget: 2},
		"c": {ID: "c", Phase: PhaseDecode, PromptTokens: []int{20, 21, 22, 23, 24, 25}},
	}
	steps := [][]string{{"a"}, {"b", "c"}}
	for _, ids := range steps {
		for _, id := range ids {
			if err := sched.Admit(seqs[id]); err != nil {
				t.Fatal(err)
			}
		}
		if err := sched.Check(); err != nil {
			t.Fatalf("after admitting %v: %v", ids, err)
		}
		if _, err := sched.ScheduleStep(context.Background()); err != nil {
			t.Fatal(err)
		}
		if err := sched.Check(); err != nil {
			t.Fatalf("after step: %v", err)
		}
	}
	if seqs["b"].CachedPages != 1 {
		t.Fatalf("b shares %d pages, want 1", seqs["b"].CachedPages)
	}
	return sched, seqs
}

func TestContinuousBatchCheck(t *testing.T) {
	for _, tt := range []struct {
		name    string
		corrupt func(s *ContinuousBatchScheduler, seqs map[string]*InFlightSequence)
		want    string
	}{
		{"valid", func(*ContinuousBatchScheduler, map[string]*InFlightSequence) {}, ""},
		{"completed", func(s *ContinuousBatchScheduler, _ map[string]*InFlightSequence) {
			if err := s.Complete("a"); err != nil {
				panic(err)
			}
		}, ""},
		{"leaked_hold", func(s *ContinuousBatchScheduler, seqs map[string]*InFlightSequence) {
			s.tree.blocks.Retain(seqs["a"].PageIDs[1:2])
		}, "has 3 holders, want 2"},
		{"lost_tree_hold", func(s *ContinuousBatchScheduler, seqs map[string]*InFlightSequence) {
			s.tree.blocks.Release(seqs["a"].PageIDs[1:2])
		}, "has 1 holders, want 2"},
		{"stale_page_ids", func(s *ContinuousBatchScheduler, seqs map[string]*InFlightSequence) {
			seqs["a"].PageIDs = seqs["a"].PageIDs[:2]
		}, "sequence a has pages"},
		// The tree records c's partly filled page, which c is still
		// writing: a page shared before it is full.
		{"partial_page_in_tree", func(s *ContinuousBatchScheduler, seqs map[string]*InFlightSequence) {
			if _, err := s.tree.InsertPrefix([]int{30, 31, 32, 33}, seqs["c"].PageIDs[1:]); err != nil {
				panic(err)
			}
		}, "but sequence"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s, seqs := checkedScheduler(t)
			tt.corrupt(s, seqs)
			err := s.Check()
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Errorf("Check() = %v, want %q", err, tt.want)
			}
		})
	}
}

// TestContinuousBatchRefusesSharedWrite checks that a row is never
// scheduled into a page another holder shares: a prefill position below
// a shared prefix is refused, not written.
func TestContinuousBatchRefusesSharedWrite(t *testing.T) {
	s, seqs := checkedScheduler(t)
	b := seqs["b"]
	b.PrefillOffset = 0 // as if b had to recompute the prefix it shares
	if _, err := s.ScheduleStep(context.Background()); err == nil || !strings.Contains(err.Error(), "sequence b position 0") {
		t.Errorf("ScheduleStep writing b's shared page: error %v, want refusal", err)
	}
}

func TestRadixKVTreeInsertPrefixWholePages(t *testing.T) {
	tree, err := NewRadixKVTree(4, 4)
	if err != nil {
		t.Fatal(err)
	}
	tokens := []int{1, 2, 3, 4, 5, 6}
	if _, _, err := tree.allocSequence(1, tokens, 0); err != nil {
		t.Fatal(err)
	}
	pages := tree.table(1)
	node, err := tree.InsertPrefix(tokens, pages)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(node.Tokens, int32s(tokens[:4])) || !slices.Equal(node.Blocks, pages[:1]) {
		t.Errorf("InsertPrefix recorded tokens %v pages %v, want %v %v: only the whole page", node.Tokens, node.Blocks, tokens[:4], pages[:1])
	}
	for i, want := range []int{2, 1} {
		if h, _ := tree.blocks.Holders(pages[i]); h != want {
			t.Errorf("page %d has %d holders, want %d", pages[i], h, want)
		}
	}
}

// TestContinuousBatchFailedAdmitKeepsPrefix checks that an admission that
// cannot get pages does not evict the cached prefix it matched to make room.
func TestContinuousBatchFailedAdmitKeepsPrefix(t *testing.T) {
	tree, err := NewRadixKVTree(2, 4)
	if err != nil {
		t.Fatal(err)
	}
	table, err := specdecode.NewMultiBucketMegakernelTable(specdecode.MultiBucketTableConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatal(err)
	}
	sched, err := NewContinuousBatchScheduler(tree, table, 8)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
	if err := sched.Admit(&InFlightSequence{ID: "a", Phase: PhaseDecode, PromptTokens: prompt}); err != nil {
		t.Fatal(err)
	}
	if err := sched.Complete("a"); err != nil {
		t.Fatal(err)
	}
	err = sched.Admit(&InFlightSequence{ID: "b", Phase: PhaseDecode, PromptTokens: append(slices.Clone(prompt), 9)})
	if err == nil || !strings.Contains(err.Error(), "out of physical KV pages") {
		t.Errorf("Admit with no page for the suffix: error %v, want out of pages", err)
	}
	if _, pages, _ := tree.MatchPrefix(prompt); len(pages) != 2 {
		t.Errorf("after the failed admission the tree holds %d pages of the prefix, want 2", len(pages))
	}
	if err := sched.Check(); err != nil {
		t.Error(err)
	}
}

// TestContinuousBatchGrowthEvicts checks that a decode position starting a
// page evicts an unused cached prefix when the pool is full.
func TestContinuousBatchGrowthEvicts(t *testing.T) {
	tree, err := NewRadixKVTree(2, 4)
	if err != nil {
		t.Fatal(err)
	}
	table, err := specdecode.NewMultiBucketMegakernelTable(specdecode.MultiBucketTableConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatal(err)
	}
	sched, err := NewContinuousBatchScheduler(tree, table, 8)
	if err != nil {
		t.Fatal(err)
	}
	if err := sched.Admit(&InFlightSequence{ID: "old", Phase: PhaseDecode, PromptTokens: []int{9, 9, 9, 9}}); err != nil {
		t.Fatal(err)
	}
	if err := sched.Complete("old"); err != nil {
		t.Fatal(err)
	}
	if err := sched.Admit(&InFlightSequence{ID: "a", Phase: PhaseDecode, PromptTokens: []int{1, 2, 3, 4}, DecodeToken: 5}); err != nil {
		t.Fatal(err)
	}
	if _, err := sched.ScheduleStep(context.Background()); err != nil {
		t.Fatalf("ScheduleStep needing the cached page: %v", err)
	}
	if _, pages, _ := tree.MatchPrefix([]int{9, 9, 9, 9}); len(pages) != 0 {
		t.Errorf("unused prefix still cached: %v", pages)
	}
	if err := sched.Check(); err != nil {
		t.Error(err)
	}
}

// TestRadixKVTreeEvictCountsFreedPages checks that EvictLRU counts the pages
// it returns to the pool, not the pages of the nodes it drops: a node one of
// whose two pages another holder keeps frees one page, not two.
func TestRadixKVTreeEvictCountsFreedPages(t *testing.T) {
	tree, err := NewRadixKVTree(3, 4)
	if err != nil {
		t.Fatal(err)
	}
	pages, _, pin, err := insertPrompt(t, tree, 1, []int{1, 2, 3, 4, 5, 6, 7, 8})
	if err != nil {
		t.Fatal(err)
	}
	tree.Release(pin)
	tree.freeSequence(1)
	if err := tree.blocks.Retain(pages[:1]); err != nil {
		t.Fatal(err)
	}
	if n, err := tree.EvictLRU(2); err == nil || n != 1 {
		t.Errorf("EvictLRU(2) = %d, %v, want 1 and an error", n, err)
	}
}

// TestContinuousBatchEvictionSkipsHeldPrefix checks that making room never
// evicts a segment whose pages a live sequence holds: evicting it would free
// nothing and lose the prefix.
func TestContinuousBatchEvictionSkipsHeldPrefix(t *testing.T) {
	tree, err := NewRadixKVTree(3, 4)
	if err != nil {
		t.Fatal(err)
	}
	table, err := specdecode.NewMultiBucketMegakernelTable(specdecode.MultiBucketTableConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatal(err)
	}
	sched, err := NewContinuousBatchScheduler(tree, table, 8)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
	if err := sched.Admit(&InFlightSequence{ID: "a", Phase: PhaseDecode, PromptTokens: prompt}); err != nil {
		t.Fatal(err)
	}
	if err := sched.Admit(&InFlightSequence{ID: "b", Phase: PhaseDecode, PromptTokens: []int{50, 51, 52, 53, 54, 55, 56, 57}}); err == nil {
		t.Errorf("Admit with one free page for two: no error")
	}
	if _, pages, _ := tree.MatchPrefix(prompt); len(pages) != 2 {
		t.Errorf("a's prefix lost to eviction: %d of 2 pages still cached", len(pages))
	}
	if err := sched.Check(); err != nil {
		t.Error(err)
	}
}
