package cudakv

import (
	"slices"
	"strings"
	"testing"
)

// sharedPool returns a pool of blocks of 2 tokens in which sequence 1 has
// 5 tokens in blocks [9 8 7] and sequence 2 starts on its first two blocks
// and has 6 tokens in [9 8 6]. Blocks 9 and 8 have two holders.
func sharedPool(t *testing.T) *BlockAllocator {
	t.Helper()
	a := NewBlockAllocator(2, 10)
	if err := a.AllocSequence(1, nil, 5); err != nil {
		t.Fatal(err)
	}
	shared, err := a.Share(1, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.AllocSequence(2, shared, 6); err != nil {
		t.Fatal(err)
	}
	if got := a.Table(1); !slices.Equal(got, []int{9, 8, 7}) {
		t.Fatalf("sequence 1 table %v, want [9 8 7]", got)
	}
	if got := a.Table(2); !slices.Equal(got, []int{9, 8, 6}) {
		t.Fatalf("sequence 2 table %v, want [9 8 6]", got)
	}
	return a
}

func TestReserve(t *testing.T) {
	a := sharedPool(t)
	for _, tt := range []struct {
		name               string
		seq                int64
		pos                int
		wantBlock, wantPos int
		wantLen            int
		wantErr            string
	}{
		{"own_tail", 1, 4, 7, 0, 5, ""},
		{"extend_in_block", 1, 5, 7, 1, 6, ""},
		{"extend_new_block", 1, 6, 5, 0, 7, ""},
		{"rewrite_own", 1, 5, 7, 1, 7, ""},
		{"shared_by_owner", 1, 3, 0, 0, 7, "block 8 is shared"},
		{"shared_by_sharer", 2, 0, 0, 0, 6, "block 9 is shared"},
		{"sharer_own", 2, 5, 6, 1, 6, ""},
		{"gap", 2, 7, 0, 0, 6, "has 6 tokens, cannot reserve position 7"},
		{"negative", 2, -1, 0, 0, 6, "cannot reserve position -1"},
		{"unknown", 3, 0, 0, 0, 0, "sequence 3 not found"},
	} {
		block, pos, err := a.Reserve(tt.seq, tt.pos)
		if tt.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("%s: Reserve(%d, %d) error %v, want %q", tt.name, tt.seq, tt.pos, err, tt.wantErr)
			}
		} else if err != nil || block != tt.wantBlock || pos != tt.wantPos {
			t.Errorf("%s: Reserve(%d, %d) = %d, %d, %v, want %d, %d", tt.name, tt.seq, tt.pos, block, pos, err, tt.wantBlock, tt.wantPos)
		}
		if n, _ := a.SequenceLength(tt.seq); n != tt.wantLen {
			t.Errorf("%s: sequence %d has %d tokens, want %d", tt.name, tt.seq, n, tt.wantLen)
		}
		if err := a.Check(); err != nil {
			t.Errorf("%s: Check: %v", tt.name, err)
		}
	}
}

func TestShare(t *testing.T) {
	a := sharedPool(t)
	for _, tt := range []struct {
		seq     int64
		tokens  int
		want    []int
		wantErr string
	}{
		{1, 0, []int{}, ""},
		{1, 1, []int{}, ""},
		{1, 2, []int{9}, ""},
		{1, 3, []int{9}, ""},
		{1, 4, []int{9, 8}, ""},
		{1, 5, []int{9, 8}, ""}, // the third block is partly filled
		{2, 6, []int{9, 8, 6}, ""},
		{1, 6, nil, "has 5 tokens, cannot share 6"},
		{1, -1, nil, "cannot share -1"},
		{3, 0, nil, "sequence 3 not found"},
	} {
		got, err := a.Share(tt.seq, tt.tokens)
		if tt.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("Share(%d, %d) error %v, want %q", tt.seq, tt.tokens, err, tt.wantErr)
			}
			continue
		}
		if err != nil || !slices.Equal(got, tt.want) {
			t.Errorf("Share(%d, %d) = %v, %v, want %v", tt.seq, tt.tokens, got, err, tt.want)
		}
	}
	got, _ := a.Share(1, 4)
	got[0] = -1
	if a.Table(1)[0] != 9 {
		t.Errorf("Share returned the table itself, not a copy")
	}
	if h, _ := a.Holders(9); h != 2 {
		t.Errorf("block 9 has %d holders after Share, want 2: Share must not add holders", h)
	}
	a.suspended[1] = true
	if got, err := a.Share(1, 4); err == nil || !strings.Contains(err.Error(), "not resident") {
		t.Errorf("Share of a suspended sequence = %v, %v, want not resident", got, err)
	}
}

func TestWritable(t *testing.T) {
	a := sharedPool(t)
	for _, tt := range []struct {
		seq   int64
		block int
		want  bool
	}{
		{1, 7, true},
		{2, 6, true},
		{1, 9, false}, // shared
		{2, 8, false}, // shared
		{1, 6, false}, // another sequence's
		{3, 7, false}, // unknown sequence
		{1, -1, false},
		{1, 10, false},
	} {
		if got := a.Writable(tt.seq, tt.block); got != tt.want {
			t.Errorf("Writable(%d, %d) = %v, want %v", tt.seq, tt.block, got, tt.want)
		}
	}
	a.FreeSequence(2)
	if !a.Writable(1, 9) {
		t.Errorf("Writable(1, 9) = false after the other holder freed it")
	}
	a.suspended[1] = true
	if a.Writable(1, 7) {
		t.Errorf("Writable(1, 7) = true while sequence 1 is not resident")
	}
	delete(a.suspended, 1)
	a.unavailable[7] = true
	if a.Writable(1, 7) {
		t.Errorf("Writable(1, 7) = true while block 7 is in a residency transition")
	}
}

func TestCheck(t *testing.T) {
	for _, tt := range []struct {
		name    string
		corrupt func(a *BlockAllocator)
		want    string
	}{
		{"valid", func(a *BlockAllocator) {}, ""},
		{"retained_full_block", func(a *BlockAllocator) { a.Retain([]int{9}) }, ""},
		{"freed_sharer", func(a *BlockAllocator) { a.FreeSequence(2) }, ""},
		// A sequence ending exactly on a block boundary has filled it, so
		// the block may be shared.
		{"retained_exact_fill", func(a *BlockAllocator) {
			if err := a.AllocSequence(3, nil, 4); err != nil {
				panic(err)
			}
			a.Retain(a.tables[3])
		}, ""},
		{"host_resident", func(a *BlockAllocator) {
			for _, b := range a.tables[2] {
				a.drop(b)
			}
			a.tables[2], a.suspended[2] = nil, true
		}, ""},
		// The egraph scheduler's pageForPos bug: a decode position mapped
		// onto a page another sequence also writes.
		{"partial_block_shared", func(a *BlockAllocator) { a.Retain([]int{7}) }, "block 7 has 2 holders but sequence 1 has filled only 1 of its 2 slots"},
		{"two_tables_one_holder", func(a *BlockAllocator) {
			a.drop(6)
			a.take()
			a.tables[2][2] = 7
		}, "block 6 is in 0 tables and retained 0 times but has 1 holders"},
		// A holder that is neither a table nor a Retain: what Release left
		// when it could drop a table's hold.
		{"unaccounted_holder", func(a *BlockAllocator) { a.holders[7]++ }, "block 7 is in 1 tables and retained 0 times but has 2 holders"},
		{"negative_retains", func(a *BlockAllocator) { a.retained[9]--; a.holders[9]-- }, "retained -1 times"},
		{"held_and_free", func(a *BlockAllocator) { a.free = append(a.free, 7) }, "block 7 has 1 holders, on the free list true"},
		{"unheld_not_free", func(a *BlockAllocator) { a.free = a.free[1:] }, "has 0 holders, on the free list false"},
		{"free_twice", func(a *BlockAllocator) { a.free = append(a.free, a.free[0]) }, "free list holds block 0 twice"},
		{"short_table", func(a *BlockAllocator) { a.lens[1] = 7 }, "sequence 1 has 3 blocks for 7 tokens of 2"},
		{"long_table", func(a *BlockAllocator) { a.lens[1] = 4 }, "sequence 1 has 3 blocks for 4 tokens of 2"},
		{"lost_table", func(a *BlockAllocator) { a.tables[1] = nil }, "sequence 1 has 0 blocks for 5 tokens of 2"},
		{"block_twice", func(a *BlockAllocator) { a.tables[1][2] = 9 }, "sequence 1 holds block 9 twice"},
		{"free_block_in_table", func(a *BlockAllocator) { a.tables[1][2] = 0 }, "sequence 1 holds free or out-of-range block 0"},
		{"out_of_range", func(a *BlockAllocator) { a.tables[1][2] = 10 }, "sequence 1 holds free or out-of-range block 10"},
	} {
		a := sharedPool(t)
		tt.corrupt(a)
		err := a.Check()
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
			t.Errorf("%s: Check() = %v, want %q", tt.name, err, tt.want)
		}
	}
	if err := (&BlockAllocator{}).Check(); err == nil {
		t.Errorf("zero BlockAllocator: Check() = nil")
	}
}

func TestPagedCacheWriteShared(t *testing.T) {
	pc, err := NewTestPagedCache(1, 1, 2, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := pc.AllocSequence(1, 4); err != nil {
		t.Fatal(err)
	}
	for tok := range 4 {
		if err := pc.WriteToken(1, tok, 0, []float32{float32(tok), 1}, []float32{2, 3}); err != nil {
			t.Fatal(err)
		}
	}
	if err := pc.AllocSequenceWithPrefix(2, pc.Table(1)[:1], 3); err != nil {
		t.Fatal(err)
	}
	if err := pc.WriteToken(2, 1, 0, []float32{-1, -1}, []float32{-1, -1}); err == nil || !strings.Contains(err.Error(), "is shared") {
		t.Errorf("writing a shared prefix block: error %v, want refusal", err)
	}
	if err := pc.WriteToken(1, 0, 0, []float32{-1, -1}, []float32{-1, -1}); err == nil {
		t.Errorf("owner writing a block it now shares: no error")
	}
	if k, _, err := pc.ReadToken(1, 1, 0); err != nil || k[0] != 1 {
		t.Errorf("ReadToken(1, 1) = %v, %v, want the owner's [1 1]", k, err)
	}
	if err := pc.WriteToken(2, 2, 0, []float32{5, 5}, []float32{6, 6}); err != nil {
		t.Errorf("writing the sharer's own block: %v", err)
	}
	if k, _, _ := pc.ReadToken(2, 2, 0); !slices.Equal(k, []float32{5, 5}) {
		t.Errorf("ReadToken(2, 2) = %v, want [5 5]", k)
	}
	if k, _, _ := pc.ReadToken(1, 3, 0); !slices.Equal(k, []float32{3, 1}) {
		t.Errorf("ReadToken(1, 3) = %v, want [3 1]: the sharer's write landed in the owner's block", k)
	}
}

// Retain and Release refuse a block whose state is corrupt rather than
// index or count through it.
func TestRetainReleaseRefuseCorruptState(t *testing.T) {
	a := NewBlockAllocator(1, 2)
	if err := a.AllocSequence(1, nil, 1); err != nil {
		t.Fatal(err)
	}
	b := a.tables[1][0]
	a.holders[b] = -1
	if err := a.Retain([]int{b}); err == nil {
		t.Error("Retain of a block with -1 holders succeeded")
	}
	a = NewBlockAllocator(1, 2)
	if err := a.AllocSequence(1, nil, 1); err != nil {
		t.Fatal(err)
	}
	a.retained = nil
	if err := a.Retain(a.tables[1]); err == nil {
		t.Error("Retain on an allocator with no Retain counts succeeded")
	}
	if err := a.Release(a.tables[1]); err == nil {
		t.Error("Release on an allocator with no Retain counts succeeded")
	}
}
