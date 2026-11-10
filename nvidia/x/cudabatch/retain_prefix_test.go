package cudabatch

import (
	"errors"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakv"
)

func TestRetainPrefixWholeBlocks(t *testing.T) {
	pool := cudakv.NewBlockAllocator(2, 8)
	tracker := NewMemoryBudgetTracker(pool)
	table, err := tracker.AllocSequence(1, nil, 5)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		tokens  int
		want    []int
		wantErr bool
	}{
		{0, []int{}, false},
		{3, table[:1], false},
		{5, table[:2], false}, // the third block is partly filled
		{6, nil, true},
		{-1, nil, true},
	} {
		got, err := tracker.RetainPrefix(1, tt.tokens)
		if (err != nil) != tt.wantErr || !tt.wantErr && !slices.Equal(got, tt.want) {
			t.Errorf("RetainPrefix(1, %d) = %v, %v, want %v (error %v)", tt.tokens, got, err, tt.want, tt.wantErr)
			continue
		}
		if err := pool.Check(); err != nil {
			t.Errorf("after RetainPrefix(1, %d): %v", tt.tokens, err)
		}
		if err := tracker.ReleasePrefix(got); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := tracker.RetainPrefix(2, 0); err == nil {
		t.Errorf("RetainPrefix of an unknown sequence: no error")
	}

	kept, err := tracker.RetainPrefix(1, 4)
	if err != nil {
		t.Fatal(err)
	}
	tracker.FreeSequence(1)
	for _, b := range kept {
		if h, _ := pool.Holders(b); h != 1 {
			t.Errorf("retained block %d has %d holders after the sequence ended, want 1", b, h)
		}
	}
	if err := tracker.ReleasePrefix(kept); err != nil {
		t.Fatal(err)
	}
	if n := pool.NumFreeBlocks(); n != 8 {
		t.Errorf("%d free blocks after releasing everything, want 8", n)
	}
	if _, err := NewMemoryBudgetTracker(unownedBlockManager{}).RetainPrefix(1, 0); !errors.Is(err, ErrCorruptBlockTable) {
		t.Errorf("RetainPrefix on an unowned manager: %v, want ErrCorruptBlockTable", err)
	}
}
