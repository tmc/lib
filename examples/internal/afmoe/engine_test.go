package afmoe

import (
	"slices"
	"testing"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

func TestServingShape(t *testing.T) {
	cfg := Config{MaxSeqLen: maxNativeContext}
	for _, tt := range []struct {
		name                 string
		opt                  Options
		context, pool, batch int
	}{
		{"default", Options{}, maxNativeContext, maxNativeContext, 1},
		{"eight_default", Options{MaxBatch: 8}, 1504, maxNativeContext, 8},
		{"mixed_last_page", Options{MaxContext: 17, MaxBatch: 3}, 17, 96, 3},
		{"context_exceeds_pool", Options{MaxContext: 1505, MaxBatch: 8}, 0, 0, 0},
		{"batch_too_large", Options{MaxBatch: 9}, 0, 0, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, p, b, err := servingShape(cfg, tt.opt)
			if (err != nil) != (tt.batch == 0) || c != tt.context || p != tt.pool || b != tt.batch {
				t.Fatalf("servingShape = (%d, %d, %d, %v), want (%d, %d, %d)", c, p, b, err, tt.context, tt.pool, tt.batch)
			}
		})
	}
}

func TestSlotIDs(t *testing.T) {
	e := Engine{batch: MaxBatch}
	for _, slots := range [][]int32{nil, {0, 0}, {-1}, {8}} {
		if _, err := e.slotIDs(slots); err == nil {
			t.Errorf("slotIDs(%v) accepted an invalid batch", slots)
		}
	}
	ids, err := e.slotIDs([]int32{7, 0, 2})
	if err != nil || len(ids) != 3 || ids[0] != "7" || ids[1] != "0" || ids[2] != "2" {
		t.Fatalf("slotIDs = %v, %v", ids, err)
	}
}

func TestPagedSlotReusePreservesOtherSequence(t *testing.T) {
	s := afmoePagedBatchDecodeSession{
		cache: cudakv.NewBlockAllocator(16, 6), maxBlocksPerSeq: 3,
		seqLengths: make(map[string]int), seqIDMap: make(map[string]int64),
	}
	for _, id := range []string{"0", "1"} {
		if err := s.cache.AllocSequence(s.seqHandle(id), nil, 17); err != nil {
			t.Fatal(err)
		}
		s.seqLengths[id] = 17
	}
	want, lengths, err := s.exportTables([]string{"1"}, 3)
	if err != nil {
		t.Fatal(err)
	}
	s.freeSequences([]string{"0"})
	if err := s.cache.AllocSequence(s.seqHandle("0"), nil, 33); err != nil {
		t.Fatal(err)
	}
	got, gotLengths, err := s.exportTables([]string{"1"}, 3)
	if err != nil || !slices.Equal(got, want) || !slices.Equal(gotLengths, lengths) {
		t.Fatalf("surviving sequence changed: table %v, lengths %v, error %v", got, gotLengths, err)
	}
}
