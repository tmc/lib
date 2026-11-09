package cudaspec

import (
	"fmt"
	"reflect"
	"testing"
)

func TestNgramFeedIncremental(t *testing.T) {
	a, b := NewNgramDrafter(3), NewNgramDrafter(3)
	tokens := []int32{1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3}
	a.Feed(tokens)
	for _, tok := range tokens {
		b.Feed([]int32{tok})
	}
	if !reflect.DeepEqual(a.table, b.table) {
		t.Fatalf("incremental table = %v, want %v", b.table, a.table)
	}
	b.Feed(nil)
	if !reflect.DeepEqual(a.table, b.table) {
		t.Fatal("empty feed reindexed old contexts")
	}
	if got := b.Draft(tokens, 3); len(got) == 0 || got[0] != 5 {
		t.Fatalf("most recent continuation = %v", got)
	}
}

func BenchmarkNgramDraft(b *testing.B) {
	for _, size := range []int{32, 65536} {
		b.Run(fmt.Sprint(size), func(b *testing.B) {
			tokens := make([]int32, size)
			for i := range tokens {
				tokens[i] = int32(i % 8)
			}
			d := NewNgramDrafter(3)
			d.Feed(tokens)
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				d.Draft(tokens, 3)
			}
		})
	}
}
