//go:build linux

package main

import (
	"math"
	"testing"
)

func TestSplitExactGroupedLogits(t *testing.T) {
	for n := 2; n <= exactGroupedMaxRows; n++ {
		packed := make([]float32, n*Flash.Vocab)
		for i := range packed {
			packed[i] = float32(i) + .5
		}
		packed[Flash.Vocab] = math.Float32frombits(1 << 31)
		rows, err := splitExactGroupedLogits(packed, n)
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != n {
			t.Fatalf("width %d: got %d rows", n, len(rows))
		}
		for i, row := range rows {
			if len(row) != Flash.Vocab || cap(row) != Flash.Vocab {
				t.Fatalf("width %d row %d: unexpected extent %d/%d", n, i, len(row), cap(row))
			}
			for j, got := range row {
				want := packed[i*Flash.Vocab+j]
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("width %d row %d word %d differs", n, i, j)
				}
			}
		}
		last := len(packed) - 1
		packed[last] = float32(math.NaN())
		if got, err := splitExactGroupedLogits(packed, n); err == nil || got != nil {
			t.Fatal("nonfinite terminal word was accepted")
		}
	}
	for _, n := range []int{0, 1, 2, exactGroupedMaxRows + 1} {
		if got, err := splitExactGroupedLogits(nil, n); err == nil || got != nil {
			t.Fatalf("accepted empty storage for width %d", n)
		}
	}
}
