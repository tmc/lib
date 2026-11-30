package kv_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

func ExampleFP4PagedLayout_Bytes() {
	// The allocations hold 512 rows of one head.
	layout := kv.FP4PagedLayout{Format: kvquant.NVFP4, PageSize: 64, PageCount: 8}
	packed, scales, _ := layout.Bytes()
	fmt.Println(packed, scales)
	// Output: 65536 8192
}

func TestFP4PagedLayout(t *testing.T) {
	tests := []struct {
		name string
		l    kv.FP4PagedLayout
		s    int
		ok   bool
	}{
		{"NVFP4", kv.FP4PagedLayout{Format: kvquant.NVFP4, PageSize: 64, PageCount: 8}, 8192, true},
		{"MXFP4", kv.FP4PagedLayout{Format: kvquant.MXFP4, PageSize: 64, PageCount: 8}, 4096, true},
		{"bad format", kv.FP4PagedLayout{Format: 99, PageSize: 64, PageCount: 8}, 0, false},
		{"empty", kv.FP4PagedLayout{Format: kvquant.NVFP4, PageCount: 8}, 0, false},
		{"negative", kv.FP4PagedLayout{Format: kvquant.NVFP4, PageSize: 64, PageCount: -1}, 0, false},
		{"row overflow", kv.FP4PagedLayout{Format: kvquant.NVFP4, PageSize: 2, PageCount: math.MaxInt32}, 0, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p, s, err := tc.l.Bytes()
			if tc.ok {
				if err != nil || p != 65536 || s != tc.s {
					t.Fatalf("Bytes() = %d, %d, %v, want 65536, %d, nil", p, s, err, tc.s)
				}
			} else if err == nil {
				t.Fatalf("Bytes() = %d, %d, nil, want error", p, s)
			}
		})
	}
}

func ExampleFP4DecodeScratch() {
	// Split the page table for 64 queries eight ways.
	n, _ := kv.FP4DecodeScratch(64, 8)
	fmt.Println(n)
	// Output: 66560
}

func TestFP4DecodeScratch(t *testing.T) {
	for _, test := range []struct {
		queries, parts, want int
	}{
		{2, 1, 0},
		{2, 3, 780},
		{0, 2, -1},
		{2, 0, -1},
		{2, 17, -1},
		{math.MaxInt, 2, -1},
	} {
		got, err := kv.FP4DecodeScratch(test.queries, test.parts)
		if (test.want < 0 && err == nil) || (test.want >= 0 && (err != nil || got != test.want)) {
			t.Errorf("FP4DecodeScratch(%d, %d) = %d, %v, want %d (-1 means error)", test.queries, test.parts, got, err, test.want)
		}
	}
}

func ExampleFP4GatedView_Layout() {
	view := kv.FP4GatedView{Slots: 2, Layers: 3, KVHeads: 4, MaxSequence: 16}
	layout, _ := view.Layout(kvquant.MXFP4)
	fmt.Println(layout.PageSize, layout.PageCount)
	// Output: 2 384
}

func TestFP4GatedView(t *testing.T) {
	for _, view := range []kv.FP4GatedView{
		{},
		{Slots: 16, Layers: 16, KVHeads: 8, MaxSequence: math.MaxInt32},
		{Slots: 1, Layers: -1, KVHeads: 4, MaxSequence: 8},
	} {
		if _, err := view.Layout(kvquant.NVFP4); err == nil {
			t.Errorf("Layout(%+v) unexpectedly succeeded", view)
		}
	}
}
