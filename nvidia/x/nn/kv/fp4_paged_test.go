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
