//go:build linux && !tpu

package main

import "testing"

func TestBatchArgmaxCampaignLeaseAncestry(t *testing.T) {
	parents := map[int]int{31: 30, 30: 20, 20: 1, 41: 42, 42: 41}
	for _, tt := range []struct {
		parent, holder int
		want           bool
	}{
		{31, 20, true},
		{31, 31, true},
		{31, 7, false},
		{31, 1, false},
		{41, 20, false},
	} {
		if got := batchArgmaxLeaseAncestor(tt.parent, tt.holder, func(p int) int { return parents[p] }); got != tt.want {
			t.Errorf("parent=%d holder=%d got %t, want %t", tt.parent, tt.holder, got, tt.want)
		}
	}
}
