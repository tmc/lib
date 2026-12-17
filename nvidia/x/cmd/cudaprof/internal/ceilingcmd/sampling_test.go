// Copyright 2026 The Authors. All rights reserved.

package ceilingcmd

import "testing"

func TestMedianElapsed(t *testing.T) {
	for _, tt := range []struct {
		samples []float64
		want    float64
	}{
		{[]float64{5, 1, 2}, 2},
		{[]float64{5, 9, 1, 2}, 3.5},
		{[]float64{1, 9, 6, 5, 2, 10, 3, 4, 8, 7}, 5.5},
	} {
		if got := medianElapsed(tt.samples); got != tt.want {
			t.Errorf("medianElapsed(%v) = %v, want %v", tt.samples, got, tt.want)
		}
	}
}
