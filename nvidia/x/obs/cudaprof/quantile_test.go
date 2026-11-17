package cudaprof

import (
	"testing"
)

func TestNearestRank(t *testing.T) {
	ten := []int64{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
	tests := []struct {
		name   string
		sorted []int64
		p      float64
		want   int64
	}{
		{"min", ten, 0, 10},
		{"negative", ten, -5, 10},
		{"p10", ten, 10, 10},
		{"p25", ten, 25, 30},
		{"p50", ten, 50, 50},
		{"p75", ten, 75, 80},
		{"p90", ten, 90, 90},
		{"p99", ten, 99, 100},
		{"max", ten, 100, 100},
		{"above max", ten, 150, 100},
		{"odd median", []int64{1, 2, 3, 4, 5}, 50, 3},
		{"single", []int64{7}, 99, 7},
		{"empty", nil, 50, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := NearestRank(tt.sorted, tt.p); got != tt.want {
				t.Errorf("NearestRank(%v, %g) = %d, want %d", tt.sorted, tt.p, got, tt.want)
			}
		})
	}
}

// TestNearestRankSmallSamples checks that P90 of fewer than ten values is
// not their maximum unless rank ⌈0.9·n⌉ is n.
func TestNearestRankSmallSamples(t *testing.T) {
	for n := 1; n <= 20; n++ {
		sorted := make([]int, n)
		for i := range sorted {
			sorted[i] = i + 1
		}
		want := (9*n + 9) / 10 // ⌈0.9·n⌉, the rank and here the value
		if got := NearestRank(sorted, 90); got != want {
			t.Errorf("n=%d: P90 = %d, want %d", n, got, want)
		}
	}
}
