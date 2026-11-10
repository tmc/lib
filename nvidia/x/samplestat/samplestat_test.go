package samplestat

import (
	"encoding/json"
	"math"
	"testing"
)

func TestQuantile(t *testing.T) {
	ten := []int64{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
	tests := []struct {
		name   string
		sorted []int64
		p      float64
		m      Method
		want   float64
	}{
		{"rank min", ten, 0, NearestRank, 10},
		{"rank negative", ten, -0.5, NearestRank, 10},
		{"rank p10", ten, 0.10, NearestRank, 10},
		{"rank p25", ten, 0.25, NearestRank, 30},
		{"rank p50", ten, 0.50, NearestRank, 50},
		{"rank p70", ten, 0.70, NearestRank, 70},
		{"rank p75", ten, 0.75, NearestRank, 80},
		{"rank p90", ten, 0.90, NearestRank, 90},
		{"rank p99", ten, 0.99, NearestRank, 100},
		{"rank max", ten, 1, NearestRank, 100},
		{"rank above max", ten, 1.5, NearestRank, 100},
		{"rank n=1", []int64{7}, 0.99, NearestRank, 7},
		{"rank n=2 median", []int64{1, 3}, 0.5, NearestRank, 1},
		{"rank n=5 p99", []int64{1, 2, 3, 4, 100}, 0.99, NearestRank, 100},
		{"linear min", ten, 0, Linear, 10},
		{"linear p25", ten, 0.25, Linear, 32.5},
		{"linear p50", ten, 0.5, Linear, 55},
		{"linear p90", ten, 0.9, Linear, 91},
		{"linear max", ten, 1, Linear, 100},
		{"linear above max", ten, 2, Linear, 100},
		{"linear negative", ten, -1, Linear, 10},
		{"linear n=1", []int64{7}, 0.3, Linear, 7},
		{"linear n=2 median", []int64{1, 3}, 0.5, Linear, 2},
		{"linear n=5 p99", []int64{1, 2, 3, 4, 100}, 0.99, Linear, 96.16},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := Quantile(tt.sorted, tt.p, tt.m); math.Abs(got-tt.want) > 1e-9 {
				t.Errorf("Quantile(%v, %g, %v) = %v, want %v", tt.sorted, tt.p, tt.m, got, tt.want)
			}
		})
	}
	for _, m := range []Method{NearestRank, Linear, Method(9)} {
		if got := Quantile([]float64(nil), 0.5, m); !math.IsNaN(got) {
			t.Errorf("Quantile(nil, 0.5, %v) = %v, want NaN", m, got)
		}
	}
	if got := Quantile(ten, 0.5, Method(9)); !math.IsNaN(got) {
		t.Errorf("Quantile with unknown method = %v, want NaN", got)
	}
}

// TestRankSmallSamples checks P90 at every n up to 100, rank ⌈0.9n⌉, so
// not the maximum until 0.9n rounds up to n; and every whole percentile
// against integer arithmetic, which catches float products such as
// 0.28·25 = 7.000000000000001.
func TestRankSmallSamples(t *testing.T) {
	for n := 1; n <= 100; n++ {
		sorted := make([]int, n)
		for i := range sorted {
			sorted[i] = i + 1
		}
		want := (9*n + 9) / 10
		if got := Rank(sorted, 0.9); got != want {
			t.Errorf("n=%d: P90 = %d, want %d", n, got, want)
		}
		for k := 1; k <= 100; k++ {
			want := (k*n + 99) / 100 // ⌈k·n/100⌉ in integers
			want = min(max(want, 1), n)
			if got := Rank(sorted, float64(k)/100); got != want {
				t.Errorf("n=%d: Rank(%d%%) = %d, want %d", n, k, got, want)
			}
		}
	}
	if got := Rank([]string(nil), 0.5); got != "" {
		t.Errorf("Rank(nil) = %q, want zero value", got)
	}
}

func TestMedian(t *testing.T) {
	tests := []struct {
		sorted []float64
		want   float64
	}{
		{[]float64{4}, 4},
		{[]float64{1, 2}, 1.5},
		{[]float64{1, 2, 9}, 2},
		{[]float64{1, 2, 3, 10}, 2.5},
	}
	for _, tt := range tests {
		if got := Median(tt.sorted); got != tt.want {
			t.Errorf("Median(%v) = %v, want %v", tt.sorted, got, tt.want)
		}
	}
}

func TestMethodText(t *testing.T) {
	for _, m := range []Method{NearestRank, Linear} {
		b, err := json.Marshal(struct{ M Method }{m})
		if err != nil {
			t.Fatal(err)
		}
		var got struct{ M Method }
		if err := json.Unmarshal(b, &got); err != nil {
			t.Fatal(err)
		}
		if got.M != m {
			t.Errorf("round trip of %v through %s = %v", m, b, got.M)
		}
	}
	if b, _ := json.Marshal(struct{ M Method }{Linear}); string(b) != `{"M":"linear"}` {
		t.Errorf("Linear marshals as %s", b)
	}
	if _, err := json.Marshal(Method(9)); err == nil {
		t.Error("unknown method marshalled")
	}
	var m Method
	if err := m.UnmarshalText([]byte("mean")); err == nil {
		t.Error("unknown method name accepted")
	}
}
