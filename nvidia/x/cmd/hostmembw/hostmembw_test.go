package main

import (
	"math"
	"slices"
	"strings"
	"testing"
)

func TestParseCPUList(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want []int
		err  string
	}{
		{"mixed", "0-3,8,10-11", []int{0, 1, 2, 3, 8, 10, 11}, ""},
		{"newline", "0-1\n", []int{0, 1}, ""},
		{"single", "5", []int{5}, ""},
		{"degenerate range", "4-4", []int{4}, ""},
		{"empty", "", []int{}, ""},
		{"blank", " \n", []int{}, ""},
		{"descending range", "3-1", nil, "descends"},
		{"not ascending", "4,2", nil, "not ascending"},
		{"overlap", "0-3,3", nil, "not ascending"},
		{"letter", "0-a", nil, "bad cpu"},
		{"negative", "-1", nil, "bad cpu"},
		{"empty element", "0,,2", nil, "bad cpu"},
		{"trailing comma", "0,", nil, "bad cpu"},
		{"open range", "2-", nil, "bad cpu"},
		{"two dashes", "1-2-3", nil, "bad cpu"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseCPUList(tt.in)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("parseCPUList(%q) = %v, %v; want error containing %q", tt.in, got, err, tt.err)
				}
				return
			}
			if err != nil || !slices.Equal(got, tt.want) {
				t.Fatalf("parseCPUList(%q) = %v, %v; want %v", tt.in, got, err, tt.want)
			}
			if f := formatCPUList(got); strings.TrimSpace(tt.in) != "" && f != canonical(tt.in) {
				t.Errorf("formatCPUList(%v) = %q, want %q", got, f, canonical(tt.in))
			}
		})
	}
}

// canonical returns the CPU list s as formatCPUList writes it.
func canonical(s string) string {
	switch s = strings.TrimSpace(s); s {
	case "4-4":
		return "4"
	}
	return s
}

func TestSummarize(t *testing.T) {
	tests := []struct {
		name          string
		in            []float64
		med, min, max float64
		wantErr       bool
	}{
		{"one", []float64{5}, 5, 5, 5, false},
		{"odd", []float64{3, 1, 2}, 2, 1, 3, false},
		{"even", []float64{4, 1, 3, 2}, 2.5, 1, 4, false},
		{"empty", nil, 0, 0, 0, true},
		{"zero", []float64{1, 0}, 0, 0, 0, true},
		{"negative", []float64{-1}, 0, 0, 0, true},
		{"nan", []float64{1, math.NaN()}, 0, 0, 0, true},
		{"inf", []float64{math.Inf(1)}, 0, 0, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := slices.Clone(tt.in)
			med, min, max, err := summarize(tt.in)
			if (err != nil) != tt.wantErr {
				t.Fatalf("summarize(%v) error = %v, want error %v", tt.in, err, tt.wantErr)
			}
			if err == nil && (med != tt.med || min != tt.min || max != tt.max) {
				t.Errorf("summarize(%v) = %v, %v, %v; want %v, %v, %v", tt.in, med, min, max, tt.med, tt.min, tt.max)
			}
			if !slices.Equal(in, tt.in) && !tt.wantErr {
				t.Errorf("summarize reordered its input")
			}
		})
	}
}

func TestTriangle(t *testing.T) {
	for _, n := range []uint64{0, 1, 2, 3, 4, 7, 1000, 1001} {
		var want uint64
		for i := range n {
			want += i
		}
		if got := triangle(n); got != want {
			t.Errorf("triangle(%d) = %d, want %d", n, got, want)
		}
	}
	// Past 2^32 words the product wraps; it must wrap as the sum does.
	n := uint64(1)<<33 + 1
	if got, want := triangle(n), (n/2)*n; got != want {
		t.Errorf("triangle(%d) = %#x, want %#x", n, got, want)
	}
}

func TestSumWords(t *testing.T) {
	for n := range 10 {
		s := make([]uint64, n)
		var want uint64
		for i := range s {
			s[i] = uint64(i*i + 1)
			want += s[i]
		}
		if got := sumWords(s); got != want {
			t.Errorf("sumWords(%v) = %d, want %d", s, got, want)
		}
	}
}

// TestMeasure runs a 32 MiB buffer end to end on 2 threads.
func TestMeasure(t *testing.T) {
	cfg := Config{Bytes: 32 << 20, Threads: 2, Runs: 3, Node: -1}
	res, err := Measure(cfg, sumWords)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []Rates{res.Read, res.Copy} {
		if len(r.GBps) != cfg.Runs || !(r.Min > 0) || r.Min > r.Median || r.Median > r.Max {
			t.Errorf("rates %+v", r)
		}
	}
	if res.Pinned || res.Threads != 2 || res.Bytes != 32<<20 || res.Method == "" {
		t.Errorf("result %+v", res)
	}
}

// TestMeasureWrongSum checks that a read kernel that skips a word, or
// one that does no work, yields an error and no rate.
func TestMeasureWrongSum(t *testing.T) {
	kernels := []struct {
		name string
		sum  func([]uint64) uint64
	}{
		{"skips last word", func(s []uint64) uint64 { return sumWords(s[:max(len(s)-1, 0)]) }},
		{"no work", func([]uint64) uint64 { return 0 }},
	}
	for _, k := range kernels {
		t.Run(k.name, func(t *testing.T) {
			res, err := Measure(Config{Bytes: 32 << 20, Threads: 2, Runs: 2, Node: -1}, k.sum)
			if err == nil || !strings.Contains(err.Error(), "read pass 0") {
				t.Fatalf("Measure with a wrong read kernel = %+v, %v; want the first read pass to fail", res, err)
			}
		})
	}
}

// TestMeasureCopyChecked checks that Measure sums the copied half after
// the copy passes, besides the read passes.
func TestMeasureCopyChecked(t *testing.T) {
	calls := 0
	// The read passes call sum once per share; the copy check once more.
	sum := func(s []uint64) uint64 {
		calls++
		return sumWords(s)
	}
	if _, err := Measure(Config{Bytes: 1 << 20, Threads: 1, Runs: 1, Node: -1}, sum); err != nil {
		t.Fatal(err)
	}
	if calls != 2 {
		t.Errorf("sum called %d times, want 2 (one read pass, one copy check)", calls)
	}
}

func TestMeasureConfig(t *testing.T) {
	tests := []struct {
		name string
		cfg  Config
	}{
		{"zero bytes", Config{Bytes: 0, Threads: 1, Runs: 1}},
		{"odd bytes", Config{Bytes: 24, Threads: 1, Runs: 1}},
		{"no threads", Config{Bytes: 16, Threads: 0, Runs: 1}},
		{"no runs", Config{Bytes: 16, Threads: 1, Runs: 0}},
		{"cpuless node", Config{Bytes: 16, Threads: 1, Runs: 1, Node: 2, CPUs: []int{}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Measure(tt.cfg, sumWords); err == nil {
				t.Errorf("Measure(%+v) succeeded", tt.cfg)
			}
		})
	}
}
