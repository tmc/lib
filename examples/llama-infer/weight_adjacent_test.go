//go:build !tpu

package main

import "testing"

func TestAdjacentSpans(t *testing.T) {
	const base = 1 << 20
	for _, tt := range []struct {
		name  string
		spans []weightSpan
		want  int
		ok    bool
	}{
		{"none", nil, 0, false},
		{"one", []weightSpan{{base, 8, 8}}, 8, true},
		{"query key value", []weightSpan{{base, 8, 16}, {base + 16, 4, 8}, {base + 24, 4, 4}}, 16, true},
		{"gap", []weightSpan{{base, 8, 32}, {base + 18, 4, 14}}, 0, false},
		{"overlap", []weightSpan{{base, 8, 16}, {base + 14, 4, 9}}, 0, false},
		{"out of order", []weightSpan{{base + 16, 4, 4}, {base, 8, 12}}, 0, false},
		// Two allocations that happen to sit next to each other: the
		// first one's capacity ends where the second begins.
		{"separate allocations", []weightSpan{{base, 8, 8}, {base + 16, 4, 4}}, 0, false},
		{"empty tensor", []weightSpan{{base, 8, 8}, {base + 16, 0, 0}}, 0, false},
	} {
		got, ok := adjacentSpans(tt.spans)
		if got != tt.want || ok != tt.ok {
			t.Errorf("%s: adjacentSpans = %d, %v, want %d, %v", tt.name, got, ok, tt.want, tt.ok)
		}
	}
}
