//go:build !windows

package moonep

import (
	"errors"
	"testing"
)

// skewed returns [r, e] counts in which every rank sends all s*k routes
// to rank 0, split between its first two experts when it has two.
func skewed(r, e, s, k int) []int32 {
	tpe := make([]int32, r*e)
	for src := range r {
		n := int32(s * k)
		if e/r > 1 {
			tpe[src*e+1] = n / 2
			n -= n / 2
		}
		tpe[src*e] = n
	}
	return tpe
}

func TestCheckRecv(t *testing.T) {
	const R, E, S, K = 4, 8, 3, 2
	worst := WorstCaseRecvRows(R, S, K)
	if worst != R*S*K {
		t.Fatalf("WorstCaseRecvRows = %d, want %d", worst, R*S*K)
	}
	balanced := make([]int32, R*E) // each rank sends its S*K routes to its own first expert
	for src := range R {
		balanced[src*E+src*(E/R)] = S * K
	}
	tests := []struct {
		name string
		tpe  []int32
		rows int
		want error
	}{
		{"all to one rank at the worst case", skewed(R, E, S, K), worst, nil},
		{"all to one rank one row short", skewed(R, E, S, K), worst - 1, ErrRecvOverflow},
		{"all to one rank in balanced rows", skewed(R, E, S, K), S * K, ErrRecvOverflow},
		{"balanced in balanced rows", balanced, S * K, nil},
	}
	for _, tt := range tests {
		if err := CheckRecv(tt.tpe, R, E, tt.rows); !errors.Is(err, tt.want) {
			t.Errorf("%s: err = %v, want %v", tt.name, err, tt.want)
		}
	}
	if err := CheckRecv(make([]int32, R*E-1), R, E, worst); err == nil || errors.Is(err, ErrRecvOverflow) {
		t.Errorf("short counts: err = %v, want a shape error", err)
	}
}
