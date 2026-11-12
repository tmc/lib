//go:build !windows

package moonep

import (
	"errors"
	"fmt"
)

// WorstCaseRecvRows returns the receive rows one destination rank needs
// for any routing of r ranks of s tokens each with top-k routing: r*s*k,
// reached when every route of every rank names an expert of the same
// rank. Repeated expert IDs within a token are not rejected, so the bound
// holds with or without them.
//
// A [Layout] sizes NvSCapacity for the balanced load s*k, which is the
// worst case divided by r; use [CheckRecv] to reject a routing it cannot
// hold.
func WorstCaseRecvRows(r, s, k int) int {
	return r * s * k
}

// ErrRecvOverflow reports a routing that sends a rank more routes than
// its receive rows.
var ErrRecvOverflow = errors.New("routes exceed receive rows")

// CheckRecv reports whether a routing fits in rows receive rows per rank.
// tokensPerExpert is [r, e]: entry (src, x) counts the routes source rank
// src sends to expert x. Experts are placed in contiguous blocks of e/r
// per rank. It returns an error wrapping [ErrRecvOverflow] naming the
// first rank whose received routes exceed rows.
func CheckRecv(tokensPerExpert []int32, r, e, rows int) error {
	if r < 1 || e < r || e%r != 0 {
		return fmt.Errorf("moonep: check recv: %d experts over %d ranks", e, r)
	}
	if len(tokensPerExpert) != r*e {
		return fmt.Errorf("moonep: check recv: tokensPerExpert len %d, want %d", len(tokensPerExpert), r*e)
	}
	epn := e / r
	for dst := range r {
		n := 0
		for src := range r {
			for _, c := range tokensPerExpert[src*e+dst*epn : src*e+(dst+1)*epn] {
				n += int(c)
			}
		}
		if n > rows {
			return fmt.Errorf("moonep: rank %d receives %d routes, %d rows: %w", dst, n, rows, ErrRecvOverflow)
		}
	}
	return nil
}
