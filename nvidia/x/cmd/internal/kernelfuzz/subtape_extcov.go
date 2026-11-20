//go:build extcoverage

package kernelfuzz

import "github.com/tmc/fuzztape"

// remainingSubTape returns the unread suffix of t using fuzztape's sub-tape API
// (available on fuzztape's next branch).
func remainingSubTape(t *fuzztape.Tape, _ []byte) []byte {
	return t.Remaining()
}

// advanceSubTape consumes used bytes on t, marking overrun if the worker read
// past the end of the sub-tape so Machine.Splits stays exact.
func advanceSubTape(t *fuzztape.Tape, used int, overrun bool) {
	if used > 0 {
		t.Advance(used)
	}
	if overrun {
		t.Advance(1)
	}
}
