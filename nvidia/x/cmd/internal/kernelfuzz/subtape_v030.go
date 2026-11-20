//go:build !extcoverage

package kernelfuzz

import "github.com/tmc/fuzztape"

// remainingSubTape returns the unread suffix of raw corresponding to t.Pos().
// This keeps builds green against released fuzztape v0.3.0 (used by all.bash)
// while preserving byte-for-byte identical decoding with the extcoverage build.
func remainingSubTape(t *fuzztape.Tape, raw []byte) []byte {
	pos := t.Pos()
	if pos >= len(raw) {
		return nil
	}
	return raw[pos:]
}

// advanceSubTape advances t by used bytes (plus one byte on overrun so t records
// exhaustion identically to Tape.Advance).
func advanceSubTape(t *fuzztape.Tape, used int, overrun bool) {
	for range used {
		t.Byte()
	}
	if overrun {
		t.Byte()
	}
}
