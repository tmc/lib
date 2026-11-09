//go:build linux && !tpu

package main

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestServeDescRows checks that descriptor rows carry each row's packed
// sequence, not one looked up by slot: rows 0 and 2 share slot 3 across a
// slot reuse and keep their own sequences.
func TestServeDescRows(t *testing.T) {
	rows := []serveRow{{token: 5, slot: 3, pos: 9, seq: 11}, {token: 6, slot: 1, pos: 0, seq: 12}, {token: 7, slot: 3, pos: 0, seq: 13}}
	want := []stepdesc.Row{{Token: 5, Pos: 9, Slot: 3, Seq: 11}, {Token: 6, Pos: 0, Slot: 1, Seq: 12}, {Token: 7, Pos: 0, Slot: 3, Seq: 13}}
	if got := serveDescRows(rows); !slices.Equal(got, want) {
		t.Errorf("serveDescRows = %+v, want %+v", got, want)
	}
}
