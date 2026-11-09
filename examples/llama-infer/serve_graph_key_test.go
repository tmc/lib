//go:build !tpu

package main

import "testing"

func TestServeShapeGraphKey(t *testing.T) {
	sh := serveShape{rows: 24, outputs: 4, singles: 2, tiles: true, sequenceTokens: 19}
	want := serveShape{rows: 24, outputs: 4, singles: 2, tiles: true}
	if got := sh.graphKey(); got != want {
		t.Fatalf("graphKey(%+v) = %+v, want %+v", sh, got, want)
	}
	other := sh
	other.sequenceTokens = 300
	if other.graphKey() != sh.graphKey() {
		t.Fatal("steps differing only in sequence tokens have different graph keys")
	}
	other = sh
	other.singles = 3
	if other.graphKey() == sh.graphKey() {
		t.Fatal("steps with different launch geometry share a graph key")
	}
}
