//go:build linux && !tpu

package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// Exercise the wide I/O stride without allocating CUDA resources.
func TestBurstPrefillLayout(t *testing.T) {
	const tile = 16
	for _, capacity := range []int{512, 2048, 4096} {
		s := &serveStep{
			serveShared: serveShared{
				cfg:         ModelConfig{VocabSize: 100, MaxSeqLen: 512},
				slots:       64,
				maxRows:     capacity,
				prefillTile: tile,
			},
			tiled:  true,
			hostIO: make([]int32, ioOut*capacity),
		}
		rows := make([]serveRow, capacity)
		var outputs []int
		for i := range rows {
			rows[i] = serveRow{token: 42, slot: i / 256, pos: i % 256}
			if i%256 == 255 {
				outputs = append(outputs, i)
			}
		}
		sh, err := s.layout(rows, outputs)
		if err != nil {
			t.Fatal(err)
		}
		if sh.rows != capacity || sh.outputs != mega.PadRows(len(outputs)) || !sh.tiles || sh.singles != 0 {
			t.Fatalf("capacity %d: shape %+v", capacity, sh)
		}
		if got := s.hostIO[ioTiles*capacity+capacity-1]; got != int32(capacity/tile) {
			t.Fatalf("tile count %d", got)
		}
		for i, r := range rows {
			if s.hostIO[ioTokens*capacity+i] != r.token || s.hostIO[ioSlots*capacity+i] != int32(r.slot) || s.hostIO[ioPos*capacity+i] != int32(r.pos) {
				t.Fatalf("capacity %d: corrupt row %d", capacity, i)
			}
		}
		widths := mega.PadWidths(capacity)
		if widths[len(widths)-1] != capacity {
			t.Fatalf("plans stop at %d", widths[len(widths)-1])
		}
	}
}
