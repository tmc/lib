//go:build linux && !tpu

package main

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"testing"
)

// TestServeSpecNgramLayoutUnchanged pins the layout of n-gram verification
// steps, 1 to 4 rows (serve.spec_ngram allows 3 drafts): their shape and
// every staged io value. Raising serveVerifyRows for longer drafts must
// leave them as they were.
func TestServeSpecNgramLayoutUnchanged(t *testing.T) {
	// Recorded at ab89696d64, before serveVerifyRows.
	want := map[int]string{
		1: "{rows:1 outputs:1 singles:1 tiles:false sampled:false sequenceTokens:21} da262adc9b5e7637",
		2: "{rows:2 outputs:2 singles:2 tiles:false sampled:false sequenceTokens:43} acb96aa6f997604b",
		3: "{rows:4 outputs:4 singles:4 tiles:false sampled:false sequenceTokens:66} 3cb52b5685d5e9c6",
		4: "{rows:4 outputs:4 singles:4 tiles:false sampled:false sequenceTokens:90} 23a6f8ae4fdcbfcd",
	}
	for n := 1; n <= 4; n++ {
		s := &serveStep{serveShared: serveShared{maxRows: 512, slots: 2}, tiled: true, verifying: true, hostIO: make([]int32, ioOut*512)}
		s.cfg.VocabSize, s.cfg.MaxSeqLen = 256, 64
		var rows []serveRow
		var outputs []int
		for i := range n {
			rows = append(rows, serveRow{token: int32(10 + i), slot: 1, pos: 20 + i, seq: 3})
			outputs = append(outputs, i)
		}
		sh, err := s.layout(rows, outputs)
		if err != nil {
			t.Fatalf("%d rows: %v", n, err)
		}
		h := sha256.New()
		binary.Write(h, binary.LittleEndian, s.hostIO)
		got := fmt.Sprintf("%+v %x", sh, h.Sum(nil)[:8])
		if got != want[n] {
			t.Errorf("%d-row verification layout:\n got %s\nwant %s", n, got, want[n])
		}
	}
}

// TestServeSpecVerifyRows checks that a verification step takes up to
// serveVerifyRows rows, a DNeo block, and no more.
func TestServeSpecVerifyRows(t *testing.T) {
	for _, tt := range []struct {
		rows int
		ok   bool
	}{{serveVerifyRows, true}, {serveVerifyRows + 1, false}} {
		s := &serveStep{serveShared: serveShared{maxRows: 512, slots: 1}, verifying: true, hostIO: make([]int32, ioOut*512)}
		s.cfg.VocabSize, s.cfg.MaxSeqLen = 256, 64
		var rows []serveRow
		var outputs []int
		for i := range tt.rows {
			rows = append(rows, serveRow{token: 1, slot: 0, pos: 4 + i})
			outputs = append(outputs, i)
		}
		sh, err := s.layout(rows, outputs)
		if (err == nil) != tt.ok {
			t.Errorf("%d rows: err %v, want ok=%v", tt.rows, err, tt.ok)
		}
		if err == nil && (sh.tiles || sh.singles < tt.rows || sh.outputs < tt.rows) {
			t.Errorf("%d rows: shape %+v, want every row single and an output", tt.rows, sh)
		}
	}
}
