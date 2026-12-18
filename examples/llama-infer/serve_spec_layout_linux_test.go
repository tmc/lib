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
		s := &serveStep{serveShared: serveShared{maxRows: 512, slots: 2, prefillTile: 16}, tiled: true, verifying: true, hostIO: make([]int32, ioOut*512)}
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

// TestServeSpecVerifyRows checks both sides of the single-slot,
// packed batch, and explicitly configured verification limits.
func TestServeSpecVerifyRows(t *testing.T) {
	for _, tt := range []struct {
		name                     string
		slots, verifyRows, limit int
	}{
		{"single", 1, 0, serveVerifyRows},
		{"batched", serveBatchedSpecMaxSlots, 0, serveBatchVerifyRows},
		{"explicit", 1, 2 * serveVerifyRows, 2 * serveVerifyRows},
	} {
		t.Run(tt.name, func(t *testing.T) {
			const capacity = 512
			s := &serveStep{
				serveShared: serveShared{
					cfg:         ModelConfig{VocabSize: 256, MaxSeqLen: capacity},
					maxRows:     capacity,
					slots:       tt.slots,
					prefillTile: 16,
				},
				tiled:      true,
				verifying:  true,
				verifyRows: tt.verifyRows,
				hostIO:     make([]int32, ioOut*capacity),
			}
			rows := make([]serveRow, tt.limit+1)
			outputs := make([]int, len(rows))
			for i := range rows {
				rows[i] = serveRow{token: 1, slot: min(i/serveVerifyRows, tt.slots-1), pos: 4 + i}
				outputs[i] = i
			}
			sh, err := s.layout(rows[:tt.limit], outputs[:tt.limit])
			if err != nil {
				t.Fatalf("%d rows: %v", tt.limit, err)
			}
			if sh.tiles || sh.singles < tt.limit || sh.outputs < tt.limit {
				t.Errorf("%d rows: shape %+v, want every row single and an output", tt.limit, sh)
			}
			if _, err := s.layout(rows, outputs); err == nil {
				t.Errorf("accepted %d rows, limit %d", len(rows), tt.limit)
			}
		})
	}
}
