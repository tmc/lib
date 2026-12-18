//go:build linux && !tpu

package main

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// This exercises the actual CPU row layout without a CUDA device. It is
// type-checked by cross-OS vet; executing it still requires a Linux host.
func TestWarmShapesCoverLayout(t *testing.T) {
	for _, tile := range []int{0, 8, 16, 32, 64} {
		tiled := tile > 0
		for _, cap := range []int{1, 128, 256, 512} {
			for _, budget := range []bool{false, true} {
				t.Run(fmt.Sprintf("tile=%d/cap=%d/budget=%v", tile, cap, budget), func(t *testing.T) {
					next := warmTestSnapshot(cap, budget)
					prepared := make(map[serveShape]bool)
					for _, sh := range settingsWarmShapes(next, tiled, 64) {
						prepared[sh] = true
					}
					s := &serveStep{
						serveShared: serveShared{
							cfg:         ModelConfig{VocabSize: 8, MaxSeqLen: 4096},
							slots:       64,
							maxRows:     4096,
							prefillTile: tile,
						},
						tiled:  tiled,
						hostIO: make([]int32, ioOut*4096),
					}
					policy := admissionPolicyFromSnapshot(next)
					rng := rand.New(rand.NewPCG(3, 4))
					for decode := 1; decode <= 64; decode++ {
						limit, _ := policy.promptRows(decode, min(cap, 512-decode))
						for trial := 0; trial < 30; trial++ {
							var rows []serveRow
							var outputs []int
							for i := 0; i < decode; i++ {
								outputs = append(outputs, len(rows))
								rows = append(rows, serveRow{token: 1, slot: i, pos: 7})
							}
							remaining := 0
							if limit > 0 && decode < 64 {
								remaining = 1 + rng.IntN(limit)
							}
							for slot := decode; slot < 64 && remaining > 0; slot++ {
								chunk := remaining
								if slot < 63 {
									chunk = 1 + rng.IntN(remaining)
								}
								for pos := 0; pos < chunk; pos++ {
									rows = append(rows, serveRow{token: 2, slot: slot, pos: pos})
								}
								if rng.IntN(2) == 0 {
									outputs = append(outputs, len(rows)-1)
								}
								remaining -= chunk
							}
							sh, err := s.layout(rows, outputs)
							if err != nil {
								t.Fatal(err)
							}
							sh.sequenceTokens = 0
							if !prepared[sh] {
								t.Fatalf("decode=%d rows=%d outputs=%d: actual layout shape not prepared: %+v", decode, len(rows), len(outputs), sh)
							}
						}
					}
				})
			}
		}
	}
}
