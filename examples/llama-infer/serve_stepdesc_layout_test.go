//go:build !darwin && !tpu

package main

import (
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestPlanGraphKeyMatchesLayout checks, without a GPU, that the planner's
// graph key is the key of the shape the executor's layout produces, for
// random mixes of decode rows and prompt chunks with tiling on and off.
func TestPlanGraphKeyMatchesLayout(t *testing.T) {
	const R = 2048
	r := rand.New(rand.NewPCG(1, 82))
	// Tiles of 64/group rows, for groups 8, 4 and 1, and no tiles.
	for _, tile := range []int{8, 16, 64, 0} {
		tiled := tile > 0
		s := &serveStep{serveShared: serveShared{cfg: ModelConfig{VocabSize: 1000, MaxSeqLen: 4096}, slots: 64, maxRows: R, prefillTile: tile}, hostIO: make([]int32, ioOut*R), tiled: tiled}
		for trial := range 2000 {
			var rows []mega.Row
			slot := 0
			for decode := r.IntN(64); decode > 0 && slot < 64; decode-- {
				rows = append(rows, mega.Row{Token: 1, Pos: int32(r.IntN(4000)), Slot: int32(slot)})
				slot++
			}
			for slot < 64 && len(rows) < 512 && r.IntN(3) > 0 {
				start, n := r.IntN(2000), 1+r.IntN(min(100, 512-len(rows)))
				for j := range n {
					rows = append(rows, mega.Row{Token: 2, Pos: int32(start + j), Slot: int32(slot)})
				}
				slot++
			}
			if len(rows) == 0 {
				continue
			}
			outputs := make([]int, min(len(rows), 1+r.IntN(serveOutputRows)))
			for i := range outputs {
				outputs[i] = r.IntN(len(rows))
			}
			srows := make([]serveRow, len(rows))
			for i, row := range rows {
				srows[i] = serveRow{token: row.Token, slot: int(row.Slot), pos: int(row.Pos)}
			}
			sh, err := s.layout(srows, outputs)
			if err != nil {
				t.Fatal(err)
			}
			want := serveGraphKey(sh.rows, sh.outputs, sh.singles, sh.tiles)
			if got := servePlanGraphKey(rows, len(outputs), tiled, tile); got != want {
				t.Fatalf("tile %d trial %d: planner key %#x, layout key %#x (shape %+v)", tile, trial, got, want, sh)
			}
			ctl := &serveStepControl{graphKey: want}
			if err := ctl.checkShape(sh); err != nil {
				t.Fatal(err)
			}
			ctl.graphKey ^= 1
			if err := ctl.checkShape(sh); err == nil {
				t.Fatal("checkShape accepted a wrong graph key")
			}
		}
	}
}

// TestStepPlanDescriptorLayout checks, without a GPU, that the executor's
// layout of the rows of every descriptor stepplan.LowerStep writes is the
// geometry its graph key names, so checkShape accepts the step.
func TestStepPlanDescriptorLayout(t *testing.T) {
	const R = 2048
	s := &serveStep{
		serveShared: serveShared{
			cfg:         ModelConfig{VocabSize: 1000, MaxSeqLen: 4096},
			slots:       64,
			maxRows:     R,
			prefillTile: stepPlanPrefillTile,
		},
		hostIO: make([]int32, ioOut*R),
		tiled:  true,
	}
	for i, d := range stepPlanDescriptors(t, 500) {
		rows := make([]serveRow, len(d.Rows))
		for j, row := range d.Rows {
			rows[j] = serveRow{token: row.Token, slot: int(row.Slot), pos: int(row.Pos)}
		}
		outputs := make([]int, len(d.Outputs))
		for j, o := range d.Outputs {
			outputs[j] = int(o)
		}
		sh, err := s.layout(rows, outputs)
		if err != nil {
			t.Fatal(err)
		}
		if err := (&serveStepControl{graphKey: d.GraphKey}).checkShape(sh); err != nil {
			t.Fatalf("descriptor %d (%d rows, %d outputs): %v", i, len(d.Rows), len(d.Outputs), err)
		}
	}
}
