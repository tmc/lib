//go:build !tpu

package main

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestServeReplayStaleSegments checks that a replay of a log replays only
// that run's steps when an earlier run on the same -serve-descriptor-log
// path rotated through files the later run did not reach.
func TestServeReplayStaleSegments(t *testing.T) {
	path := filepath.Join(t.TempDir(), "steps.log")
	run := func(model string, steps int) {
		l, err := mega.OpenLog(path, mega.Preamble{ModelHash: model}, 1, 4) // rotate after every step
		if err != nil {
			t.Fatal(err)
		}
		for i := range steps {
			d := &mega.Descriptor{Header: mega.Header{Epoch: 1, StepID: uint64(i + 1)}, Rows: []mega.Row{{Seq: 1, Pos: int32(i)}}, Outputs: []uint32{0}}
			d.SetActive(0, 1)
			if err := l.WriteStep(d, mega.Result{StepID: d.StepID, Tokens: []int32{7}}); err != nil {
				t.Fatal(err)
			}
		}
		if err := l.Close(); err != nil {
			t.Fatal(err)
		}
	}
	run("sha256:A", 3) // leaves path.1..path.3 (and an empty path)
	run("sha256:B", 0) // a later run on the same path that logs nothing yet
	files, err := serveReplayFiles(path)
	if err != nil {
		t.Fatal(err)
	}
	var rs []io.Reader
	for _, f := range files {
		fh, err := os.Open(f)
		if err != nil {
			t.Fatal(err)
		}
		defer fh.Close()
		rs = append(rs, fh)
	}
	var checked []string
	rep, err := mega.Replay(context.Background(), mega.NewLogReader(io.MultiReader(rs...)),
		mega.ReplayExecutorFunc(func(context.Context, *mega.Descriptor) ([]int32, error) { return []int32{7}, nil }),
		func(p mega.Preamble) error { checked = append(checked, p.ModelHash); return nil })
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("files %d, preambles checked %v, steps replayed %d", len(files), checked, rep.Steps)
	if rep.Steps != 0 {
		t.Errorf("replay of run B's log replayed %d steps of run A (model %v)", rep.Steps, checked)
	}
}
