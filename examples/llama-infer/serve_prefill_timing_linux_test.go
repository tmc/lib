//go:build linux && !tpu

package main

import (
	"context"
	"os"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// TestServePrefillTiming reports the wall time of whole prefills of a few
// prompt lengths, in steps of at most servePrefillRows rows, the time of
// each op of the prompt's last step, and the candidate algorithms of that
// step's multiplies. It asserts nothing; run it with LLAMA_SERVE_TIMING=1.
func TestServePrefillTiming(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_TIMING is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	ctx := context.Background()
	for _, n := range []int{383, 1500} {
		prompt := make([]serveRow, n)
		for i := range prompt {
			prompt[i] = serveRow{token: int32(1000 + i%5000), pos: i}
		}
		prefill := func() error {
			rows := prompt
			for len(rows) > step.prefillRows {
				if _, err := step.run(ctx, rows[:step.prefillRows], nil); err != nil {
					return err
				}
				rows = rows[step.prefillRows:]
			}
			_, err := step.run(ctx, rows, []int{len(rows) - 1})
			return err
		}
		var ds []time.Duration
		for range 11 {
			start := time.Now()
			if err := prefill(); err != nil {
				t.Fatal(err)
			}
			ds = append(ds, time.Since(start))
		}
		ds = ds[1:]
		sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
		t.Logf("prefill %d tokens: median %v [%v, %v]", n, ds[len(ds)/2], ds[0], ds[len(ds)-1])
		last := prompt[(n-1)/step.prefillRows*step.prefillRows:]
		opTimes(t, step, last, []int{len(last) - 1})
		planTimes(t, step, stepdesc.PadRows(len(last)))
	}
}
