//go:build linux && !tpu

package main

import (
	"errors"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

func TestBatchArgmaxStageRetainsSequenceUntilDrain(t *testing.T) {
	waitErr := errors.New("stage completion unknown")
	p := &testBatchArgmaxStage{waitErr: waitErr}
	engine := &ModelEngine{batchArgmaxPending: p}
	cache := new(SequenceKVCache)
	b := &cudaServingBackend{engine: engine, batch: new(GPUBatchScratchpad), live: map[*SequenceKVCache]uint64{cache: 1}}
	state := &continuousbatch.State{KV: cudaSequenceState{cache: cache, generation: 1}}
	b.Release(state)
	if b.live[cache] != 1 || state.KV != nil {
		t.Fatalf("release did not transfer retained sequence: live=%v kv=%+v", b.live, state.KV)
	}
	if err := b.close(); !errors.Is(err, waitErr) || b.live[cache] != 1 {
		t.Fatalf("close released work before completion: error=%v live=%v", err, b.live)
	}
	p.waitErr = nil
	if err := b.close(); err != nil || len(b.live) != 0 || p.waits != 2 {
		t.Fatalf("close retry: error=%v live=%v waits=%d", err, b.live, p.waits)
	}
}
