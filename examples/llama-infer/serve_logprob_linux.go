//go:build linux && !tpu

package main

import "github.com/tmc/lib/nvidia/x/nn/logprob"

// logprobs returns the positions recorded for the last step's output
// rows, or nil when -serve-logprobs is off.
func (d serveCUDADevice) logprobs() []logprob.Position {
	lp := d.b.step.logprobs
	if lp == nil {
		return nil
	}
	out := make([]logprob.Position, len(lp.last))
	for i, r := range lp.last {
		out[i] = r.Position
	}
	return out
}
