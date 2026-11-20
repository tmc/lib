//go:build !tpu

package main

import (
	"flag"
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

var (
	serveLogprobMode   = flag.String("serve-logprobs", "", "record the log-probability of every token the serving step draws, in mode raw (softmax at T=1) or processed (the distribution the sampler drew from); the plain bf16 and f16 serving step only")
	serveLogprobLog    = flag.String("serve-logprob-log", "", "with -serve-logprobs, write one JSON line per output row of each step to this file")
	serveLogprobRecord = flag.String("serve-logprob-record", "", "with -serve-logprobs, append a logprob-evidence record of each completion that asked for logprobs to this JSONL file")
)

// A logprobDevice is a step device that records the log-probability of
// each output row's token.
type logprobDevice interface {
	// logprobs returns the positions of the last step's output rows, in
	// output order, or nil when it recorded none.
	logprobs() []logprob.Position
}

// stepLogprobs returns the recorded positions of dev's last step, one per
// output row, or nil when dev records none.
func stepLogprobs(dev any) []*logprob.Position {
	d, ok := dev.(logprobDevice)
	if !ok {
		return nil
	}
	pos := d.logprobs()
	if pos == nil {
		return nil
	}
	out := make([]*logprob.Position, len(pos))
	for i := range pos {
		out[i] = &pos[i]
	}
	return out
}

// logprobAt returns lps[i], or nil when it has none.
func logprobAt(lps []*logprob.Position, i int) *logprob.Position {
	if i < 0 || i >= len(lps) {
		return nil
	}
	return lps[i]
}

// serveLogprobWeights is the digest of the served checkpoint's logical
// tensors, root only, set by initServeLogprobs; evidence records carry it.
var serveLogprobWeights *logprob.WeightsDigest

// initServeLogprobs digests the checkpoint in dir if -serve-logprobs is
// set, so every record names the weights that produced it.
func initServeLogprobs(dir string) error {
	if *serveLogprobMode == "" {
		return nil
	}
	d, err := checkpointDigest(dir)
	if err != nil {
		return fmt.Errorf("weights digest: %w", err)
	}
	serveLogprobWeights = &logprob.WeightsDigest{Algo: d.Algo, Root: d.Root}
	return nil
}
