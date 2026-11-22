//go:build !tpu

package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"sync"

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

// A serveLogprobSink is where a process's logprob recording goes: the
// digest of the served checkpoint's logical tensors, root only, that
// evidence records name, and the -serve-logprob-log file every serving
// step of the process appends to (a green split has two). A nil sink
// records neither.
type serveLogprobSink struct {
	weights *logprob.WeightsDigest
	mu      sync.Mutex
	w       *bufio.Writer
}

// initServeLogprobs returns the sink of the checkpoint in dir if
// -serve-logprobs is set, so every record names the weights that produced
// it, or nil.
func initServeLogprobs(dir string) (*serveLogprobSink, error) {
	if *serveLogprobMode == "" {
		return nil, nil
	}
	d, err := checkpointDigest(dir)
	if err != nil {
		return nil, fmt.Errorf("weights digest: %w", err)
	}
	sink := &serveLogprobSink{weights: &logprob.WeightsDigest{Algo: d.Algo, Root: d.Root}}
	if *serveLogprobLog != "" {
		f, err := os.Create(*serveLogprobLog)
		if err != nil {
			return nil, err
		}
		sink.w = bufio.NewWriter(f)
	}
	return sink, nil
}

// weightsDigest returns the digest records name, or nil.
func (k *serveLogprobSink) weightsDigest() *logprob.WeightsDigest {
	if k == nil {
		return nil
	}
	return k.weights
}
