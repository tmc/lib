package qwen35

import "github.com/tmc/lib/nvidia/x/nn/spec"

// verifyMTPPair keeps both caches at a verified prefix. The draft callback
// appends a known token at its shifted draft position. The target callback
// consumes that token using ordinary target arithmetic and remembers its
// hidden row for the next draft append. A candidate cannot advance either
// cache until the target's first result confirms it.
func verifyMTPPair(token, position int32, pair bool,
	draft func(token, draftPosition int32, predict bool) (int32, error),
	target func(token, position int32) (int32, error),
) ([]int32, error) {
	guess, err := draft(token, position-1, pair)
	if err != nil {
		return nil, err
	}
	next, err := target(token, position)
	if err != nil {
		return nil, err
	}
	if !pair || spec.VerifyGreedy([]int32{next}, []int32{guess}).AcceptedCount == 0 {
		return []int32{next}, nil
	}
	if _, err := draft(next, position, false); err != nil {
		return nil, err
	}
	after, err := target(next, position+1)
	if err != nil {
		return nil, err
	}
	return []int32{next, after}, nil
}
