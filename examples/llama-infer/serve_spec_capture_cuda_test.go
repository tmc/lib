//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// specParityBackend observes logits after DecodeBatch returns and before the
// scheduler commits its results. The test has one active request, so no next
// decode or prefill can overwrite them before this method returns.
type specParityBackend struct {
	*serveBackend
	mu       sync.Mutex
	rankings map[string]map[int]specTokenRanking
}

func (b *specParityBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	results := b.serveBackend.DecodeBatch(ctx, states)
	if len(states) != 1 || len(results) != 1 || results[0].Err != nil {
		return results
	}
	result := &results[0]
	count := max(1, len(result.Tokens))
	vocab := b.step.cfg.VocabSize
	logits := make([]float32, count*vocab)
	// The test enables scaling before generation; this call is a no-op and
	// also keeps FP8 diagnostic reads on the same scale as device argmax.
	if b.step.fp8 {
		if !b.step.scaleLogits {
			result.Err = fmt.Errorf("parity logit scaling was not enabled before generation")
			return results
		}
		if err := b.step.setScaleLogits(true); err != nil {
			result.Err = err
			return results
		}
	}
	if err := b.step.dev.WithContext(func() error { return b.step.logits.Slice(0, len(logits)).CopyToHost(logits) }); err != nil {
		result.Err = err
		return results
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rankings == nil {
		b.rankings = make(map[string]map[int]specTokenRanking)
	}
	if b.rankings[states[0].ID] == nil {
		b.rankings[states[0].ID] = make(map[int]specTokenRanking)
	}
	for row := 0; row < count; row++ {
		rank := specTokenRanking{IDs: [2]int32{-1, -1}, Logits: [2]float32{float32(math.Inf(-1)), float32(math.Inf(-1))}}
		for id, x := range logits[row*vocab : (row+1)*vocab] {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				result.Err = fmt.Errorf("nonfinite parity logit")
				return results
			}
			if x > rank.Logits[0] {
				rank.IDs[1] = rank.IDs[0]
				rank.Logits[1] = rank.Logits[0]
				rank.IDs[0] = int32(id)
				rank.Logits[0] = x
			} else if x > rank.Logits[1] {
				rank.IDs[1] = int32(id)
				rank.Logits[1] = x
			}
		}
		b.rankings[states[0].ID][states[0].Generated+row] = rank
	}
	return results
}
