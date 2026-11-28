//go:build linux

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
)

// evalDSparkPrefillBatch evaluates a multi-token prefill while DSpark feature
// capture is attached, chunking to the smaller of the runtime prefill width
// and the DSpark feature journal capacity so each chunk publishes contiguous
// trusted rows without overwriting an uncommitted row in the same batch.
func (s *cudaRequestState) evalDSparkPrefillBatch(tokens []int, position int) error {
	if s == nil || s.closed || s.runtime == nil {
		return dsv4.ErrClosed
	}
	r := s.runtime
	if errors.Is(r.failed, dsv4.ErrClosed) {
		return r.failed
	}
	if r.failed != nil {
		return fmt.Errorf("cuda runtime: reset required: %w", r.failed)
	}
	f := s.dspark
	if f == nil || !f.bound() || f.history == nil || f.history.journal == nil || r.dspark != nil {
		return fmt.Errorf("cuda dspark prefill: invalid feature owner")
	}
	if err := dsparkRequestOpen(r); err != nil {
		return err
	}
	if position != r.pos || position != f.history.journal.frontier {
		return fmt.Errorf("cuda dspark prefill: frontier mismatch at position %d", position)
	}
	if uint64(len(tokens)) > ^uint64(0)-s.generation {
		return fmt.Errorf("cuda dspark prefill: history generation overflow")
	}
	for _, token := range tokens {
		if token < 0 || token >= Flash.Vocab {
			return fmt.Errorf("cuda dspark prefill: token %d out of range", token)
		}
		if r.model != nil && uint64(token) >= r.model.output.embedding.dimensions[1] {
			return fmt.Errorf("cuda runtime: token %d out of range", token)
		}
	}
	chunks, err := planDSparkPrefillChunks(position, len(tokens), r.ctx, r.prefillWidth(), len(f.history.journal.rows))
	if err != nil {
		return err
	}
	if r.streamingExperts != nil {
		for i, token := range tokens {
			if err := s.evalWithLogits(token, position+i, true, cudaScalarUnqualified); err != nil {
				return fmt.Errorf("cuda state batch token %d: %w", i, err)
			}
		}
		return nil
	}
	poison := func(err error) error {
		s.invalidateDSpark()
		_ = s.advanceSpeculativeEpoch()
		if r.failed != nil && !errors.Is(err, r.failed) {
			r.failed = errors.Join(r.failed, dsv4.ErrDesynchronized, err)
		} else {
			r.failed = errors.Join(dsv4.ErrDesynchronized, err)
		}
		return r.failed
	}
	for _, chunk := range chunks {
		slice := tokens[chunk.offset : chunk.offset+chunk.count]
		if !chunk.batched {
			for j, token := range slice {
				if err := s.evalWithLogits(token, chunk.position+j, true, cudaScalarUnqualified); err != nil {
					if chunk.offset+j > 0 {
						return poison(fmt.Errorf("cuda dspark prefill tail token %d: %w", chunk.offset+j, err))
					}
					return fmt.Errorf("cuda state batch token %d: %w", chunk.offset+j, err)
				}
			}
		} else {
			if err := f.publishPrefillChunk(slice, chunk.position, chunk.final); err != nil {
				if chunk.offset > 0 || r.pos != chunk.position || r.failed != nil {
					return poison(err)
				}
				return err
			}
			if err := s.advanceSpeculativeEpoch(); err != nil {
				return poison(err)
			}
		}
		if r.batchProgress != nil {
			if err := r.batchProgress(chunk.offset + chunk.count); err != nil {
				return poison(err)
			}
		}
	}
	return nil
}

// publishPrefillChunk runs one batched prefill chunk through the runtime's
// grouped layer capture seam and seals its contiguous rows into the DSpark
// feature journal. Only the final chunk projects vocabulary logits.
func (f *cudaDSparkFeatures) publishPrefillChunk(tokens []int, position int, logits bool) (err error) {
	if !f.bound() || f.r.dspark != nil {
		return fmt.Errorf("cuda dspark prefill: feature capture unavailable")
	}
	if err := f.beginGrouped(tokens, position); err != nil {
		return err
	}
	r := f.r
	r.dspark = f
	defer func() {
		r.dspark = nil
		if err != nil {
			f.invalidate()
		}
	}()
	if err = r.evalBatch(tokens, position, logits); err != nil {
		return fmt.Errorf("cuda dspark prefill batch at %d: %w", position, err)
	}
	if err = f.sealGrouped(); err != nil {
		return fmt.Errorf("cuda dspark prefill seal at %d: %w", position, err)
	}
	return nil
}
