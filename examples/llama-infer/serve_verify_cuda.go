//go:build !darwin && !tpu

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// setVerifyRows makes every step of up to rows rows compute each row's
// logits bit for bit as a 1-row step does, so that greedy speculative
// decoding verifying up to rows rows emits the tokens plain greedy decode
// would. Two things otherwise depend on a step's width: the cuBLASLt plan
// of each projection and of the lm_head, and the number of blocks
// attention splits each row's positions among. With rows set, narrower
// steps multiply on the plan of width PadRows(rows), padding rows
// included, and every step of up to rows rows attends with
// serveMaxSplits splits, and verification steps may run up to rows rows
// rather than 4. Zero restores the width-dependent choices.
//
// It needs bfloat16 weights and kv cache on one device and a step of at
// least rows rows, keeps steps off the megakernel, and drops captured
// graphs. It runs between steps; the caller holds the device context.
func (s *serveStep) setVerifyRows(rows int) error {
	if rows < 0 || rows > s.maxRows || rows > serveOutputRows {
		return fmt.Errorf("verify rows: %d rows, step runs at most %d with %d outputs", rows, s.maxRows, serveOutputRows)
	}
	if rows > 0 && (s.fp8 || s.nvfp4KV || s.tp != nil) {
		return errors.New("verify rows: needs bfloat16 weights and kv cache on one device")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	kvH := s.cfg.NumKeyValueHeads
	group := s.cfg.NumAttentionHeads / kvH
	per := group*s.cfg.HeadDim() + group + 1 // values per split result
	if need := serveMaxSplits * kvH * mega.PadRows(max(rows, 1)) * per; rows > 0 && need > s.partial.Len() {
		p, err := cuda.Alloc[float32](s.dev, need)
		if err != nil {
			return fmt.Errorf("verify rows: %w", err)
		}
		if s.verifyPartial.Len() > 0 {
			err = s.verifyPartial.Close()
		}
		s.verifyPartial, s.partial = p, p
		if err != nil {
			return fmt.Errorf("verify rows: %w", err)
		}
	}
	s.verifyRows = rows
	s.resetCapturedGraphs()
	return nil
}
