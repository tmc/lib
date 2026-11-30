//go:build !darwin && !tpu

package qwen35

import "fmt"

func (e *Engine) validateExactPrompt(slot int32, prompt []int32) error {
	if slot < 0 || int(slot) >= e.opts.MaxBatch {
		return fmt.Errorf("qwen35: slot %d out of range [0, %d)", slot, e.opts.MaxBatch)
	}
	if len(prompt) == 0 || len(prompt) > e.opts.MaxSeqLen {
		return fmt.Errorf("qwen35: prompt length %d out of range [1, %d]", len(prompt), e.opts.MaxSeqLen)
	}
	for i, token := range prompt {
		if token < 0 || int(token) >= e.cfg.VocabSize {
			return fmt.Errorf("qwen35: prompt token[%d]=%d out of range [0, %d)", i, token, e.cfg.VocabSize)
		}
	}
	return nil
}

func (e *Engine) validateBatchPrompts(slots []int32, prompts [][]int32) error {
	var seen uint16
	for i, slot := range slots {
		if err := e.validateExactPrompt(slot, prompts[i]); err != nil {
			return err
		}
		bit := uint16(1) << slot
		if seen&bit != 0 {
			return fmt.Errorf("qwen35: duplicate slot %d", slot)
		}
		seen |= bit
	}
	return nil
}

func (e *Engine) prefillExactBatch(slots []int32, prompts [][]int32) ([]int32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.validateBatchPrompts(slots, prompts); err != nil {
		return nil, err
	}

	out := make([]int32, len(slots))
	for i, slot := range slots {
		token, _, err := e.prefillExactLocked(slot, prompts[i], false)
		if err != nil {
			return nil, err
		}
		out[i] = token
	}
	return out, nil
}

func (e *Engine) prefillExactLocked(slot int32, prompt []int32, wantLogits bool) (int32, []float32, error) {
	if err := e.resetSlotLocked(slot); err != nil {
		return 0, nil, err
	}
	var next int32
	var logits []float32
	for pos := range prompt {
		tokens, rows, err := e.forwardBatchLocked(prompt[pos:pos+1], []int32{slot}, []int32{int32(pos)}, wantLogits && pos == len(prompt)-1)
		if err != nil {
			return 0, nil, err
		}
		next = tokens[0]
		if len(rows) > 0 {
			logits = rows[0]
		}
	}
	return next, logits, nil
}
