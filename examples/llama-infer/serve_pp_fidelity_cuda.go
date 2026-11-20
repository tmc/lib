//go:build !darwin && !tpu

package main

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

// servePPFidelityResult holds the teacher-forced logprob positions for one
// completion alongside the raw float32 logits rows used to score them.
type servePPFidelityResult struct {
	Positions    []logprob.Position
	Logits       [][]float32 // indexed by position j = p-1 for scored p in [promptLen, len(tokens))
	CachedTokens int
}

// teacherForceServeStepCompletion teacher-forces tokens[:promptLen] on s in
// chunks of prefillChunk (emitting logits only at the final prompt token), then
// teacher-forces tokens[promptLen:len(tokens)-1] one token per decode step and
// scores tokens[promptLen:] through sc.TeacherForce.
func teacherForceServeStepCompletion(ctx context.Context, s *serveStep, slot int, tokens []int32, promptLen, prefillChunk int, batch []serveRow, sc logprob.Scorer) (*servePPFidelityResult, error) {
	if promptLen < 1 || promptLen >= len(tokens) {
		return nil, fmt.Errorf("serve pp fidelity: promptLen %d outside [1,%d)", promptLen, len(tokens))
	}
	if prefillChunk <= 0 {
		prefillChunk = promptLen
	}
	logitRows := make([][]float32, len(tokens)-1)

	for p := 0; p < promptLen; p += prefillChunk {
		end := min(p+prefillChunk, promptLen)
		stepRows := make([]serveRow, 0, len(batch)+(end-p))
		stepRows = append(stepRows, batch...)
		for i := p; i < end; i++ {
			stepRows = append(stepRows, serveRow{token: tokens[i], slot: slot, pos: i, prompt: true})
		}
		var outputs []int
		if end == promptLen {
			outputs = []int{len(stepRows) - 1}
		}
		if _, err := s.run(ctx, stepRows, outputs); err != nil {
			return nil, fmt.Errorf("serve pp fidelity: P=1 prefill [%d,%d): %w", p, end, err)
		}
		if end == promptLen {
			row, err := s.readLogits(1)
			if err != nil {
				return nil, fmt.Errorf("serve pp fidelity: P=1 prefill readLogits: %w", err)
			}
			logitRows[promptLen-1] = row
		}
	}

	for pos := promptLen; pos < len(tokens)-1; pos++ {
		stepRows := make([]serveRow, 0, 1+len(batch))
		stepRows = append(stepRows, serveRow{token: tokens[pos], slot: slot, pos: pos})
		stepRows = append(stepRows, batch...)
		if _, err := s.run(ctx, stepRows, []int{0}); err != nil {
			return nil, fmt.Errorf("serve pp fidelity: P=1 decode pos=%d: %w", pos, err)
		}
		row, err := s.readLogits(1)
		if err != nil {
			return nil, fmt.Errorf("serve pp fidelity: P=1 decode pos=%d readLogits: %w", pos, err)
		}
		logitRows[pos] = row
	}

	positions, err := sc.TeacherForce(logitRows, tokens, promptLen)
	if err != nil {
		return nil, fmt.Errorf("serve pp fidelity: P=1 score: %w", err)
	}
	return &servePPFidelityResult{
		Positions: positions,
		Logits:    logitRows,
	}, nil
}

// warmServePPWavePPPrompt prefills prompt through pp with WavePP enabled so its
// complete 16-token blocks are stored into every stage's GPU KV pool and
// committed to the shared RadixTree.
func warmServePPWavePPPrompt(ctx context.Context, pp *servePPStep, reqID int64, slot int, prompt []int32, prefillChunk int) error {
	if pp == nil || pp.wavepp == nil {
		return fmt.Errorf("serve pp fidelity: WavePP not enabled")
	}
	if len(prompt) == 0 {
		return nil
	}
	if prefillChunk <= 0 {
		prefillChunk = len(prompt)
	}
	cachedTokens, restorePairs, err := pp.wavepp.preparePrompt(reqID, slot, prompt)
	if err != nil {
		return fmt.Errorf("serve pp fidelity: warm preparePrompt: %w", err)
	}
	finished := false
	defer func() {
		if !finished {
			_ = pp.wavepp.endPrompt(reqID, false)
		}
	}()
	for s, pairs := range restorePairs {
		pp.waveppPools[s].enqueueRestore(slot, pairs)
	}
	for p := cachedTokens; p < len(prompt); p += prefillChunk {
		end := min(p+prefillChunk, len(prompt))
		stepRows := make([]serveRow, 0, end-p)
		for i := p; i < end; i++ {
			stepRows = append(stepRows, serveRow{token: prompt[i], slot: slot, pos: i, seq: uint64(reqID), prompt: true})
		}
		storePairs := pp.wavepp.queueStores(reqID, end)
		for s, pairs := range storePairs {
			pp.waveppPools[s].enqueueStore(slot, pairs)
		}
		var outputs []int
		if end == len(prompt) {
			outputs = []int{len(stepRows) - 1}
		}
		if _, err := pp.run(ctx, stepRows, outputs, nil, nil); err != nil {
			return fmt.Errorf("serve pp fidelity: warm prefill [%d,%d): %w", p, end, err)
		}
	}
	if err := pp.wavepp.endPrompt(reqID, true); err != nil {
		return fmt.Errorf("serve pp fidelity: warm endPrompt: %w", err)
	}
	finished = true
	return nil
}

// teacherForceServePPCompletion teacher-forces tokens[:promptLen] on pp (with
// WavePP admission/restore/store when useWavePP is true, or cold otherwise),
// then teacher-forces tokens[promptLen:len(tokens)-1] one token per decode step
// and scores tokens[promptLen:] through sc.TeacherForce.
func teacherForceServePPCompletion(ctx context.Context, pp *servePPStep, reqID int64, slot int, tokens []int32, promptLen, prefillChunk int, batch []serveRow, useWavePP bool, sc logprob.Scorer) (*servePPFidelityResult, error) {
	if pp == nil || len(pp.stages) < 2 {
		return nil, fmt.Errorf("serve pp fidelity: pipeline not initialized")
	}
	if promptLen < 1 || promptLen >= len(tokens) {
		return nil, fmt.Errorf("serve pp fidelity: promptLen %d outside [1,%d)", promptLen, len(tokens))
	}
	if prefillChunk <= 0 {
		prefillChunk = promptLen
	}
	lastStage := pp.stages[len(pp.stages)-1]
	logitRows := make([][]float32, len(tokens)-1)

	start := 0
	if useWavePP {
		if pp.wavepp == nil {
			return nil, fmt.Errorf("serve pp fidelity: WavePP requested but not enabled")
		}
		cachedTokens, restorePairs, err := pp.wavepp.preparePrompt(reqID, slot, tokens[:promptLen])
		if err != nil {
			return nil, fmt.Errorf("serve pp fidelity: WavePP preparePrompt: %w", err)
		}
		finished := false
		defer func() {
			if !finished {
				_ = pp.wavepp.endPrompt(reqID, false)
			}
		}()
		if cachedTokens >= promptLen {
			return nil, fmt.Errorf("serve pp fidelity: cachedTokens=%d >= promptLen=%d leaves no prompt tail to score", cachedTokens, promptLen)
		}
		for s, pairs := range restorePairs {
			pp.waveppPools[s].enqueueRestore(slot, pairs)
		}
		start = cachedTokens
		for p := start; p < promptLen; p += prefillChunk {
			end := min(p+prefillChunk, promptLen)
			stepRows := make([]serveRow, 0, len(batch)+(end-p))
			stepRows = append(stepRows, batch...)
			for i := p; i < end; i++ {
				stepRows = append(stepRows, serveRow{token: tokens[i], slot: slot, pos: i, seq: uint64(reqID), prompt: true})
			}
			storePairs := pp.wavepp.queueStores(reqID, end)
			for s, pairs := range storePairs {
				pp.waveppPools[s].enqueueStore(slot, pairs)
			}
			var outputs []int
			if end == promptLen {
				outputs = []int{len(stepRows) - 1}
			}
			if _, err := pp.run(ctx, stepRows, outputs, nil, nil); err != nil {
				return nil, fmt.Errorf("serve pp fidelity: P=2 WavePP prefill [%d,%d): %w", p, end, err)
			}
			if end == promptLen {
				row, err := lastStage.readLogits(1)
				if err != nil {
					return nil, fmt.Errorf("serve pp fidelity: P=2 WavePP prefill readLogits: %w", err)
				}
				logitRows[promptLen-1] = row
			}
		}
		if err := pp.wavepp.endPrompt(reqID, true); err != nil {
			return nil, fmt.Errorf("serve pp fidelity: WavePP endPrompt: %w", err)
		}
		finished = true
	} else {
		for p := 0; p < promptLen; p += prefillChunk {
			end := min(p+prefillChunk, promptLen)
			stepRows := make([]serveRow, 0, len(batch)+(end-p))
			stepRows = append(stepRows, batch...)
			for i := p; i < end; i++ {
				stepRows = append(stepRows, serveRow{token: tokens[i], slot: slot, pos: i, prompt: true})
			}
			var outputs []int
			if end == promptLen {
				outputs = []int{len(stepRows) - 1}
			}
			if _, err := pp.run(ctx, stepRows, outputs, nil, nil); err != nil {
				return nil, fmt.Errorf("serve pp fidelity: P=2 cold prefill [%d,%d): %w", p, end, err)
			}
			if end == promptLen {
				row, err := lastStage.readLogits(1)
				if err != nil {
					return nil, fmt.Errorf("serve pp fidelity: P=2 cold prefill readLogits: %w", err)
				}
				logitRows[promptLen-1] = row
			}
		}
	}

	for pos := promptLen; pos < len(tokens)-1; pos++ {
		stepRows := make([]serveRow, 0, 1+len(batch))
		stepRows = append(stepRows, serveRow{token: tokens[pos], slot: slot, pos: pos})
		stepRows = append(stepRows, batch...)
		if _, err := pp.run(ctx, stepRows, []int{0}, nil, nil); err != nil {
			return nil, fmt.Errorf("serve pp fidelity: P=2 decode pos=%d: %w", pos, err)
		}
		row, err := lastStage.readLogits(1)
		if err != nil {
			return nil, fmt.Errorf("serve pp fidelity: P=2 decode pos=%d readLogits: %w", pos, err)
		}
		logitRows[pos] = row
	}

	positions, err := sc.TeacherForce(logitRows, tokens, promptLen)
	if err != nil {
		return nil, fmt.Errorf("serve pp fidelity: P=2 score: %w", err)
	}
	return &servePPFidelityResult{
		Positions:    positions,
		Logits:       logitRows,
		CachedTokens: start,
	}, nil
}
