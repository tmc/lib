//go:build !darwin && !tpu

package main

import (
	"context"
	"fmt"
)

// runExactFP8 uses the same M8 row reductions for cold prefill, cached suffix
// prefill, and decode. Inactive rows use the normal negative-slot sentinel.
func (s *serveStep) runExactFP8(ctx context.Context, rows []serveRow, outputs []int, plan *serveStepTrace) ([]int32, error) {
	if len(rows) > s.maxRows || len(outputs) > exactFP8Width {
		return nil, fmt.Errorf("exact FP8: %d rows and %d outputs", len(rows), len(outputs))
	}
	waves, err := exactFP8Waves(rows, s.slots)
	if err != nil {
		return nil, err
	}
	for i, row := range rows {
		if row.token < 0 || int(row.token) >= s.cfg.VocabSize || row.pos < 0 || row.pos >= s.cfg.MaxSeqLen {
			return nil, fmt.Errorf("exact FP8: invalid row %d: %+v", i, row)
		}
	}
	for _, row := range outputs {
		if row < 0 || row >= len(rows) {
			return nil, fmt.Errorf("exact FP8: output row %d out of range", row)
		}
	}
	out := make([]int32, len(outputs))
	var total serveStepExecStats
	for w, indices := range waves {
		var physical [exactFP8Width]serveRow
		var physicalOutputs, outputIndices []int
		var sub *serveStepTrace
		if plan != nil {
			sub = &serveStepTrace{}
		}
		for i, index := range indices {
			physical[i] = rows[index]
			for j, row := range outputs {
				if row == index {
					physicalOutputs = append(physicalOutputs, i)
					outputIndices = append(outputIndices, j)
				}
			}
			if sub != nil {
				if rows[index].prompt {
					sub.prefillRows++
					sub.prompts++
				} else {
					sub.decodeRows++
				}
				for _, member := range plan.members {
					if index >= member.firstRow && index < member.firstRow+member.rows {
						sub.members = append(sub.members, stepTraceMember{
							trace: member.trace, firstRow: i, rows: 1, phase: member.phase,
						})
						sub.requestIDs = append(sub.requestIDs, member.trace.RequestID)
					}
				}
			}
		}
		// A queued store can contain rows from any wave in this logical step.
		// Publish those KV payloads only after all their rows are computed.
		waveCtx := context.WithValue(ctx, exactFP8WaveKey{}, exactFP8Wave{active: true, final: w == len(waves)-1})
		picked, err := s.runWith(waveCtx, physical[:len(indices)], physicalOutputs, nil, sub, nil)
		if err != nil {
			return nil, err
		}
		for i, index := range outputIndices {
			out[index] = picked[i]
		}
		if s.stepLog != nil {
			exec := s.lastExec
			if w == 0 {
				total = *exec
			} else {
				total.shape.outputs = max(total.shape.outputs, exec.shape.outputs)
				total.gpuMs += exec.gpuMs
				total.launchCount += exec.launchCount
				total.wallEnd = exec.wallEnd
				total.graphOrEager = "exact_fp8_waves"
				total.ht.pack += exec.ht.pack
				total.ht.capture += exec.ht.capture
				total.ht.h2d += exec.ht.h2d
				total.ht.launch += exec.ht.launch
				total.ht.syncWait += exec.ht.syncWait
				total.ht.d2h += exec.ht.d2h
			}
		}
	}
	if s.stepLog != nil {
		total.ht.rows = len(rows)
		total.ht.outputs = len(outputs)
		s.lastExec = &total
	}
	return out, nil
}
