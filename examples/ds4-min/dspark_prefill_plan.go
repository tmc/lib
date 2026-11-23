package main

import (
	"fmt"
	"os"
)

// dsparkPrefillChunkSpan describes one contiguous slice of a batched prefill
// request sized to fit both the runtime's prefill batch resources and the
// DSpark feature journal ring capacity.
type dsparkPrefillChunkSpan struct {
	offset   int
	position int
	count    int
	final    bool
	batched  bool
}

// dsparkBatchPrefillEnabled reports whether CUDA EvalBatch uses the batched
// prefill path when DSpark feature capture is attached. Setting
// DS4_CUDA_DSPARK_BATCH_PREFILL=0 forces the exact scalar per-token path as a
// parity control.
func dsparkBatchPrefillEnabled() bool {
	return os.Getenv("DS4_CUDA_DSPARK_BATCH_PREFILL") != "0"
}

// planDSparkPrefillChunks splits [position, position+total) into contiguous
// chunks whose width never exceeds min(runtimeWidth, journalCap). A chunk of
// length 1 (for example a trailing remainder after full journal-sized chunks)
// is marked batched=false so the caller routes it through scalar Eval. Only
// the final chunk is marked final=true for vocabulary logit projection.
func planDSparkPrefillChunks(position, total, context, runtimeWidth, journalCap int) ([]dsparkPrefillChunkSpan, error) {
	if position < 0 || context < 1 || position > context || total < 2 || total > context-position {
		return nil, fmt.Errorf("cuda dspark prefill: batch at position %d exceeds timeline", position)
	}
	if runtimeWidth < 1 || journalCap < 1 {
		return nil, fmt.Errorf("cuda dspark prefill: invalid chunk width")
	}
	width := min(runtimeWidth, journalCap)
	chunks := make([]dsparkPrefillChunkSpan, 0, (total+width-1)/width)
	for offset := 0; offset < total; {
		n := min(width, total-offset)
		chunks = append(chunks, dsparkPrefillChunkSpan{
			offset:   offset,
			position: position + offset,
			count:    n,
			final:    offset+n == total,
			batched:  n >= 2,
		})
		offset += n
	}
	return chunks, nil
}
