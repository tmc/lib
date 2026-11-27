//go:build !darwin && !tpu

package main

import (
	"context"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// generateMu protects the pending owner until completion, even after an
// unsuccessful launch or wait. The caller must drain it before engine close
// or reuse of the bound batch scratch.
func (eng *ModelEngine) drainBatchArgmaxStage() error {
	if err := drainBatchArgmaxStage(&eng.batchArgmaxPending); err != nil {
		return err
	}
	for _, release := range eng.batchArgmaxReleases {
		release()
	}
	eng.batchArgmaxReleases = nil
	return nil
}

func (eng *ModelEngine) runBatchArgmaxStage(ctx context.Context, binding *BatchArgmaxStageBinding, logits cuda.Slice[float32], token cuda.Slice[int32]) error {
	input, err := cuda.Reinterpret[byte](logits)
	if err != nil {
		return err
	}
	output, err := cuda.Reinterpret[byte](token)
	if err != nil {
		return err
	}
	pending, launchErr := binding.Run(ctx, hotswap.StageLaunch{Buffers: []cuda.Slice[byte]{input, output}, Stream: eng.stream})
	if pending == nil {
		return finishBatchArgmaxStage(&eng.batchArgmaxPending, nil, launchErr, nil)
	}
	return finishBatchArgmaxStage(&eng.batchArgmaxPending, pending, launchErr, binding.Observe)
}
