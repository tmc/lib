//go:build !darwin && !tpu

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudasample"
)

// A serveSampler draws the tokens of a step's sampled output rows with
// cudasample's SampleRows, after ServeArgmax has written every row's
// argmax. Greedy rows keep the argmax token.
//
// SampleRows is not IKET-instrumented: an IKET trace of a sampled step
// attributes its kernels up to ServeArgmax and none of the six sampler
// launches after it.
type serveSampler struct {
	mod *cuda.Module
	k   struct {
		Sample *cuda.Kernel `cuda:"SampleRows"`
	}
	// params holds each output row's parameters; a sampled step copies
	// serveStep.sampleHost to it before it launches, so a captured graph
	// serves any parameters.
	params  cudamem.Slice[cudasample.SampleRowParams]
	scratch cudamem.Slice[uint32]
}

// ensureSampler compiles and loads SampleRows and allocates its buffers
// the first time a step samples. The caller holds the device context.
func (s *serveStep) ensureSampler() error {
	if s.sampler != nil {
		return nil
	}
	major, minor, err := s.dev.ComputeCapability()
	if err != nil {
		return fmt.Errorf("sampler: %w", err)
	}
	compiled, err := cudasample.CompileSampler(major, minor)
	if err != nil {
		return err
	}
	sp := new(serveSampler)
	if sp.mod, err = loadCUDAProgram(s.dev, compiled); err != nil {
		return fmt.Errorf("sampler: %w", err)
	}
	if err := cudalaunch.BindOwned(sp.mod, &sp.k); err != nil {
		return errors.Join(fmt.Errorf("sampler: %w", err), sp.mod.Close())
	}
	sp.params = cudamem.AllocIn[cudasample.SampleRowParams](s.arena, "serve-sample-params", serveOutputRows)
	sp.scratch = cudamem.AllocIn[uint32](s.arena, "serve-sample-scratch", serveOutputRows*cudasample.SampleScratchWords)
	if err := s.arena.Err(); err != nil {
		return errors.Join(fmt.Errorf("sampler: %w", err), sp.mod.Close())
	}
	if err := sp.scratch.MemsetAsync(0, s.stream); err != nil {
		return errors.Join(fmt.Errorf("sampler: %w", err), sp.mod.Close())
	}
	s.sampler = sp
	return nil
}

// sampleOps returns the SampleRows launches of a sampled step with mo
// output rows, whose argmax tokens are in outTokens.
func (s *serveStep) sampleOps(mo int, outTokens cudamem.Slice[int32]) []serveOp {
	vocab := s.cfg.VocabSize
	ops := make([]serveOp, cudasample.SamplePasses)
	for pass := range ops {
		ops[pass] = serveOp{fmt.Sprintf("sample-%d", pass), func() error {
			var xScale, wScale driver.DevicePtr
			if s.fp8 && !s.scaleLogits {
				xScale, wScale = s.outScales.Ptr(), s.headScale
			}
			return cudalaunch.OwnedKernel(s.sampler.k.Sample).On(s.stream).
				Grid(uint32(cudasample.SampleBlocks(vocab)), uint32(mo), 1).Block(cudasample.SampleThreads, 1, 1).
				Launch(s.logits, xScale, wScale, s.sampler.params, s.sampler.scratch, outTokens, int32(vocab), int32(pass))
		}}
	}
	return ops
}

func (sp *serveSampler) close() error {
	if sp == nil || sp.mod == nil {
		return nil
	}
	err := sp.mod.Close()
	sp.mod = nil
	return err
}
