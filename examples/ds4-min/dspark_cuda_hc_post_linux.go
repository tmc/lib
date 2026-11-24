//go:build linux

package main

import (
	_ "embed"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

const dsparkHCPostHeader = cudaSourceRoot + "split.cuh"

//go:embed cuda_dspark_hc_post_split.cu
var cudaDSparkHCPostSplitSource string

// cudaDSparkHCPost owns one ordered stream's support block outputs and
// temporary norm, projection and gate results. Both support phases use it.
type cudaDSparkHCPost struct {
	block, inverse, mix, split    cuda.Slice[float32]
	norm, project, gate, residual *cuda.Kernel
}

func compileDSparkHCPost() (*nvrtc.CompiledModule, error) {
	options := append(cudaMathCompileOptions(12, 1),
		nvrtc.WithHeader(dsparkHCPostHeader, cudaDSparkHCPostSplitSource))
	source := fmt.Sprintf("#include %q\n#include %q\n", cudaSourceRoot+"cuda_probe.cu", dsparkHCPostHeader)
	return nvrtc.Compile(source, options...)
}

func (s *cudaDSparkFFN) bindHCPost(r *cudaRuntime, arena *cuda.Arena, rows int) error {
	program, err := compileDSparkHCPost()
	if err != nil {
		return fmt.Errorf("compile DSpark HC post: %w", err)
	}
	post := &cudaDSparkHCPost{
		block:   cuda.AllocIn[float32](arena, "dspark-hc-post-block", rows*Flash.Embed),
		inverse: cuda.AllocIn[float32](arena, "dspark-hc-post-inverse", rows),
		mix:     cuda.AllocIn[float32](arena, "dspark-hc-post-mix", rows*24),
		split:   cuda.AllocIn[float32](arena, "dspark-hc-post-split", rows*20),
	}
	if err := arena.Err(); err != nil {
		return err
	}
	mod, err := cuda.LoadModule(r.device, program.CUBIN())
	if err != nil {
		return fmt.Errorf("load cuda dspark HC post image: %w", err)
	}
	// Retain the release before resolving entries. Partial construction
	// follows the FFN owner's existing stream-drain and retry path.
	s.releases = append(s.releases, mod.Close)
	for _, entry := range []struct {
		name string
		fn   **cuda.Kernel
	}{
		{"ds4_hc_post_norm", &post.norm},
		{"ds4_hc_post_mix", &post.project},
		{"ds4_hc_post_gate", &post.gate},
		{"ds4_hc_post_residual", &post.residual},
	} {
		fn, err := mod.Function(entry.name)
		if err != nil {
			return err
		}
		*entry.fn = fn
	}
	s.hcPost = post
	return nil
}

func (p *cudaDSparkHCPost) encode(r *cudaRuntime, state, out cuda.Slice[float32], weights []cudaModelTensor) error {
	n := p.inverse.Len()
	const width = 16384
	if n != 5 || p.block.Len() != n*4096 || state.Len() != n*width || out.Len() != state.Len() ||
		state.Ptr() == 0 || out.Ptr() == 0 || len(weights) != 3 ||
		dsparkDeviceOverlap(state.Ptr(), out.Ptr(), uint64(state.Len())*4) {
		return fmt.Errorf("cuda dspark HC post: invalid workspace")
	}
	for i, t := range weights {
		if err := dsparkFFNTensorProfile(t, i); err != nil {
			return err
		}
	}
	stream := r.stream()
	rows := uint32(n)
	// Norm and mix were compiled for exactly 256 threads. The split
	// keeps the original FP32-activation expression (half_input == 0).
	if err := p.norm.Grid(rows, 1, 1).Block(256, 1, 1).On(stream).Launch(state, p.inverse); err != nil {
		return fmt.Errorf("cuda dspark HC post norm: %w", err)
	}
	if err := p.project.Grid(24, rows, 1).Block(256, 1, 1).On(stream).Launch(state, weights[0].device, p.inverse, p.mix, uint32(0)); err != nil {
		return fmt.Errorf("cuda dspark HC post mix: %w", err)
	}
	if err := p.gate.Grid(rows, 1, 1).Block(32, 1, 1).On(stream).Launch(p.mix, weights[1].device, weights[2].device, p.split); err != nil {
		return fmt.Errorf("cuda dspark HC post gate: %w", err)
	}
	if err := p.residual.Grid(64, rows, 1).Block(256, 1, 1).On(stream).Launch(state, p.block, p.split, out); err != nil {
		return fmt.Errorf("cuda dspark HC post residual: %w", err)
	}
	return nil
}
