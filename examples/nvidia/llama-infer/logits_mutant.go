//go:build !logitsmutant_bf16scores

package main

import (
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

// compileAttention compiles the decode attention module. A build with
// -tags logitsmutant_bf16scores plants a numerics mutant in its place
// (logits_mutant_bf16scores.go): the kernel rounds each attention score
// to BF16 twice, before and after the 1/sqrt(head_dim) scale. Its tokens
// often survive greedy decoding; llamapair -logits must reject it.
func compileAttention(major, minor int) (*nvrtc.CompiledModule, error) {
	m, err := cudaattn.Compile(major, minor)
	if err != nil {
		return nil, releaseErrorOwner(err)
	}
	return m, nil
}
