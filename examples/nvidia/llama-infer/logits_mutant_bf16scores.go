//go:build logitsmutant_bf16scores

package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

func init() {
	fmt.Fprintln(os.Stderr, "llama-infer: built with the planted bf16scores numerics mutant")
}

// bf16Round rounds a float to BF16, nearest even, and back.
const bf16Round = `
static __device__ __forceinline__ float bf16_round(float x) {
    unsigned u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}
`

// compileAttention compiles the decode attention module with every score
// rounded to BF16 before and after scaling.
func compileAttention(major, minor int) (*nvrtc.CompiledModule, error) {
	const scale = "        dot *= scale;\n"
	if strings.Count(cudaattn.CausalFlashAttentionTemplate, scale) != 1 {
		return nil, fmt.Errorf("bf16scores mutant: the attention source no longer has one %q", strings.TrimSpace(scale))
	}
	src := bf16Round + strings.Replace(cudaattn.CausalFlashAttentionTemplate, scale,
		"        dot = bf16_round(dot);\n"+scale+"        dot = bf16_round(dot);\n", 1)
	m, err := nvrtc.Compile(src, nvrtc.WithName("flash_attn_bf16scores.cu"), nvrtc.WithPhysicalArch(major, minor))
	if err != nil {
		return nil, releaseErrorOwner(err)
	}
	return m, nil
}
