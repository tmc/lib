package attn_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/nn/attn"
)

func ExampleKernelStreamCandidates() {
	cands := attn.KernelStreamCandidates()
	tu := attn.KernelStreamTU(cands)
	fmt.Println(len(cands), strings.Count(tu, "__global__"))
	fmt.Println(cands[0].Phase, attn.KernelStreamEntry(cands[0].Index))
	fmt.Println(cands[0].Lines[26])
	// Output:
	// 24 24
	// baseline_scalar_f32 cand_00_fused_rmsnorm_swiglu_gemv
	// __global__ void __launch_bounds__(256, 1) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
}

func ExampleKernelStreamRewrite() {
	lines, applied := attn.KernelStreamRewrite(nil, []string{"launch_bounds_4cta", "bogus"})
	fmt.Println(applied)
	fmt.Println(lines[0])
	fmt.Println(lines[26])
	// Output:
	// [launch_bounds_4cta]
	// // Stage s0: Fused RMSNorm (launch_bounds_4cta)
	// __global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
}
