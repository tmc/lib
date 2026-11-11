package kernelstream_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph/kernelstream"
)

func Example() {
	cands := kernelstream.Candidates()
	tu := kernelstream.TU(cands)
	fmt.Println(len(cands), strings.Count(tu, "__global__"))
	fmt.Println(cands[0].Phase, kernelstream.Entry(cands[0].Index))
	fmt.Println(cands[0].Lines[26])
	// Output:
	// 24 24
	// baseline_scalar_f32 cand_00_fused_rmsnorm_swiglu_gemv
	// __global__ void __launch_bounds__(256, 1) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
}

func ExampleRewrite() {
	lines, applied := kernelstream.Rewrite(nil, []string{"launch_bounds_4cta", "bogus"})
	fmt.Println(applied)
	fmt.Println(lines[0])
	fmt.Println(lines[26])
	// Output:
	// [launch_bounds_4cta]
	// // Stage s0: Fused RMSNorm (launch_bounds_4cta)
	// __global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
}
