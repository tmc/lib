package quant_test

import (
	"fmt"
	"strings"

	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func ExampleNewBlockScaleMMAPlan() {
	plan, err := nnquant.NewBlockScaleMMAPlan(nnquant.BlockScaleMMAConfig{
		M:                  16,
		N:                  8,
		K:                  64,
		TargetArch:         "sm_121a",
		RequireHardwareMMA: true,
	})
	if err != nil {
		panic(err)
	}
	src, err := plan.EmitCUDA("mxfp4_gemm_tile")
	if err != nil {
		panic(err)
	}
	fmt.Printf("hw_mma=%t has_ptx=%t\n",
		plan.UsesHardwareBlockScaleMMA(),
		strings.Contains(src, "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"))
	// Output:
	// hw_mma=true has_ptx=true
}
