// SPDX-License-Identifier: Apache-2.0

package quant_test

import (
	"fmt"
	"strings"

	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func ExampleEmitNVFP4GEMV() {
	src, err := nnquant.EmitNVFP4GEMV("q_proj_nvfp4", nnquant.NVFP4GEMVConfig{N: 2048, K: 2048, TargetArch: "sm_121a"})
	if err != nil {
		panic(err)
	}
	fmt.Println(strings.Contains(src, nnquant.NVFP4MMAInstr))

	_, err = nnquant.EmitNVFP4GEMV("q_proj_nvfp4", nnquant.NVFP4GEMVConfig{N: 2048, K: 2048, TargetArch: "sm_89"})
	fmt.Println(err)
	// Output:
	// true
	// mxfp4: target "sm_89" does not support mma.sync kind::mxf4nvf4.block_scale: target does not support the requested capability
}
