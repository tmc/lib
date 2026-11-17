// SPDX-License-Identifier: Apache-2.0

package quant

// The A arm of TestNativeActivationQuantAB is main's activation kernel
// source at 47587fb3a, kept in testdata/main-47587fb3a. These directives
// regenerate it from that revision; kernelsrc -check verifies a copy.

//go:generate sh -c "go run -C ../cmd ./cudabin kernelsrc -rev 47587fb3a -pkg github.com/tmc/lib/nvidia/x/cudaquant -call 'cudaquant.OwnedActivationKernelSource(cudaquant.ActFormatBF16)' >testdata/main-47587fb3a/cudaquant_act_bf16.cu"
//go:generate sh -c "go run -C ../cmd ./cudabin kernelsrc -rev 47587fb3a -pkg github.com/tmc/lib/nvidia/x/cudaquant -call 'cudaquant.OwnedActivationKernelSource(cudaquant.ActFormatFP8PerToken)' >testdata/main-47587fb3a/cudaquant_act_fp8_per_token.cu"
//go:generate sh -c "go run -C ../cmd ./cudabin kernelsrc -rev 47587fb3a -pkg github.com/tmc/lib/nvidia/x/cudaquant -call 'cudaquant.OwnedActivationKernelSource(cudaquant.ActFormatMXFP8Block32)' >testdata/main-47587fb3a/cudaquant_act_mxfp8_block32.cu"
