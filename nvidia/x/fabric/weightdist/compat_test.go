package weightdist

import "testing"

func TestAcceleratorCompatible(t *testing.T) {
	plainBF16 := CompatPolicy{
		SourceType:   SourceWeights,
		Quantization: "",
		DType:        "bfloat16",
		DeferUnknown: true,
	}
	plainTorchFP16 := CompatPolicy{
		SourceType:   SourceWeights,
		Quantization: "none",
		DType:        "torch.float16",
		DeferUnknown: false,
	}
	quantFP8Pre := CompatPolicy{
		SourceType:   SourceWeights,
		Quantization: "fp8",
		DType:        "bfloat16",
		DeferUnknown: true,
	}
	quantFP8Post := CompatPolicy{
		SourceType:   SourceWeights,
		Quantization: "fp8",
		DType:        "bfloat16",
		DeferUnknown: false,
	}
	quantByDTypePost := CompatPolicy{
		SourceType:   SourceWeights,
		Quantization: "",
		DType:        "float8_e4m3fn",
		DeferUnknown: false,
	}
	cudaGraphPolicy := CompatPolicy{
		SourceType:   SourceCUDAGraph,
		Quantization: "",
		DType:        "bfloat16",
		DeferUnknown: false,
	}
	zeroPolicy := CompatPolicy{}

	tests := []struct {
		name   string
		target string
		source string
		policy CompatPolicy
		want   bool
	}{
		{"same_family_cuda", "cuda", "cuda", quantFP8Post, true},
		{"same_family_xpu", "xpu", "xpu", quantFP8Post, true},
		{"same_family_zero_policy", "cuda", "cuda", zeroPolicy, true},
		{"hetero_cuda_xpu_unquantized", "cuda", "xpu", plainBF16, true},
		{"hetero_xpu_cuda_torch_fp16", "xpu", "cuda", plainTorchFP16, true},
		{"hetero_cuda_xpu_quantized_pre_rejected", "cuda", "xpu", quantFP8Pre, false},
		{"hetero_cuda_xpu_quantized_post_rejected", "cuda", "xpu", quantFP8Post, false},
		{"hetero_cuda_xpu_quant_dtype_rejected", "cuda", "xpu", quantByDTypePost, false},
		{"hetero_cuda_xpu_zero_policy_fail_closed", "cuda", "xpu", zeroPolicy, false},
		{"hetero_unlisted_pair_rejected", "cuda", "rocm", plainBF16, false},
		{"hetero_non_weights_artifact_rejected", "cuda", "xpu", cudaGraphPolicy, false},
		{"unknown_source_quantized_prefetch_deferred", "cuda", "", quantFP8Pre, true},
		{"unknown_source_quantized_postfetch_rejected", "cuda", "", quantFP8Post, false},
		{"unknown_target_quantized_postfetch_rejected", "", "cuda", quantFP8Post, false},
		{"unknown_both_quantized_postfetch_rejected", "", "", quantFP8Post, false},
		{"unknown_source_unquantized_postfetch_allowed", "cuda", "", plainTorchFP16, true},
		{"unknown_source_zero_policy_postfetch_rejected", "cuda", "", zeroPolicy, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := AcceleratorCompatible(tc.target, tc.source, tc.policy)
			if got != tc.want {
				t.Errorf("AcceleratorCompatible(%q, %q, %+v) = %v, want %v", tc.target, tc.source, tc.policy, got, tc.want)
			}
		})
	}
}
