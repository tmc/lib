package budget

import "github.com/tmc/lib/nvidia/x/compile/nvrtc"

const qwen35Dir = "examples/llama-infer/internal/qwen35"

func qwen35Units() []unit {
	dense := goConst(qwen35Dir, "KernelSourceCUDA")
	withSource := func(names ...string) func() (string, error) {
		return func() (string, error) {
			source, err := dense()
			if err != nil {
				return "", err
			}
			for _, name := range names {
				extra, err := goConst(qwen35Dir, name)()
				if err != nil {
					return "", err
				}
				source += extra
			}
			return source, nil
		}
	}

	launch := qwen35Dir + "/engine_cuda.go"
	kernels := []kernel{
		{entry: "qwen35_f32_to_f16_pad8", block: 256, launcher: launch},
		{entry: "qwen35_f32_to_bf16", block: 256, launcher: launch},
		{entry: "qwen35_prefill_fp8_block", block: 128, launcher: launch},
		{entry: "qwen35_dequant_fp8_block_to_bf16", block: 256, launcher: launch},
		{entry: "qwen35_dequant_fp8_block_to_bf16_vector", block: 128, launcher: launch},
		{entry: "qwen35_dequant_fp8_block_to_bf16_table", block: 128, launcher: launch},
		{entry: "qwen35_dequant_fp8_tensor_to_bf16", block: 256, launcher: launch},
		{entry: "qwen35_dequant_nvfp4_to_bf16", block: 256, launcher: launch},
		{entry: "qwen35_embed_gather", block: 256, launcher: launch},
		{entry: "qwen35_rmsnorm_gemma", block: 256, launcher: launch},
		{entry: "qwen35_residual_add", block: 256, launcher: launch},
		{entry: "qwen35_swiglu_mul", block: 256, launcher: launch},
		{entry: "qwen35_gemv_fp8_block_b1", block: 128, launcher: launch},
		{entry: "qwen35_gemv_fp8_block_b8", block: 64, launcher: launch},
		{entry: "qwen35_gemv_fp8_tensor_b1", block: 128, launcher: launch},
		{entry: "qwen35_gemv_fp8_tensor_b8", block: 64, launcher: launch},
		{entry: "qwen35_gemv_nvfp4_b1", block: 128, launcher: launch},
		{entry: "qwen35_gemv_nvfp4_b8", block: 64, launcher: launch},
		{entry: "qwen35_gemv_bf16_b1", block: 128, launcher: launch},
		{entry: "qwen35_gemv_bf16_b8", block: 64, launcher: launch},
		{entry: "qwen35_gemv_bf16_f16_b8", block: 64, launcher: launch},
		{entry: "qwen35_gemv_bf16_f16_small", block: 256, launcher: launch},
		{entry: "qwen35_gemv_bf16_f16_small_pair", block: 256, launcher: launch},
		{entry: "qwen35_gdn_conv1d_silu", block: 256, launcher: launch},
		{entry: "qwen35_gdn_conv1d_silu_prefill", block: 256, launcher: launch},
		{entry: "qwen35_gdn_recurrence_norm", block: 128, launcher: launch},
		{entry: "qwen35_gdn_recurrence_norm_prefill", block: 128, launcher: launch},
		{entry: "qwen35_attn_qk_norm_rope_kv", block: 256, launcher: launch},
		{entry: "qwen35_attn_qk_norm_rope_kv_prefill", block: 256, launcher: launch},
		{entry: "qwen35_attn_decode_gated", block: 256, launcher: launch},
		{entry: "qwen35_attn_causal_prefill_gated", block: 256, launcher: launch},
		{entry: "qwen35_argmax", block: 256, launcher: launch},
	}
	// The small BF16 projection launches use 32*batch threads, where
	// NewEngine caps batch at eight. All other blocks are constant.
	routed := append(append([]kernel(nil), kernels...),
		kernel{entry: "qwen35_moe_route", block: 256, launcher: qwen35Dir + "/moe_engine_cuda.go combineMoE"},
		kernel{entry: "qwen35_moe_nvfp4", block: 128, launcher: qwen35Dir + "/moe_engine_cuda.go combineMoE"},
		kernel{entry: "qwen35_moe_combine", block: 256, launcher: qwen35Dir + "/moe_engine_cuda.go combineMoE"},
	)
	invariant := append(append([]kernel(nil), kernels...),
		kernel{entry: "qwen35_invariant_pack_f16", block: 256, launcher: qwen35Dir + "/invariant_cuda.go prefillInvariantLinear"},
		kernel{entry: "qwen35_invariant_prefill_mma", block: 256, launcher: qwen35Dir + "/invariant_cuda.go prefillInvariantLinear"},
		kernel{entry: "qwen35_invariant_prefill_small", block: 256, launcher: qwen35Dir + "/invariant_cuda.go prefillInvariantLinear"},
	)
	nvfp4 := append(append([]kernel(nil), invariant...),
		kernel{entry: "qwen35_invariant_prefill_nvfp4", block: 256, launcher: qwen35Dir + "/invariant_cuda.go prefillInvariantLinear"},
	)
	nvfp4MoE := append(append([]kernel(nil), nvfp4...), routed[len(kernels):]...)
	prefill := append(append([]kernel(nil), kernels...),
		kernel{entry: "qwen35_prefill_quantize_fp8", block: 128, launcher: qwen35Dir + "/prefill_fp8_cuda.go prefillFP8MMA"},
		kernel{entry: "qwen35_prefill_swiglu_quantize_fp8", block: 128, launcher: qwen35Dir + "/prefill_fp8_cuda.go prefillSwiGLUFP8"},
		kernel{entry: "qwen35_prefill_norm_quantize_fp8", block: 256, launcher: qwen35Dir + "/prefill_fp8_cuda.go prefillNormProjection"},
		kernel{entry: "qwen35_prefill_block_fp8_mma", block: 256, launcher: qwen35Dir + "/prefill_fp8_cuda.go prefillFP8MMA"},
	)
	m7 := append(append([]kernel(nil), kernels...),
		kernel{entry: "qwen35_m7_dual_fp8_probe", block: 64, launcher: qwen35Dir + "/m7_target_cuda.go launchPackedPair"},
		kernel{entry: "qwen35_m7_dual_bf16_head_probe", block: 64, launcher: qwen35Dir + "/m7_target_cuda.go launchPackedPair"},
	)
	pairLaunch := qwen35Dir + "/mtp_pair_cuda.go project"
	mtp := append(append([]kernel(nil), kernels...),
		kernel{entry: "qwen35_mtp_pair_bf16", block: 128, launcher: pairLaunch},
		kernel{entry: "qwen35_mtp_pair_fp8_block", block: 128, launcher: pairLaunch},
	)
	mtpNVFP4 := append(append([]kernel(nil), mtp...),
		kernel{entry: "qwen35_mtp_pair_fp8_tensor", block: 128, launcher: pairLaunch},
		kernel{entry: "qwen35_mtp_pair_nvfp4", block: 128, launcher: pairLaunch},
	)
	mtpPrefill := append(append([]kernel(nil), prefill...), mtp[len(kernels):]...)
	next := append(append([]kernel(nil), routed...),
		kernel{entry: "qwen35_next_route", block: 512, launcher: qwen35Dir + "/moe_engine_cuda.go combineMoE"},
		kernel{entry: "qwen35_next_moe_group", block: 512, launcher: qwen35Dir + "/moe_engine_cuda.go combineMoE"},
		kernel{entry: "qwen35_next_moe_gate_up_fp8", block: 128, launcher: qwen35Dir + "/moe_engine_cuda.go combineMoE"},
		kernel{entry: "qwen35_next_moe_down_fp8", block: 128, launcher: qwen35Dir + "/moe_engine_cuda.go combineMoE"},
	)
	invNext := append(append([]kernel(nil), invariant...), next[len(kernels):]...)
	var out []unit
	for _, variant := range []struct {
		name    string
		source  func() (string, error)
		kernels []kernel
		bf16    bool
	}{
		{"dense", dense, kernels, false},
		{"dense-bf16-state", dense, kernels, true},
		{"packed-m7", withSource("m7DualFP8ProbeCUDA", "m7DualBF16HeadProbeCUDA"), m7, true},
		{"mtp-fp8", withSource("mtpPairKernelSourceCUDA"), mtp, true},
		{"mtp-fp8-prefill-mma", withSource("prefillFP8KernelSourceCUDA", "mtpPairKernelSourceCUDA"), mtpPrefill, true},
		{"mtp-nvfp4", withSource("mtpPairKernelSourceCUDA", "mtpNVPairKernelSourceCUDA"), mtpNVFP4, false},
		{"moe", withSource("MoEKernelSourceCUDA"), routed, false},
		{"next-fp8", withSource("MoEKernelSourceCUDA", "NextMoEKernelSourceCUDA"), next, false},
		{"invariant-next-fp8", withSource("InvariantKernelSourceCUDA", "MoEKernelSourceCUDA", "NextMoEKernelSourceCUDA"), invNext, false},
		{"invariant", withSource("InvariantKernelSourceCUDA"), invariant, true},
		{"prefill-fp8-mma", withSource("prefillFP8KernelSourceCUDA"), prefill, true},
		{"invariant-nvfp4", withSource("InvariantKernelSourceCUDA", "InvariantNVFP4KernelSourceCUDA"), nvfp4, false},
		{"invariant-nvfp4-moe", withSource("InvariantKernelSourceCUDA", "InvariantNVFP4KernelSourceCUDA", "MoEKernelSourceCUDA"), nvfp4MoE, false},
	} {
		out = append(out, unit{
			name:    "qwen35/" + variant.name,
			archs:   allArchs,
			source:  variant.source,
			kernels: variant.kernels,
			nvrtc: &nvrtcProgram{
				name:    "qwen35_kernels.cu",
				headers: func() (map[string]string, error) { return nil, nil },
				options: func(arch string) ([]nvrtc.Option, error) {
					opts := []nvrtc.Option{nvrtc.WithName("qwen35_kernels.cu"), nvrtc.WithPhysicalArchTarget(arch)}
					if inc := nvrtc.ToolkitIncludeDir(); inc != "" {
						opts = append(opts, nvrtc.WithIncludePaths(inc))
					}
					if variant.bf16 {
						opts = append(opts, nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
					}
					return opts, nil
				},
			},
		})
	}
	return append(out, qwen35SelfOptUnits()...)
}

var qwen35Sites = map[string]site{
	qwen35Dir + "/selfopt_fp8.go":              {n: 2, units: []string{"qwen35/self-opt-k-lookahead-2", "qwen35/self-opt-k-lookahead-4", "qwen35/self-opt-paired-rows"}},
	qwen35Dir + "/next_moe_source.go":          {n: 4, units: []string{"qwen35/next-fp8", "qwen35/invariant-next-fp8"}},
	qwen35Dir + "/m7_dual_fp8_source.go":       {n: 1, units: []string{"qwen35/packed-m7"}},
	qwen35Dir + "/m7_dual_bf16_head_source.go": {n: 1, units: []string{"qwen35/packed-m7"}},

	qwen35Dir + "/prefill_fp8_source.go":     {n: 4, units: []string{"qwen35/prefill-fp8-mma", "qwen35/mtp-fp8-prefill-mma"}},
	qwen35Dir + "/invariant_source.go":       {n: 3, units: []string{"qwen35/invariant", "qwen35/invariant-nvfp4", "qwen35/invariant-nvfp4-moe", "qwen35/invariant-next-fp8"}},
	qwen35Dir + "/invariant_nvfp4_source.go": {n: 1, units: []string{"qwen35/invariant-nvfp4", "qwen35/invariant-nvfp4-moe"}},
	qwen35Dir + "/kernel_source.go":          {n: 32, units: []string{"qwen35/dense", "qwen35/dense-bf16-state", "qwen35/moe", "qwen35/invariant", "qwen35/invariant-nvfp4", "qwen35/invariant-nvfp4-moe", "qwen35/prefill-fp8-mma", "qwen35/packed-m7", "qwen35/mtp-fp8", "qwen35/mtp-nvfp4", "qwen35/mtp-fp8-prefill-mma", "qwen35/next-fp8", "qwen35/invariant-next-fp8"}},
	qwen35Dir + "/moe_source.go":             {n: 3, units: []string{"qwen35/moe", "qwen35/invariant-nvfp4-moe", "qwen35/next-fp8", "qwen35/invariant-next-fp8"}},
	qwen35Dir + "/mtp_pair_source.go":        {n: 2, units: []string{"qwen35/mtp-fp8", "qwen35/mtp-nvfp4", "qwen35/mtp-fp8-prefill-mma"}},
	qwen35Dir + "/mtp_nvpair_source.go":      {n: 2, units: []string{"qwen35/mtp-nvfp4"}},
}
