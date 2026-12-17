package budget

import "github.com/tmc/lib/nvidia/x/compile/nvrtc"

const qwen3Dir = "nvidia/x/swepretrain/qwen3"

var qwen3Sites = map[string]site{
	qwen3Dir + "/kernels.go":                  {n: 24, units: []string{"qwen3/train"}},
	qwen3Dir + "/bf16_kernels.go":             {n: 26, units: []string{"qwen3/train-bf16"}},
	qwen3Dir + "/bf16_flash_attn.go":          {n: 8, units: []string{"qwen3/train-bf16"}},
	qwen3Dir + "/bf16_cce.go":                 {n: 2, units: []string{"qwen3/train-bf16"}},
	qwen3Dir + "/bf16_eval.go":                {n: 2, units: []string{"qwen3/train-bf16"}},
	qwen3Dir + "/fp8_nvfp4.go":                {n: 5, units: []string{"qwen3/fp8-nvfp4"}},
	"nvidia/x/swepretrain/ptxlib/snippets.go": {n: 7, skip: "test-only: six verification probes and a comment"},
}

// The trainers compile header-free CUDA for the physical device.
// NewFP8LinearEngine adds the architecture-specific suffix on SM 9 and up.
func qwen3Units() []unit {
	const trainer = qwen3Dir + "/cuda_trainer.go CUDATrainer."
	const bf16 = qwen3Dir + "/bf16_trainer.go BF16Trainer."
	const fp8 = qwen3Dir + "/fp8_nvfp4.go FP8LinearEngine."
	program := &nvrtcProgram{
		name:    jitProgram,
		headers: func() (map[string]string, error) { return nil, nil },
		options: func(arch string) ([]nvrtc.Option, error) {
			return []nvrtc.Option{nvrtc.WithPhysicalArchTarget(arch), nvrtc.WithNoToolkitIncludes()}, nil
		},
	}
	return []unit{
		{
			name:       "qwen3/train",
			archs:      physicalArchs,
			exceptions: qwen3AttentionFrames("qwen3_attn_varlen_", ""),
			source:     goConst(qwen3Dir, "cudaKernelSource"),
			nvrtc:      program,
			kernels: []kernel{
				{entry: "qwen3_embed_fwd", block: 256, launcher: trainer + "forwardHidden"},
				{entry: "qwen3_embed_bwd", block: 256, launcher: trainer + "Step"},
				{entry: "qwen3_rmsnorm_fwd", block: 256, launcher: trainer + "forwardHidden"},
				{entry: "qwen3_rmsnorm_bwd", block: 256, launcher: trainer + "Step"},
				{entry: "qwen3_rope_apply", block: 256, launcher: trainer + "forwardHidden"},
				{entry: "qwen3_attn_varlen_fwd", block: 64, launcher: trainer + "forwardHidden"},
				{entry: "qwen3_attn_varlen_bwd_d", block: 64, launcher: trainer + "blockBwdGPU"},
				{entry: "qwen3_attn_varlen_bwd_dq", block: 64, launcher: trainer + "blockBwdGPU"},
				{entry: "qwen3_attn_varlen_bwd_dkv", block: 64, launcher: trainer + "blockBwdGPU"},
				{entry: "qwen3_swiglu_fwd", block: 256, launcher: trainer + "forwardHidden"},
				{entry: "qwen3_swiglu_bwd", block: 256, launcher: trainer + "blockBwdGPU"},
				{entry: "qwen3_add_f32", block: 256, launcher: trainer + "forwardHidden"},
				{entry: "qwen3_add_inplace_f32", block: 256, launcher: trainer + "blockBwdGPU"},
				{entry: "qwen3_ce_chunk_fwd_bwd", block: 256, launcher: trainer + "Step"},
				{entry: "qwen3_sum_sq_f32", block: 256, launcher: trainer + "clipGroupGPU"},
				{entry: "qwen3_scale_f32", block: 256, launcher: trainer + "clipGroupGPU"},
				{entry: "qwen3_muon_nesterov_f32", block: 256, launcher: trainer + "muonStepOneGPU"},
				{entry: "qwen3_transpose_f32", block: 256, launcher: trainer + "muonStepOneGPU"},
				{entry: "qwen3_lincomb_f32", block: 256, launcher: trainer + "muonStepOneGPU"},
				{entry: "qwen3_norm_preserving_step_f32", block: 256, launcher: trainer + "normPreservingInPlaceGPU"},
				{entry: "qwen3_adamh_dir_f32", block: 256, launcher: trainer + "optimizerStepGPU"},
				{entry: "qwen3_adam_step_f32", block: 256, launcher: trainer + "optimizerStepGPU"},
				{entry: "qwen3_row_bits_f32", block: 256, launcher: qwen3Dir + "/score_methods.go CUDATrainer.WindowBits"},
				{entry: "qwen3_max_abs_diff_f32", block: 256, launcher: qwen3Dir + "/score_methods.go CUDATrainer.MaxLogitDiff"},
			},
		},
		{
			name:       "qwen3/train-bf16",
			archs:      physicalArchs,
			exceptions: qwen3AttentionFrames("qwen3_bf16_attn_varlen_", "_fallback"),
			source: concat(
				goConst(qwen3Dir, "bf16KernelSource"),
				goConst(qwen3Dir, "bf16FlashAttnKernelSource"),
				goConst(qwen3Dir, "bf16CCEKernelSource"),
				goConst(qwen3Dir, "bf16EvalKernelSource"),
			),
			nvrtc: program,
			kernels: []kernel{
				{entry: "qwen3_f32_to_bf16", block: 256, launcher: bf16 + "syncParamsToBF16"},
				{entry: "qwen3_bf16_embed_fwd", block: 256, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_bf16_embed_bwd", block: 256, launcher: bf16 + "StepAccum"},
				{entry: "qwen3_bf16_rmsnorm_fwd", block: 256, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_bf16_res_rmsnorm_fwd", block: 256, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_bf16_res_rmsnorm_dual_fwd", block: 128, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_bf16_rmsnorm_bwd", block: 256, launcher: bf16 + "StepAccum"},
				{entry: "qwen3_bf16_rmsnorm_bwd_dual", block: 128, launcher: bf16 + "StepAccum"},
				{entry: "qwen3_bf16_qk_norm_rope_fwd", block: 256, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_bf16_qk_norm_rope_bwd", block: 256, launcher: bf16 + "blockBwdGPU"},
				{entry: "qwen3_bf16_swiglu_fwd", block: 256, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_bf16_swiglu_bwd", block: 256, launcher: bf16 + "blockBwdGPU"},
				{entry: "qwen3_bf16_ce_chunk_fwd_bwd", block: 256, launcher: bf16 + "StepAccum"},
				{entry: "qwen3_bf16_sum_sq_f32", block: 256, launcher: bf16 + "clipGroupGPU"},
				{entry: "qwen3_bf16_scale_f32", block: 256, launcher: bf16 + "clipGroupGPU"},
				{entry: "qwen3_bf16_scale_inv_norm_f32", block: 256, launcher: bf16 + "muonStepOneGPU"},
				{entry: "qwen3_bf16_muon_nesterov_f32", block: 256, launcher: bf16 + "muonStepOneGPU"},
				{entry: "qwen3_bf16_transpose_f32", block: 256, launcher: bf16 + "muonStepOneGPU"},
				{entry: "qwen3_bf16_lincomb_f32", block: 256, launcher: bf16 + "muonStepOneGPU"},
				{entry: "qwen3_bf16_norm_preserving_step_f32", launcher: "none: BF16Trainer uses the device norm variant"},
				{entry: "qwen3_bf16_norm_preserving_step_dev_f32", block: 256, launcher: bf16 + "normPreservingInPlaceGPU"},
				{entry: "qwen3_bf16_renorm_dev_f32", block: 256, launcher: bf16 + "normPreservingInPlaceGPU"},
				{entry: "qwen3_bf16_adamh_dir_f32", block: 256, launcher: bf16 + "optimizerStepGPU"},
				{entry: "qwen3_bf16_adam_step_f32", block: 256, launcher: bf16 + "optimizerStepGPU"},
				{entry: "qwen3_bf16_row_bits_f32", block: 256, launcher: qwen3Dir + "/bf16_eval.go BF16Trainer.windowBitsMaterialized"},
				{entry: "qwen3_bf16_max_abs_diff_f32", block: 256, launcher: bf16 + "MaxLogitDiff"},
				{entry: "qwen3_bf16_attn_varlen_bwd_d", block: 256, launcher: bf16 + "blockBwdGPU"},
				{entry: "qwen3_fa2_bf16_hd64_fwd", block: 256, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_fa2_bf16_hd64_bwd_dq", launcher: "none: BF16Trainer uses the fused backward kernel"},
				{entry: "qwen3_fa2_bf16_hd64_bwd_dkv", launcher: "none: BF16Trainer uses the fused backward kernel"},
				{entry: "qwen3_fa2_bf16_hd64_bwd_fused_v2", block: 256, smem: 66560, declared: 65 << 10, launcher: bf16 + "blockBwdGPU"},
				{entry: "qwen3_bf16_attn_varlen_fwd_fallback", block: 64, launcher: bf16 + "forwardHidden"},
				{entry: "qwen3_bf16_attn_varlen_bwd_dq_fallback", block: 64, launcher: bf16 + "blockBwdGPU"},
				{entry: "qwen3_bf16_attn_varlen_bwd_dkv_fallback", block: 64, launcher: bf16 + "blockBwdGPU"},
				{entry: "qwen3_bf16_cce_fwd_lse_dh", block: 256, smem: 98304, declared: 96 << 10, launcher: bf16 + "StepAccum"},
				{entry: "qwen3_bf16_cce_bwd_dw", block: 256, smem: 98304, declared: 96 << 10, launcher: bf16 + "StepAccum"},
				{entry: "qwen3_bf16_cce_fwd_bits", block: 256, smem: 100864, declared: (98 << 10) + 512, launcher: bf16 + "WindowBits"},
				{entry: "qwen3_bf16_max_abs_diff_u16", block: 256, launcher: bf16 + "MaxLogitDiff"},
			},
		},
		{
			name:   "qwen3/fp8-nvfp4",
			archs:  allArchs,
			source: goConst(qwen3Dir, "fp8NVFP4KernelSource"),
			nvrtc:  program,
			kernels: []kernel{
				{entry: "qwen3_bf16_absmax_u32", block: 256, launcher: fp8 + "QuantizeFP8Tensor"},
				{entry: "qwen3_finalize_tensor_scale", block: 1, launcher: fp8 + "QuantizeFP8Tensor"},
				{entry: "qwen3_bf16_to_fp8_tensor", block: 256, launcher: fp8 + "QuantizeFP8Tensor"},
				{entry: "qwen3_bf16_to_mxfp8", block: 256, launcher: fp8 + "QuantizeMXFP8"},
				{entry: "qwen3_bf16_to_nvfp4", block: 256, launcher: fp8 + "QuantizeNVFP4"},
			},
		},
	}
}

// The variable-length attention kernels index two, three or four float[4]
// arrays by head dimension. On SM 90 ptxas keeps the first two sets in
// registers. The other frames have local loads and stores but no spills.
func qwen3AttentionFrames(prefix, suffix string) map[string]exception {
	blackwell := []string{"sm_100", "sm_121"}
	return mergeExceptions(
		exceptionsOn(blackwell, exception{frame: 32, why: "indexed qreg and acc"}, prefix+"fwd"+suffix),
		exceptionsOn(blackwell, exception{frame: 48, why: "indexed qreg, doreg and dqacc"}, prefix+"bwd_dq"+suffix),
		exceptionsOn(physicalArchs, exception{frame: 64, why: "indexed kreg, vreg, dkacc and dvacc"}, prefix+"bwd_dkv"+suffix),
	)
}
