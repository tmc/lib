//go:build !tpu

package main

// serveKernelRole returns the kernel.role ([spanschema.KernelRoles]) of the
// hand-written step op named op ([serveStep.expectedStepOps]), or "" for
// an op it does not know.
func serveKernelRole(op string) string {
	switch op {
	case "embed", "swiglu", "argmax":
		return op
	case "input_norm", "post_attention_norm", "final_norm":
		return "norm"
	case "qkv_gemm":
		return "qkv"
	case "rope_kv_store":
		return "rope"
	case "decode_attention", "prefill_attention":
		return "attention"
	case "decode_attn_combine":
		return "attn_combine"
	case "o_gemm":
		return "o_proj"
	case "gate_up_gemm":
		return "gate_up"
	case "down_gemm":
		return "down"
	case "lm_head_gemm":
		return "lm_head"
	case "attn_quant_fp8", "scale_logits_fp8":
		return "cast"
	}
	return ""
}
