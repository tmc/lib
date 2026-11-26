//go:build (darwin || linux) && !tpu

package main

import (
	"errors"
	"strings"
)

// baselineServeCUSHA256 is the SHA-256 of serve.cu with its IKET
// instrumentation and PDL removed by uninstrumentedServeCU. It changes
// whenever serve.cu's kernel source does; the darwin and linux
// TestServeCUDisabledByteIdentical both check it.
const baselineServeCUSHA256 = "ef434f93c8e628b825aa78cad2e77b5c6e53b7bdbf28b61fab151ce476b2ca33"

func uninstrumentedServeCU(src string) (string, error) {
	const startMarker = "#if !defined(LLAMA_SERVE_IKET) && !defined(CUDAPROFILE_DISABLE)\n"
	const endMarker = "#line 19\n"
	i := strings.Index(src, startMarker)
	j := strings.Index(src, endMarker)
	if i < 0 || j < 0 || j < i {
		return "", errors.New("missing CUDAPROFILE_DISABLE header block in serve.cu")
	}
	out := src[:i] + src[j+len(endMarker):]
	replacements := [][2]string{
		{" SERVE_IKET_BEGIN(SERVE_IKET_EMBED_LOOKUP)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_RMSNORM)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_ROPE_KV_STORE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTENTION)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_SWIGLU)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_ARGMAX_REDUCE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_PREFILL_ATTENTION)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTN_COMBINE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_QUANT_BF16_TO_FP8)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_SCALE_LOGITS_FP8)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_LOAD_SUM_SQ)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_BLOCK_REDUCE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_SCALE_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_QK_ROTATE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_V_CACHE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_Q_SETUP)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_MERGE_WRITE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_Q_FRAG_SETUP)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_KV_CP_ASYNC_MMA)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_EPILOGUE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_AMAX_REDUCE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_SILU_COMPUTE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_VOCAB_SCAN)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_BLOCK_REDUCE, scale)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_SCALE_PACK_STORE, inv)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_Q_SETUP, len)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX, m[0])", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_QUANT_FP8_AMAX_REDUCE, max_v)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_SWIGLU_PACK_STORE, inv)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE, index)", ""},
		{" SERVE_IKET_SUB_END()", ""},
		{" SERVE_IKET_END()", ""},
	}
	for _, r := range replacements {
		out = strings.ReplaceAll(out, r[0], r[1])
	}
	return stripServePDL(out), nil
}
