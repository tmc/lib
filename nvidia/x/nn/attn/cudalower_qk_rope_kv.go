package attn

import (
	"fmt"
	"strings"
)

// CUDALowerQKRopeKVOpts configures [CUDALowerQKRopeKVOpts.CUDA].
type CUDALowerQKRopeKVOpts struct {
	Name            string
	NumHeads        int
	KVHeads         int
	HeadDim         int
	RotaryDim       int
	PageSize        int
	MaxPages        int
	Eps             float32
	QKNorm          bool
	InterleavedRoPE bool
	KVFP8           bool
	DType           CUDALowerDType
	Params          []string
}

// CUDA returns the device kernel source (without [Prelude]).
func (k CUDALowerQKRopeKVOpts) CUDA() (string, error) {
	qType := k.DType.cType()
	loadVal := func(expr string) string {
		if k.DType == clBF16 {
			return "eg_bf16_to_f32(" + expr + ")"
		}
		return expr
	}
	storeQ := func(dst, val string) string {
		if k.DType == clBF16 {
			return dst + " = eg_f32_to_bf16(" + val + ")"
		}
		return dst + " = " + val
	}
	storeK := func(dst, val string) string {
		if k.KVFP8 {
			return dst + " = eg_f32_to_e4m3((" + val + ") / ks)"
		}
		if k.DType == clBF16 {
			return dst + " = eg_f32_to_bf16(" + val + ")"
		}
		return dst + " = " + val
	}
	storeV := func(dst, val string) string {
		if k.KVFP8 {
			return dst + " = eg_f32_to_e4m3((" + val + ") / vs)"
		}
		if k.DType == clBF16 {
			return dst + " = eg_f32_to_bf16(" + val + ")"
		}
		return dst + " = " + val
	}

	var b strings.Builder
	b.WriteString(`#ifndef EG_F32_TO_E4M3_HELPER
#define EG_F32_TO_E4M3_HELPER
EG_DEV uint8_t eg_f32_to_e4m3(float v) {
    return (uint8_t)(eg_f32x2_to_e4m3x2(v, 0.0f) & 0xffu);
}
#endif
`)
	fmt.Fprintf(&b, "// %s: fused QK RMSNorm, RoPE (%d/%d), and paged KV cache append (%d/%d heads, page %d).\n",
		k.Name, k.RotaryDim, k.HeadDim, k.NumHeads, k.KVHeads, k.PageSize)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(128) %s(\n    %s) {\n",
		k.Name, strings.Join(k.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int HQ = %d, HKV = %d, D = %d, DROPE = %d, HALF_ROPE = %d;\n",
		k.NumHeads, k.KVHeads, k.HeadDim, k.RotaryDim, k.RotaryDim/2)
	fmt.Fprintf(&b, "    constexpr int PAGE = %d, MAX_PAGES = %d, QKV_STRIDE = (HQ + 2 * HKV) * D;\n",
		k.PageSize, k.MaxPages)
	fmt.Fprintf(&b, "    constexpr float EPS = %s;\n", clFloatLiteral(k.Eps))

	b.WriteString(`    const int m = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pos = positions ? positions[m] : 0;
    const int seq_id = seq_ids ? seq_ids[m] : m;
    const int token_pos = kv_positions ? kv_positions[m] : (seqlens[seq_id] - 1);
    const float* const cs_row = cos_sin_table + (size_t)pos * DROPE;
`)
	fmt.Fprintf(&b, "    const %s* const qkv_row = qkv + (size_t)m * QKV_STRIDE;\n", qType)
	fmt.Fprintf(&b, "    const %s* const q_in = qkv_row;\n", qType)
	fmt.Fprintf(&b, "    const %s* const k_in = qkv_row + HQ * D;\n", qType)
	fmt.Fprintf(&b, "    const %s* const v_in = qkv_row + (HQ + HKV) * D;\n", qType)
	if k.KVFP8 {
		b.WriteString(`    const float ks = (k_scale && k_scale[0] != 0.0f) ? k_scale[0] : 1.0f;
    const float vs = (v_scale && v_scale[0] != 0.0f) ? v_scale[0] : 1.0f;
`)
	}
	b.WriteString(`    alignas(16) __shared__ float s_head[4][D];

    // 1. Process Q heads: optional per-head RMSNorm + RoPE -> q_out[m, h, d].
    for (int h = blockIdx.y * 4 + warp; h < HQ; h += 4 * gridDim.y) {
`)
	fmt.Fprintf(&b, "        const %s* const src = q_in + h * D;\n", qType)
	if k.QKNorm {
		b.WriteString("        float sq = 0.0f;\n")
		b.WriteString("        for (int d = lane; d < D; d += 32) {\n")
		fmt.Fprintf(&b, "            const float v = %s;\n", loadVal("src[d]"))
		b.WriteString("            s_head[warp][d] = v;\n")
		b.WriteString("            sq += v * v;\n")
		b.WriteString("        }\n")
		b.WriteString("        const float scale = rsqrtf(eg_warp_sum(sq) * (1.0f / (float)D) + EPS);\n")
		b.WriteString("        __syncwarp();\n")
		b.WriteString("        for (int d = lane; d < D; d += 32) {\n")
		fmt.Fprintf(&b, "            const float w = q_norm_weight ? %s : 1.0f;\n", loadVal("q_norm_weight[d]"))
		b.WriteString("            s_head[warp][d] = s_head[warp][d] * scale * w;\n")
		b.WriteString("        }\n")
		b.WriteString("        __syncwarp();\n")
	} else {
		b.WriteString("        for (int d = lane; d < D; d += 32) {\n")
		fmt.Fprintf(&b, "            s_head[warp][d] = %s;\n", loadVal("src[d]"))
		b.WriteString("        }\n")
		b.WriteString("        __syncwarp();\n")
	}

	fmt.Fprintf(&b, "        %s* const dst = q_out + ((size_t)m * HQ + h) * D;\n", qType)
	if k.InterleavedRoPE {
		b.WriteString(`        for (int i = lane; i < HALF_ROPE; i += 32) {
            const float x0 = s_head[warp][2 * i];
            const float x1 = s_head[warp][2 * i + 1];
            const float c = cs_row[2 * i];
            const float s = cs_row[2 * i + 1];
            const float y0 = x0 * c - x1 * s;
            const float y1 = x1 * c + x0 * s;
`)
		fmt.Fprintf(&b, "            %s;\n", storeQ("dst[2 * i]", "y0"))
		fmt.Fprintf(&b, "            %s;\n", storeQ("dst[2 * i + 1]", "y1"))
		b.WriteString("        }\n")
	} else {
		b.WriteString(`        for (int i = lane; i < HALF_ROPE; i += 32) {
            const float x0 = s_head[warp][i];
            const float x1 = s_head[warp][i + HALF_ROPE];
            const float c = cs_row[i];
            const float s = cs_row[i + HALF_ROPE];
            const float y0 = x0 * c - x1 * s;
            const float y1 = x1 * c + x0 * s;
`)
		fmt.Fprintf(&b, "            %s;\n", storeQ("dst[i]", "y0"))
		fmt.Fprintf(&b, "            %s;\n", storeQ("dst[i + HALF_ROPE]", "y1"))
		b.WriteString("        }\n")
	}
	b.WriteString("        for (int d = DROPE + lane; d < D; d += 32) {\n")
	fmt.Fprintf(&b, "            %s;\n", storeQ("dst[d]", "s_head[warp][d]"))
	b.WriteString("        }\n")
	b.WriteString("        __syncwarp();\n")
	b.WriteString("    }\n\n")

	// 2. Resolve paged KV cache slot and write rotated K and unpacked V.
	b.WriteString(`    if (token_pos < 0) return;
    const int page_id = page_table[(size_t)seq_id * MAX_PAGES + token_pos / PAGE];
    if (page_id < 0) return;
    const int page_offset = token_pos % PAGE;
    const size_t kv_slot = (size_t)page_id * PAGE + page_offset;

    for (int kh = blockIdx.y * 4 + warp; kh < HKV; kh += 4 * gridDim.y) {
`)
	fmt.Fprintf(&b, "        const %s* const k_src = k_in + kh * D;\n", qType)
	fmt.Fprintf(&b, "        const %s* const v_src = v_in + kh * D;\n", qType)
	if k.QKNorm {
		b.WriteString("        float sq = 0.0f;\n")
		b.WriteString("        for (int d = lane; d < D; d += 32) {\n")
		fmt.Fprintf(&b, "            const float v = %s;\n", loadVal("k_src[d]"))
		b.WriteString("            s_head[warp][d] = v;\n")
		b.WriteString("            sq += v * v;\n")
		b.WriteString("        }\n")
		b.WriteString("        const float scale = rsqrtf(eg_warp_sum(sq) * (1.0f / (float)D) + EPS);\n")
		b.WriteString("        __syncwarp();\n")
		b.WriteString("        for (int d = lane; d < D; d += 32) {\n")
		fmt.Fprintf(&b, "            const float w = k_norm_weight ? %s : 1.0f;\n", loadVal("k_norm_weight[d]"))
		b.WriteString("            s_head[warp][d] = s_head[warp][d] * scale * w;\n")
		b.WriteString("        }\n")
		b.WriteString("        __syncwarp();\n")
	} else {
		b.WriteString("        for (int d = lane; d < D; d += 32) {\n")
		fmt.Fprintf(&b, "            s_head[warp][d] = %s;\n", loadVal("k_src[d]"))
		b.WriteString("        }\n")
		b.WriteString("        __syncwarp();\n")
	}

	kvType := qType
	if k.KVFP8 {
		kvType = "uint8_t"
	}
	fmt.Fprintf(&b, "        %s* const k_dst = k_cache + (kv_slot * HKV + kh) * D;\n", kvType)
	fmt.Fprintf(&b, "        %s* const v_dst = v_cache + (kv_slot * HKV + kh) * D;\n", kvType)
	if k.InterleavedRoPE {
		b.WriteString(`        for (int i = lane; i < HALF_ROPE; i += 32) {
            const float x0 = s_head[warp][2 * i];
            const float x1 = s_head[warp][2 * i + 1];
            const float c = cs_row[2 * i];
            const float s = cs_row[2 * i + 1];
            const float y0 = x0 * c - x1 * s;
            const float y1 = x1 * c + x0 * s;
`)
		fmt.Fprintf(&b, "            %s;\n", storeK("k_dst[2 * i]", "y0"))
		fmt.Fprintf(&b, "            %s;\n", storeK("k_dst[2 * i + 1]", "y1"))
		b.WriteString("        }\n")
	} else {
		b.WriteString(`        for (int i = lane; i < HALF_ROPE; i += 32) {
            const float x0 = s_head[warp][i];
            const float x1 = s_head[warp][i + HALF_ROPE];
            const float c = cs_row[i];
            const float s = cs_row[i + HALF_ROPE];
            const float y0 = x0 * c - x1 * s;
            const float y1 = x1 * c + x0 * s;
`)
		fmt.Fprintf(&b, "            %s;\n", storeK("k_dst[i]", "y0"))
		fmt.Fprintf(&b, "            %s;\n", storeK("k_dst[i + HALF_ROPE]", "y1"))
		b.WriteString("        }\n")
	}
	b.WriteString("        for (int d = DROPE + lane; d < D; d += 32) {\n")
	fmt.Fprintf(&b, "            %s;\n", storeK("k_dst[d]", "s_head[warp][d]"))
	b.WriteString("        }\n")
	b.WriteString("        for (int d = lane; d < D; d += 32) {\n")
	fmt.Fprintf(&b, "            const float vv = %s;\n", loadVal("v_src[d]"))
	fmt.Fprintf(&b, "            %s;\n", storeV("v_dst[d]", "vv"))
	b.WriteString("        }\n")
	b.WriteString("        __syncwarp();\n")
	b.WriteString("    }\n}\n")
	return b.String(), nil
}
