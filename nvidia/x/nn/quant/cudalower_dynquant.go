package quant

import (
	"fmt"
	"strings"
)

// CUDALowerRMSNormDynQuantOpts configures [CUDALowerRMSNormDynQuantOpts.CUDA].
type CUDALowerRMSNormDynQuantOpts struct {
	Name        string
	Cols        int
	Eps         float32
	In          CUDALowerDType
	Residual    bool
	ScaleLayout CUDALowerScaleLayout
	Params      []string
}

// CUDALowerSwiGLUDynQuantOpts configures [CUDALowerSwiGLUDynQuantOpts.CUDA].
type CUDALowerSwiGLUDynQuantOpts struct {
	Name        string
	Cols        int
	In          CUDALowerDType
	ScaleLayout CUDALowerScaleLayout
	Params      []string
}

// CUDALowerDynQuantDeviceHelpers exposes the dynamic NVFP4 quantization device C++ helpers.
const CUDALowerDynQuantDeviceHelpers = dynQuantDeviceHelpers

const dynQuantDeviceHelpers = `#ifndef EG_DYNQUANT_HELPERS
#define EG_DYNQUANT_HELPERS

// eg_f32_to_ue4m3 encodes a non-negative scale s into a positive E4M3 byte,
// clamping underflow/zero to 0x01 (2^-9) so s_rep = eg_e4m3_to_f32(scale_u8)
// is always strictly positive and finite.
EG_DEV uint8_t eg_f32_to_ue4m3(float s) {
    if (!(s > 0.0f)) return 1u;
    uint8_t b = (uint8_t)(eg_f32x2_to_e4m3x2(s, 0.0f) & 0x7fu);
    if (b == 0u) return 1u;
    if (b == 0x7fu) return 0x7eu;
    return b;
}

// eg_f32_to_e2m1_code quantizes x to a 4-bit E2M1 nibble in [0..15] as
// cvt.rn.satfinite.e2m1x2.f32 does: bits [2:0] index
// [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] rounding to nearest, ties to even,
// saturating to ±6 and NaN to +6; bit 3 is the sign, kept on a zero result.
EG_DEV uint8_t eg_f32_to_e2m1_code(float x) {
    if (!(x == x)) return 7u;
    const uint8_t sign = (uint8_t)((__float_as_uint(x) >> 28) & 8u);
    const float a = fabsf(x);
    uint8_t mag;
    if (a > 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a > 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a > 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a > 0.25f) mag = 1u;
    else mag = 0u;
    return sign | mag;
}

// eg_tcgen05_swizzle_scale_offset computes the byte offset of scale block
// (row, kb) in the 32x128b swizzled layout for tcgen05.cp.cta_group::1.32x128b.warpx4.
EG_DEV size_t eg_tcgen05_swizzle_scale_offset(int row, int kb, int m_rows, int num_k_blocks) {
    const int full_m = (m_rows / 32) * 32;
    if (row >= full_m || (num_k_blocks & 3) != 0) {
        return (size_t)row * num_k_blocks + kb;
    }
    const int r_tile = row >> 5;
    const int r_rem = row & 31;
    const int k_tile = kb >> 2;
    const int k_rem = kb & 3;
    const int sub = r_rem >> 3;
    const int lane8 = r_rem & 7;
    const int atom_idx = r_tile * (num_k_blocks >> 2) + k_tile;
    return (size_t)atom_idx * 128 + lane8 * 16 + sub * 4 + k_rem;
}

#endif // EG_DYNQUANT_HELPERS
`

// CUDA returns the device kernel source (without [Prelude]).
func (k CUDALowerRMSNormDynQuantOpts) CUDA() (string, error) {
	loadElem := func(expr string) string {
		if k.In == clBF16 {
			return "eg_bf16_to_f32(" + expr + ")"
		}
		return expr
	}
	storeH := func(dst, val string) string {
		if k.In == clBF16 {
			return dst + " = eg_f32_to_bf16(" + val + ")"
		}
		return dst + " = " + val
	}

	var b strings.Builder
	b.WriteString(dynQuantDeviceHelpers)
	b.WriteString("\n")
	fmt.Fprintf(&b, "// %s: fused RMSNorm + dynamic NVFP4 activation quantizer (Cols=%d, In=%v, Residual=%v, ScaleLayout=%s).\n",
		k.Name, k.Cols, k.In, k.Residual, k.ScaleLayout)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
		k.Name, strings.Join(k.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int K = %d, K_BYTES = K / 2, K_BLOCKS = K / 16;\n", k.Cols)
	fmt.Fprintf(&b, "    constexpr float EPS = %s;\n", clFloatLiteral(k.Eps))
	b.WriteString(`    const int r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    __shared__ float eg_red[8];
    EG_DYNAMIC_SMEM(float, s_h);

    const size_t row_off = (size_t)r * K;
    float sum_sq = 0.0f;
    for (int c = tid; c < K; c += 256) {
`)
	fmt.Fprintf(&b, "        float h = %s;\n", loadElem("x[row_off + c]"))
	if k.Residual {
		fmt.Fprintf(&b, "        h += %s;\n", loadElem("residual[row_off + c]"))
		fmt.Fprintf(&b, "        %s;\n", storeH("h_out[row_off + c]", "h"))
		if k.In == clBF16 {
			b.WriteString("        h = eg_bf16_to_f32(eg_f32_to_bf16(h));\n")
		}
	}
	b.WriteString(`        s_h[c] = h;
        sum_sq += h * h;
    }
    sum_sq = eg_warp_sum(sum_sq);
    sum_sq = eg_block_combine<0>(sum_sq, eg_red);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / (float)K) + EPS);

    // Normalize in place in shared memory: y[c] = (h[c] / rms) * weight[c].
    for (int c = tid; c < K; c += 256) {
`)
	fmt.Fprintf(&b, "        const float w = %s;\n", loadElem("weight[c]"))
	b.WriteString(`        s_h[c] = (s_h[c] * inv_rms) * w;
    }
    __syncthreads();

    // Dynamic per-16-element NVFP4 quantization: each thread quantizes blocks b = tid, tid+256, ...
    for (int kb = tid; kb < K_BLOCKS; kb += 256) {
        const int base = kb * 16;
        float amax = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            amax = fmaxf(amax, fabsf(s_h[base + t]));
        }
        const uint8_t scale_u8 = eg_f32_to_ue4m3(amax * (1.0f / 6.0f));
        float s_rep = eg_e4m3_to_f32(scale_u8);
        if (!(s_rep > 0.0f)) s_rep = 1.0f / 512.0f;
        const float inv_s = 1.0f / s_rep;

        uint8_t* const dst_fp4 = out_fp4 + (size_t)r * K_BYTES + kb * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t q0 = eg_f32_to_e2m1_code(s_h[base + 2 * i] * inv_s);
            const uint8_t q1 = eg_f32_to_e2m1_code(s_h[base + 2 * i + 1] * inv_s);
            dst_fp4[i] = (uint8_t)(q0 | (q1 << 4));
        }
`)
	if k.ScaleLayout == clScaleLayoutTCGen05Swizzled {
		b.WriteString("        out_scales[eg_tcgen05_swizzle_scale_offset(r, kb, rows, K_BLOCKS)] = scale_u8;\n")
	} else {
		b.WriteString("        out_scales[(size_t)r * K_BLOCKS + kb] = scale_u8;\n")
	}
	b.WriteString("    }\n}\n")
	return b.String(), nil
}

// CUDA returns the device kernel source (without [Prelude]).
func (k CUDALowerSwiGLUDynQuantOpts) CUDA() (string, error) {
	loadElem := func(expr string) string {
		if k.In == clBF16 {
			return "eg_bf16_to_f32(" + expr + ")"
		}
		return expr
	}

	var b strings.Builder
	b.WriteString(dynQuantDeviceHelpers)
	b.WriteString("\n")
	fmt.Fprintf(&b, "// %s: fused SwiGLU + dynamic NVFP4 activation quantizer (Cols=%d, In=%v, ScaleLayout=%s).\n",
		k.Name, k.Cols, k.In, k.ScaleLayout)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
		k.Name, strings.Join(k.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int K = %d, K_BYTES = K / 2, K_BLOCKS = K / 16;\n", k.Cols)
	b.WriteString(`    const int r = blockIdx.x, tid = threadIdx.x;
    if (r >= rows) return;
    const size_t row_off = (size_t)r * K;

    for (int kb = tid; kb < K_BLOCKS; kb += 256) {
        const size_t base = row_off + (size_t)kb * 16;
        float y[16];
        float amax = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
`)
	fmt.Fprintf(&b, "            const float g = %s;\n", loadElem("gate[base + t]"))
	fmt.Fprintf(&b, "            const float u = %s;\n", loadElem("up[base + t]"))
	b.WriteString(`            const float v = eg_silu(g) * u;
            y[t] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        const uint8_t scale_u8 = eg_f32_to_ue4m3(amax * (1.0f / 6.0f));
        float s_rep = eg_e4m3_to_f32(scale_u8);
        if (!(s_rep > 0.0f)) s_rep = 1.0f / 512.0f;
        const float inv_s = 1.0f / s_rep;

        uint8_t* const dst_fp4 = out_fp4 + (size_t)r * K_BYTES + kb * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t q0 = eg_f32_to_e2m1_code(y[2 * i] * inv_s);
            const uint8_t q1 = eg_f32_to_e2m1_code(y[2 * i + 1] * inv_s);
            dst_fp4[i] = (uint8_t)(q0 | (q1 << 4));
        }
`)
	if k.ScaleLayout == clScaleLayoutTCGen05Swizzled {
		b.WriteString("        out_scales[eg_tcgen05_swizzle_scale_offset(r, kb, rows, K_BLOCKS)] = scale_u8;\n")
	} else {
		b.WriteString("        out_scales[(size_t)r * K_BLOCKS + kb] = scale_u8;\n")
	}
	b.WriteString("    }\n}\n")
	return b.String(), nil
}
