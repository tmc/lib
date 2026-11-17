package tcgen05

import (
	"fmt"
	"strings"
)

// CUDALowerRubinUE5M3Opts configures [CUDALowerRubinUE5M3Opts.CUDA].
type CUDALowerRubinUE5M3Opts struct {
	Name       string
	Rows, Cols int
	Eps        float32
	UsePZO     bool
	Target     string
	Params     []string
}

// CUDALowerRubinF32x2NormOpts configures [CUDALowerRubinF32x2NormOpts.CUDA].
type CUDALowerRubinF32x2NormOpts struct {
	Name       string
	Rows, Cols int
	Eps        float32
	Target     string
	Params     []string
}

const rubinPTX94Prelude = `#ifndef EG_RUBIN_PTX94_PRELUDE
#define EG_RUBIN_PTX94_PRELUDE

EG_DEV float eg_rubin_flush_subnormal_f32(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7f800000u) == 0u && (bits & 0x007fffffu) != 0u) {
        return 0.0f;
    }
    return x;
}

EG_DEV uint8_t eg_rubin_to_ue8m0(float s) {
    const uint32_t bits = __float_as_uint(s);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0xffu;
    if ((bits & 0x80000000u) != 0u || bits == 0u) return 0x00u;
    if (s <= __uint_as_float(0x00400000u)) return 0x00u;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp == 0u) return 0x00u;
    if (exp >= 0xffu) return 0xfeu;
    uint32_t e = exp + (mant != 0u ? 1u : 0u);
    if (e > 254u) e = 254u;
    return (uint8_t)e;
}

EG_DEV float eg_rubin_from_ue8m0(uint8_t code) {
    if (code == 0xffu) return __uint_as_float(0x7fc00000u);
    if (code == 0x00u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)code << 23);
}

EG_DEV uint8_t eg_rubin_f32_to_ue5m3(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0xf7u;
    if ((bits & 0x80000000u) != 0u || bits == 0u) return 0x00u;
    if (bits >= 0x47700000u) return 0xf7u;
    if (bits < 0x38800000u) {
        const float scaled = v * 131072.0f;
        int m = (int)floorf(scaled);
        const float frac = scaled - (float)m;
        if (frac > 0.5f || (frac == 0.5f && (m & 1) != 0)) {
            m++;
        }
        return (uint8_t)m;
    }
    int e = (int)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t m = (bits >> 20) & 0x7u;
    const uint32_t rem = bits & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u) == 1u)) {
        m++;
        if (m == 8u) {
            m = 0u;
            e++;
        }
    }
    if (e > 30) return 0xf7u;
    return (uint8_t)((e << 3) | (int)m);
}

EG_DEV float eg_rubin_ue5m3_to_f32(uint8_t b) {
    const uint32_t e = (b >> 3) & 0x1fu;
    const uint32_t m = b & 0x7u;
    if (e == 31u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return (float)m * (1.0f / 131072.0f);
    return __uint_as_float(((e + 112u) << 23) | (m << 20));
}

// eg_rubin_cvt_pzo_e2m1x2_f32 converts (a, b) to packed e2m1x2 with PTX ISA 9.4
// .pzo (Positive-Zero-Only) canonicalization.
EG_DEV uint8_t eg_rubin_cvt_pzo_e2m1x2_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    uint16_t d16;
    asm("{\n\t"
        ".reg .b8 d8;\n\t"
        "cvt.rn.satfinite.pzo.e2m1x2.f32 d8, %1, %2;\n\t"
        "cvt.u16.u8 %0, d8;\n\t"
        "}" : "=h"(d16) : "f"(a), "f"(b));
    return (uint8_t)(d16 & 0xffu);
#else
    auto enc = [](float x) -> uint8_t {
        uint8_t sign = 0u;
        if (__float_as_uint(x) & 0x80000000u) {
            sign = 8u;
            x = -x;
        }
        uint8_t mag = 0u;
        if (x > 5.0f) mag = 7u;
        else if (x > 3.5f) mag = 6u;
        else if (x > 2.5f) mag = 5u;
        else if (x > 1.75f) mag = 4u;
        else if (x > 1.25f) mag = 3u;
        else if (x > 0.75f) mag = 2u;
        else if (x > 0.25f) mag = 1u;
        uint8_t code = sign | mag;
        return (code == 8u) ? 0u : code;
    };
    const uint8_t lo = enc(b);
    const uint8_t hi = enc(a);
    return (uint8_t)(lo | (hi << 4));
#endif
}

// eg_rubin_cvt_scaled_n1_ue8m0_ue5m3x2_f32 implements PTX ISA 9.4
// cvt.rn.satfinite.scaled::n1::ue8m0.ue5m3x2.f32 d, a, b, scale-factor;
// converting b into d[7:0] and a into d[15:8].
EG_DEV uint16_t eg_rubin_cvt_scaled_n1_ue8m0_ue5m3x2_f32(float a, float b, uint8_t ue8m0_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    uint16_t d;
    const uint16_t sf = (uint16_t)ue8m0_scale;
    asm("{\n\t"
        ".reg .b8 s8;\n\t"
        "cvt.u8.u16 s8, %3;\n\t"
        "cvt.rn.satfinite.scaled::n1::ue8m0.ue5m3x2.f32 %0, %1, %2, s8;\n\t"
        "}" : "=h"(d) : "f"(a), "f"(b), "h"(sf));
    return d;
#else
    const float af = eg_rubin_flush_subnormal_f32(a);
    const float bf = eg_rubin_flush_subnormal_f32(b);
    const float scale = eg_rubin_from_ue8m0(ue8m0_scale);
    const uint8_t lo = eg_rubin_f32_to_ue5m3(bf / scale);
    const uint8_t hi = eg_rubin_f32_to_ue5m3(af / scale);
    return (uint16_t)lo | ((uint16_t)hi << 8);
#endif
}

// eg_rubin_cvt_scaled_n2_ue8m0_bf16x2_ue5m3x2 implements PTX ISA 9.4
// cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2 d, a, scale-factor;
EG_DEV uint32_t eg_rubin_cvt_scaled_n2_ue8m0_bf16x2_ue5m3x2(uint16_t packed_ue5m3x2, uint16_t ue8m0_pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    uint32_t d;
    asm("cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2 %0, %1, %2;"
        : "=r"(d) : "h"(packed_ue5m3x2), "h"(ue8m0_pair));
    return d;
#else
    const float v_lo = eg_rubin_ue5m3_to_f32((uint8_t)(packed_ue5m3x2 & 0xffu)) *
                       eg_rubin_from_ue8m0((uint8_t)(ue8m0_pair & 0xffu));
    const float v_hi = eg_rubin_ue5m3_to_f32((uint8_t)(packed_ue5m3x2 >> 8)) *
                       eg_rubin_from_ue8m0((uint8_t)(ue8m0_pair >> 8));
    return eg_pack_bf16x2(v_lo, v_hi);
#endif
}

// eg_rubin_add_rn_f32x2 implements PTX ISA 9.4 64-bit packed SIMD add.rn.f32x2.
EG_DEV float2 eg_rubin_add_rn_f32x2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    uint64_t da;
    const uint64_t pa = ((uint64_t)__float_as_uint(a.x)) | (((uint64_t)__float_as_uint(a.y)) << 32);
    const uint64_t pb = ((uint64_t)__float_as_uint(b.x)) | (((uint64_t)__float_as_uint(b.y)) << 32);
    asm("add.rn.f32x2 %0, %1, %2;" : "=l"(da) : "l"(pa), "l"(pb));
    return float2{__uint_as_float((uint32_t)(da & 0xffffffffu)), __uint_as_float((uint32_t)(da >> 32))};
#else
    return float2{a.x + b.x, a.y + b.y};
#endif
}

// eg_rubin_fma_rn_f32x2 implements PTX ISA 9.4 64-bit packed SIMD fma.rn.f32x2.
EG_DEV float2 eg_rubin_fma_rn_f32x2(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    uint64_t da;
    const uint64_t pa = ((uint64_t)__float_as_uint(a.x)) | (((uint64_t)__float_as_uint(a.y)) << 32);
    const uint64_t pb = ((uint64_t)__float_as_uint(b.x)) | (((uint64_t)__float_as_uint(b.y)) << 32);
    const uint64_t pc = ((uint64_t)__float_as_uint(c.x)) | (((uint64_t)__float_as_uint(c.y)) << 32);
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(da) : "l"(pa), "l"(pb), "l"(pc));
    return float2{__uint_as_float((uint32_t)(da & 0xffffffffu)), __uint_as_float((uint32_t)(da >> 32))};
#else
    return float2{a.x * b.x + c.x, a.y * b.y + c.y};
#endif
}

#endif // EG_RUBIN_PTX94_PRELUDE
`

// CUDA returns the Rubin (sm_107f) PTX ISA 9.4 device kernel source (without [Prelude]).
func (k CUDALowerRubinUE5M3Opts) CUDA() (string, error) {
	var b strings.Builder
	b.WriteString(rubinPTX94Prelude)
	b.WriteString("\n")
	fmt.Fprintf(&b, "// %s: Rubin (%s) PTX ISA 9.4 RMSNorm + UE5M3 block-scaled quantizer (Rows=%d, Cols=%d, UsePZO=%v).\n",
		k.Name, k.Target, k.Rows, k.Cols, k.UsePZO)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(32) %s(\n    %s) {\n",
		k.Name, strings.Join(k.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int ROWS = %d, COLS = %d, BLOCKS = COLS / 32;\n", k.Rows, k.Cols)
	fmt.Fprintf(&b, "    constexpr float EPS = %s;\n", clFloatLiteral(k.Eps))
	b.WriteString(`    const int r = blockIdx.x, lane = threadIdx.x;
    if (r >= ROWS) return;
    __shared__ float s_norm[COLS];

    const size_t row_off = (size_t)r * COLS;
    float sum_sq = 0.0f;
    for (int c = lane; c < COLS; c += 32) {
        const float xv = x[row_off + c];
        sum_sq += xv * xv;
    }
    sum_sq = eg_warp_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / (float)COLS) + EPS);

    for (int c = lane; c < COLS; c += 32) {
        s_norm[c] = (x[row_off + c] * inv_rms) * w[c];
    }
    __syncwarp();

    for (int kb = 0; kb < BLOCKS; ++kb) {
        const int base = kb * 32;
        const float v = s_norm[base + lane];
        const float amax = eg_warp_max(fabsf(v));
        const uint8_t scale_u8 = eg_rubin_to_ue8m0(amax * (1.0f / 61440.0f));
        if (lane == 0) {
            out_scales[(size_t)r * BLOCKS + kb] = scale_u8;
        }
        if (lane < 16) {
            float y0 = s_norm[base + 2 * lane];
            float y1 = s_norm[base + 2 * lane + 1];
`)
	if k.UsePZO {
		b.WriteString(`            const uint8_t pzo_probe = eg_rubin_cvt_pzo_e2m1x2_f32(y1, y0);
            (void)pzo_probe;
            if (y0 == 0.0f) y0 = 0.0f;
            if (y1 == 0.0f) y1 = 0.0f;
`)
	}
	b.WriteString(`            const uint16_t q_pair = eg_rubin_cvt_scaled_n1_ue8m0_ue5m3x2_f32(y1, y0, scale_u8);
            out_ue5m3[row_off + base + 2 * lane] = (uint8_t)(q_pair & 0xffu);
            out_ue5m3[row_off + base + 2 * lane + 1] = (uint8_t)(q_pair >> 8);
            const uint16_t scale_pair = (uint16_t)scale_u8 | ((uint16_t)scale_u8 << 8);
            const uint32_t dq_bf16x2 = eg_rubin_cvt_scaled_n2_ue8m0_bf16x2_ue5m3x2(q_pair, scale_pair);
            out_dequant[row_off + base + 2 * lane] = eg_bf16_to_f32(dq_bf16x2);
            out_dequant[row_off + base + 2 * lane + 1] = eg_bf16_hi_to_f32(dq_bf16x2);
        }
    }
}
`)
	return b.String(), nil
}

// CUDA returns the Rubin (sm_107f) PTX ISA 9.4 device kernel source (without [Prelude]).
func (k CUDALowerRubinF32x2NormOpts) CUDA() (string, error) {
	var b strings.Builder
	b.WriteString(rubinPTX94Prelude)
	b.WriteString("\n")
	fmt.Fprintf(&b, "// %s: Rubin (%s) PTX ISA 9.4 packed f32x2 residual RMSNorm (Rows=%d, Cols=%d).\n",
		k.Name, k.Target, k.Rows, k.Cols)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(32) %s(\n    %s) {\n",
		k.Name, strings.Join(k.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int ROWS = %d, COLS = %d, PAIRS = COLS / 2;\n", k.Rows, k.Cols)
	fmt.Fprintf(&b, "    constexpr float EPS = %s;\n", clFloatLiteral(k.Eps))
	b.WriteString(`    const int r = blockIdx.x, lane = threadIdx.x;
    if (r >= ROWS) return;
    __shared__ float s_r[COLS];

    const size_t row_off = (size_t)r * COLS;
    float2 sq_acc = float2{0.0f, 0.0f};
    for (int p = lane; p < PAIRS; p += 32) {
        const int c = 2 * p;
        const float2 xv = float2{x[row_off + c], x[row_off + c + 1]};
        const float2 rv = float2{residual[row_off + c], residual[row_off + c + 1]};
        const float2 h = eg_rubin_add_rn_f32x2(xv, rv);
        s_r[c] = h.x;
        s_r[c + 1] = h.y;
        r_out[row_off + c] = h.x;
        r_out[row_off + c + 1] = h.y;
        sq_acc = eg_rubin_fma_rn_f32x2(h, h, sq_acc);
    }
    const float sum_sq = eg_warp_sum(sq_acc.x + sq_acc.y);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / (float)COLS) + EPS);
    const float2 inv_rms2 = float2{inv_rms, inv_rms};
    const float2 zero2 = float2{0.0f, 0.0f};

    for (int p = lane; p < PAIRS; p += 32) {
        const int c = 2 * p;
        const float2 h = float2{s_r[c], s_r[c + 1]};
        const float2 wv = float2{weight[c], weight[c + 1]};
        const float2 h_norm = eg_rubin_fma_rn_f32x2(h, inv_rms2, zero2);
        const float2 yv = eg_rubin_fma_rn_f32x2(h_norm, wv, zero2);
        y_out[row_off + c] = yv.x;
        y_out[row_off + c + 1] = yv.y;
    }
}
`)
	return b.String(), nil
}
