package tcgen05

import (
	"fmt"
	"strings"
)

// CUDALowerPTX94SIMDOpts configures [CUDALowerPTX94SIMDOpts.CUDA].
type CUDALowerPTX94SIMDOpts struct {
	Name     string
	NumQuads int
	Target   string
	Params   []string
}

const rubinPTX94QuadSIMDHelpers = `#ifndef EG_RUBIN_PTX94_QUAD_SIMD_HELPERS
#define EG_RUBIN_PTX94_QUAD_SIMD_HELPERS

EG_DEV float eg_rubin_simd_flush_subnormal_f32(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7f800000u) == 0u && (bits & 0x007fffffu) != 0u) {
        return 0.0f;
    }
    return x;
}

EG_DEV float eg_rubin_simd_e2m1_to_f32(uint32_t code) {
    static constexpr float grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = grid[code & 7u];
    return (code & 8u) ? -v : v;
}

EG_DEV uint8_t eg_rubin_simd_f32_to_e4m3_rn_satfinite(float f) {
    const uint32_t bits = __float_as_uint(f);
    const uint32_t a = bits & 0x7fffffffu;
    if (a > 0x7f800000u) return 0x7fu;
    const uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    if (a >= 0x43e00000u) return sign | 0x7eu;
    if (a < 0x3c800000u) {
        const float scaled = __uint_as_float(a) * 512.0f;
        int m = (int)floorf(scaled);
        const float frac = scaled - (float)m;
        if (frac > 0.5f || (frac == 0.5f && (m & 1) != 0)) {
            m++;
        }
        return sign | (uint8_t)m;
    }
    int e = (int)(a >> 23) - 127 + 7;
    uint32_t m = (a >> 20) & 7u;
    const uint32_t rem = a & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u) != 0u)) {
        if (++m == 8u) {
            m = 0u;
            ++e;
        }
    }
    if (e > 15 || (e == 15 && m == 7u)) return sign | 0x7eu;
    return sign | (uint8_t)(e << 3) | (uint8_t)m;
}

EG_DEV uint16_t eg_rubin_simd_f32_to_f16_ftz_rz(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint16_t s = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7e00u;
    if (a == 0x7f800000u) return s | 0x7c00u;
    if (a >= 0x47800000u) return s | 0x7bffu;
    if (a < 0x38800000u) return s;
    const uint32_t e = ((a >> 23) - 112u) << 10;
    const uint32_t m = (a >> 13) & 0x3ffu;
    return s | (uint16_t)(e | m);
}

EG_DEV float eg_rubin_simd_f16_to_f32(uint16_t h) {
    const uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        const float v = (float)m * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31u) {
        return __uint_as_float(s | (m ? 0x7fc00000u : 0x7f800000u));
    }
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}

// eg_rubin_fma_e4m3x4_e2m1p4x4 implements PTX ISA 9.4 (§9.7.6)
// fma.rn.satfinite.e4m3x4.e2m1p4x4.e4m3x4.e4m3x4 d, a, b, c;
EG_DEV uint32_t eg_rubin_fma_e4m3x4_e2m1p4x4(uint32_t a_e2m1p4x4, uint32_t b_e4m3x4, uint32_t c_e4m3x4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1070
    uint32_t d;
    asm("fma.rn.satfinite.e4m3x4.e2m1p4x4.e4m3x4.e4m3x4 %0, %1, %2, %3;"
        : "=r"(d) : "r"(a_e2m1p4x4), "r"(b_e4m3x4), "r"(c_e4m3x4));
    return d;
#else
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const float av = eg_rubin_simd_e2m1_to_f32((a_e2m1p4x4 >> (8 * i)) & 0x0fu);
        const float bv = eg_e4m3_to_f32((b_e4m3x4 >> (8 * i)) & 0xffu);
        const float cv = eg_e4m3_to_f32((c_e4m3x4 >> (8 * i)) & 0xffu);
        const uint8_t dv = eg_rubin_simd_f32_to_e4m3_rn_satfinite(av * bv + cv);
        out |= ((uint32_t)dv) << (8 * i);
    }
    return out;
#endif
}

// eg_rubin_add_e4m3x4_e2m1p4x4 implements PTX ISA 9.4 (§9.7.6)
// add.rn.satfinite.e4m3x4.e2m1p4x4.e4m3x4 d, a, b;
EG_DEV uint32_t eg_rubin_add_e4m3x4_e2m1p4x4(uint32_t a_e2m1p4x4, uint32_t b_e4m3x4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1070
    uint32_t d;
    asm("add.rn.satfinite.e4m3x4.e2m1p4x4.e4m3x4 %0, %1, %2;"
        : "=r"(d) : "r"(a_e2m1p4x4), "r"(b_e4m3x4));
    return d;
#else
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const float av = eg_rubin_simd_e2m1_to_f32((a_e2m1p4x4 >> (8 * i)) & 0x0fu);
        const float bv = eg_e4m3_to_f32((b_e4m3x4 >> (8 * i)) & 0xffu);
        const uint8_t dv = eg_rubin_simd_f32_to_e4m3_rn_satfinite(av + bv);
        out |= ((uint32_t)dv) << (8 * i);
    }
    return out;
#endif
}

// eg_rubin_mul_ftz_rz_f16x2_f32x2 implements PTX ISA 9.4 (§9.7.6)
// mul.ftz.rz.f16x2.f32x2.f32x2 d, a, b;
EG_DEV uint32_t eg_rubin_mul_ftz_rz_f16x2_f32x2(float a0, float a1, float b0, float b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1070
    uint32_t d;
    const uint64_t pa = ((uint64_t)__float_as_uint(a0)) | (((uint64_t)__float_as_uint(a1)) << 32);
    const uint64_t pb = ((uint64_t)__float_as_uint(b0)) | (((uint64_t)__float_as_uint(b1)) << 32);
    asm("mul.ftz.rz.f16x2.f32x2.f32x2 %0, %1, %2;" : "=r"(d) : "l"(pa), "l"(pb));
    return d;
#else
    const float p0 = eg_rubin_simd_flush_subnormal_f32(a0) * eg_rubin_simd_flush_subnormal_f32(b0);
    const float p1 = eg_rubin_simd_flush_subnormal_f32(a1) * eg_rubin_simd_flush_subnormal_f32(b1);
    const uint16_t h0 = eg_rubin_simd_f32_to_f16_ftz_rz(p0);
    const uint16_t h1 = eg_rubin_simd_f32_to_f16_ftz_rz(p1);
    return (uint32_t)h0 | (((uint32_t)h1) << 16);
#endif
}

#endif // EG_RUBIN_PTX94_QUAD_SIMD_HELPERS
`

// CUDA returns the Rubin (sm_107f) PTX ISA 9.4 quad-packed sub-byte SIMD
// epilogue device kernel source (without [Prelude]).
func (k CUDALowerPTX94SIMDOpts) CUDA() (string, error) {
	var b strings.Builder
	b.WriteString(rubinPTX94QuadSIMDHelpers)
	b.WriteString("\n")
	fmt.Fprintf(&b, "// %s: Rubin (%s) PTX ISA 9.4 quad-packed sub-byte SIMD epilogue (NumQuads=%d).\n",
		k.Name, k.Target, k.NumQuads)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(64) %s(\n    %s) {\n",
		k.Name, strings.Join(k.Params, ",\n    "))
	b.WriteString(`    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int q = tid; q < num_quads; q += stride) {
        const uint32_t a_q = a_e2m1x4[q];
        const uint32_t b_q = b_e4m3x4[q];
        const uint32_t c_q = c_e4m3x4[q];

        const uint32_t d_fma = eg_rubin_fma_e4m3x4_e2m1p4x4(a_q, b_q, c_q);
        const uint32_t d_add = eg_rubin_add_e4m3x4_e2m1p4x4(a_q, b_q);

        out_fma_e4m3x4[q] = d_fma;
        out_add_e4m3x4[q] = d_add;

        const float f0 = eg_e4m3_to_f32(d_fma & 0xffu);
        const float f1 = eg_e4m3_to_f32((d_fma >> 8) & 0xffu);
        const float f2 = eg_e4m3_to_f32((d_fma >> 16) & 0xffu);
        const float f3 = eg_e4m3_to_f32((d_fma >> 24) & 0xffu);

        const float g0 = eg_e4m3_to_f32(d_add & 0xffu);
        const float g1 = eg_e4m3_to_f32((d_add >> 8) & 0xffu);
        const float g2 = eg_e4m3_to_f32((d_add >> 16) & 0xffu);
        const float g3 = eg_e4m3_to_f32((d_add >> 24) & 0xffu);

        const uint32_t p01 = eg_rubin_mul_ftz_rz_f16x2_f32x2(f0, f1, g0, g1);
        const uint32_t p23 = eg_rubin_mul_ftz_rz_f16x2_f32x2(f2, f3, g2, g3);

        const int base = 4 * q;
        out_f32[base + 0] = eg_rubin_simd_f16_to_f32((uint16_t)(p01 & 0xffffu));
        out_f32[base + 1] = eg_rubin_simd_f16_to_f32((uint16_t)(p01 >> 16));
        out_f32[base + 2] = eg_rubin_simd_f16_to_f32((uint16_t)(p23 & 0xffffu));
        out_f32[base + 3] = eg_rubin_simd_f16_to_f32((uint16_t)(p23 >> 16));
    }
}
`)
	return b.String(), nil
}
