package tcgen05

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// SupportsCvtF16x2E2M1x2 reports whether target supports hardware
// cvt.rn.f16x2.e2m1x2 according to devicetable.
func SupportsCvtF16x2E2M1x2(target string) bool {
	return devicetable.Ask(target, "cvt_f16x2_e2m1x2").Or(devicetable.AssumeAbsent)
}

// BlackwellFP4HelpersForTarget returns the Blackwell FP4 helper block for
// target. When devicetable does not report hardware cvt.rn.f16x2.e2m1x2
// support for target, it emits the portable software widening path only.
func BlackwellFP4HelpersForTarget(target string) string {
	if SupportsCvtF16x2E2M1x2(target) {
		return BlackwellFP4Helpers
	}
	return strings.Replace(
		BlackwellFP4Helpers,
		"#elif defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH__ >= 1000))",
		"#elif 0 // cvt_f16x2_e2m1x2 absent in devicetable for target",
		1,
	)
}

// CUDALowerTileGEMMOpts configures [CUDALowerTileGEMMOpts.CUDA].
type CUDALowerTileGEMMOpts struct {
	Name                  string
	N, K                  int
	Weight                CUDALowerWeight
	Out                   CUDALowerDType
	Epilogue              string
	EpilogueCUDA          func(...string) (string, error)
	Extras                []CUDALowerOperand
	Grouped               bool
	GLU                   bool
	WGMMA                 bool
	Gather                bool
	SumSq                 bool
	Repacked              bool
	CompactScales         bool
	DequantWords          int
	Swizzle128B           bool
	GroupM                int
	StreamK               int
	WarpSpecialized       bool
	VectorActivationLoads bool
	BlackwellFP4          bool
	BM, BN                int
	Stages                int
	Params                []string
	Dequant1W, Dequant2W  string
}

const BlackwellFP4Helpers = `#ifndef EG_BLACKWELL_FP4_HELPERS
#define EG_BLACKWELL_FP4_HELPERS
// eg_e2m1x2_to_f16x2 widens the two E2M1 nibbles in the low byte of b to F16x2
// (cvt.rn.f16x2.e2m1x2 on sm_100a / sm_103a / sm_110a / sm_120a / sm_121a and sm_100f..sm_121f).
EG_DEV uint32_t eg_e2m1x2_to_f16x2(uint32_t b) {
#if defined(EG_HOST_EMU)
    return eg_emu_e2m1x2_to_f16x2(b);
#elif defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH__ >= 1000))
    uint32_t r;
    asm("{\n.reg .b8 q;\ncvt.u8.u32 q, %1;\ncvt.rn.f16x2.e2m1x2 %0, q;\n}" : "=r"(r) : "r"(b));
    return r;
#else
    uint32_t h[2];
    eg_e2m1x4_to_bf16x4(b & 0xffu, h);
    return eg_pack_f16x2(eg_bf16_to_f32(h[0]), eg_bf16_hi_to_f32(h[0]));
#endif
}

// eg_e2m1x4_to_f16x4 widens four E2M1 nibbles in bits 0..15 of q to two F16x2 words.
EG_DEV void eg_e2m1x4_to_f16x4(uint32_t q, uint32_t out[2]) {
    out[0] = eg_e2m1x2_to_f16x2(q & 0xffu);
    out[1] = eg_e2m1x2_to_f16x2((q >> 8) & 0xffu);
}

// eg_e2m1x8_to_bf16 widens eight E2M1 nibbles in q to four BF16x2 words, using
// hardware cvt.rn.f16x2.e2m1x2 on Blackwell (__CUDA_ARCH__ >= 1000).
EG_DEV void eg_e2m1x8_to_bf16(uint32_t q, uint32_t out[4]) {
#if defined(EG_HOST_EMU) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t f2 = eg_e2m1x2_to_f16x2((q >> (8 * i)) & 0xffu);
        const uint32_t lo = f2 & 0xffffu, hi = f2 >> 16;
        // E2M1 values in F16 have biased exponent 14..17 (or 0 for ±0), so
        // shifting the 10-bit F16 mantissa >>3 and adding (127-15)<<7 = 0x3800
        // converts non-zero F16 to BF16 in register without FP32 round-trip.
        const uint32_t blo = (lo & 0x7fffu) ? (((lo & 0x7fffu) >> 3) + 0x3800u) | (lo & 0x8000u) : (lo & 0x8000u);
        const uint32_t bhi = (hi & 0x7fffu) ? (((hi & 0x7fffu) >> 3) + 0x3800u) | (hi & 0x8000u) : (hi & 0x8000u);
        out[i] = blo | (bhi << 16);
    }
#else
    eg_e2m1x4_to_bf16x4(q & 0xffffu, out);
    eg_e2m1x4_to_bf16x4(q >> 16, out + 2);
#endif
}

// eg_dequant_nvfp4 widens four E2M1 nibbles in bits 0..15 of q with
// cvt.rn.f16x2.e2m1x2 and multiplies by block scale byte s_e4m3 into two BF16x2 words.
EG_DEV void eg_dequant_nvfp4(uint32_t q, uint32_t s_e4m3, uint32_t out[2]) {
    uint32_t h[4];
    eg_e2m1x8_to_bf16(q & 0xffffu, h);
    const float sf = eg_e4m3_to_f32(s_e4m3);
    out[0] = eg_pack_bf16x2(eg_bf16_to_f32(h[0]) * sf, eg_bf16_hi_to_f32(h[0]) * sf);
    out[1] = eg_pack_bf16x2(eg_bf16_to_f32(h[1]) * sf, eg_bf16_hi_to_f32(h[1]) * sf);
}

#endif // EG_BLACKWELL_FP4_HELPERS
`

// CUDA returns the kernel source (without [Prelude]):
//
//	__global__ void Name(int m_total, x, [rows,] w..., [offsets,] extras..., out)
//
// launched with [TileGEMM.SharedBytes] of dynamic shared memory.
func (g CUDALowerTileGEMMOpts) CUDA() (string, error) {
	if g.WarpSpecialized {
		return g.cudaWarpSpecialized()
	}
	if g.WGMMA {
		return g.cudaWGMMA()
	}
	bx := "blockIdx.x"
	if g.GroupM > 1 || g.StreamK > 0 {
		bx = "tile_n"
	}
	var b strings.Builder
	if g.BlackwellFP4 {
		b.WriteString(BlackwellFP4Helpers)
	}
	fmt.Fprintf(&b, "// %s: out = %s over x[M, %d] · W[%d, %d]ᵀ (%v), %dx%d tiles, %d stages.\n",
		g.Name, g.Epilogue, g.K, g.N, g.K, g.Weight, g.BM, g.BN, g.Stages)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n", g.Name, strings.Join(g.Params, ",\n    "))
	ld := 72
	if g.Swizzle128B {
		ld = 64
	}
	fmt.Fprintf(&b, "    constexpr int N = %d, K = %d, BM = %d, BN = %d, BK = 64, STAGES = %d, LD = %d;\n", g.N, g.K, g.BM, g.BN, g.Stages, ld)
	// chunk(r, c) is the offset in a shared-memory row r of its 16-byte chunk c.
	chunk := func(r, c string) string {
		if g.Swizzle128B {
			return fmt.Sprintf("((%s) ^ ((%s) & 7)) * 8", c, r)
		}
		return fmt.Sprintf("(%s) * 8", c)
	}
	if g.GLU {
		b.WriteString("    constexpr int NOUT = N / 2;\n")
	} else {
		b.WriteString("    constexpr int NOUT = N;\n")
	}
	b.WriteString(`    constexpr int WM = BM / 2, WN = BN / 4, MT = WM / 16, NT = WN / 8, KT = K / BK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / 4, wn = warp % 4;
`)
	if g.Grouped {
		b.WriteString("    const int e = blockIdx.z, row0 = offsets[e], row1 = offsets[e + 1];\n")
	} else {
		b.WriteString("    const int e = 0, row0 = 0, row1 = m_total;\n")
	}
	tileSetup(&b, g.GroupM, g.StreamK)
	b.WriteString("    EG_DYNAMIC_SMEM(uint16_t, sa); // [STAGES][BM][LD], then the W ring\n")
	if g.GLU {
		fmt.Fprintf(&b, `    // Tile row j: warp column j / WN holds WN/2 gate rows, then the matching up rows.
    auto wrow = [&](int j) {
        const int o = j %% WN, c = %s * (BN / 2) + (j / WN) * (WN / 2) + o %% (WN / 2);
        return o < WN / 2 ? c : NOUT + c;
    };
`, bx)
	} else {
		b.WriteString("    auto wrow = [&](int j) { return bn0 + j; };\n")
	}
	if g.Weight == clWeightNVFP4 {
		b.WriteString(`    uint8_t* const sbq = reinterpret_cast<uint8_t*>(sa + STAGES * BM * LD); // [STAGES][BN][48]
    uint8_t* const sbs = sbq + STAGES * BN * 48;                                 // [STAGES][BN][4]
    const uint8_t* const we = w + (size_t)e * N * (K / 2);
    const uint8_t* const se = w_sf + (size_t)e * N * (K / 16);
    const float gs = w_gs[e];
`)
	} else {
		b.WriteString(`    uint16_t* const sb = sa + STAGES * BM * LD; // [STAGES][BN][LD]
    const uint16_t* const we = w + (size_t)e * N * K;
`)
	}
	xrow := "min(bm0 + r, row1 - 1)"
	if g.Gather {
		// Read the gathered row indices once, before the first copy, so
		// the loop's copies wait on no global load.
		xrow = "srow[r]"
		b.WriteString(`    __shared__ int srow[BM];
    for (int r = tid; r < BM; r += 256) srow[r] = rows[min(bm0 + r, row1 - 1)];
    __syncthreads();
`)
	}
	if g.Swizzle128B {
		fmt.Fprintf(&b, `    auto load = [&](int st, int kt) {
        for (int c = tid; c < BM * 8; c += 256) {
            const int r = c / 8, ch = c %% 8;
            eg_cp_async16(&sa[(st * BM + r) * LD + %s], x + (size_t)%s * K + kt * BK + ch * 8);
        }
`, chunk("r", "ch"), xrow)
	} else {
		fmt.Fprintf(&b, `    auto load = [&](int st, int kt) {
        for (int c = tid; c < BM * 8; c += 256) {
            const int r = c / 8, ch = c %% 8;
            eg_cp_async16(&sa[(st * BM + r) * LD + ch * 8], x + (size_t)%s * K + kt * BK + ch * 8);
        }
`, xrow)
	}
	if g.Weight == clWeightNVFP4 {
		b.WriteString(`        for (int c = tid; c < BN * 2; c += 256) {
            const int r = c / 2, ch = c % 2;
            eg_cp_async16(&sbq[(st * BN + r) * 48 + ch * 16], we + (size_t)wrow(r) * (K / 2) + kt * 32 + ch * 16);
        }
        for (int r = tid; r < BN; r += 256) eg_cp_async4(&sbs[(st * BN + r) * 4], se + (size_t)wrow(r) * (K / 16) + kt * 4);
`)
	} else if g.Swizzle128B {
		fmt.Fprintf(&b, `        for (int c = tid; c < BN * 8; c += 256) {
            const int r = c / 8, ch = c %% 8;
            eg_cp_async16(&sb[(st * BN + r) * LD + %s], we + (size_t)wrow(r) * K + kt * BK + ch * 8);
        }
`, chunk("r", "ch"))
	} else {
		b.WriteString(`        for (int c = tid; c < BN * 8; c += 256) {
            const int r = c / 8, ch = c % 8;
            eg_cp_async16(&sb[(st * BN + r) * LD + ch * 8], we + (size_t)wrow(r) * K + kt * BK + ch * 8);
        }
`)
	}
	b.WriteString(`    };
    float acc[MT][NT][4] = {};
`)
	if g.StreamK > 0 {
		b.WriteString(`    const int sk_kt = sk_k1 - sk_k0;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < sk_kt) load(s, sk_k0 + s);
        eg_cp_async_commit();
    }
    for (int kt = sk_k0; kt < sk_k1; ++kt) {
        const int step = kt - sk_k0;
        eg_cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < sk_k1) load((step + STAGES - 1) % STAGES, kt + STAGES - 1);
        eg_cp_async_commit();
        const int st = step % STAGES;
`)
	} else {
		b.WriteString(`#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        eg_cp_async_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        eg_cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < KT) load((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        eg_cp_async_commit();
        const int st = kt % STAGES;
`)
	}
	if g.Swizzle128B {
		fmt.Fprintf(&b, `#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t af[MT][4], bf[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ar = wm * WM + mt * 16 + lane %% 16;
                eg_ldmatrix_x4(af[mt], &sa[(st * BM + ar) * LD + %s]);
            }
`, chunk("ar", "ks * 2 + lane / 16"))
	} else {
		b.WriteString(`#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t af[MT][4], bf[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                eg_ldmatrix_x4(af[mt], &sa[(st * BM + wm * WM + mt * 16 + lane % 16) * LD + ks * 16 + (lane / 16) * 8]);
`)
	}
	if g.Weight == clWeightNVFP4 {
		if g.BlackwellFP4 {
			b.WriteString(`#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                // b0 holds k = 2t, 2t+1 (byte t of the k16 step), b1 k + 8 (byte t + 4).
                // sfb packs the 4 E4M3 block-16 scales for the k=64 slice in bytes 0..3.
                const int r = st * BN + wn * WN + nt * 8 + lane / 4;
                const uint8_t* const qb = &sbq[r * 48 + ks * 8 + lane % 4];
                const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&sbs[r * 4]);
                const uint32_t s_e4m3 = (sfb >> (8 * ks)) & 0xffu;
                eg_dequant_nvfp4(qb[0] | (uint32_t)qb[4] << 8, s_e4m3, bf[nt]);
            }
`)
		} else {
			b.WriteString(`#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                // b0 holds k = 2t, 2t+1 (byte t of the k16 step), b1 k + 8 (byte t + 4).
                const int r = st * BN + wn * WN + nt * 8 + lane / 4;
                const uint8_t* const qb = &sbq[r * 48 + ks * 8 + lane % 4];
                uint32_t h[2];
                eg_e2m1x4_to_bf16x4(qb[0] | (uint32_t)qb[4] << 8, h);
                const float sf = eg_e4m3_to_f32(sbs[r * 4 + ks]);
                bf[nt][0] = eg_pack_bf16x2(eg_bf16_to_f32(h[0]) * sf, eg_bf16_hi_to_f32(h[0]) * sf);
                bf[nt][1] = eg_pack_bf16x2(eg_bf16_to_f32(h[1]) * sf, eg_bf16_hi_to_f32(h[1]) * sf);
            }
`)
		}
	} else if g.Swizzle128B {
		fmt.Fprintf(&b, `#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint32_t t4[4];
                const int br = wn * WN + np * 16 + lane %% 8 + 8 * (lane / 16);
                eg_ldmatrix_x4(t4, &sb[(st * BN + br) * LD + %s]);
                bf[2 * np][0] = t4[0]; bf[2 * np][1] = t4[1];
                bf[2 * np + 1][0] = t4[2]; bf[2 * np + 1][1] = t4[3];
            }
`, chunk("br", "ks * 2 + (lane / 8) % 2"))
	} else {
		b.WriteString(`#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint32_t t4[4];
                eg_ldmatrix_x4(t4, &sb[(st * BN + wn * WN + np * 16 + lane % 8 + 8 * (lane / 16)) * LD + ks * 16 + 8 * ((lane / 8) % 2)]);
                bf[2 * np][0] = t4[0]; bf[2 * np][1] = t4[1];
                bf[2 * np + 1][0] = t4[2]; bf[2 * np + 1][1] = t4[3];
            }
`)
	}
	b.WriteString(`#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) eg_mma_bf16(acc[mt][nt], af[mt], bf[nt], acc[mt][nt]);
        }
    }
    eg_cp_async_wait<0>();
`)
	if g.StreamK > 0 {
		b.WriteString(`    if (is_partial) {
        float* const sk_part = ws + (size_t)(2 * (int)blockIdx.x + (sk_k0 == 0 ? 1 : 0)) * (BM * BN);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sk_part[((mt * NT + nt) * 4 + i) * 256 + tid] = acc[mt][nt][i];
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int ta = tile_idx * KT, tb = ta + KT;
            int cta_lo = (int)(((int64_t)ta * STREAM_K) / total_iters);
            while (cta_lo + 1 < STREAM_K && (int)(((int64_t)(cta_lo + 1) * total_iters) / STREAM_K) <= ta) ++cta_lo;
            int cta_hi = cta_lo;
            while (cta_hi + 1 < STREAM_K && (int)(((int64_t)(cta_hi + 1) * total_iters) / STREAM_K) < tb) ++cta_hi;
            const int old = atomicAdd(&counters[cta_lo], sk_k1 - sk_k0);
            sk_ctrl[1] = (old + (sk_k1 - sk_k0) == KT) ? 1 : 0;
            sk_ctrl[2] = cta_lo;
            sk_ctrl[3] = cta_hi;
        }
        __syncthreads();
        if (!sk_ctrl[1]) continue;
        __threadfence();
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[mt][nt][i] = 0.0f;
        for (int c = sk_ctrl[2]; c <= sk_ctrl[3]; ++c) {
            const int c0 = (int)(((int64_t)c * total_iters) / STREAM_K);
            const int c1 = (int)(((int64_t)(c + 1) * total_iters) / STREAM_K);
            if (c0 >= c1) continue;
            const float* const c_part = ws + (size_t)(2 * c + (c0 <= tile_idx * KT ? 1 : 0)) * (BM * BN);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        acc[mt][nt][i] += eg_ld_cg(&c_part[((mt * NT + nt) * 4 + i) * 256 + tid]);
        }
        __syncthreads();
        if (tid == 0) counters[sk_ctrl[2]] = 0;
    }
`)
	}
	nts, col := "NT", "bn0 + wn * WN"
	if g.GLU {
		nts, col = "NT / 2", bx+" * (BN / 2) + wn * (WN / 2)"
	}
	if g.SumSq {
		b.WriteString("    float sq[MT][2] = {};\n")
	}
	fmt.Fprintf(&b, `#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < %s; ++nt) {
            float yv[2]; // a row's two adjacent columns, stored together
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = bm0 + wm * WM + mt * 16 + lane / 4 + 8 * (i / 2);
                const int n = %s + nt * 8 + 2 * (lane %% 4) + (i & 1);
                if (m >= row1) continue;
`, nts, col)
	scale := ""
	if g.Weight == clWeightNVFP4 {
		scale = " * gs"
	}
	fmt.Fprintf(&b, "                const float v = acc[mt][nt][i]%s;\n", scale)
	args := []string{"v"}
	if g.GLU {
		fmt.Fprintf(&b, "                const float u = acc[mt][nt + NT / 2][i]%s;\n", scale)
		args = append(args, "u")
	}
	for _, e := range g.Extras {
		args = append(args, e.load("m", "n", "NOUT"))
	}
	expr, err := g.EpilogueCUDA(args...)
	if err != nil {
		return "", err
	}
	fmt.Fprintf(&b, "                const float y = %s;\n", expr)
	b.WriteString("                yv[i & 1] = y;\n")
	b.WriteString("                if (i & 1) eg_store<2>(out + (size_t)m * NOUT + n - 1, yv);\n")
	if g.SumSq {
		b.WriteString("                sq[mt][i / 2] += y * y;\n")
	}
	b.WriteString("            }\n        }\n")
	if g.SumSq {
		bno := "BN"
		if g.GLU {
			bno = "BN / 2"
		}
		fmt.Fprintf(&b, `    // Row sums of squares: lanes of a row, then the warps of each 32-column
    // group in column order.
    constexpr int E = (%s) / 32, WPE = 4 / E;
    __shared__ float red_ss[4][BM];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float s = sq[mt][h];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            if (lane %% 4 == 0) red_ss[wn][wm * WM + mt * 16 + lane / 4 + 8 * h] = s;
        }
    __syncthreads();
    for (int c = tid; c < BM * E; c += 256) {
        const int r = c / E, j = c %% E;
        if (bm0 + r >= row1) continue;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < WPE; ++k) s += red_ss[j * WPE + k][r];
        ss[(size_t)(bm0 + r) * (NOUT / 32) + %s * E + j] = s;
    }
`, bno, bx)
	}
	if g.StreamK > 0 {
		b.WriteString("    }\n")
	}
	b.WriteString("}\n")
	return b.String(), nil
}

// tileSetup emits the CTA coordinate setup, or the persistent Stream-K outer
// loop and uniform shared-memory broadcast when streamK > 0.
func tileSetup(b *strings.Builder, groupM, streamK int) {
	if streamK <= 0 {
		tileCoord(b, groupM)
		b.WriteString("    if (bm0 >= row1) return;\n")
		return
	}
	fmt.Fprintf(b, `    constexpr int STREAM_K = %d, NUM_N = N / BN;
    const int num_m = (row1 - row0 + BM - 1) / BM;
    const int total_tiles = num_m * NUM_N;
    const int total_iters = total_tiles * KT;
    int* const counters = reinterpret_cast<int*>(ws + (size_t)(2 * STREAM_K) * BM * BN);
    __shared__ int sk_ctrl[4];
    for (int sk_base = (int)(((int64_t)blockIdx.x * total_iters) / STREAM_K),
             sk_end = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / STREAM_K);
         ; ) {
        __syncthreads();
        if (tid == 0) {
            if (sk_base >= sk_end) {
                sk_ctrl[0] = -1;
                sk_ctrl[1] = 0;
                sk_ctrl[2] = 0;
                sk_ctrl[3] = 0;
            } else {
                const int tile_idx = sk_base / KT;
                const int k_begin = sk_base - tile_idx * KT;
                const int k_end = min(sk_end, (tile_idx + 1) * KT) - tile_idx * KT;
                sk_ctrl[0] = tile_idx;
                sk_ctrl[1] = k_begin;
                sk_ctrl[2] = k_end;
                sk_ctrl[3] = (k_begin > 0 || k_end < KT) ? 1 : 0;
            }
        }
        __syncthreads();
        const int tile_idx = sk_ctrl[0];
        if (tile_idx < 0) break;
        const int sk_k0 = sk_ctrl[1], sk_k1 = sk_ctrl[2], is_partial = sk_ctrl[3];
        sk_base = tile_idx * KT + sk_k1;
`, streamK)
	if groupM <= 1 {
		b.WriteString(`        const int tile_m = tile_idx / NUM_N, tile_n = tile_idx % NUM_N;
        const int bm0 = row0 + tile_m * BM, bn0 = tile_n * BN;
`)
	} else {
		fmt.Fprintf(b, `        constexpr int GROUP_M = %d;
        const int in_group = GROUP_M * NUM_N;
        const int first_m = (tile_idx / in_group) * GROUP_M;
        const int gsz = min(num_m - first_m, GROUP_M);
        const int tile_m = first_m + (tile_idx %% in_group) %% gsz;
        const int tile_n = (tile_idx %% in_group) / gsz;
        const int bm0 = row0 + tile_m * BM, bn0 = tile_n * BN;
`, groupM)
	}
}

// tileCoord emits the CTA (tile_m, tile_n) and (bm0, bn0) coordinate setup.
// When groupM <= 1, it emits the direct blockIdx.y / blockIdx.x mapping.
// When groupM > 1, it decomposes linear pid = blockIdx.y * gridDim.x + blockIdx.x
// into GroupM-row M-bands so concurrently scheduled blocks share A and B tiles in L2.
func tileCoord(b *strings.Builder, groupM int) {
	if groupM <= 1 {
		b.WriteString("    const int bm0 = row0 + blockIdx.y * BM, bn0 = blockIdx.x * BN;\n")
		return
	}
	fmt.Fprintf(b, `    constexpr int GROUP_M = %d, NUM_N = N / BN;
    const int num_m = (row1 - row0 + BM - 1) / BM;
    const int pid = blockIdx.y * gridDim.x + blockIdx.x;
    if (pid >= num_m * NUM_N) return;
    const int in_group = GROUP_M * NUM_N;
    const int first_m = (pid / in_group) * GROUP_M;
    const int gsz = min(num_m - first_m, GROUP_M);
    const int tile_m = first_m + (pid %% in_group) %% gsz;
    const int tile_n = (pid %% in_group) / gsz;
    const int bm0 = row0 + tile_m * BM, bn0 = tile_n * BN;
`, groupM)
}
