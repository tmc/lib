// umma.h: host emulation of Blackwell (sm_100a, sm_103a) tcgen05 matrix
// multiplies as the hardware sees them: through 64-bit shared-memory matrix
// descriptors and 32-bit instruction descriptors, with tensor memory (TMEM)
// written by tcgen05.mma and tcgen05.cp and made visible by tcgen05.commit.
//
// Include it after cudahostemu.h. The descriptor layouts are CUTLASS's
// cute::UMMA::SmemDescriptor, InstrDescriptor and InstrDescriptorBlockScaled
// (cute/arch/mma_sm100_desc.hpp). Shared addresses in descriptors are byte
// offsets from the start of dynamic shared memory, which the emulation treats
// as 1024-byte aligned, as eg_emu_cp_async_bulk_tensor_2d does; the 128-byte
// swizzle is applied to those offsets, so a TMA box landed with the swizzle
// reads back through a SWIZZLE_128B descriptor.
//
// The model is adversarial in the way cudahostemu's mbarriers are:
//
//   - Allocated TMEM reads as NaN until written.
//   - tcgen05.mma computes at issue, reading shared memory then, but its
//     result is invisible: the accumulator columns read as NaN, and a
//     tcgen05.ld of them is an error, until a tcgen05.commit covering the
//     MMA has arrived on an mbarrier and a thread's wait has observed that
//     phase complete.
//   - tcgen05.ld from a warp outside the 32-lane quadrant it addresses is an
//     error (warp w may access lanes [32*(w%4), 32*(w%4)+32)), and so is a
//     tcgen05.ld whose taddr differs between the lanes of the warp.
//   - Descriptor fields the emulation does not model (MN-major A, MN-major B
//     for block-scaled kinds, swizzles other than none and 128B, M other than
//     128 (or 64 for kind::f16), sparse or sub-byte scale ids) are errors, not
//     silently misread.
//
// Errors print and exit with status 3, as the rest of cudahostemu does.
//
// For .kind::f16, two additional FA4-emitted descriptor features are modeled
// (matching frozen PL20 FA4 decode IDESC_QK=0x04100490u, IDESC_PV=0x04110490u;
// both verified byte-for-byte on GB300 sm_103a hardware in Lane 6 across
// 40,960/40,960 TMEM cells including untouched Layout F sentinel lanes):
//
//   - M = 64 (cta_group::1, non-.ws, lane alignment 0): modeled per PTX ISA
//     9.7.18.10.5 Layout F (4x1 half-utilized datapath), mapping logical row i
//     (0..63) to TMEM lane (i/16)*32 + (i%16): rows 0..15 -> lanes 0..15
//     (Warp 0), 16..31 -> 32..47 (Warp 1), 32..47 -> 64..79 (Warp 2), and
//     48..63 -> 96..111 (Warp 3). Lanes 16..31, 48..63, 80..95 and 112..127
//     are untouched (remain NaN on freshly allocated TMEM). In FA4 decode,
//     Warp 0 reads TMEM lanes 0..31 via tcgen05.ld.32x32b.x32, where lanes
//     0..15 hold logical rows 0..15 (covering PL20 GQA=8 and any GQA <= 16).
//   - b_major = 1 (MN-major B under SWIZZLE_NONE and SWIZZLE_128B): N is the
//     contiguous leading dimension (16B core matrices or 128B swizzled rows,
//     stepped across tiles by LBO) and K is the outer strided dimension (8 K
//     rows per SBO step). Matches FA4 PV where V[64 tokens (K), 64 hd (N)]
//     BF16 is TMA-loaded with SWIZZLE_128B (sbo=1024) and stepped across
//     16-token K steps via desc_v0 + ks*128 (+2048B per step).
//
// The block-scaled scale-factor placement is a model, not a measurement:
// tcgen05.cp.32x128b.warpx4 copies 32 rows of 16 bytes into lanes r, r+32,
// r+64, r+96 of four columns, and the scale of operand row i, 16-element
// block j of the 64-element MMA K step, is byte j of TMEM cell
// [lane i][scale column + i/32]. That is how CUTLASS's Sm1xxBlockScaledConfig
// SfKMajorAtom lays a 128-row chunk out (byte 16*(i%32) + 4*(i/32) + j) and
// copies it with SM100_UTCCP_4x32dp128bit; whether the tensor core reads it
// that way has not been checked on hardware.
//
// For .kind::mxf8f6f4.block_scale.scale_vec::1X (E4M3 operands, UE8M0
// scales, 32-element K step) the same chunk holds four K steps: the scale of
// operand row i is byte sf_id of TMEM cell [lane i%128][scale column + i/32],
// sf_id being the instruction descriptor's scale-factor id (bits 29-30 for A,
// 4-5 for B), as CUTLASS's make_runtime_instr_desc_block_scaled sets it. A B
// operand of 256 rows takes two chunks, eight columns.
//
// Scalar arithmetic precision:
//   - kind::f16 (BF16/F16, K=16) and kind::mxf8f6f4 (dense E4M3 x E4M3 with
//     UE8M0 scale_vec::1X, K=32) use exact Blackwell 25-bit raw-exponent window
//     pure-integer arithmetic from umma_arith.h (including the -133 subnormal
//     window floor for BF16 and MXF8; MXF8 floor measured on sm_103a, B200
//     untested below -133; N=256 two-chunk B scale placement verified across
//     131,072/131,072 dots on sm_103a). TMEM accumulators are staged as raw
//     uint32_t bit patterns (staged_bits) so canonical NaN 0x7fffffff, -0, and
//     subnormals are never altered by the host FPU.
//   - kind::mxf4nvf4 stays on approximate host float until Lanes 2-4. NEVER
//     reuse the 25-bit raw-exponent window rule from umma_arith.h for NVFP4
//     or MXF4, which use 39/35-bit windows and C-dominant merge.
#pragma once

#include <functional>

#include "umma_arith.h"

constexpr int eg_umma_lanes = 128;
constexpr int eg_umma_cols = 512;

enum : uint8_t {
    eg_umma_free = 0,      // not allocated
    eg_umma_live = 1,      // allocated; reads see cell
    eg_umma_pending = 2,   // written by an uncommitted MMA
    eg_umma_committed = 3, // committed, not yet observed complete
};

// An eg_umma_tmem is one CTA's tensor memory. It lives in the block's keyed
// shared storage, zero-filled, so a zero eg_umma_tmem is empty.
struct eg_umma_tmem {
    uint32_t cell[eg_umma_lanes][eg_umma_cols];        // visible bits
    uint32_t staged_bits[eg_umma_lanes][eg_umma_cols]; // raw MMA F32 bits, visible or not
    uint8_t state[eg_umma_cols];
    uint8_t copied[eg_umma_cols];                      // last written by tcgen05.cp
    uint8_t relinquished;
};

inline std::mutex eg_umma_mu;

[[noreturn]] inline void eg_umma_fail(const char* op, const std::string& msg) {
    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %u %s: %s\n",
                 blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, op, msg.c_str());
    std::fflush(stderr);
    std::_Exit(3);
}

inline eg_umma_tmem* eg_umma_cur() {
    return static_cast<eg_umma_tmem*>(eg_emu_cur_block->get("eg_umma_tmem", sizeof(eg_umma_tmem), 0));
}

// eg_emu_umma_alloc is tcgen05.alloc.cta_group::1: ncols, a power of two in
// [32, 512], columns aligned to ncols. One thread stands for the warp.
inline void eg_emu_umma_alloc(uint32_t* slot, uint32_t ncols) {
    if (ncols < 32 || ncols > 512 || (ncols & (ncols - 1)) != 0) {
        eg_umma_fail("tcgen05.alloc", "column count " + std::to_string(ncols) + " is not a power of two in [32, 512]");
    }
    eg_umma_tmem* t = eg_umma_cur();
    std::lock_guard<std::mutex> lock(eg_umma_mu);
    if (t->relinquished) eg_umma_fail("tcgen05.alloc", "allocation after relinquish_alloc_permit");
    for (uint32_t base = 0; base + ncols <= eg_umma_cols; base += ncols) {
        bool free = true;
        for (uint32_t c = base; c < base + ncols && free; ++c) free = t->state[c] == eg_umma_free;
        if (!free) continue;
        for (uint32_t c = base; c < base + ncols; ++c) {
            t->state[c] = eg_umma_live;
            t->copied[c] = 0;
            for (int r = 0; r < eg_umma_lanes; ++r) {
                t->cell[r][c] = 0x7fc00000u;
                t->staged_bits[r][c] = 0x7fc00000u;
            }
        }
        *slot = base;
        return;
    }
    eg_umma_fail("tcgen05.alloc", "no " + std::to_string(ncols) + " free columns");
}

inline void eg_emu_umma_relinquish() {
    eg_umma_tmem* t = eg_umma_cur();
    std::lock_guard<std::mutex> lock(eg_umma_mu);
    t->relinquished = 1;
}

// eg_emu_umma_dealloc is tcgen05.dealloc.cta_group::1.
inline void eg_emu_umma_dealloc(uint32_t taddr, uint32_t ncols) {
    eg_umma_tmem* t = eg_umma_cur();
    std::lock_guard<std::mutex> lock(eg_umma_mu);
    const uint32_t col = taddr & 0xffffu;
    if ((taddr >> 16) != 0 || col + ncols > eg_umma_cols) eg_umma_fail("tcgen05.dealloc", "bad address");
    for (uint32_t c = col; c < col + ncols; ++c) {
        if (t->state[c] == eg_umma_free) eg_umma_fail("tcgen05.dealloc", "column " + std::to_string(c) + " not allocated");
        if (t->state[c] != eg_umma_live) eg_umma_fail("tcgen05.dealloc", "column " + std::to_string(c) + " has an MMA in flight");
        t->state[c] = eg_umma_free;
        t->copied[c] = 0;
    }
}

// An eg_umma_operand decodes a shared-memory matrix descriptor (K-major via
// byte(), or MN-major via byte_mn_major()).
struct eg_umma_operand {
    uint32_t start, lbo, sbo;
    bool swizzle128;

    // byte returns byte b of the K extent of row r (K-major operand).
    unsigned char byte(int r, int b, const char* op) const {
        uint32_t off;
        if (swizzle128) {
            off = start + (uint32_t)(r / 8) * sbo + (uint32_t)(r % 8) * 128 + (uint32_t)b;
            off ^= ((off >> 7) & 7u) << 4;
        } else {
            off = start + (uint32_t)(r / 8) * sbo + (uint32_t)(b / 16) * lbo + (uint32_t)(r % 8) * 16 + (uint32_t)(b % 16);
        }
        if (off >= eg_emu_cur_block->smem.size()) eg_umma_fail(op, "descriptor addresses shared byte " + std::to_string(off) + ", outside dynamic shared memory");
        return eg_emu_dynamic_smem()[off];
    }

    // byte_mn_major returns byte sub (0 <= sub < elem_bytes) of element
    // (n_row, k_elem) of an MN-major operand (b_major == 1), where N is the
    // contiguous leading dimension (16B core matrices or 128B swizzled rows,
    // stepped by LBO) and K is the outer strided dimension (8 K-rows per SBO).
    unsigned char byte_mn_major(int n_row, int k_elem, int elem_bytes, int sub, const char* op) const {
        const uint32_t mn_b = (uint32_t)n_row * (uint32_t)elem_bytes + (uint32_t)sub;
        uint32_t off;
        if (swizzle128) {
            off = start + (uint32_t)(k_elem / 8) * sbo + (mn_b / 128u) * lbo + (uint32_t)(k_elem % 8) * 128u + (mn_b % 128u);
            off ^= ((off >> 7) & 7u) << 4;
        } else {
            off = start + (uint32_t)(k_elem / 8) * sbo + (mn_b / 16u) * lbo + (uint32_t)(k_elem % 8) * 16u + (mn_b % 16u);
        }
        if (off >= eg_emu_cur_block->smem.size()) eg_umma_fail(op, "descriptor addresses shared byte " + std::to_string(off) + ", outside dynamic shared memory");
        return eg_emu_dynamic_smem()[off];
    }
};

inline eg_umma_operand eg_umma_decode_sdesc(uint64_t d, int lead_bytes, const char* op, bool mn_major = false) {
    eg_umma_operand o;
    o.start = (uint32_t)(d & 0x3fffu) << 4;
    o.lbo = (uint32_t)((d >> 16) & 0x3fffu) << 4;
    o.sbo = (uint32_t)((d >> 32) & 0x3fffu) << 4;
    const uint32_t version = (d >> 46) & 3u, base_offset = (d >> 49) & 7u, lbo_mode = (d >> 52) & 1u, layout = (d >> 61) & 7u;
    if (version != 1) eg_umma_fail(op, "shared descriptor version " + std::to_string(version) + ", want 1");
    if (base_offset != 0 || lbo_mode != 0) eg_umma_fail(op, "shared descriptor base offset or LBO mode set");
    switch (layout) {
    case 0:
        o.swizzle128 = false;
        break;
    case 2:
        o.swizzle128 = true;
        if (!mn_major) {
            if (o.start % 128 + (uint32_t)lead_bytes > 128) eg_umma_fail(op, "128B-swizzled K step crosses its 128-byte row");
        } else if (lead_bytes <= 128) {
            if (o.start % 128 + (uint32_t)lead_bytes > 128) eg_umma_fail(op, "128B-swizzled MN tile crosses its 128-byte row");
        } else {
            if (o.start % 128 != 0) eg_umma_fail(op, "128B-swizzled multi-tile MN operand must be 128-byte aligned");
            if (o.lbo % 128 != 0) eg_umma_fail(op, "128B-swizzled multi-tile MN operand LBO must be 128-byte aligned");
        }
        break;
    default:
        eg_umma_fail(op, "shared descriptor layout type " + std::to_string(layout) + " is not modeled");
    }
    return o;
}

inline float eg_umma_e2m1(unsigned v) {
    static const float g[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (v & 8) ? -g[v & 7] : g[v & 7];
}

inline float eg_umma_ue4m3(unsigned v) {
    const unsigned e = (v >> 3) & 15, m = v & 7;
    if (e == 15 && m == 7) return __uint_as_float(0x7fc00000u);
    return e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
}

inline float eg_umma_half(uint16_t h) {
    const unsigned s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1.0f + (float)m / 1024.0f, (int)e - 15);
    return s ? -v : v;
}

// eg_umma_e4m3 decodes float8_e4m3fn bits; 0x7f and 0xff are NaN.
inline float eg_umma_e4m3(unsigned v) {
    const unsigned e = (v >> 3) & 15, m = v & 7;
    float x;
    if (e == 15 && m == 7) x = __uint_as_float(0x7fc00000u);
    else x = e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m / 8.0f, (int)e - 7);
    return (v & 0x80) ? -x : x;
}

enum { eg_umma_kind_f16 = 0, eg_umma_kind_mxf4nvf4 = 1, eg_umma_kind_mxf8f6f4 = 2 };

// eg_emu_umma_mma is tcgen05.mma.cta_group::1.kind::f16 (kind
// eg_umma_kind_f16), .kind::mxf4nvf4.block_scale.scale_vec::4X
// (eg_umma_kind_mxf4nvf4) or .kind::mxf8f6f4.block_scale.scale_vec::1X
// (eg_umma_kind_mxf8f6f4), the last two with scale columns sfa and sfb:
// D[M, N] = (accumulate ? D : 0) + A[M, K] · B[N, K]ᵀ, one K step (16
// F16/BF16, 64 E2M1 or 32 E4M3 elements, 32 bytes of each K-major row), with
// D at TMEM address d (M=128 Layout D for all kinds; M=64 Layout F and
// b_major=1 MN-major B additionally supported for kind::f16).
inline void eg_emu_umma_mma(int kind, uint32_t d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, int accumulate, uint32_t sfa, uint32_t sfb) {
    const char* op = kind == eg_umma_kind_f16        ? "tcgen05.mma.kind::f16"
                     : kind == eg_umma_kind_mxf4nvf4 ? "tcgen05.mma.kind::mxf4nvf4"
                                                     : "tcgen05.mma.kind::mxf8f6f4";
    const uint32_t c_format = (idesc >> 4) & 3u, a_format = (idesc >> 7) & 7u, b_format = (idesc >> 10) & 7u;
    const bool a_neg = (idesc >> 13) & 1u, b_neg = (idesc >> 14) & 1u;
    const uint32_t a_major = (idesc >> 15) & 1u, b_major = (idesc >> 16) & 1u;
    const int n = (int)((idesc >> 17) & 63u) << 3, m = (int)((idesc >> 24) & 31u) << 4;
    if ((idesc & 7u) != 0) eg_umma_fail(op, "sparse MMA is not modeled");
    if (a_major) eg_umma_fail(op, "MN-major A operand is not modeled");
    if (kind == eg_umma_kind_f16) {
        if (m != 64 && m != 128) eg_umma_fail(op, "M " + std::to_string(m) + " is not modeled (want 64 or 128)");
        if (c_format != 1) eg_umma_fail(op, "accumulator format " + std::to_string(c_format) + ", want F32 (1)");
        if (a_format > 1 || b_format != a_format) eg_umma_fail(op, "A/B formats must both be F16 (0) or BF16 (1)");
        if (n < 16 || n > 256 || n % 16 != 0) eg_umma_fail(op, "N " + std::to_string(n) + " invalid for M " + std::to_string(m));
        if ((idesc >> 30) != 0) eg_umma_fail(op, "max shift is not modeled");
    } else if (kind == eg_umma_kind_mxf4nvf4) {
        if (b_major) eg_umma_fail(op, "MN-major B operand is not modeled");
        if (m != 128) eg_umma_fail(op, "M " + std::to_string(m) + " is not modeled (want 128)");
        if (a_format != 1 || b_format != 1) eg_umma_fail(op, "A/B formats must be E2M1 (1)");
        if (((idesc >> 4) & 3u) || ((idesc >> 29) & 3u)) eg_umma_fail(op, "nonzero scale-factor ids are not modeled");
        if (idesc >> 31) eg_umma_fail(op, "K 96 is not modeled");
        if (n < 8 || n > 128 || n % 8 != 0) eg_umma_fail(op, "N " + std::to_string(n) + " is not modeled (want a multiple of 8 up to 128)");
        if ((sfa >> 16) || (sfb >> 16)) eg_umma_fail(op, "scale-factor addresses must be lane 0");
    } else {
        if (b_major) eg_umma_fail(op, "MN-major B operand is not modeled");
        if (m != 128) eg_umma_fail(op, "M " + std::to_string(m) + " is not modeled (want 128)");
        if (a_format != 0 || b_format != 0) eg_umma_fail(op, "A/B formats must be E4M3 (0); E5M2, FP6 and FP4 are not modeled");
        if (!((idesc >> 23) & 1u)) eg_umma_fail(op, "scale format must be UE8M0 (bit 23)");
        if ((idesc >> 3) & 1u || (idesc >> 6) & 1u) eg_umma_fail(op, "reserved descriptor bits set");
        if (idesc >> 31) eg_umma_fail(op, "K size bit set; kind::mxf8f6f4 has K 32 only");
        if (n < 16 || n > 256 || n % 16 != 0) eg_umma_fail(op, "N " + std::to_string(n) + " is not modeled (want a multiple of 16 up to 256)");
        if ((sfa >> 16) || (sfb >> 16)) eg_umma_fail(op, "scale-factor addresses must be lane 0");
    }
    const eg_umma_operand a = eg_umma_decode_sdesc(adesc, 32, op);
    const eg_umma_operand b = eg_umma_decode_sdesc(bdesc, b_major ? n * 2 : 32, op, b_major != 0);
    const uint32_t dcol = d & 0xffffu;
    if ((d >> 16) != 0 || dcol + (uint32_t)n > eg_umma_cols) eg_umma_fail(op, "bad accumulator address");

    // Gather operands before locking TMEM.
    std::vector<uint16_t> a16, b16;
    std::vector<uint8_t> a8, b8;
    std::vector<float> av, bv;
    if (kind == eg_umma_kind_f16) {
        a16.resize((size_t)m * 16);
        b16.resize((size_t)n * 16);
        for (int r = 0; r < m; ++r) {
            for (int k = 0; k < 16; ++k) {
                a16[(size_t)r * 16 + k] = (uint16_t)(a.byte(r, 2 * k, op) | (a.byte(r, 2 * k + 1, op) << 8));
            }
        }
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < 16; ++k) {
                b16[(size_t)r * 16 + k] = b_major
                    ? (uint16_t)(b.byte_mn_major(r, k, 2, 0, op) | (b.byte_mn_major(r, k, 2, 1, op) << 8))
                    : (uint16_t)(b.byte(r, 2 * k, op) | (b.byte(r, 2 * k + 1, op) << 8));
            }
        }
    } else if (kind == eg_umma_kind_mxf8f6f4) {
        a8.resize((size_t)m * 32);
        b8.resize((size_t)n * 32);
        for (int r = 0; r < m; ++r) {
            for (int k = 0; k < 32; ++k) a8[(size_t)r * 32 + k] = a.byte(r, k, op);
        }
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < 32; ++k) b8[(size_t)r * 32 + k] = b.byte(r, k, op);
        }
    } else {
        // eg_umma_kind_mxf4nvf4: approximate host-float path until Lanes 2-4.
        // WARNING: NEVER reuse the 25-bit raw-exponent window rule from
        // umma_arith.h for NVFP4 or MXF4, which use 39/35-bit windows and
        // C-dominant merge.
        av.resize((size_t)m * 64);
        bv.resize((size_t)n * 64);
        auto load_e2m1 = [&](const eg_umma_operand& o, int rows, std::vector<float>& v) {
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < 64; ++k) {
                    const unsigned q = o.byte(r, k / 2, op);
                    v[(size_t)r * 64 + k] = eg_umma_e2m1(k % 2 ? q >> 4 : q & 15);
                }
            }
        };
        load_e2m1(a, m, av);
        load_e2m1(b, n, bv);
    }

    eg_umma_tmem* t = eg_umma_cur();
    std::lock_guard<std::mutex> lock(eg_umma_mu);
    for (uint32_t c = dcol; c < dcol + (uint32_t)n; ++c) {
        if (t->state[c] == eg_umma_free) eg_umma_fail(op, "accumulator column " + std::to_string(c) + " not allocated");
    }
    if (kind == eg_umma_kind_f16) {
        // Layout D (M=128): logical row i -> TMEM lane i.
        // Layout F (M=64, cta_group::1, non-.ws, lane align 0): logical row i
        // -> TMEM lane (i/16)*32 + (i%16) (16 lanes per 32-lane warp region).
        auto d_lane = [&](int i) -> int { return m == 64 ? (i / 16) * 32 + (i % 16) : i; };
        for (int i = 0; i < m; ++i) {
            const int dl = d_lane(i);
            const uint16_t* a_row = &a16[(size_t)i * 16];
            for (int j = 0; j < n; ++j) {
                const uint32_t c = dcol + (uint32_t)j;
                const uint16_t* b_row = &b16[(size_t)j * 16];
                const uint32_t c_bits = accumulate ? t->staged_bits[dl][c] : 0u;
                t->staged_bits[dl][c] = (a_format == 1)
                    ? eg_umma_dot_bf16(a_row, b_row, c_bits, a_neg, b_neg)
                    : eg_umma_dot_f16(a_row, b_row, c_bits, a_neg, b_neg);
            }
        }
    } else if (kind == eg_umma_kind_mxf8f6f4) {
        // Dense E4M3 x E4M3 with UE8M0 scale_vec::1X uses exact 25-bit
        // raw-exponent window pure-integer arithmetic from umma_arith.h.
        auto scale = [&](uint32_t col, int row, uint32_t id) -> uint8_t {
            const uint32_t c = col + (uint32_t)(row / 32);
            if (c >= eg_umma_cols || t->state[c] != eg_umma_live || !t->copied[c]) eg_umma_fail(op, "scale column " + std::to_string(c) + " not written by tcgen05.cp");
            return (uint8_t)((t->cell[row % eg_umma_lanes][c] >> (8 * id)) & 0xffu);
        };
        const uint32_t a_id = (idesc >> 29) & 3u, b_id = (idesc >> 4) & 3u;
        std::vector<uint8_t> sa(m), sb(n);
        for (int r = 0; r < m; ++r) sa[r] = scale(sfa & 0xffffu, r, a_id);
        for (int r = 0; r < n; ++r) sb[r] = scale(sfb & 0xffffu, r, b_id);
        for (int i = 0; i < m; ++i) {
            const uint8_t* a_row = &a8[(size_t)i * 32];
            for (int j = 0; j < n; ++j) {
                const uint32_t c = dcol + (uint32_t)j;
                const uint8_t* b_row = &b8[(size_t)j * 32];
                const uint32_t c_bits = accumulate ? t->staged_bits[i][c] : 0u;
                t->staged_bits[i][c] = eg_umma_dot_mxf8(a_row, b_row, sa[i], sb[j], c_bits, a_neg, b_neg);
            }
        }
    } else {
        // eg_umma_kind_mxf4nvf4: approximate host-float path until Lanes 2-4.
        // WARNING: NEVER reuse the 25-bit window rule for NVFP4 or MXF4 (which
        // use 39/35-bit windows and C-dominant merge).
        const bool ue8m0 = (idesc >> 23) & 1u;
        auto scale = [&](uint32_t col, int row, int j) -> float {
            const uint32_t c = col + (uint32_t)(row / 32);
            if (c >= eg_umma_cols || t->state[c] != eg_umma_live || !t->copied[c]) eg_umma_fail(op, "scale column " + std::to_string(c) + " not written by tcgen05.cp");
            const unsigned code = (t->cell[row][c] >> (8 * j)) & 0xffu;
            if (ue8m0) return code == 0xffu ? NAN : std::ldexp(1.0f, (int)code - 127);
            return eg_umma_ue4m3(code);
        };
        for (int r = 0; r < m; ++r)
            for (int k = 0; k < 64; ++k) av[(size_t)r * 64 + k] *= scale(sfa & 0xffffu, r, k / 16);
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < 64; ++k) bv[(size_t)r * 64 + k] *= scale(sfb & 0xffffu, r, k / 16);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                const uint32_t c = dcol + (uint32_t)j;
                float acc = accumulate ? __uint_as_float(t->staged_bits[i][c]) : 0.0f;
                for (int k = 0; k < 64; ++k) {
                    float x = av[(size_t)i * 64 + k], y = bv[(size_t)j * 64 + k];
                    if (a_neg) x = -x;
                    if (b_neg) y = -y;
                    acc += x * y;
                }
                t->staged_bits[i][c] = __float_as_uint(acc);
            }
        }
    }
    for (uint32_t c = dcol; c < dcol + (uint32_t)n; ++c) {
        t->state[c] = eg_umma_pending;
        t->copied[c] = 0;
        for (int r = 0; r < eg_umma_lanes; ++r) t->cell[r][c] = 0x7fc00000u;
    }
}

// eg_emu_umma_cp_32x128b_warpx4 is tcgen05.cp.cta_group::1.32x128b.warpx4:
// 32 rows of 16 bytes, described by the no-swizzle descriptor sdesc, land in
// columns [col, col+4) of lanes r, r+32, r+64 and r+96.
inline void eg_emu_umma_cp_32x128b_warpx4(uint32_t taddr, uint64_t sdesc) {
    const char* op = "tcgen05.cp.32x128b.warpx4";
    const eg_umma_operand s = eg_umma_decode_sdesc(sdesc, 16, op);
    if (s.swizzle128) eg_umma_fail(op, "swizzled source is not modeled");
    const uint32_t col = taddr & 0xffffu;
    if ((taddr >> 16) != 0 || col + 4 > eg_umma_cols) eg_umma_fail(op, "bad TMEM address");
    unsigned char rows[32][16];
    for (int r = 0; r < 32; ++r)
        for (int b = 0; b < 16; ++b) rows[r][b] = s.byte(r, b, op);
    eg_umma_tmem* t = eg_umma_cur();
    std::lock_guard<std::mutex> lock(eg_umma_mu);
    for (uint32_t c = col; c < col + 4; ++c) {
        if (t->state[c] != eg_umma_live) eg_umma_fail(op, "column " + std::to_string(c) + " not allocated or has an MMA in flight");
    }
    for (int r = 0; r < 32; ++r) {
        for (int i = 0; i < 4; ++i) {
            uint32_t w;
            std::memcpy(&w, &rows[r][4 * i], 4);
            for (int q = 0; q < 4; ++q) {
                t->cell[r + 32 * q][col + (uint32_t)i] = w;
                t->staged_bits[r + 32 * q][col + (uint32_t)i] = w;
            }
            t->copied[col + (uint32_t)i] = 1;
        }
    }
}

// eg_emu_umma_commit is tcgen05.commit.cta_group::1.mbarrier::arrive::one:
// it arrives on bar, and the results of this CTA's MMAs issued before it,
// including those an earlier commit covered, become visible when a wait
// observes that arrival's phase complete.
inline void eg_emu_umma_commit(uint64_t* bar) {
    eg_umma_tmem* t = eg_umma_cur();
    std::vector<uint32_t> cols;
    {
        std::lock_guard<std::mutex> lock(eg_umma_mu);
        for (uint32_t c = 0; c < eg_umma_cols; ++c) {
            if (t->state[c] == eg_umma_pending || t->state[c] == eg_umma_committed) {
                t->state[c] = eg_umma_committed;
                cols.push_back(c);
            }
        }
    }
    eg_emu_mbar_arrive_effect(bar, [t, cols] {
        std::lock_guard<std::mutex> lock(eg_umma_mu);
        for (uint32_t c : cols) {
            // A later MMA may have taken the column back to pending; its
            // own commit publishes it.
            if (t->state[c] != eg_umma_committed) continue;
            for (int r = 0; r < eg_umma_lanes; ++r) t->cell[r][c] = t->staged_bits[r][c];
            t->state[c] = eg_umma_live;
        }
    });
}

// eg_emu_umma_ld is tcgen05.ld.sync.aligned.32x32b.xN for the calling
// thread: n consecutive 32-bit columns of lane (taddr>>16) + lane. Every
// lane of the warp must pass the same taddr (eg_emu_tcgen05_check_taddr).
inline void eg_emu_umma_ld(uint32_t* r, uint32_t taddr, int n) {
    const char* op = "tcgen05.ld.32x32b";
    eg_emu_tcgen05_check_taddr(op, taddr);
    const uint32_t lane0 = taddr >> 16, col = taddr & 0xffffu;
    const uint32_t warp = (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) / 32;
    if (lane0 != 32 * (warp % 4)) {
        eg_umma_fail(op, "warp " + std::to_string(warp) + " addresses lanes from " + std::to_string(lane0) + ", outside its quadrant");
    }
    eg_umma_tmem* t = eg_umma_cur();
    std::lock_guard<std::mutex> lock(eg_umma_mu);
    for (int i = 0; i < n; ++i) {
        const uint32_t c = col + (uint32_t)i;
        if (c >= eg_umma_cols || t->state[c] == eg_umma_free) eg_umma_fail(op, "column " + std::to_string(c) + " not allocated");
        if (t->state[c] != eg_umma_live) {
            eg_umma_fail(op, "column " + std::to_string(c) + " read before the commit of the MMA writing it was waited on");
        }
        r[i] = t->cell[lane0 + (uint32_t)eg_emu_lane][c];
    }
}
