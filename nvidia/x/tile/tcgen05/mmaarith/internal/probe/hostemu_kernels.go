package probe

// HostEmuLane5DescSource is the cudahostemu + umma.h kernel matching
// probe_lane5_desc_f16 for CPU-vs-sm_103a byte-for-byte descriptor comparison.
const HostEmuLane5DescSource = `
#include "umma.h"

static inline uint32_t sw128(uint32_t a) { return a ^ (((a >> 7) & 7u) << 4); }

static inline uint64_t make_sdesc(uint32_t start, uint32_t lbo, uint32_t sbo, uint32_t layout) {
    return (uint64_t)((start >> 4) & 0x3fffu) |
           ((uint64_t)((lbo >> 4) & 0x3fffu) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3fffu) << 32) |
           (1ull << 46) |
           ((uint64_t)(layout & 7u) << 61);
}

static inline uint64_t fa4_sdesc_128b(uint32_t smem_addr) {
    return (uint64_t)((smem_addr >> 4) & 0x3fffu) |
           (1ull << 16) |
           ((uint64_t)(1024u >> 4) << 32) |
           (1ull << 46) |
           (2ull << 61);
}

__global__ void hostemu_lane5_desc_f16(
    const uint16_t* a_in,
    const uint16_t* b_in,
    uint32_t idesc,
    int m, int n, int k_steps,
    int swizzle_a, int swizzle_b,
    int b_mn_major,
    uint32_t* out_lanes
) {
    unsigned char* smem = eg_emu_dynamic_smem();
    const uint32_t a_off = 0;
    const uint32_t b_off = 16384;
    const uint32_t bar_off = 32768;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem + bar_off);
    uint32_t* slot = reinterpret_cast<uint32_t*>(bar + 1);
    const int tid = threadIdx.x, warp = tid / 32;
    const int k_total = k_steps * 16;

    const uint32_t a_sbo_none = (uint32_t)(k_steps * 2 * 128);
    for (int idx = tid; idx < m * k_total; idx += 128) {
        const int r = idx / k_total, k = idx % k_total;
        uint32_t dst;
        if (swizzle_a) {
            dst = a_off + sw128((uint32_t)(r / 8) * 1024u + (uint32_t)(r % 8) * 128u + (uint32_t)(2 * k));
        } else {
            const int b = 2 * k;
            dst = a_off + (uint32_t)(r / 8) * a_sbo_none + (uint32_t)(b / 16) * 128u + (uint32_t)(r % 8) * 16u + (uint32_t)(b % 16);
        }
        std::memcpy(smem + dst, &a_in[idx], 2);
    }

    const uint32_t b_sbo_none_k = (uint32_t)(k_steps * 2 * 128);
    const uint32_t n_tiles_128 = (uint32_t)((n * 2 + 127) / 128);
    const uint32_t b_lbo_128_mn = (uint32_t)(k_total * 128);
    const uint32_t b_sbo_none_mn = (uint32_t)((n * 2 / 16) * 128);
    if (!b_mn_major) {
        for (int idx = tid; idx < n * k_total; idx += 128) {
            const int r = idx / k_total, k = idx % k_total;
            uint32_t dst;
            if (swizzle_b) {
                dst = b_off + sw128((uint32_t)(r / 8) * 1024u + (uint32_t)(r % 8) * 128u + (uint32_t)(2 * k));
            } else {
                const int b = 2 * k;
                dst = b_off + (uint32_t)(r / 8) * b_sbo_none_k + (uint32_t)(b / 16) * 128u + (uint32_t)(r % 8) * 16u + (uint32_t)(b % 16);
            }
            std::memcpy(smem + dst, &b_in[idx], 2);
        }
    } else {
        for (int idx = tid; idx < k_total * n; idx += 128) {
            const int k = idx / n, col = idx % n;
            const uint32_t mn_b = (uint32_t)(2 * col);
            uint32_t dst;
            if (swizzle_b) {
                const uint32_t strip = mn_b / 128u;
                const uint32_t in_strip = mn_b % 128u;
                dst = b_off + strip * b_lbo_128_mn + sw128((uint32_t)(k / 8) * 1024u + (uint32_t)(k % 8) * 128u + in_strip);
            } else {
                dst = b_off + (uint32_t)(k / 8) * b_sbo_none_mn + (mn_b / 16u) * 128u + (uint32_t)(k % 8) * 16u + (mn_b % 16u);
            }
            std::memcpy(smem + dst, &b_in[idx], 2);
        }
    }

    if (tid == 0) {
        eg_emu_mbar_init(bar, 1);
        eg_emu_umma_alloc(slot, 256);
        eg_emu_umma_relinquish();
    }
    __syncthreads();

    const uint32_t tm = *slot;
    if (tid == 0) {
        uint64_t da_base = swizzle_a ? fa4_sdesc_128b(a_off) : make_sdesc(a_off, 128u, a_sbo_none, 0u);
        uint64_t db_base;
        if (!b_mn_major) {
            db_base = swizzle_b ? fa4_sdesc_128b(b_off) : make_sdesc(b_off, 128u, b_sbo_none_k, 0u);
        } else if (swizzle_b && n_tiles_128 == 1) {
            db_base = fa4_sdesc_128b(b_off);
        } else {
            const uint32_t lbo_b = swizzle_b ? b_lbo_128_mn : 128u;
            const uint32_t sbo_b = swizzle_b ? 1024u : b_sbo_none_mn;
            db_base = make_sdesc(b_off, lbo_b, sbo_b, swizzle_b ? 2u : 0u);
        }

        for (int ks = 0; ks < k_steps; ++ks) {
            uint64_t da = swizzle_a
                ? (da_base + (uint64_t)(ks * 2))
                : make_sdesc(a_off + (uint32_t)(ks * 256), 128u, a_sbo_none, 0u);
            uint64_t db;
            if (!b_mn_major) {
                db = swizzle_b
                    ? (db_base + (uint64_t)(ks * 2))
                    : make_sdesc(b_off + (uint32_t)(ks * 256), 128u, b_sbo_none_k, 0u);
            } else if (swizzle_b) {
                db = db_base + (uint64_t)(ks * 128);
            } else {
                db = make_sdesc(b_off + (uint32_t)(ks * 2) * b_sbo_none_mn, 128u, b_sbo_none_mn, 0u);
            }
            eg_emu_umma_mma(eg_umma_kind_f16, tm, da, db, idesc, ks > 0 ? 1 : 0, 0, 0);
        }
        eg_emu_umma_commit(bar);
    }
    eg_emu_mbar_wait(bar, 0);

    for (int c = 0; c < n; c += 16) {
        uint32_t r[16];
        eg_emu_umma_ld(r, (uint32_t)(32 * warp) << 16 | (tm + (uint32_t)c), 16);
        for (int j = 0; j < 16; ++j) {
            out_lanes[(32 * warp + eg_emu_lane) * n + c + j] = r[j];
        }
    }
    __syncthreads();
    if (tid == 0) eg_emu_umma_dealloc(tm, 256);
}
`

// HostEmuMXF8N256Source is the cudahostemu + umma.h kernel matching
// probe_mxf8_mma (single K=32 step with N=256 two-chunk B scale-factor TMEM placement, enable_d=0).
const HostEmuMXF8N256Source = `
#include "umma.h"

__global__ void hostemu_mxf8_n256(
    const uint8_t* a,
    const uint8_t* b,
    const uint8_t* sfa,
    const uint8_t* sfb,
    uint32_t idesc,
    uint32_t* out
) {
    unsigned char* smem = eg_emu_dynamic_smem();
    unsigned char* sa   = smem;         // 4096 B
    unsigned char* sb   = smem + 4096;  // 8192 B
    unsigned char* ssa  = smem + 12288; // 512 B
    unsigned char* ssb  = smem + 12800; // 1024 B
    uint64_t* bar       = (uint64_t*)(smem + 13824);
    uint32_t* slot      = (uint32_t*)(smem + 13832);
    const int tid = threadIdx.x, warp = tid / 32;
    auto core = [](int r, int k) { return (r / 8) * 256 + (k / 16) * 128 + (r % 8) * 16 + (k % 16); };
    for (int i = tid; i < 128 * 32; i += 128) sa[core(i / 32, i % 32)] = a[i];
    for (int i = tid; i < 256 * 32; i += 128) sb[core(i / 32, i % 32)] = b[i];
    for (int i = tid; i < 512; i += 128) ssa[i] = sfa[i];
    for (int i = tid; i < 1024; i += 128) ssb[i] = sfb[i];
    if (tid == 0) {
        eg_emu_mbar_init(bar, 1);
        eg_emu_umma_alloc(slot, 512);
        eg_emu_umma_relinquish();
    }
    __syncthreads();
    const uint32_t tm = *slot, sfa_col = tm + 256, sfb_col = tm + 260;
    auto desc = [&](const unsigned char* p, uint32_t lbo, uint32_t sbo) {
        const uint32_t s = (uint32_t)(p - smem);
        return (uint64_t)(s >> 4) | (uint64_t)(lbo >> 4) << 16 | (uint64_t)(sbo >> 4) << 32 | 1ull << 46;
    };
    if (tid == 0) {
        eg_emu_umma_cp_32x128b_warpx4(sfa_col, desc(ssa, 128, 128));
        eg_emu_umma_cp_32x128b_warpx4(sfb_col, desc(ssb, 128, 128));
        eg_emu_umma_cp_32x128b_warpx4(sfb_col + 4, desc(ssb + 512, 128, 128));
        eg_emu_umma_mma(eg_umma_kind_mxf8f6f4, tm, desc(sa, 128, 256), desc(sb, 128, 256), idesc, 0, sfa_col, sfb_col);
        eg_emu_umma_commit(bar);
    }
    eg_emu_mbar_wait(bar, 0);
    for (int c = 0; c < 256; c += 16) {
        uint32_t r[16];
        eg_emu_umma_ld(r, (uint32_t)(32 * warp) << 16 | (tm + (uint32_t)c), 16);
        for (int j = 0; j < 16; ++j) out[(32 * warp + eg_emu_lane) * 256 + c + j] = r[j];
    }
    __syncthreads();
    if (tid == 0) eg_emu_umma_dealloc(tm, 512);
}
`
