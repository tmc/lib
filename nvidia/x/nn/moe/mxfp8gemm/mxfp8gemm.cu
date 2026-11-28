// mxfp8gemm.cu: a grouped MXFP8 GEMM on the tcgen05 tensor cores of
// sm_100a and sm_103a. Package mxfp8gemm documents it; GroupedGEMM.Source
// appends one extern "C" entry point per configuration.
//
// Every PTX instruction sits behind an mxg_ function whose EG_HOST_EMU form
// calls cudahostemu's umma.h, so the same source runs on the host.
#ifndef MXG_DEVICE
#define MXG_DEVICE

#if defined(EG_HOST_EMU)
#include "umma.h"
#elif defined(__CUDACC_RTC__)
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
#else
#include <stdint.h>
#endif

#define MXG_DEV static __device__ __forceinline__

#if defined(EG_HOST_EMU)
typedef eg_emu_tensor_map mxg_tmap;
#define MXG_TMAP const mxg_tmap
#elif defined(__CUDACC_RTC__)
// NVRTC has no cuda.h: the host encodes the maps with the driver and
// passes their 128 bytes by value.
struct alignas(64) mxg_tmap { unsigned long long opaque[16]; };
#define MXG_TMAP const __grid_constant__ mxg_tmap
#else
#include <cuda.h>
typedef CUtensorMap mxg_tmap;
#define MXG_TMAP const __grid_constant__ mxg_tmap
#endif

// mxg_saddr returns p's address in the shared window.
MXG_DEV uint32_t mxg_saddr(const void* p) {
#if defined(EG_HOST_EMU)
    return (uint32_t)((const unsigned char*)p - eg_emu_dynamic_smem());
#else
    return (uint32_t)__cvta_generic_to_shared(p);
#endif
}

MXG_DEV void mxg_bar_init(uint64_t* bar, uint32_t count) {
#if defined(EG_HOST_EMU)
    eg_emu_mbar_init(bar, (int)count);
#else
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mxg_saddr(bar)), "r"(count) : "memory");
#endif
}

// mxg_bar_fence_init makes initialized mbarriers visible to the async proxy.
MXG_DEV void mxg_bar_fence_init() {
#if !defined(EG_HOST_EMU)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

// mxg_bar_expect arrives on bar and adds bytes to the transaction count
// its phase waits for.
MXG_DEV void mxg_bar_expect(uint64_t* bar, uint32_t bytes) {
#if defined(EG_HOST_EMU)
    eg_emu_mbar_arrive_expect_tx(bar, bytes);
#else
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mxg_saddr(bar)), "r"(bytes) : "memory");
#endif
}

MXG_DEV void mxg_bar_arrive(uint64_t* bar) {
#if defined(EG_HOST_EMU)
    eg_emu_mbar_arrive(bar);
#else
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mxg_saddr(bar)) : "memory");
#endif
}

// mxg_bar_wait returns once the phase of bar with parity parity has completed.
MXG_DEV void mxg_bar_wait(uint64_t* bar, uint32_t parity) {
#if defined(EG_HOST_EMU)
    eg_emu_mbar_wait(bar, (int)parity);
#else
    asm volatile(
        "{\n.reg .pred p;\nMXG_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra MXG_WAIT_%=;\n}\n" :: "r"(mxg_saddr(bar)), "r"(parity) : "memory");
#endif
}

// mxg_tma loads the box of map at element (c0, c1) into dst, completing its
// bytes on bar.
MXG_DEV void mxg_tma(void* dst, const mxg_tmap* map, int c0, int c1, uint64_t* bar) {
#if defined(EG_HOST_EMU)
    eg_emu_cp_async_bulk_tensor_2d(dst, map, c0, c1, bar);
#else
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(mxg_saddr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(mxg_saddr(bar)) : "memory");
#endif
}

// mxg_alloc allocates cols tensor-memory columns, storing the base address
// in *slot, and gives up the right to allocate more. One warp calls it.
MXG_DEV void mxg_alloc(uint32_t* slot, uint32_t cols) {
#if defined(EG_HOST_EMU)
    if ((threadIdx.x & 31) == 0) {
        eg_emu_umma_alloc(slot, cols);
        eg_emu_umma_relinquish();
    }
#else
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                 :: "r"(mxg_saddr(slot)), "r"(cols) : "memory");
#endif
}

// mxg_dealloc frees the cols columns at taddr. One warp calls it.
MXG_DEV void mxg_dealloc(uint32_t taddr, uint32_t cols) {
#if defined(EG_HOST_EMU)
    if ((threadIdx.x & 31) == 0) eg_emu_umma_dealloc(taddr, cols);
#else
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(taddr), "r"(cols) : "memory");
#endif
}

// mxg_fence_before and mxg_fence_after order tcgen05 operations around a
// thread synchronization.
MXG_DEV void mxg_fence_before() {
#if !defined(EG_HOST_EMU)
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}

MXG_DEV void mxg_fence_after() {
#if !defined(EG_HOST_EMU)
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}

// mxg_fence_proxy_async orders this thread's shared-memory stores before
// later reads by the async proxy (tcgen05.cp).
MXG_DEV void mxg_fence_proxy_async() {
#if !defined(EG_HOST_EMU)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

// mxg_desc_sw128 describes a K-major operand of 128-byte rows at p with
// the 128-byte swizzle, 8-row groups 1024 bytes apart; p is a 1024-byte
// aligned tile plus a K step's byte offset within the row.
MXG_DEV uint64_t mxg_desc_sw128(const void* p) {
    return (uint64_t)((mxg_saddr(p) >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

// mxg_desc_scales describes a 512-byte scale chunk at p, 32 rows of 16
// bytes, for tcgen05.cp.
MXG_DEV uint64_t mxg_desc_scales(const void* p) {
    return (uint64_t)((mxg_saddr(p) >> 4) & 0x3fffu) | (8ull << 16) | (8ull << 32) | (1ull << 46);
}

// mxg_mma issues D (+)= (A·sa)·(B·sb)ᵀ, one 32-element K step of E4M3
// operands with UE8M0 scales in tensor memory at sfa and sfb, the byte of
// each scale word chosen by idesc's scale-factor ids. One thread calls it.
MXG_DEV void mxg_mma(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t accumulate, uint32_t sfa, uint32_t sfb) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_mma(eg_umma_kind_mxf8f6f4, d, a, b, idesc, (int)accumulate, sfa, sfb);
#else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%5], [%6], p;\n}"
                 :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(sfa), "r"(sfb) : "memory");
#endif
}

// mxg_cp_scales copies a 512-byte scale chunk described by s into four
// columns at taddr of every lane quadrant.
MXG_DEV void mxg_cp_scales(uint32_t taddr, uint64_t s) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_cp_32x128b_warpx4(taddr, s);
#else
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(taddr), "l"(s) : "memory");
#endif
}

// mxg_commit arrives on bar once this thread's earlier tcgen05 operations
// complete.
MXG_DEV void mxg_commit(uint64_t* bar) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_commit(bar);
#else
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(mxg_saddr(bar)) : "memory");
#endif
}

// mxg_ld16 loads 16 consecutive 32-bit columns of the calling thread's
// tensor-memory lane and waits for them. The warp's 32 threads call it.
MXG_DEV void mxg_ld16(uint32_t r[16], uint32_t taddr) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_ld(r, taddr, 16);
#else
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                 "tcgen05.wait::ld.sync.aligned;"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(taddr) : "memory");
#endif
}

// mxg_store stores v as a float, or as a uint16_t holding v rounded to
// BF16, to nearest even (cvt.rn.bf16.f32).
template <typename Out>
MXG_DEV void mxg_store(Out* p, float v) {
    if constexpr (sizeof(Out) == 4) {
        *p = v;
    } else {
#if defined(EG_HOST_EMU)
        *p = eg_emu_f32_to_bf16(v);
#else
        uint16_t r;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
        *p = r;
#endif
    }
}

// mxg_grouped_gemm is the body of every entry point. The CTA at
// (blockIdx.x, blockIdx.y) computes out[r, n] for 128 weight rows n from
// 128·blockIdx.x and BT rows r of the blockIdx.y-th token tile, counting
// ceil(rows/BT) tiles in each group in order. A CTA past the last tile
// returns at once.
//
// Shared memory: barriers, then S stages of A (128 weight rows × 128
// bytes), B (BT token rows × 128 bytes), both TMA boxes with the 128-byte
// swizzle, and the stage's scales: one 512-byte chunk for A and one or two
// for B, row i's four bytes (one per 32-element block) at 16·(i%32) +
// 4·(i/32) of chunk i/128. Tensor memory: the BT-column accumulator, then
// SC columns of copied scales per stage.
//
// Warp 0 lane 0 loads A and B by TMA; warp 2 loads the scales with plain
// loads; both arrive on full[s]. Warp 1 lane 0 copies the scales into
// tensor memory and issues four MMAs per stage, the k-th reading scale
// byte k, and commits the stage to empty[s] and the last to accum. All
// four warps then read their 32 lanes (weight rows) of the accumulator.
template <int N, int K, int BT, int S, int TCOLS, uint32_t IDESC, typename Out>
MXG_DEV void mxg_grouped_gemm(const mxg_tmap* tm_w, const mxg_tmap* tm_x, const uint8_t* __restrict__ w_sf,
                              const uint8_t* __restrict__ x_sf, const int* __restrict__ offsets, int groups, Out* __restrict__ out) {
    constexpr int KT = K / 128, KB = K / 32;
    constexpr int B_CHUNKS = BT > 128 ? 2 : 1, SC = 4 + 4 * B_CHUNKS;
    constexpr uint32_t A_BYTES = 128 * 128, B_BYTES = BT * 128, TX = A_BYTES + B_BYTES;
    constexpr uint32_t STAGE = (A_BYTES + B_BYTES + 512 * (1 + B_CHUNKS) + 1023) / 1024 * 1024;
    static_assert(N % 128 == 0 && K % 128 == 0 && BT % 16 == 0 && BT >= 16 && BT <= 256, "bad shape");
    static_assert(BT + S * SC <= TCOLS && TCOLS <= 512, "tensor memory");

#if defined(EG_HOST_EMU)
    unsigned char* const smem = eg_emu_dynamic_smem();
#else
    extern __shared__ __align__(1024) unsigned char mxg_smem[];
    unsigned char* const smem = mxg_smem;
#endif
    uint64_t* const full = reinterpret_cast<uint64_t*>(smem);
    uint64_t* const empty = full + S;
    uint64_t* const accum = empty + S;
    uint32_t* const tslot = reinterpret_cast<uint32_t*>(accum + 1);
    int* const tile = reinterpret_cast<int*>(tslot + 1); // group, tile within it
    unsigned char* const tiles = smem + 1024 + ((1024u - (mxg_saddr(smem + 1024) & 1023u)) & 1023u);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

    // Find this CTA's tile, 32 groups at a time.
    if (warp == 0) {
        int g = -1, t = 0, before = 0;
        for (int g0 = 0; g0 < groups; g0 += 32) {
            const int mine = g0 + lane;
            const int n = mine < groups ? (offsets[mine + 1] - offsets[mine] + BT - 1) / BT : 0;
            int incl = n;
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int first = before + incl - n;
            const uint32_t hit = __ballot_sync(0xffffffffu, (int)blockIdx.y >= first && (int)blockIdx.y < first + n);
            if (hit != 0) {
                const int src = __popc((hit & (~hit + 1u)) - 1u);
                g = g0 + src;
                t = (int)blockIdx.y - __shfl_sync(0xffffffffu, first, src);
                break;
            }
            before += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (lane == 0) {
            tile[0] = g;
            tile[1] = t;
        }
    }
    __syncthreads();
    const int g = tile[0];
    if (g < 0) return;
    const int row0 = offsets[g] + tile[1] * BT, row_end = offsets[g + 1];
    const int n0 = (int)blockIdx.x * 128, wrow0 = g * N + n0;

    if (warp == 0) {
        if (lane == 0) {
            for (int s = 0; s < S; ++s) {
                mxg_bar_init(&full[s], 2);
                mxg_bar_init(&empty[s], 1);
            }
            mxg_bar_init(accum, 1);
            mxg_bar_fence_init();
        }
        mxg_alloc(tslot, TCOLS);
    }
    mxg_fence_before();
    __syncthreads();
    mxg_fence_after();
    const uint32_t tmem = *tslot;

    if (warp == 0 && lane == 0) {
        // Operands: a stage is free once the MMAs reading it commit.
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % S;
            if (kt >= S) mxg_bar_wait(&empty[s], (kt / S - 1) & 1);
            unsigned char* const st = tiles + s * STAGE;
            mxg_bar_expect(&full[s], TX);
            mxg_tma(st, tm_w, kt * 128, wrow0, &full[s]);
            mxg_tma(st + A_BYTES, tm_x, kt * 128, row0, &full[s]);
        }
    } else if (warp == 2) {
        // Scales: one 32-bit word, four blocks, per row and stage. Token
        // rows past the group read as zero; their outputs are not stored.
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % S;
            if (kt >= S) mxg_bar_wait(&empty[s], (kt / S - 1) & 1);
            unsigned char* const sfa = tiles + s * STAGE + A_BYTES + B_BYTES;
            unsigned char* const sfb = sfa + 512;
            for (int i = lane; i < 128; i += 32) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(w_sf + (size_t)(wrow0 + i) * KB + kt * 4);
                *reinterpret_cast<uint32_t*>(sfa + 16 * (i % 32) + 4 * (i / 32)) = v;
            }
            for (int i = lane; i < 128 * B_CHUNKS; i += 32) {
                const int r = row0 + i;
                const uint32_t v = i < BT && r < row_end ? *reinterpret_cast<const uint32_t*>(x_sf + (size_t)r * KB + kt * 4) : 0u;
                *reinterpret_cast<uint32_t*>(sfb + 512 * (i / 128) + 16 * (i % 32) + 4 * (i % 128 / 32)) = v;
            }
            mxg_fence_proxy_async();
            __syncwarp();
            if (lane == 0) mxg_bar_arrive(&full[s]);
        }
    } else if (warp == 1) {
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % S;
            mxg_bar_wait(&full[s], (kt / S) & 1);
            // Every lane must leave the full[s] wait before lane 0 releases the
            // stage: once KT > S, a lagging lane could see full[s] advance past
            // the waited phase and deadlock.
            __syncwarp();
            mxg_fence_after();
            if (lane == 0) {
                unsigned char* const st = tiles + s * STAGE;
                unsigned char* const sfa = st + A_BYTES + B_BYTES;
                const uint32_t sf = tmem + (uint32_t)(BT + s * SC);
                mxg_cp_scales(sf, mxg_desc_scales(sfa));
                for (int c = 0; c < B_CHUNKS; ++c) mxg_cp_scales(sf + 4 + 4 * c, mxg_desc_scales(sfa + 512 + 512 * c));
                for (uint32_t kk = 0; kk < 4; ++kk) {
                    const uint64_t da = mxg_desc_sw128(st + kk * 32), db = mxg_desc_sw128(st + A_BYTES + kk * 32);
                    mxg_mma(tmem, da, db, IDESC | kk << 29 | kk << 4, (kt | kk) != 0, sf, sf + 4);
                }
                mxg_commit(&empty[s]);
            }
            __syncwarp();
        }
        if (lane == 0) mxg_commit(accum);
        __syncwarp();
    }

    // Epilogue: warp w reads tensor-memory lanes [32w, 32w + 32), weight
    // rows n0 + 32w + lane, and writes BT token rows of out.
    mxg_bar_wait(accum, 0);
    __syncwarp();
    mxg_fence_after();
    const int n = n0 + 32 * warp + lane;
    for (int c0 = 0; c0 < BT; c0 += 16) {
        uint32_t r[16];
        mxg_ld16(r, tmem + ((uint32_t)(32 * warp) << 16) + (uint32_t)c0);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int row = row0 + c0 + j;
            if (row < row_end) mxg_store(out + (size_t)row * N + n, __uint_as_float(r[j]));
        }
    }
    mxg_fence_before();
    __syncthreads();
    if (warp == 0) {
        mxg_fence_after();
        mxg_dealloc(tmem, TCOLS);
    }
}

#if !defined(__CUDACC_RTC__)
// mxg_tmap_2d encodes into *m a 2D tensor map over a row-major [outer,
// inner] byte tensor, rows inner bytes apart, read in boxes of 128 bytes by
// box_outer rows with the 128-byte swizzle; rows past outer read as zero.
static inline cudaError_t mxg_tmap_2d(mxg_tmap* m, const void* base, uint64_t inner, uint64_t outer, uint32_t box_outer) {
#if defined(EG_HOST_EMU)
    *m = eg_emu_make_tensor_map_2d(base, 1, inner, outer, inner, 128, box_outer, true);
    return cudaSuccess;
#else
    typedef CUresult (*encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn encode = nullptr;
    if (!encode) {
        cudaDriverEntryPointQueryResult q;
        const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
        if (e != cudaSuccess) return e;
        if (q != cudaDriverEntryPointSuccess || !encode) return cudaErrorNotSupported;
    }
    const cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner};
    const cuuint32_t box[2] = {128, box_outer}, elem[2] = {1, 1};
    const CUresult r = encode(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box, elem,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
#endif
}
#endif // !__CUDACC_RTC__
#endif // MXG_DEVICE
