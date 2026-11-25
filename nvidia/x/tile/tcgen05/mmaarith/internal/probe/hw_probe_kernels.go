package probe

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strconv"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith"
)

const (
	// SM103ProbeTileM is the M dimension of the one-instruction tcgen05.mma
	// batch probe kernels (Layout D, 128 TMEM lanes).
	SM103ProbeTileM = 128

	// SM103ProbeTileN is the N dimension of the one-instruction tcgen05.mma
	// batch probe kernels (256 accumulator columns, exercising both B scale
	// chunks for kind::mxf8f6f4).
	SM103ProbeTileN = 256

	// SM103ProbeDotsPerTile is the number of independent dot products executed
	// by a single tcgen05.mma instruction launch (128 x 256 = 32,768).
	SM103ProbeDotsPerTile = SM103ProbeTileM * SM103ProbeTileN

	// IDescFA4QK is the frozen PL20 FA4 decode QK instruction descriptor:
	// kind::f16, D=F32, A=BF16 (K-major), B=BF16 (K-major), M=64 (Layout F), N=64, K=16.
	IDescFA4QK uint32 = 0x04100490

	// IDescFA4PV is the frozen PL20 FA4 decode PV instruction descriptor:
	// kind::f16, D=F32, A=BF16 (K-major), B=BF16 (b_major=1 MN-major), M=64 (Layout F), N=64, K=16.
	IDescFA4PV uint32 = 0x04110490

	// TMEMSentinelNaN is the sentinel quiet NaN word pre-loaded into all 128
	// TMEM lanes before Lane 5 descriptor probes so untouched Layout F lanes
	// match hostemu's umma.h allocation sentinel (0x7fc00000) byte-for-byte.
	TMEMSentinelNaN uint32 = 0x7fc00000

	// PreregisteredSchemaVersion is the schema version of sm103a_preregistered.json.
	PreregisteredSchemaVersion = 1

	// PreregisteredProvenance tags committed pre-hardware predictions.
	PreregisteredProvenance = "sm103a_preregistered_prediction"
)

// F16InstDesc builds a 32-bit Blackwell tcgen05.mma kind::f16 instruction
// descriptor (PTX ISA 9.4 Table 51) with D=F32.
func F16InstDesc(m, n int, bf16, aNeg, bNeg, aMajor, bMajor bool) uint32 {
	var fmtBits uint32
	if bf16 {
		fmtBits = 1<<7 | 1<<10
	}
	w := uint32(1)<<4 | fmtBits | uint32(n>>3)<<17 | uint32(m>>4)<<24
	if aNeg {
		w |= 1 << 13
	}
	if bNeg {
		w |= 1 << 14
	}
	if aMajor {
		w |= 1 << 15
	}
	if bMajor {
		w |= 1 << 16
	}
	return w
}

// MXF8InstDesc builds a 32-bit Blackwell tcgen05.mma kind::mxf8f6f4
// scale_vec::1X instruction descriptor (PTX ISA 9.4 Table 52) with E4M3 A/B,
// UE8M0 scales, M=128, and the given N, negation flags, and scale-factor IDs.
func MXF8InstDesc(n int, aNeg, bNeg bool, sfAID, sfBID uint8) uint32 {
	w := uint32(1)<<23 | uint32(n>>3)<<17 | uint32(1)<<27 |
		uint32(sfBID&3)<<4 | uint32(sfAID&3)<<29
	if aNeg {
		w |= 1 << 13
	}
	if bNeg {
		w |= 1 << 14
	}
	return w
}

// PackMXF8ScaleAtom places row i's four UE8M0 scale bytes (scale_factor_id 0..3)
// into CUTLASS Sm1xxBlockScaledConfig SfKMajorAtom layout (512 bytes per 128 rows).
// For N=256 B operands, rows 0..127 populate chunk 0 [0..511] (TMEM sfb_col..sfb_col+3)
// and rows 128..255 populate chunk 1 [512..1023] (TMEM sfb_col+4..sfb_col+7).
// The row must be nonnegative and img must contain the entire 512-byte chunk.
func PackMXF8ScaleAtom(img []byte, row int, scales [4]byte) {
	off := 512*(row/128) + 16*(row%32) + 4*((row%128)/32)
	copy(img[off:off+4], scales[:])
}

// EvalBF16DotNeg evaluates BF16Dot after applying pre-decode hardware sign-bit
// negation (a_neg / b_neg XOR 0x8000), matching umma_arith.h.
func EvalBF16DotNeg(a, b *[16]uint16, c uint32, aNeg, bNeg bool) uint32 {
	aa, bb := *a, *b
	if aNeg {
		for k := range aa {
			aa[k] ^= 0x8000
		}
	}
	if bNeg {
		for k := range bb {
			bb[k] ^= 0x8000
		}
	}
	return mmaarith.BF16Dot(&aa, &bb, c)
}

// EvalF16DotNeg evaluates F16Dot after applying pre-decode hardware sign-bit
// negation (a_neg / b_neg XOR 0x8000), matching umma_arith.h.
func EvalF16DotNeg(a, b *[16]uint16, c uint32, aNeg, bNeg bool) uint32 {
	aa, bb := *a, *b
	if aNeg {
		for k := range aa {
			aa[k] ^= 0x8000
		}
	}
	if bNeg {
		for k := range bb {
			bb[k] ^= 0x8000
		}
	}
	return mmaarith.F16Dot(&aa, &bb, c)
}

// EvalMXF8DotNeg evaluates MXF8Dot after applying pre-decode hardware sign-bit
// negation (a_neg / b_neg XOR 0x80), matching umma_arith.h.
func EvalMXF8DotNeg(a, b *[32]byte, scaleA, scaleB byte, c uint32, aNeg, bNeg bool) uint32 {
	aa, bb := *a, *b
	if aNeg {
		for k := range aa {
			aa[k] ^= 0x80
		}
	}
	if bNeg {
		for k := range bb {
			bb[k] ^= 0x80
		}
	}
	return mmaarith.MXF8Dot(&aa, &bb, scaleA, scaleB, c)
}

// SM103ProbeKernelsCUDA is the self-contained CUDA C++ source (NVRTC and nvcc
// compatible, zero external header dependencies) for Lane 6 GB300 (sm_103a) and
// B200 (sm_100a) tcgen05 hardware validation and differential fuzzing.
//
// Kernels:
//   - probe_f16_mma: single-instruction tcgen05.mma.cta_group::1.kind::f16
//     (BF16 or F16, M=128, N=256, K=16 = 32,768 independent dot products per block).
//   - probe_mxf8_mma: single-instruction tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X
//     (E4M3 x E4M3 with UE8M0 scales, M=128, N=256, K=32 = 32,768 independent dot products per block,
//     staging 1 A scale chunk and 2 B scale chunks via tcgen05.cp.cta_group::1.32x128b.warpx4).
//   - probe_lane5_desc_f16: Lane 5 hardware descriptor probe supporting M=64 Layout F
//     (IDESC_QK=0x04100490u), b_major=1 MN-major B under SWIZZLE_128B (IDESC_PV=0x04110490u),
//     multi-tile LBO stepping, and full 128-lane TMEM readback with 0x7fc00000 sentinel pre-fill.
const SM103ProbeKernelsCUDA = `// Self-contained Blackwell sm_100a / sm_103a tcgen05 hardware probe kernels.
// Compiles cleanly with NVRTC (-arch=sm_103a / sm_100a) or nvcc without external headers.
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

static __device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ uint32_t sw128(uint32_t off) {
    return off ^ (((off >> 7) & 7u) << 4);
}

static __device__ __forceinline__ uint64_t make_sdesc(const void* p, uint32_t lbo, uint32_t sbo, uint32_t layout) {
    const uint32_t s = smem_u32(p);
    return (uint64_t)((s >> 4) & 0x3fffu) |
           ((uint64_t)((lbo >> 4) & 0x3fffu) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3fffu) << 32) |
           (1ull << 46) |
           ((uint64_t)(layout & 7u) << 61);
}

static __device__ __forceinline__ uint64_t make_fa4_sdesc_128b(const void* p) {
    const uint32_t s = smem_u32(p);
    return (uint64_t)((s >> 4) & 0x3fffu) |
           (1ull << 16) |
           ((uint64_t)(1024u >> 4) << 32) |
           (1ull << 46) |
           (2ull << 61);
}

static __device__ __forceinline__ void tmem_alloc(uint32_t* slot, uint32_t ncols) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
        :: "r"(smem_u32(slot)), "r"(ncols) : "memory");
}

static __device__ __forceinline__ void tmem_dealloc(uint32_t taddr, uint32_t ncols) {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
        :: "r"(taddr), "r"(ncols) : "memory");
}

static __device__ __forceinline__ void mbar_init(uint64_t* mbar) {
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], 1;\n"
        "fence.mbarrier_init.release.cluster;"
        :: "r"(smem_u32(mbar)) : "memory");
}

static __device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    const uint32_t s = smem_u32(mbar);
    uint32_t done = 0;
    while (!done) {
        asm volatile(
            "{\n.reg .pred p;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "selp.u32 %0, 1, 0, p;\n}"
            : "=r"(done) : "r"(s), "r"(phase) : "memory");
    }
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

static __device__ __forceinline__ void tmem_commit(uint64_t* mbar) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
        :: "r"(smem_u32(mbar)) : "memory");
}

static __device__ __forceinline__ void tmem_st16(const uint32_t v[16], uint32_t taddr) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
        :: "r"(taddr),
           "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
           "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
           "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]),
           "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
        : "memory");
}

static __device__ __forceinline__ void tmem_ld16(uint32_t r[16], uint32_t taddr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
          "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr) : "memory");
}

static __device__ __forceinline__ void tmem_cp_scales_32x128b(uint32_t taddr, uint64_t sdesc) {
    asm volatile(
        "tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
        :: "r"(taddr), "l"(sdesc) : "memory");
}

static __device__ __forceinline__ void tmem_mma_f16(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t enable_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
        :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(enable_d) : "memory");
}

static __device__ __forceinline__ void tmem_mma_mxf8(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                                     uint32_t enable_d, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%5], [%6], p;\n}"
        :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(enable_d), "r"(sfa), "r"(sfb) : "memory");
}

static __device__ __forceinline__ void sync_before_mma() {
    asm volatile(
        "fence.proxy.async.shared::cta;\n"
        "tcgen05.wait::st.sync.aligned;\n"
        "tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

static __device__ __forceinline__ uint8_t* align_smem_1024(uint8_t* raw) {
    const uint32_t base = smem_u32(raw);
    const uint32_t pad = (1024u - (base & 1023u)) & 1023u;
    return raw + pad;
}

// Single-instruction kind::f16 (BF16 or F16) probe: M=128, N=256, K=16.
// Batches 128 x 256 = 32,768 independent dot products per block (blockIdx.x).
// Launch with: grid=(num_tiles,1,1), block=(128,1,1), shmem=16384.
extern "C" __global__ void __launch_bounds__(128) probe_f16_mma(
    const uint16_t* __restrict__ a_in, // [num_tiles, 128, 16]
    const uint16_t* __restrict__ b_in, // [num_tiles, 256, 16]
    const uint32_t* __restrict__ c_in, // [num_tiles, 128, 256]
    uint32_t idesc,
    uint32_t enable_d,
    uint32_t* __restrict__ d_out       // [num_tiles, 128, 256]
) {
    extern __shared__ uint8_t dyn_smem[];
    uint8_t* smem = align_smem_1024(dyn_smem);
    uint8_t* smem_a = smem;               // 4096 B (128 x 32 B)
    uint8_t* smem_b = smem + 4096;        // 8192 B (256 x 32 B)
    uint64_t* mbar  = (uint64_t*)(smem + 12288);
    uint32_t* slot  = (uint32_t*)(smem + 12296);

    const uint32_t tile = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;

    const uint16_t* a_tile = a_in + (size_t)tile * 128u * 16u;
    const uint16_t* b_tile = b_in + (size_t)tile * 256u * 16u;
    const uint32_t* c_tile = c_in + (size_t)tile * 128u * 256u;
    uint32_t* d_tile       = d_out + (size_t)tile * 128u * 256u;

    if (warp == 0) {
        tmem_alloc(slot, 256u);
    }
    if (tid == 0) {
        mbar_init(mbar);
    }

    // Pack A [128, 16] u16 and B [256, 16] u16 into no-swizzle K-major core matrices
    // (lbo=128, sbo=256: 8 rows x 32B = 256B per 8-row group).
    for (uint32_t idx = tid; idx < 128u * 16u; idx += 128u) {
        const uint32_t r = idx >> 4;
        const uint32_t byte_k = (idx & 15u) << 1;
        const uint32_t dst = (r >> 3) * 256u + (byte_k >> 4) * 128u + (r & 7u) * 16u + (byte_k & 15u);
        const uint16_t v = a_tile[idx];
        smem_a[dst]     = (uint8_t)(v & 0xffu);
        smem_a[dst + 1] = (uint8_t)(v >> 8);
    }
    for (uint32_t idx = tid; idx < 256u * 16u; idx += 128u) {
        const uint32_t r = idx >> 4;
        const uint32_t byte_k = (idx & 15u) << 1;
        const uint32_t dst = (r >> 3) * 256u + (byte_k >> 4) * 128u + (r & 7u) * 16u + (byte_k & 15u);
        const uint16_t v = b_tile[idx];
        smem_b[dst]     = (uint8_t)(v & 0xffu);
        smem_b[dst + 1] = (uint8_t)(v >> 8);
    }
    __syncthreads();

    const uint32_t tm = *slot;

    // Pre-load raw F32 accumulator bits C[128, 256] into TMEM via tcgen05.st.
    for (uint32_t col = 0; col < 256u; col += 16u) {
        uint32_t v[16];
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = c_tile[tid * 256u + col + j];
        }
        tmem_st16(v, ((warp * 32u) << 16) | (tm + col));
    }

    sync_before_mma();

    if (tid == 0) {
        const uint64_t da = make_sdesc(smem_a, 128u, 256u, 0u);
        const uint64_t db = make_sdesc(smem_b, 128u, 256u, 0u);
        tmem_mma_f16(tm, da, db, idesc, enable_d);
        tmem_commit(mbar);
    }
    mbar_wait(mbar, 0u);

    for (uint32_t col = 0; col < 256u; col += 16u) {
        uint32_t r[16];
        tmem_ld16(r, ((warp * 32u) << 16) | (tm + col));
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            d_tile[tid * 256u + col + j] = r[j];
        }
    }
    __syncthreads();
    if (warp == 0) {
        tmem_dealloc(tm, 256u);
    }
}

// Single-instruction kind::mxf8f6f4.block_scale.scale_vec::1X probe: M=128, N=256, K=32.
// Batches 128 x 256 = 32,768 independent E4M3/UE8M0 dot products per block (blockIdx.x),
// exercising N=256 two-chunk B scale-factor TMEM placement (sfb_col and sfb_col + 4).
// Launch with: grid=(num_tiles,1,1), block=(128,1,1), shmem=16384.
extern "C" __global__ void __launch_bounds__(128) probe_mxf8_mma(
    const uint8_t* __restrict__ a_in,   // [num_tiles, 128, 32]
    const uint8_t* __restrict__ b_in,   // [num_tiles, 256, 32]
    const uint8_t* __restrict__ sfa_in, // [num_tiles, 512]  (1 chunk: 128 rows)
    const uint8_t* __restrict__ sfb_in, // [num_tiles, 1024] (2 chunks: 256 rows)
    const uint32_t* __restrict__ c_in,  // [num_tiles, 128, 256]
    uint32_t idesc,
    uint32_t enable_d,
    uint32_t* __restrict__ d_out        // [num_tiles, 128, 256]
) {
    extern __shared__ uint8_t dyn_smem[];
    uint8_t* smem   = align_smem_1024(dyn_smem);
    uint8_t* smem_a = smem;               // 4096 B (128 x 32 B)
    uint8_t* smem_b = smem + 4096;        // 8192 B (256 x 32 B)
    uint8_t* smem_sa = smem + 12288;      // 512 B
    uint8_t* smem_sb = smem + 12800;      // 1024 B (2 x 512 B chunks)
    uint64_t* mbar  = (uint64_t*)(smem + 13824);
    uint32_t* slot  = (uint32_t*)(smem + 13832);

    const uint32_t tile = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;

    const uint8_t* a_tile   = a_in + (size_t)tile * 128u * 32u;
    const uint8_t* b_tile   = b_in + (size_t)tile * 256u * 32u;
    const uint8_t* sfa_tile = sfa_in + (size_t)tile * 512u;
    const uint8_t* sfb_tile = sfb_in + (size_t)tile * 1024u;
    const uint32_t* c_tile  = c_in + (size_t)tile * 128u * 256u;
    uint32_t* d_tile        = d_out + (size_t)tile * 128u * 256u;

    if (warp == 0) {
        tmem_alloc(slot, 512u);
    }
    if (tid == 0) {
        mbar_init(mbar);
    }

    for (uint32_t idx = tid; idx < 128u * 32u; idx += 128u) {
        const uint32_t r = idx >> 5;
        const uint32_t k = idx & 31u;
        const uint32_t dst = (r >> 3) * 256u + (k >> 4) * 128u + (r & 7u) * 16u + (k & 15u);
        smem_a[dst] = a_tile[idx];
    }
    for (uint32_t idx = tid; idx < 256u * 32u; idx += 128u) {
        const uint32_t r = idx >> 5;
        const uint32_t k = idx & 31u;
        const uint32_t dst = (r >> 3) * 256u + (k >> 4) * 128u + (r & 7u) * 16u + (k & 15u);
        smem_b[dst] = b_tile[idx];
    }
    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        smem_sa[idx] = sfa_tile[idx];
    }
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        smem_sb[idx] = sfb_tile[idx];
    }
    __syncthreads();

    const uint32_t tm = *slot;
    const uint32_t sfa_col = tm + 256u;
    const uint32_t sfb_col = tm + 260u;

    // Pre-load raw F32 accumulator bits C[128, 256] into TMEM via tcgen05.st.
    for (uint32_t col = 0; col < 256u; col += 16u) {
        uint32_t v[16];
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = c_tile[tid * 256u + col + j];
        }
        tmem_st16(v, ((warp * 32u) << 16) | (tm + col));
    }

    sync_before_mma();

    if (tid == 0) {
        // Stage 1 A scale chunk (4 TMEM cols) and 2 B scale chunks (8 TMEM cols for N=256).
        tmem_cp_scales_32x128b(sfa_col, make_sdesc(smem_sa, 128u, 128u, 0u));
        tmem_cp_scales_32x128b(sfb_col, make_sdesc(smem_sb, 128u, 128u, 0u));
        tmem_cp_scales_32x128b(sfb_col + 4u, make_sdesc(smem_sb + 512, 128u, 128u, 0u));

        const uint64_t da = make_sdesc(smem_a, 128u, 256u, 0u);
        const uint64_t db = make_sdesc(smem_b, 128u, 256u, 0u);
        tmem_mma_mxf8(tm, da, db, idesc, enable_d, sfa_col, sfb_col);
        tmem_commit(mbar);
    }
    mbar_wait(mbar, 0u);

    for (uint32_t col = 0; col < 256u; col += 16u) {
        uint32_t r[16];
        tmem_ld16(r, ((warp * 32u) << 16) | (tm + col));
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            d_tile[tid * 256u + col + j] = r[j];
        }
    }
    __syncthreads();
    if (warp == 0) {
        tmem_dealloc(tm, 512u);
    }
}

// Lane 5 hardware descriptor probe: exercises M=64 Layout F (IDESC_QK=0x04100490u),
// b_major=1 MN-major B under SWIZZLE_128B (IDESC_PV=0x04110490u), multi-tile LBO
// stepping, and reads back all 128 TMEM lanes x N columns (with 0x7fc00000 sentinel
// pre-fill so untouched Layout F lanes match hostemu byte-for-byte).
// Launch with: grid=(1,1,1), block=(128,1,1), shmem=40960.
extern "C" __global__ void __launch_bounds__(128) probe_lane5_desc_f16(
    const uint16_t* __restrict__ a_in, // [m, k_total]
    const uint16_t* __restrict__ b_in, // K-major: [n, k_total]; MN-major: [k_total, n]
    uint32_t idesc,
    int m, int n, int k_steps,
    int swizzle_a, int swizzle_b,
    int b_mn_major,
    uint32_t* __restrict__ out_lanes   // [128, n]
) {
    extern __shared__ uint8_t dyn_smem[];
    uint8_t* smem   = align_smem_1024(dyn_smem);
    uint8_t* smem_a = smem;            // 16384 B (up to 128 x 64 x 2)
    uint8_t* smem_b = smem + 16384;    // 16384 B (up to 128 x 64 x 2)
    uint64_t* mbar  = (uint64_t*)(smem + 32768);
    uint32_t* slot  = (uint32_t*)(smem + 32776);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const int k_total   = k_steps * 16;

    if (warp == 0) {
        tmem_alloc(slot, 256u);
    }
    if (tid == 0) {
        mbar_init(mbar);
    }

    // Populate A [m, k_total] K-major.
    const uint32_t a_sbo_none = (uint32_t)(k_steps * 2 * 128);
    for (int idx = (int)tid; idx < m * k_total; idx += 128) {
        const int r = idx / k_total, k = idx % k_total;
        uint32_t dst;
        if (swizzle_a) {
            dst = sw128((uint32_t)(r / 8) * 1024u + (uint32_t)(r % 8) * 128u + (uint32_t)(2 * k));
        } else {
            const int b = 2 * k;
            dst = (uint32_t)(r / 8) * a_sbo_none + (uint32_t)(b / 16) * 128u + (uint32_t)(r % 8) * 16u + (uint32_t)(b % 16);
        }
        const uint16_t v = a_in[idx];
        smem_a[dst]     = (uint8_t)(v & 0xffu);
        smem_a[dst + 1] = (uint8_t)(v >> 8);
    }

    // Populate B (K-major or MN-major).
    const uint32_t b_sbo_none_k  = (uint32_t)(k_steps * 2 * 128);
    const uint32_t n_tiles_128   = (uint32_t)((n * 2 + 127) / 128);
    const uint32_t b_lbo_128_mn  = (uint32_t)(k_total * 128);
    const uint32_t b_sbo_none_mn = (uint32_t)((n * 2 / 16) * 128);
    if (!b_mn_major) {
        for (int idx = (int)tid; idx < n * k_total; idx += 128) {
            const int r = idx / k_total, k = idx % k_total;
            uint32_t dst;
            if (swizzle_b) {
                dst = sw128((uint32_t)(r / 8) * 1024u + (uint32_t)(r % 8) * 128u + (uint32_t)(2 * k));
            } else {
                const int b = 2 * k;
                dst = (uint32_t)(r / 8) * b_sbo_none_k + (uint32_t)(b / 16) * 128u + (uint32_t)(r % 8) * 16u + (uint32_t)(b % 16);
            }
            const uint16_t v = b_in[idx];
            smem_b[dst]     = (uint8_t)(v & 0xffu);
            smem_b[dst + 1] = (uint8_t)(v >> 8);
        }
    } else {
        for (int idx = (int)tid; idx < k_total * n; idx += 128) {
            const int k = idx / n, col = idx % n;
            const uint32_t mn_b = (uint32_t)(2 * col);
            uint32_t dst;
            if (swizzle_b) {
                const uint32_t strip = mn_b / 128u;
                const uint32_t in_strip = mn_b % 128u;
                dst = strip * b_lbo_128_mn + sw128((uint32_t)(k / 8) * 1024u + (uint32_t)(k % 8) * 128u + in_strip);
            } else {
                dst = (uint32_t)(k / 8) * b_sbo_none_mn + (mn_b / 16u) * 128u + (uint32_t)(k % 8) * 16u + (mn_b % 16u);
            }
            const uint16_t v = b_in[idx];
            smem_b[dst]     = (uint8_t)(v & 0xffu);
            smem_b[dst + 1] = (uint8_t)(v >> 8);
        }
    }
    __syncthreads();

    const uint32_t tm = *slot;

    // Pre-fill all 128 TMEM lanes x n cols with sentinel 0x7fc00000u so untouched
    // Layout F lanes match hostemu's freshly allocated TMEM sentinel verbatim.
    for (int col = 0; col < n; col += 16) {
        uint32_t v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = 0x7fc00000u;
        tmem_st16(v, ((warp * 32u) << 16) | (tm + (uint32_t)col));
    }

    sync_before_mma();

    if (tid == 0) {
        const uint64_t da_base = swizzle_a
            ? make_fa4_sdesc_128b(smem_a)
            : make_sdesc(smem_a, 128u, a_sbo_none, 0u);
        uint64_t db_base;
        if (!b_mn_major) {
            db_base = swizzle_b
                ? make_fa4_sdesc_128b(smem_b)
                : make_sdesc(smem_b, 128u, b_sbo_none_k, 0u);
        } else if (swizzle_b && n_tiles_128 == 1u) {
            db_base = make_fa4_sdesc_128b(smem_b);
        } else {
            const uint32_t lbo_b = swizzle_b ? b_lbo_128_mn : 128u;
            const uint32_t sbo_b = swizzle_b ? 1024u : b_sbo_none_mn;
            db_base = make_sdesc(smem_b, lbo_b, sbo_b, swizzle_b ? 2u : 0u);
        }

        for (int ks = 0; ks < k_steps; ++ks) {
            const uint64_t da = swizzle_a
                ? (da_base + (uint64_t)(ks * 2))
                : make_sdesc(smem_a + ks * 256, 128u, a_sbo_none, 0u);
            uint64_t db;
            if (!b_mn_major) {
                db = swizzle_b
                    ? (db_base + (uint64_t)(ks * 2))
                    : make_sdesc(smem_b + ks * 256, 128u, b_sbo_none_k, 0u);
            } else if (swizzle_b) {
                db = db_base + (uint64_t)(ks * 128);
            } else {
                db = make_sdesc(smem_b + (uint32_t)(ks * 2) * b_sbo_none_mn, 128u, b_sbo_none_mn, 0u);
            }
            tmem_mma_f16(tm, da, db, idesc, ks > 0 ? 1u : 0u);
        }
        tmem_commit(mbar);
    }
    mbar_wait(mbar, 0u);

    for (int col = 0; col < n; col += 16) {
        uint32_t r[16];
        tmem_ld16(r, ((warp * 32u) << 16) | (tm + (uint32_t)col));
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out_lanes[(int)tid * n + col + j] = r[j];
        }
    }
    __syncthreads();
    if (warp == 0) {
        tmem_dealloc(tm, 256u);
    }
}
`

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

// -----------------------------------------------------------------------------
// Stage 6A Preregistered Hypothesis Schema & Deterministic Generator
// -----------------------------------------------------------------------------

// SM103PreregisteredFile holds all Stage 6A preregistered predictions committed
// before any GB300 (sm_103a) hardware execution.
type SM103PreregisteredFile struct {
	SchemaVersion int                      `json:"schema_version"`
	Provenance    string                   `json:"provenance"`
	TargetArch    string                   `json:"target_arch"`
	ModelPackage  string                   `json:"model_package"`
	B200VectorCnt int                      `json:"b200_frozen_vector_count"`
	BF16          []SM103U16Probe          `json:"bf16"`
	F16           []SM103U16Probe          `json:"f16"`
	MXF8          []SM103MXF8Probe         `json:"mxf8"`
	N256TwoChunk  []SM103N256TwoChunkProbe `json:"mxf8_n256_two_chunk"`
	Lane5Desc     []SM103Lane5DescProbe    `json:"lane5_descriptor_probes"`
}

// SM103U16Probe is one preregistered BF16 or F16 kind::f16 scalar probe.
type SM103U16Probe struct {
	Name         string   `json:"name"`
	Category     string   `json:"category"` // "b200_frozen", "negation_edge", "window_boundary"
	A            []string `json:"a"`
	B            []string `json:"b"`
	C            string   `json:"c"`
	ANeg         bool     `json:"a_neg,omitempty"`
	BNeg         bool     `json:"b_neg,omitempty"`
	B200Expected string   `json:"b200_expected,omitempty"`
	Expected     string   `json:"expected"`
	Note         string   `json:"note,omitempty"`
}

// SM103MXF8Probe is one preregistered MXF8 E4M3/UE8M0 scalar probe.
type SM103MXF8Probe struct {
	Name         string   `json:"name"`
	Category     string   `json:"category"` // "b200_frozen", "negation_edge", "ue8m0_boundary", "window_boundary"
	A            []string `json:"a"`
	B            []string `json:"b"`
	ScaleA       string   `json:"scale_a"`
	ScaleB       string   `json:"scale_b"`
	ScaleAID     uint8    `json:"scale_a_id,omitempty"`
	ScaleBID     uint8    `json:"scale_b_id,omitempty"`
	TargetNCol   int      `json:"target_n_col,omitempty"` // >=128 forces B scale chunk 1 (sfb_col+4)
	C            string   `json:"c"`
	ANeg         bool     `json:"a_neg,omitempty"`
	BNeg         bool     `json:"b_neg,omitempty"`
	B200Expected string   `json:"b200_expected,omitempty"`
	Expected     string   `json:"expected"`
	Note         string   `json:"note,omitempty"`
}

// MXF8CurrentWord evaluates the current reference for a frozen MXF8 probe.
func MXF8CurrentWord(p SM103MXF8Probe) (uint32, error) {
	if len(p.A) != 32 || len(p.B) != 32 {
		return 0, fmt.Errorf("%s: expected 32 elements per operand", p.Name)
	}
	var a, b [32]byte
	for i := range a {
		var err error
		a[i], err = ParseHexU8(p.A[i])
		if err != nil {
			return 0, err
		}
		b[i], err = ParseHexU8(p.B[i])
		if err != nil {
			return 0, err
		}
	}
	sa, err := ParseHexU8(p.ScaleA)
	if err != nil {
		return 0, err
	}
	sb, err := ParseHexU8(p.ScaleB)
	if err != nil {
		return 0, err
	}
	c, err := ParseHexU32(p.C)
	if err != nil {
		return 0, err
	}
	return EvalMXF8DotNeg(&a, &b, sa, sb, c, p.ANeg, p.BNeg), nil
}

// SM103SampleCell records a single preregistered (row/lane, col) output word.
type SM103SampleCell struct {
	RowOrLane int    `json:"row_or_lane"`
	Col       int    `json:"col"`
	Expected  string `json:"expected"`
	Note      string `json:"note,omitempty"`
}

// SM103N256TwoChunkProbe preregisters a full 128 x 256 MXF8 tile verifying both
// B scale-factor chunks (n=0..127 in sfb_col..sfb_col+3, n=128..255 in sfb_col+4..sfb_col+7).
type SM103N256TwoChunkProbe struct {
	Name           string            `json:"name"`
	Seed           uint64            `json:"seed"`
	M              int               `json:"m"`
	N              int               `json:"n"`
	ScaleID        uint8             `json:"scale_id"`
	IDesc          string            `json:"idesc"`
	ExpectedSHA256 string            `json:"expected_sha256"`
	SampleCells    []SM103SampleCell `json:"sample_cells"`
	Note           string            `json:"note,omitempty"`
}

// SM103Lane5DescProbe preregisters a Lane 5 hardware descriptor tile comparing
// mmaarith, hostemu (umma.h), and sm_103a hardware across all 128 TMEM lanes x N cols.
type SM103Lane5DescProbe struct {
	Name                   string            `json:"name"`
	Seed                   uint64            `json:"seed"`
	IDesc                  string            `json:"idesc"`
	M                      int               `json:"m"`
	N                      int               `json:"n"`
	KSteps                 int               `json:"k_steps"`
	BF16                   bool              `json:"bf16"`
	SwizzleA               bool              `json:"swizzle_a"`
	SwizzleB               bool              `json:"swizzle_b"`
	BMNMajor               bool              `json:"b_mn_major"`
	ExpectedAllLanesSHA256 string            `json:"expected_all_lanes_sha256"`
	SampleLanes            []SM103SampleCell `json:"sample_lanes"`
	Note                   string            `json:"note,omitempty"`
}

// ParseHexU8 parses a hex or decimal uint8 string.
func ParseHexU8(s string) (byte, error) {
	v, err := strconv.ParseUint(s, 0, 8)
	return byte(v), err
}

// ParseHexU16 parses a hex or decimal uint16 string.
func ParseHexU16(s string) (uint16, error) {
	v, err := strconv.ParseUint(s, 0, 16)
	return uint16(v), err
}

// ParseHexU32 parses a hex or decimal uint32 string.
func ParseHexU32(s string) (uint32, error) {
	v, err := strconv.ParseUint(s, 0, 32)
	return uint32(v), err
}

// HashUint32LE computes the lowercase hex SHA-256 of words encoded in little-endian.
func HashUint32LE(words []uint32) string {
	h := sha256.New()
	var buf [4]byte
	for _, w := range words {
		binary.LittleEndian.PutUint32(buf[:], w)
		_, _ = h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func fmtU8(v byte) string    { return fmt.Sprintf("0x%02x", v) }
func fmtU16(v uint16) string { return fmt.Sprintf("0x%04x", v) }
func fmtU32(v uint32) string { return fmt.Sprintf("0x%08x", v) }

func hexSliceU16(v [16]uint16) []string {
	out := make([]string, 16)
	for i, x := range v {
		out[i] = fmtU16(x)
	}
	return out
}

func hexSliceU8(v [32]byte) []string {
	out := make([]string, 32)
	for i, x := range v {
		out[i] = fmtU8(x)
	}
	return out
}

// BuildSM103Preregistered constructs the complete Stage 6A preregistered
// prediction suite from b200_hardware_vectors.json and mmaarith.{BF16Dot,F16Dot,MXF8Dot}.
func BuildSM103Preregistered(b200JSON []byte) (*SM103PreregisteredFile, error) {
	var b200 struct {
		BF16 []struct {
			Name     string   `json:"name"`
			A        []string `json:"a"`
			B        []string `json:"b"`
			C        string   `json:"c"`
			Expected string   `json:"expected"`
			Note     string   `json:"note"`
		} `json:"bf16"`
		F16 []struct {
			Name     string   `json:"name"`
			A        []string `json:"a"`
			B        []string `json:"b"`
			C        string   `json:"c"`
			Expected string   `json:"expected"`
			Note     string   `json:"note"`
		} `json:"f16"`
		MXF8 []struct {
			Name     string   `json:"name"`
			A        []string `json:"a"`
			B        []string `json:"b"`
			ScaleA   string   `json:"scale_a"`
			ScaleB   string   `json:"scale_b"`
			C        string   `json:"c"`
			Expected string   `json:"expected"`
			Note     string   `json:"note"`
		} `json:"mxf8"`
	}
	if err := json.Unmarshal(b200JSON, &b200); err != nil {
		return nil, fmt.Errorf("unmarshal b200_hardware_vectors.json: %w", err)
	}

	out := &SM103PreregisteredFile{
		SchemaVersion: PreregisteredSchemaVersion,
		Provenance:    PreregisteredProvenance,
		TargetArch:    "sm_103a",
		ModelPackage:  "github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith",
		B200VectorCnt: len(b200.BF16) + len(b200.F16) + len(b200.MXF8),
	}

	// 1a. All 8 frozen B200 BF16 vectors.
	for _, v := range b200.BF16 {
		var a, b [16]uint16
		for i := range 16 {
			var err error
			if a[i], err = ParseHexU16(v.A[i]); err != nil {
				return nil, fmt.Errorf("%s a[%d]: %w", v.Name, i, err)
			}
			if b[i], err = ParseHexU16(v.B[i]); err != nil {
				return nil, fmt.Errorf("%s b[%d]: %w", v.Name, i, err)
			}
		}
		c, err := ParseHexU32(v.C)
		if err != nil {
			return nil, fmt.Errorf("%s c: %w", v.Name, err)
		}
		exp := mmaarith.BF16Dot(&a, &b, c)
		out.BF16 = append(out.BF16, SM103U16Probe{
			Name:         v.Name,
			Category:     "b200_frozen",
			A:            v.A,
			B:            v.B,
			C:            fmtU32(c),
			B200Expected: v.Expected,
			Expected:     fmtU32(exp),
			Note:         v.Note,
		})
	}

	// 1b. BF16 negation edge cases (Review item #8: a_neg/b_neg on NaN, +0, -0, Inf, finite)
	// plus signature 25-bit window / -133 subnormal clamp / RZ boundary probes.
	addBF16 := func(name, category string, a, b [16]uint16, c uint32, aNeg, bNeg bool, note string) {
		exp := EvalBF16DotNeg(&a, &b, c, aNeg, bNeg)
		out.BF16 = append(out.BF16, SM103U16Probe{
			Name:     name,
			Category: category,
			A:        hexSliceU16(a),
			B:        hexSliceU16(b),
			C:        fmtU32(c),
			ANeg:     aNeg,
			BNeg:     bNeg,
			Expected: fmtU32(exp),
			Note:     note,
		})
	}
	addBF16("bf16-aneg-pos-qnan", "negation_edge",
		[16]uint16{0x7fc0}, [16]uint16{0x3f80}, 0, true, false,
		"a_neg on +qNaN must still yield CanonicalNaN 0x7fffffff")
	addBF16("bf16-aneg-neg-qnan", "negation_edge",
		[16]uint16{0xffc0}, [16]uint16{0x3f80}, 0, true, false,
		"a_neg on -qNaN must still yield CanonicalNaN 0x7fffffff")
	addBF16("bf16-bneg-pos-snan", "negation_edge",
		[16]uint16{0x3f80}, [16]uint16{0x7f81}, 0, false, true,
		"b_neg on +sNaN must still yield CanonicalNaN 0x7fffffff")
	addBF16("bf16-abneg-qnan-pair", "negation_edge",
		[16]uint16{0x7fc1}, [16]uint16{0xffc2}, 0, true, true,
		"a_neg+b_neg on NaN operands must yield CanonicalNaN 0x7fffffff")
	addBF16("bf16-aneg-pos-zero-c-pos-zero", "negation_edge",
		[16]uint16{0x0000}, [16]uint16{0x0000}, 0x00000000, true, false,
		"a_neg on +0 x +0 with C=+0 canonicalizes to +0")
	addBF16("bf16-aneg-pos-zero-c-neg-zero", "negation_edge",
		[16]uint16{0x0000}, [16]uint16{0x3f80}, 0x80000000, true, false,
		"a_neg on +0 x +1 with C=-0 canonicalizes to +0")
	addBF16("bf16-aneg-neg-zero-c-neg-zero", "negation_edge",
		[16]uint16{0x8000}, [16]uint16{0x3f80}, 0x80000000, true, false,
		"a_neg on -0 x +1 with C=-0 canonicalizes to +0")
	addBF16("bf16-bneg-pos-zero-c-neg-zero", "negation_edge",
		[16]uint16{0x3f80}, [16]uint16{0x0000}, 0x80000000, false, true,
		"b_neg on +1 x +0 with C=-0 canonicalizes to +0")
	addBF16("bf16-abneg-neg-zero-c-neg-zero", "negation_edge",
		[16]uint16{0x8000}, [16]uint16{0x8000}, 0x80000000, true, true,
		"a_neg+b_neg on -0 x -0 with C=-0 canonicalizes to +0")
	addBF16("bf16-aneg-pos-inf", "negation_edge",
		[16]uint16{0x7f80}, [16]uint16{0x3f80}, 0, true, false,
		"a_neg flips +Inf * +1 to -Inf (proves hardware a_neg bit active)")
	addBF16("bf16-abneg-pos-inf", "negation_edge",
		[16]uint16{0x7f80}, [16]uint16{0x3f80}, 0, true, true,
		"a_neg+b_neg cancels on +Inf * +1 -> +Inf")
	addBF16("bf16-aneg-finite", "negation_edge",
		[16]uint16{0x3f80}, [16]uint16{0x4000}, 0x40400000, true, false,
		"-(1.0 * 2.0) + 3.0 = 1.0")
	addBF16("bf16-bneg-finite", "negation_edge",
		[16]uint16{0x3f80}, [16]uint16{0x4000}, 0x40400000, false, true,
		"1.0 * (-2.0) + 3.0 = 1.0")
	addBF16("bf16-abneg-finite", "negation_edge",
		[16]uint16{0x3f80}, [16]uint16{0x4000}, 0x40400000, true, true,
		"(-1.0) * (-2.0) + 3.0 = 5.0")
	// Signature BF16 arithmetic boundaries:
	addBF16("bf16-window-25bit-kept-26bit-dropped", "window_boundary",
		[16]uint16{0x3f80, 0xbf80, 0x3300, 0x3280},
		[16]uint16{0x3f80, 0x3f80, 0x3f80, 0x3f80},
		0, false, false,
		"1.0 - 1.0 + 2^-25 (kept) + 2^-26 (dropped) = 2^-25")
	addBF16("bf16-rz-not-rne-tie", "window_boundary",
		[16]uint16{0x3f80, 0x3300, 0x3300, 0x3300},
		[16]uint16{0x3f80, 0x3f80, 0x3f80, 0x3f80},
		0, false, false,
		"1.0 + 3*2^-25 truncates to 1.0 (RZ) rather than rounding up (RNE)")
	addBF16("bf16-subnormal-clamp-minus133", "window_boundary",
		// Product 0: 2^-68 * 2^-68 = 2^-136 (raw=-136 < -133).
		// Product 1: 2^-70 * 2^-70 = 2^-140 (raw=-140).
		// Product 2: -2^-75 * 2^-83 = -2^-158 (below q=-133-25=-158? wait: exact -158 kept, -159 dropped!).
		// Use clean exact -133 clamp witness:
		// a0=2^-70 (0x1c80), b0=2^-65 (0x1f00) => +2^-135 (raw=-135)
		// a1=-2^-70 (0x9c80), b1=2^-65 (0x1f00) => -2^-135 (cancels)
		// a2=2^-79 (0x1800), b2=2^-79 (0x1800) => +2^-158 (raw=-158 == -133-25, kept if clamp=-133)
		// a3=2^-79 (0x1800), b3=2^-80 (0x1780) => +2^-159 (dropped if clamp=-133, kept if no clamp)
		// Wait: 2^-158 underflows F32 min subnormal 2^-149! To observe -133 clamp in F32 output,
		// put +2^-149 in a2*b2 (2^-74 * 2^-75 = 2^-149) and -2^-159 in a3*b3 (2^-79 * -2^-80):
		// With clamp=-133: q=-158, -2^-159 truncates to 0, sum = +2^-149 (0x00000001).
		// Without clamp: maxRaw=-135 -> q=-160, -2^-159 survives, sum = 2^-149 - 2^-159 -> RZ 0x00000000!
		[16]uint16{0x1c80, 0x9c80, 0x1a80, 0x9800},
		[16]uint16{0x1f00, 0x1f00, 0x1a00, 0x1780},
		0, false, false,
		"Discriminates BF16 -133 window floor (0x00000001) from unclamped window (0x00000000)")

	// 2a. All 7 frozen B200 F16 vectors.
	for _, v := range b200.F16 {
		var a, b [16]uint16
		for i := range 16 {
			var err error
			if a[i], err = ParseHexU16(v.A[i]); err != nil {
				return nil, fmt.Errorf("%s a[%d]: %w", v.Name, i, err)
			}
			if b[i], err = ParseHexU16(v.B[i]); err != nil {
				return nil, fmt.Errorf("%s b[%d]: %w", v.Name, i, err)
			}
		}
		c, err := ParseHexU32(v.C)
		if err != nil {
			return nil, fmt.Errorf("%s c: %w", v.Name, err)
		}
		exp := mmaarith.F16Dot(&a, &b, c)
		out.F16 = append(out.F16, SM103U16Probe{
			Name:         v.Name,
			Category:     "b200_frozen",
			A:            v.A,
			B:            v.B,
			C:            fmtU32(c),
			B200Expected: v.Expected,
			Expected:     fmtU32(exp),
			Note:         v.Note,
		})
	}

	// 2b. F16 negation edge cases + window boundary probes.
	addF16 := func(name, category string, a, b [16]uint16, c uint32, aNeg, bNeg bool, note string) {
		exp := EvalF16DotNeg(&a, &b, c, aNeg, bNeg)
		out.F16 = append(out.F16, SM103U16Probe{
			Name:     name,
			Category: category,
			A:        hexSliceU16(a),
			B:        hexSliceU16(b),
			C:        fmtU32(c),
			ANeg:     aNeg,
			BNeg:     bNeg,
			Expected: fmtU32(exp),
			Note:     note,
		})
	}
	addF16("f16-aneg-pos-qnan", "negation_edge",
		[16]uint16{0x7e00}, [16]uint16{0x3c00}, 0, true, false,
		"a_neg on F16 +qNaN must yield CanonicalNaN 0x7fffffff")
	addF16("f16-bneg-neg-qnan", "negation_edge",
		[16]uint16{0x3c00}, [16]uint16{0xfe01}, 0, false, true,
		"b_neg on F16 -qNaN must yield CanonicalNaN 0x7fffffff")
	addF16("f16-aneg-pos-zero-c-neg-zero", "negation_edge",
		[16]uint16{0x0000}, [16]uint16{0x3c00}, 0x80000000, true, false,
		"a_neg on F16 +0 x +1 with C=-0 canonicalizes to +0")
	addF16("f16-bneg-neg-zero-c-neg-zero", "negation_edge",
		[16]uint16{0x8000}, [16]uint16{0x8000}, 0x80000000, false, true,
		"b_neg on F16 -0 x -0 with C=-0 canonicalizes to +0")
	addF16("f16-abneg-mixed-zero-c-neg-zero", "negation_edge",
		[16]uint16{0x0000}, [16]uint16{0x8000}, 0x80000000, true, true,
		"a_neg+b_neg on F16 +0 x -0 with C=-0 canonicalizes to +0")
	addF16("f16-aneg-pos-inf", "negation_edge",
		[16]uint16{0x7c00}, [16]uint16{0x3c00}, 0, true, false,
		"a_neg flips F16 +Inf * +1 to -Inf")
	addF16("f16-aneg-finite", "negation_edge",
		[16]uint16{0x3c00}, [16]uint16{0x4000}, 0x40400000, true, false,
		"F16 -(1.0 * 2.0) + 3.0 = 1.0")
	addF16("f16-abneg-finite", "negation_edge",
		[16]uint16{0x3c00}, [16]uint16{0x4000}, 0x40400000, true, true,
		"F16 (-1.0) * (-2.0) + 3.0 = 5.0")
	addF16("f16-window-25bit-kept-26bit-dropped", "window_boundary",
		[16]uint16{0x3c00, 0xbc00, 0x0800, 0x0800},
		[16]uint16{0x3c00, 0x3c00, 0x0c00, 0x0800},
		0, false, false,
		"F16 1.0 - 1.0 + 2^-25 (kept) + 2^-26 (dropped) = 2^-25")

	// 3a. All 7 frozen B200 MXF8 vectors.
	for _, v := range b200.MXF8 {
		var a, b [32]byte
		for i := range 32 {
			var err error
			if a[i], err = ParseHexU8(v.A[i]); err != nil {
				return nil, fmt.Errorf("%s a[%d]: %w", v.Name, i, err)
			}
			if b[i], err = ParseHexU8(v.B[i]); err != nil {
				return nil, fmt.Errorf("%s b[%d]: %w", v.Name, i, err)
			}
		}
		sa, err := ParseHexU8(v.ScaleA)
		if err != nil {
			return nil, fmt.Errorf("%s scale_a: %w", v.Name, err)
		}
		sb, err := ParseHexU8(v.ScaleB)
		if err != nil {
			return nil, fmt.Errorf("%s scale_b: %w", v.Name, err)
		}
		c, err := ParseHexU32(v.C)
		if err != nil {
			return nil, fmt.Errorf("%s c: %w", v.Name, err)
		}
		exp := mmaarith.MXF8Dot(&a, &b, sa, sb, c)
		out.MXF8 = append(out.MXF8, SM103MXF8Probe{
			Name:         v.Name,
			Category:     "b200_frozen",
			A:            v.A,
			B:            v.B,
			ScaleA:       fmtU8(sa),
			ScaleB:       fmtU8(sb),
			C:            fmtU32(c),
			B200Expected: v.Expected,
			Expected:     fmtU32(exp),
			Note:         v.Note,
		})
	}

	// 3b. MXF8 negation edge cases (Review item #8) + UE8M0 boundary scales (0x00, 0x01, 0xfe, 0xff)
	// + chunk-1 N>=128 scale placement probes!
	var allOne, allNegOne, allMinSub [32]byte
	for i := range 32 {
		allOne[i] = 0x38    // E4M3 +1.0
		allNegOne[i] = 0xb8 // E4M3 -1.0
		allMinSub[i] = 0x01 // E4M3 2^-9
	}
	addMXF8 := func(name, category string, a, b [32]byte, sa, sb byte, sfAID, sfBID uint8, targetNCol int, c uint32, aNeg, bNeg bool, note string) {
		exp := EvalMXF8DotNeg(&a, &b, sa, sb, c, aNeg, bNeg)
		out.MXF8 = append(out.MXF8, SM103MXF8Probe{
			Name:       name,
			Category:   category,
			A:          hexSliceU8(a),
			B:          hexSliceU8(b),
			ScaleA:     fmtU8(sa),
			ScaleB:     fmtU8(sb),
			ScaleAID:   sfAID,
			ScaleBID:   sfBID,
			TargetNCol: targetNCol,
			C:          fmtU32(c),
			ANeg:       aNeg,
			BNeg:       bNeg,
			Expected:   fmtU32(exp),
			Note:       note,
		})
	}

	// Negation edge cases for MXF8 E4M3:
	addMXF8("mxf8-aneg-pos-nan", "negation_edge",
		[32]byte{0x7f}, [32]byte{0x38}, 0x7f, 0x7f, 0, 0, 0, 0, true, false,
		"a_neg on E4M3 +NaN (0x7f) must yield CanonicalNaN 0x7fffffff")
	addMXF8("mxf8-aneg-neg-nan", "negation_edge",
		[32]byte{0xff}, [32]byte{0x38}, 0x7f, 0x7f, 0, 0, 0, 0, true, false,
		"a_neg on E4M3 -NaN (0xff) must yield CanonicalNaN 0x7fffffff")
	addMXF8("mxf8-bneg-pos-nan", "negation_edge",
		[32]byte{0x38}, [32]byte{0x7f}, 0x7f, 0x7f, 0, 0, 0, 0, false, true,
		"b_neg on E4M3 +NaN (0x7f) must yield CanonicalNaN 0x7fffffff")
	addMXF8("mxf8-aneg-pos-zero-c-neg-zero", "negation_edge",
		[32]byte{0x00}, [32]byte{0x38}, 0x7f, 0x7f, 0, 0, 0, 0x80000000, true, false,
		"a_neg on E4M3 +0 x +1 with C=-0 canonicalizes to +0")
	addMXF8("mxf8-bneg-neg-zero-c-neg-zero", "negation_edge",
		[32]byte{0x38}, [32]byte{0x80}, 0x7f, 0x7f, 0, 0, 0, 0x80000000, false, true,
		"b_neg on E4M3 +1 x -0 with C=-0 canonicalizes to +0")
	addMXF8("mxf8-abneg-neg-zero-c-neg-zero", "negation_edge",
		[32]byte{0x80}, [32]byte{0x80}, 0x7f, 0x7f, 0, 0, 0, 0x80000000, true, true,
		"a_neg+b_neg on E4M3 -0 x -0 with C=-0 canonicalizes to +0")
	addMXF8("mxf8-aneg-finite", "negation_edge",
		[32]byte{0x38}, [32]byte{0x40}, 0x7f, 0x7f, 0, 0, 0, 0x40400000, true, false,
		"MXF8 -(1.0 * 2.0) + 3.0 = 1.0")
	addMXF8("mxf8-bneg-finite", "negation_edge",
		[32]byte{0x38}, [32]byte{0x40}, 0x7f, 0x7f, 0, 0, 0, 0x40400000, false, true,
		"MXF8 1.0 * (-2.0) + 3.0 = 1.0")
	addMXF8("mxf8-abneg-finite", "negation_edge",
		[32]byte{0x38}, [32]byte{0x40}, 0x7f, 0x7f, 0, 0, 0, 0x40400000, true, true,
		"MXF8 (-1.0) * (-2.0) + 3.0 = 5.0")

	// UE8M0 boundary scales (0x00, 0x01, 0xfe, 0xff) across chunk 0 and chunk 1 (target_n_col >= 128):
	addMXF8("mxf8-ue8m0-00-00-underflow", "ue8m0_boundary",
		allNegOne, allOne, 0x00, 0x00, 0, 0, 0, 0, false, false,
		"UE8M0 (0x00, 0x00) negative underflow canonicalizes to +0")
	addMXF8("mxf8-ue8m0-00-01-preserve-min-subnormal-c", "ue8m0_boundary",
		allOne, allOne, 0x00, 0x01, 0, 0, 130, 0x00000001, false, false,
		"UE8M0 (0x00, 0x01) in B chunk 1 (col 130) with C=2^-149 preserves C")
	addMXF8("mxf8-ue8m0-01-01-underflow", "ue8m0_boundary",
		allOne, allOne, 0x01, 0x01, 0, 0, 131, 0, false, false,
		"UE8M0 (0x01, 0x01) in B chunk 1 (col 131): 32 * 2^-252 underflows to +0")
	addMXF8("mxf8-ue8m0-00-fe-cancels-to-unit", "ue8m0_boundary",
		allOne, allOne, 0x00, 0xfe, 0, 0, 132, 0, false, false,
		"UE8M0 (0x00, 0xfe) = 2^-127 * 2^127 = 1.0 in B chunk 1 (col 132) -> 32.0")
	addMXF8("mxf8-ue8m0-01-fe-scale-two", "ue8m0_boundary",
		allOne, allOne, 0x01, 0xfe, 0, 0, 133, 0, false, false,
		"UE8M0 (0x01, 0xfe) = 2^-126 * 2^127 = 2.0 in B chunk 1 (col 133) -> 64.0")
	addMXF8("mxf8-ue8m0-fe-00-cancels-to-unit", "ue8m0_boundary",
		allOne, allOne, 0xfe, 0x00, 0, 0, 134, 0, false, false,
		"UE8M0 (0xfe, 0x00) = 2^127 * 2^-127 = 1.0 in B chunk 1 (col 134) -> 32.0")
	addMXF8("mxf8-ue8m0-fe-fe-pos-inf", "ue8m0_boundary",
		allOne, allOne, 0xfe, 0xfe, 0, 0, 135, 0, false, false,
		"UE8M0 (0xfe, 0xfe) overflows to +Inf")
	addMXF8("mxf8-ue8m0-fe-fe-neg-inf", "ue8m0_boundary",
		allNegOne, allOne, 0xfe, 0xfe, 0, 0, 136, 0, false, false,
		"UE8M0 (0xfe, 0xfe) negative overflows to -Inf")
	addMXF8("mxf8-ue8m0-ff-00-zero-data-nan", "ue8m0_boundary",
		[32]byte{}, [32]byte{}, 0xff, 0x00, 0, 0, 137, 0x3f800000, false, false,
		"UE8M0 scaleA=0xff yields CanonicalNaN even with all-zero operands")
	addMXF8("mxf8-ue8m0-00-ff-zero-data-nan-chunk1", "ue8m0_boundary",
		[32]byte{}, [32]byte{}, 0x00, 0xff, 0, 0, 138, 0x3f800000, false, false,
		"UE8M0 scaleB=0xff in B chunk 1 (col 138) yields CanonicalNaN even with all-zero operands")
	addMXF8("mxf8-ue8m0-00-00-zero-data-preserve-neg-subnormal-c", "ue8m0_boundary",
		[32]byte{}, [32]byte{}, 0x00, 0x00, 0, 0, 139, 0x80000001, false, false,
		"All-zero products with UE8M0 (0x00, 0x00) preserve negative subnormal C verbatim")
	addMXF8("mxf8-ue8m0-fe-fe-min-subnormal-overflow", "ue8m0_boundary",
		allMinSub, allMinSub, 0xfe, 0xfe, 0, 0, 140, 0x00000001, false, false,
		"32 * (2^-9 * 2^-9) * 2^254 = 2^241 overflows to +Inf")
	addMXF8("mxf8-no-minus133-clamp", "window_boundary",
		[32]byte{0x70, 0xf0, 0x18, 0x81}, [32]byte{0x38, 0x38, 0x18, 0x01},
		0x00, 0x71, 0, 0, 141, 0, false, false,
		"Proves MXF8 does NOT apply BF16 -133 window floor (yields 0x00000000)")
	// Preserve the falsified preregistration byte for byte. The measured
	// result and current model are checked against the hardware capture.
	out.MXF8[len(out.MXF8)-1].Expected = "0x00000000"
	addMXF8("mxf8-sfid3-chunk1-placement", "ue8m0_boundary",
		allOne, allOne, 0x81, 0x7d, 3, 3, 255, 0x3f800000, false, false,
		"Verifies sf_id=3 byte lane in B chunk 1 (col 255): 32*(2^2*2^-2)+1 = 33.0")

	// 4. N=256 two-chunk B scale-factor TMEM placement tiles across all four sf_id values (0..3).
	for sfID := uint8(0); sfID < 4; sfID++ {
		seed := uint64(0x6a256000) + uint64(sfID)
		tile := GenerateN256TwoChunkTile(seed, sfID)
		expected := EvalMXF8FuzzTile(&tile)
		sampleCoords := [][2]int{
			{0, 0}, {31, 31}, {64, 64}, {127, 127}, // chunk 0 (sfb_col..sfb_col+3)
			{0, 128}, {31, 159}, {64, 192}, {127, 255}, // chunk 1 (sfb_col+4..sfb_col+7)
		}
		samples := make([]SM103SampleCell, 0, len(sampleCoords))
		for _, sc := range sampleCoords {
			chunk := "chunk0"
			if sc[1] >= 128 {
				chunk = "chunk1"
			}
			samples = append(samples, SM103SampleCell{
				RowOrLane: sc[0],
				Col:       sc[1],
				Expected:  fmtU32(expected[sc[0]*SM103ProbeTileN+sc[1]]),
				Note:      fmt.Sprintf("b_%s_sfid%d", chunk, sfID),
			})
		}
		out.N256TwoChunk = append(out.N256TwoChunk, SM103N256TwoChunkProbe{
			Name:           fmt.Sprintf("mxf8_n256_two_chunk_sfid%d", sfID),
			Seed:           seed,
			M:              SM103ProbeTileM,
			N:              SM103ProbeTileN,
			ScaleID:        sfID,
			IDesc:          fmtU32(tile.IDesc),
			ExpectedSHA256: HashUint32LE(expected),
			SampleCells:    samples,
			Note:           fmt.Sprintf("Full 128x256 tile verifying B scale chunks 0 (sfb_col) and 1 (sfb_col+4) at sf_id=%d", sfID),
		})
	}

	// 5. Lane 5 hardware descriptor probes (M=64 Layout F IDESC_QK=0x04100490 and
	// b_major=1 MN-major B under SWIZZLE_128B IDESC_PV=0x04110490, plus multi-tile LBO & F16).
	lane5Specs := []struct {
		name     string
		seed     uint64
		idesc    uint32
		m, n, ks int
		bf16     bool
		swA, swB bool
		bMN      bool
		note     string
	}{
		{
			name:  "fa4_qk_m64_n64_k64_layout_f_swizzle128b",
			seed:  0xfa400001,
			idesc: IDescFA4QK,
			m:     64, n: 64, ks: 4,
			bf16: true, swA: true, swB: true, bMN: false,
			note: "Frozen PL20 FA4 decode IDESC_QK=0x04100490 (M=64 Layout F, K-major SWIZZLE_128B)",
		},
		{
			name:  "fa4_pv_m64_n64_k64_bmajor1_swizzle128b",
			seed:  0xfa400002,
			idesc: IDescFA4PV,
			m:     64, n: 64, ks: 4,
			bf16: true, swA: true, swB: true, bMN: true,
			note: "Frozen PL20 FA4 decode IDESC_PV=0x04110490 (M=64 Layout F, b_major=1 MN-major V[64,64] SWIZZLE_128B + ks*128)",
		},
		{
			name:  "fa4_pv_m128_n128_k32_bmajor1_swizzle128b_multitile_lbo",
			seed:  0xfa400003,
			idesc: F16InstDesc(128, 128, true, false, false, false, true),
			m:     128, n: 128, ks: 2,
			bf16: true, swA: true, swB: true, bMN: true,
			note: "M=128 Layout D, N=128 two-strip MN-major B under SWIZZLE_128B with LBO=4096",
		},
		{
			name:  "f16_m64_n64_k32_bmajor1_swizzle128b",
			seed:  0xfa400004,
			idesc: F16InstDesc(64, 64, false, false, false, false, true),
			m:     64, n: 64, ks: 2,
			bf16: false, swA: true, swB: true, bMN: true,
			note: "IEEE FP16 M=64 Layout F with b_major=1 MN-major B under SWIZZLE_128B",
		},
	}

	for _, sp := range lane5Specs {
		p := SM103Lane5DescProbe{
			Name:     sp.name,
			Seed:     sp.seed,
			IDesc:    fmtU32(sp.idesc),
			M:        sp.m,
			N:        sp.n,
			KSteps:   sp.ks,
			BF16:     sp.bf16,
			SwizzleA: sp.swA,
			SwizzleB: sp.swB,
			BMNMajor: sp.bMN,
			Note:     sp.note,
		}
		_, _, expectedAllLanes := GenerateLane5DescTile(p)
		p.ExpectedAllLanesSHA256 = HashUint32LE(expectedAllLanes)
		sampleLanes := []struct {
			lane, col int
			note      string
		}{
			{0, 0, "warp0_active_row0"},
			{15, sp.n - 1, "warp0_active_row15"},
			{16, 0, "warp0_upper_half_lane16"},
			{32, 7, "warp1_active_lane32"},
			{48, 7, "warp1_upper_half_lane48"},
			{64, 15, "warp2_active_lane64"},
			{96, 31, "warp3_active_lane96"},
			{127, sp.n - 1, "warp3_last_lane127"},
		}
		for _, sl := range sampleLanes {
			p.SampleLanes = append(p.SampleLanes, SM103SampleCell{
				RowOrLane: sl.lane,
				Col:       sl.col,
				Expected:  fmtU32(expectedAllLanes[sl.lane*sp.n+sl.col]),
				Note:      sl.note,
			})
		}
		out.Lane5Desc = append(out.Lane5Desc, p)
	}

	return out, nil
}

// MarshalPreregisteredJSON marshals f in deterministic indented JSON with trailing newline.
func MarshalPreregisteredJSON(f *SM103PreregisteredFile) ([]byte, error) {
	b, err := json.MarshalIndent(f, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

// GenerateLane5DescTile deterministically constructs input A and B tiles and
// the exact expected 128 x N TMEM lane output (with TMEMSentinelNaN on unused
// Layout F lanes) using mmaarith.{BF16Dot,F16Dot}.
func GenerateLane5DescTile(p SM103Lane5DescProbe) (aVals, bVals []uint16, expectedAllLanes []uint32) {
	r := rand.New(rand.NewPCG(p.Seed, 0xfa4a5))
	kTotal := p.KSteps * 16
	aVals = make([]uint16, p.M*kTotal)
	bVals = make([]uint16, p.N*kTotal)

	// Populate with exact finite BF16/F16 bit patterns spanning diverse magnitudes
	// and signs (including subnormals and cancellation pairs) so any layout/swizzle
	// permutation error produces an immediate bit mismatch.
	bf16Pool := []uint16{
		0x3f80, 0xbf80, 0x4000, 0xc000, 0x3f00, 0xbf00, 0x3e80, 0xbe80,
		0x4040, 0xc040, 0x40a0, 0xc0a0, 0x3d80, 0xbd80, 0x3300, 0xb300,
		0x0001, 0x8001, 0x0000, 0x8000, 0x4120, 0xc120, 0x3fc0, 0xbfc0,
	}
	f16Pool := []uint16{
		0x3c00, 0xbc00, 0x4000, 0xc000, 0x3800, 0xb800, 0x3400, 0xb400,
		0x4200, 0xc200, 0x4500, 0xc500, 0x2c00, 0xac00, 0x0800, 0x8800,
		0x0001, 0x8001, 0x0000, 0x8000, 0x4900, 0xc900, 0x3e00, 0xbe00,
	}
	pool := f16Pool
	if p.BF16 {
		pool = bf16Pool
	}
	for i := range aVals {
		aVals[i] = pool[r.IntN(len(pool))]
	}
	for i := range bVals {
		bVals[i] = pool[r.IntN(len(pool))]
	}

	expectedAllLanes = make([]uint32, 128*p.N)
	for i := range expectedAllLanes {
		expectedAllLanes[i] = TMEMSentinelNaN
	}

	for row := 0; row < p.M; row++ {
		tmemLane := row
		if p.M == 64 {
			// PTX ISA 9.7.18.10.5 Layout F (4x1 half-utilized, align 0):
			// rows 0..15 -> lanes 0..15, 16..31 -> 32..47, 32..47 -> 64..79, 48..63 -> 96..111.
			tmemLane = (row/16)*32 + (row % 16)
		}
		for col := 0; col < p.N; col++ {
			var acc uint32
			for ks := 0; ks < p.KSteps; ks++ {
				var aStep, bStep [16]uint16
				for k := 0; k < 16; k++ {
					kIdx := ks*16 + k
					aStep[k] = aVals[row*kTotal+kIdx]
					if p.BMNMajor {
						bStep[k] = bVals[kIdx*p.N+col]
					} else {
						bStep[k] = bVals[col*kTotal+kIdx]
					}
				}
				if p.BF16 {
					acc = mmaarith.BF16Dot(&aStep, &bStep, acc)
				} else {
					acc = mmaarith.F16Dot(&aStep, &bStep, acc)
				}
			}
			expectedAllLanes[tmemLane*p.N+col] = acc
		}
	}
	return aVals, bVals, expectedAllLanes
}

// -----------------------------------------------------------------------------
// Stage 6B High-Volume Differential Fuzzer Generators & Evaluators
// -----------------------------------------------------------------------------

// FuzzDistKind identifies a targeted input distribution for Stage 6B fuzzing.
type FuzzDistKind string

const (
	DistWindowCancel25       FuzzDistKind = "window_cancel_25bit"
	DistBF16ClampM133        FuzzDistKind = "bf16_subnormal_clamp_m133"
	DistUE8M0Boundary        FuzzDistKind = "ue8m0_boundary_scales"
	DistSpecialNaNInfNegZero FuzzDistKind = "special_nan_inf_negzero"
	DistUniformRandom        FuzzDistKind = "uniform_random"
)

// AllFuzzDists returns all five targeted Stage 6B distributions in canonical order.
func AllFuzzDists() []FuzzDistKind {
	return []FuzzDistKind{
		DistWindowCancel25,
		DistBF16ClampM133,
		DistUE8M0Boundary,
		DistSpecialNaNInfNegZero,
		DistUniformRandom,
	}
}

// F16FuzzTile holds one full 128 x 256 (32,768 dot products) BF16 or F16 tile.
type F16FuzzTile struct {
	BF16    bool
	ANeg    bool
	BNeg    bool
	EnableD bool
	IDesc   uint32
	A       []uint16 // [128 * 16]
	B       []uint16 // [256 * 16]
	C       []uint32 // [128 * 256]
}

// MXF8FuzzTile holds one full 128 x 256 (32,768 dot products) MXF8 E4M3/UE8M0 tile.
type MXF8FuzzTile struct {
	ANeg    bool
	BNeg    bool
	EnableD bool
	ScaleAD uint8
	ScaleBD uint8
	IDesc   uint32
	A       []byte   // [128 * 32]
	B       []byte   // [256 * 32]
	SFA     []byte   // [512] packed CUTLASS atom
	SFB     []byte   // [1024] packed CUTLASS 2-chunk atoms
	ScaleA  []byte   // [128] active UE8M0 scale for each A row
	ScaleB  []byte   // [256] active UE8M0 scale for each B row
	C       []uint32 // [128 * 256]
}

// GenerateN256TwoChunkTile builds a deterministic 128 x 256 MXF8 tile with
// distinct UE8M0 scales per row across BOTH B chunks (n=0..127 and n=128..255)
// and poison sentinel scales in the other 3 sf_id slots so any wrong sf_id or
// chunk-1 address lookup immediately produces a mismatch.
func GenerateN256TwoChunkTile(seed uint64, sfID uint8) MXF8FuzzTile {
	r := rand.New(rand.NewPCG(seed, 0x256c0de))
	tile := MXF8FuzzTile{
		EnableD: false, // EnableD=false so hostemu (umma.h) can also verify identically
		ScaleAD: sfID & 3,
		ScaleBD: sfID & 3,
		IDesc:   MXF8InstDesc(SM103ProbeTileN, false, false, sfID, sfID),
		A:       make([]byte, SM103ProbeTileM*32),
		B:       make([]byte, SM103ProbeTileN*32),
		SFA:     make([]byte, 512),
		SFB:     make([]byte, 1024),
		ScaleA:  make([]byte, SM103ProbeTileM),
		ScaleB:  make([]byte, SM103ProbeTileN),
		C:       make([]uint32, SM103ProbeDotsPerTile),
	}
	randFiniteE4M3 := func() byte {
		for {
			if b := byte(r.Uint32()); b&0x7f != 0x7f {
				return b
			}
		}
	}
	for i := range tile.A {
		tile.A[i] = randFiniteE4M3()
	}
	for i := range tile.B {
		tile.B[i] = randFiniteE4M3()
	}
	// Populate active sf_id with diverse scales including boundary values 0x00, 0x01, 0xfe;
	// populate inactive sf_id slots with 0xff (NaN) so reading the wrong sf_id slot fails loudly!
	boundaryScales := []byte{0x00, 0x01, 0x70, 0x7e, 0x7f, 0x80, 0x81, 0x88, 0xfd, 0xfe}
	for row := 0; row < SM103ProbeTileM; row++ {
		sc := byte(118 + r.IntN(18))
		if row%16 == 0 {
			sc = boundaryScales[(row/16)%len(boundaryScales)]
		}
		tile.ScaleA[row] = sc
		var atom [4]byte
		for s := range 4 {
			atom[s] = 0xff // poison unused sf_id lanes
		}
		atom[sfID&3] = sc
		PackMXF8ScaleAtom(tile.SFA, row, atom)
	}
	for col := 0; col < SM103ProbeTileN; col++ {
		// Deliberately bias chunk 1 (col >= 128) differently from chunk 0 so swapping chunks fails.
		sc := byte(115 + (col/128)*7 + r.IntN(14))
		if col%16 == 0 {
			sc = boundaryScales[(col/16+3)%len(boundaryScales)]
		}
		tile.ScaleB[col] = sc
		var atom [4]byte
		for s := range 4 {
			atom[s] = 0xff // poison unused sf_id lanes
		}
		atom[sfID&3] = sc
		PackMXF8ScaleAtom(tile.SFB, col, atom)
	}
	return tile
}

// GenerateF16FuzzTile constructs a deterministic 128 x 256 (32,768 dot products)
// BF16 or F16 tile following the requested targeted fuzz distribution.
func GenerateF16FuzzTile(seed uint64, dist FuzzDistKind, bf16 bool) F16FuzzTile {
	r := rand.New(rand.NewPCG(seed, 0xf16b00b5))
	aNeg := false
	bNeg := false
	if dist == DistSpecialNaNInfNegZero {
		aNeg = (seed & 1) != 0
		bNeg = (seed & 2) != 0
	} else if r.IntN(4) == 0 {
		aNeg = r.IntN(2) == 0
		bNeg = r.IntN(2) == 0
	}

	tile := F16FuzzTile{
		BF16:    bf16,
		ANeg:    aNeg,
		BNeg:    bNeg,
		EnableD: true,
		IDesc:   F16InstDesc(SM103ProbeTileM, SM103ProbeTileN, bf16, aNeg, bNeg, false, false),
		A:       make([]uint16, SM103ProbeTileM*16),
		B:       make([]uint16, SM103ProbeTileN*16),
		C:       make([]uint32, SM103ProbeDotsPerTile),
	}

	oneU16 := uint16(0x3c00)
	negOneU16 := uint16(0xbc00)
	if bf16 {
		oneU16 = 0x3f80
		negOneU16 = 0xbf80
	}

	switch dist {
	case DistWindowCancel25:
		// Anchor products around exponent 0 (1.0, -1.0) plus terms straddling 2^-24..2^-28.
		bf16Small := []uint16{0x3380, 0x3300, 0x3280, 0x3200, 0xb380, 0xb300, 0xb280, 0xb200, 0x3340, 0x32c0}
		f16SmallA := []uint16{0x0c00, 0x0800, 0x0400, 0x8c00, 0x8800, 0x8400, 0x0a00, 0x0600}
		f16SmallB := []uint16{0x0c00, 0x0800, 0x0400, 0x1000, 0x3c00, 0xbc00}
		for m := 0; m < SM103ProbeTileM; m++ {
			base := m * 16
			tile.A[base+0] = oneU16
			tile.A[base+1] = negOneU16
			for k := 2; k < 16; k++ {
				if bf16 {
					tile.A[base+k] = bf16Small[r.IntN(len(bf16Small))]
				} else {
					tile.A[base+k] = f16SmallA[r.IntN(len(f16SmallA))]
				}
			}
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			base := n * 16
			tile.B[base+0] = oneU16
			tile.B[base+1] = oneU16
			for k := 2; k < 16; k++ {
				if bf16 {
					if r.IntN(3) == 0 {
						tile.B[base+k] = oneU16
					} else {
						tile.B[base+k] = bf16Small[r.IntN(len(bf16Small))]
					}
				} else {
					tile.B[base+k] = f16SmallB[r.IntN(len(f16SmallB))]
				}
			}
		}
		cChoices := []uint32{0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x33000000, 0x32800000, 0xb2800000, 0x33800001}
		for i := range tile.C {
			if r.IntN(2) == 0 {
				tile.C[i] = cChoices[r.IntN(len(cChoices))]
			} else {
				// Random F32 around exponent -28..+2.
				exp := uint32(127 - 28 + r.IntN(31))
				sign := uint32(r.IntN(2)) << 31
				frac := r.Uint32() & 0x7fffff
				tile.C[i] = sign | (exp << 23) | frac
			}
		}

	case DistBF16ClampM133:
		// Target products near raw exponent -136..-130 (BF16 -133 clamp vs F16 subnormal products).
		bf16Near := []uint16{
			0x1c80, 0x9c80, 0x1f00, 0x9f00, 0x1a80, 0x9a80, 0x1a00, 0x9a00,
			0x1800, 0x9800, 0x1780, 0x9780, 0x0001, 0x8001, 0x007f, 0x807f,
			0x0080, 0x8080, 0x2000, 0xa000,
		}
		f16Sub := []uint16{
			0x0001, 0x8001, 0x0002, 0x8002, 0x0003, 0x8003, 0x03ff, 0x83ff,
			0x0400, 0x8400, 0x0401, 0x8401, 0x0800, 0x8800, 0x0000, 0x8000,
		}
		for i := range tile.A {
			if bf16 {
				tile.A[i] = bf16Near[r.IntN(len(bf16Near))]
			} else {
				tile.A[i] = f16Sub[r.IntN(len(f16Sub))]
			}
		}
		for i := range tile.B {
			if bf16 {
				tile.B[i] = bf16Near[r.IntN(len(bf16Near))]
			} else {
				tile.B[i] = f16Sub[r.IntN(len(f16Sub))]
			}
		}
		for i := range tile.C {
			switch r.IntN(4) {
			case 0:
				tile.C[i] = 0x00000000
			case 1:
				tile.C[i] = 0x80000000
			case 2:
				// F32 subnormal (exp=0, small frac)
				tile.C[i] = (uint32(r.IntN(2)) << 31) | (r.Uint32() & 0x7fffff)
			default:
				// Near 2^-126..2^-120
				exp := uint32(1 + r.IntN(8))
				tile.C[i] = (uint32(r.IntN(2)) << 31) | (exp << 23) | (r.Uint32() & 0x7fffff)
			}
		}

	case DistSpecialNaNInfNegZero:
		bf16Spec := []uint16{
			0x0000, 0x8000, 0x3f80, 0xbf80, 0x0001, 0x8001,
			0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81, 0xff81,
		}
		f16Spec := []uint16{
			0x0000, 0x8000, 0x3c00, 0xbc00, 0x0001, 0x8001,
			0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01, 0xfc01,
		}
		cSpec := []uint32{
			0x00000000, 0x80000000, 0x00000001, 0x80000001,
			0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff,
			0x7f800000, 0xff800000, 0x7fc00000, 0xffc00001, 0x7f800001,
		}
		pool := f16Spec
		if bf16 {
			pool = bf16Spec
		}
		// Keep most lanes zero and inject special values sparsely so we test both
		// pure-special and mixed finite+special rows without 100% NaN saturation.
		for m := 0; m < SM103ProbeTileM; m++ {
			base := m * 16
			active := 1 + r.IntN(4)
			for j := 0; j < active; j++ {
				k := r.IntN(16)
				tile.A[base+k] = pool[r.IntN(len(pool))]
			}
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			base := n * 16
			active := 1 + r.IntN(4)
			for j := 0; j < active; j++ {
				k := r.IntN(16)
				tile.B[base+k] = pool[r.IntN(len(pool))]
			}
		}
		for i := range tile.C {
			tile.C[i] = cSpec[r.IntN(len(cSpec))]
		}

	case DistUE8M0Boundary, DistUniformRandom:
		// Full uniform random raw 16-bit & 32-bit patterns (with slight non-NaN weighting
		// on 75% of rows so finite rounding paths get heavy exercise alongside raw bit patterns).
		for m := 0; m < SM103ProbeTileM; m++ {
			finiteOnly := (m % 4) != 0
			for k := 0; k < 16; k++ {
				v := uint16(r.Uint32())
				if finiteOnly {
					if bf16 && (v&0x7f80) == 0x7f80 {
						v &^= 0x0080
					} else if !bf16 && (v&0x7c00) == 0x7c00 {
						v &^= 0x0400
					}
				}
				tile.A[m*16+k] = v
			}
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			finiteOnly := (n % 4) != 0
			for k := 0; k < 16; k++ {
				v := uint16(r.Uint32())
				if finiteOnly {
					if bf16 && (v&0x7f80) == 0x7f80 {
						v &^= 0x0080
					} else if !bf16 && (v&0x7c00) == 0x7c00 {
						v &^= 0x0400
					}
				}
				tile.B[n*16+k] = v
			}
		}
		for i := range tile.C {
			v := r.Uint32()
			if (i%4) != 0 && (v&0x7f800000) == 0x7f800000 {
				v &^= 0x00800000
			}
			tile.C[i] = v
		}
	}

	return tile
}

// GenerateMXF8FuzzTile constructs a deterministic 128 x 256 (32,768 dot products)
// MXF8 E4M3/UE8M0 tile following the requested targeted fuzz distribution.
func GenerateMXF8FuzzTile(seed uint64, dist FuzzDistKind) MXF8FuzzTile {
	r := rand.New(rand.NewPCG(seed, 0xe4a308))
	aNeg := false
	bNeg := false
	if dist == DistSpecialNaNInfNegZero {
		aNeg = (seed & 1) != 0
		bNeg = (seed & 2) != 0
	} else if r.IntN(4) == 0 {
		aNeg = r.IntN(2) == 0
		bNeg = r.IntN(2) == 0
	}
	sfAID := uint8(seed & 3)
	sfBID := uint8((seed >> 2) & 3)

	tile := MXF8FuzzTile{
		ANeg:    aNeg,
		BNeg:    bNeg,
		EnableD: true,
		ScaleAD: sfAID,
		ScaleBD: sfBID,
		IDesc:   MXF8InstDesc(SM103ProbeTileN, aNeg, bNeg, sfAID, sfBID),
		A:       make([]byte, SM103ProbeTileM*32),
		B:       make([]byte, SM103ProbeTileN*32),
		SFA:     make([]byte, 512),
		SFB:     make([]byte, 1024),
		ScaleA:  make([]byte, SM103ProbeTileM),
		ScaleB:  make([]byte, SM103ProbeTileN),
		C:       make([]uint32, SM103ProbeDotsPerTile),
	}

	randFiniteE4M3 := func() byte {
		for {
			if b := byte(r.Uint32()); b&0x7f != 0x7f {
				return b
			}
		}
	}

	packRowScales := func(aScales, bScales []byte) {
		for m := 0; m < SM103ProbeTileM; m++ {
			var atom [4]byte
			for s := range 4 {
				atom[s] = byte(r.Uint32())
			}
			atom[sfAID] = aScales[m]
			PackMXF8ScaleAtom(tile.SFA, m, atom)
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			var atom [4]byte
			for s := range 4 {
				atom[s] = byte(r.Uint32())
			}
			atom[sfBID] = bScales[n]
			PackMXF8ScaleAtom(tile.SFB, n, atom)
		}
	}

	switch dist {
	case DistWindowCancel25:
		// E4M3 max 448 (0x7e) cancels -448 (0xfe), leaving small subnormals/normals near 2^-25..2^-26.
		for m := 0; m < SM103ProbeTileM; m++ {
			base := m * 32
			tile.A[base+0] = 0x7e // +448
			tile.A[base+1] = 0xfe // -448
			for k := 2; k < 32; k++ {
				if r.IntN(2) == 0 {
					tile.A[base+k] = byte(r.IntN(16)) | (byte(r.IntN(2)) << 7) // subnormal/tiny E4M3
				} else {
					tile.A[base+k] = randFiniteE4M3()
				}
			}
			tile.ScaleA[m] = byte(120 + r.IntN(15))
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			base := n * 32
			tile.B[base+0] = 0x7e
			tile.B[base+1] = 0x7e
			for k := 2; k < 32; k++ {
				if r.IntN(2) == 0 {
					tile.B[base+k] = byte(r.IntN(16)) | (byte(r.IntN(2)) << 7)
				} else {
					tile.B[base+k] = randFiniteE4M3()
				}
			}
			tile.ScaleB[n] = byte(120 + r.IntN(15))
		}
		for i := range tile.C {
			exp := uint32(115 + r.IntN(30))
			tile.C[i] = (uint32(r.IntN(2)) << 31) | (exp << 23) | (r.Uint32() & 0x7fffff)
		}

	case DistBF16ClampM133:
		// Test MXF8 around raw exponent -145..-126 (verifying NO -133 clamp!).
		for m := 0; m < SM103ProbeTileM; m++ {
			base := m * 32
			tile.A[base+0] = 0x70
			tile.A[base+1] = 0xf0
			for k := 2; k < 32; k++ {
				tile.A[base+k] = randFiniteE4M3()
			}
			tile.ScaleA[m] = byte(r.IntN(8)) // 0x00..0x07
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			base := n * 32
			tile.B[base+0] = 0x38
			tile.B[base+1] = 0x38
			for k := 2; k < 32; k++ {
				tile.B[base+k] = randFiniteE4M3()
			}
			tile.ScaleB[n] = byte(0x6c + r.IntN(12)) // 0x6c..0x77 => scaleRaw ~ -146..-128
		}
		for i := range tile.C {
			if r.IntN(3) == 0 {
				tile.C[i] = 0
			} else {
				tile.C[i] = (uint32(r.IntN(2)) << 31) | (r.Uint32() & 0x007fffff) // F32 subnormal
			}
		}

	case DistUE8M0Boundary:
		// Heavy focus on UE8M0 boundary codes {0x00, 0x01, 0x02, 0x7e, 0x7f, 0x80, 0xfd, 0xfe, 0xff}.
		bScales := []byte{0x00, 0x01, 0x02, 0x7e, 0x7f, 0x80, 0xfd, 0xfe, 0xff}
		e4m3Edge := []byte{0x00, 0x80, 0x01, 0x81, 0x38, 0xb8, 0x7e, 0xfe, 0x7f, 0xff}
		for m := 0; m < SM103ProbeTileM; m++ {
			allZero := (m % 8) == 0
			for k := 0; k < 32; k++ {
				if allZero {
					tile.A[m*32+k] = 0x00
				} else if r.IntN(4) == 0 {
					tile.A[m*32+k] = e4m3Edge[r.IntN(len(e4m3Edge)-2)] // finite edge
				} else {
					tile.A[m*32+k] = randFiniteE4M3()
				}
			}
			// Keep 0xff sparse (~1/9) so NaN doesn't mask finite boundary checks.
			tile.ScaleA[m] = bScales[m%len(bScales)]
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			allZero := (n % 8) == 0
			for k := 0; k < 32; k++ {
				if allZero {
					tile.B[n*32+k] = 0x00
				} else if r.IntN(4) == 0 {
					tile.B[n*32+k] = e4m3Edge[r.IntN(len(e4m3Edge)-2)]
				} else {
					tile.B[n*32+k] = randFiniteE4M3()
				}
			}
			tile.ScaleB[n] = bScales[(n+n/128)%len(bScales)]
		}
		cEdge := []uint32{0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x3f800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000}
		for i := range tile.C {
			tile.C[i] = cEdge[r.IntN(len(cEdge))]
		}

	case DistSpecialNaNInfNegZero:
		e4m3Spec := []byte{0x00, 0x80, 0x01, 0x81, 0x38, 0xb8, 0x7e, 0xfe, 0x7f, 0xff}
		sSpec := []byte{0x00, 0x7f, 0xfe, 0xff}
		cSpec := []uint32{
			0x00000000, 0x80000000, 0x00000001, 0x80000001,
			0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
			0x7fc00000, 0xffc00001, 0x7f800001,
		}
		for m := 0; m < SM103ProbeTileM; m++ {
			active := 1 + r.IntN(4)
			for j := 0; j < active; j++ {
				tile.A[m*32+r.IntN(32)] = e4m3Spec[r.IntN(len(e4m3Spec))]
			}
			tile.ScaleA[m] = sSpec[r.IntN(len(sSpec))]
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			active := 1 + r.IntN(4)
			for j := 0; j < active; j++ {
				tile.B[n*32+r.IntN(32)] = e4m3Spec[r.IntN(len(e4m3Spec))]
			}
			tile.ScaleB[n] = sSpec[r.IntN(len(sSpec))]
		}
		for i := range tile.C {
			tile.C[i] = cSpec[r.IntN(len(cSpec))]
		}

	case DistUniformRandom:
		for m := 0; m < SM103ProbeTileM; m++ {
			finiteOnly := (m % 4) != 0
			for k := 0; k < 32; k++ {
				if finiteOnly {
					tile.A[m*32+k] = randFiniteE4M3()
				} else {
					tile.A[m*32+k] = byte(r.Uint32())
				}
			}
			sc := byte(r.Uint32())
			if finiteOnly && sc == 0xff {
				sc = 0xfe
			}
			tile.ScaleA[m] = sc
		}
		for n := 0; n < SM103ProbeTileN; n++ {
			finiteOnly := (n % 4) != 0
			for k := 0; k < 32; k++ {
				if finiteOnly {
					tile.B[n*32+k] = randFiniteE4M3()
				} else {
					tile.B[n*32+k] = byte(r.Uint32())
				}
			}
			sc := byte(r.Uint32())
			if finiteOnly && sc == 0xff {
				sc = 0xfe
			}
			tile.ScaleB[n] = sc
		}
		for i := range tile.C {
			v := r.Uint32()
			if (i%4) != 0 && (v&0x7f800000) == 0x7f800000 {
				v &^= 0x00800000
			}
			tile.C[i] = v
		}
	}

	packRowScales(tile.ScaleA, tile.ScaleB)
	return tile
}

// EvalF16FuzzTile computes all 32,768 reference output words for tile via mmaarith.
func EvalF16FuzzTile(tile *F16FuzzTile) []uint32 {
	out := make([]uint32, SM103ProbeDotsPerTile)
	var aRow, bRow [16]uint16
	for m := 0; m < SM103ProbeTileM; m++ {
		copy(aRow[:], tile.A[m*16:m*16+16])
		for n := 0; n < SM103ProbeTileN; n++ {
			copy(bRow[:], tile.B[n*16:n*16+16])
			var c uint32
			if tile.EnableD {
				c = tile.C[m*SM103ProbeTileN+n]
			}
			if tile.BF16 {
				out[m*SM103ProbeTileN+n] = EvalBF16DotNeg(&aRow, &bRow, c, tile.ANeg, tile.BNeg)
			} else {
				out[m*SM103ProbeTileN+n] = EvalF16DotNeg(&aRow, &bRow, c, tile.ANeg, tile.BNeg)
			}
		}
	}
	return out
}

// EvalMXF8FuzzTile computes all 32,768 reference output words for tile via mmaarith.
func EvalMXF8FuzzTile(tile *MXF8FuzzTile) []uint32 {
	out := make([]uint32, SM103ProbeDotsPerTile)
	var aRow, bRow [32]byte
	for m := 0; m < SM103ProbeTileM; m++ {
		copy(aRow[:], tile.A[m*32:m*32+32])
		sa := tile.ScaleA[m]
		for n := 0; n < SM103ProbeTileN; n++ {
			copy(bRow[:], tile.B[n*32:n*32+32])
			var c uint32
			if tile.EnableD {
				c = tile.C[m*SM103ProbeTileN+n]
			}
			out[m*SM103ProbeTileN+n] = EvalMXF8DotNeg(&aRow, &bRow, sa, tile.ScaleB[n], c, tile.ANeg, tile.BNeg)
		}
	}
	return out
}

// -----------------------------------------------------------------------------
// Provenance & Mismatch Receipt Schema (Required by 3A441D28 + BF088983)
// -----------------------------------------------------------------------------

// HardwareProvenance records mandatory hardware identity and clock metadata for
// every GB300 / B200 run receipt JSON.
type HardwareProvenance struct {
	TimestampUTC        string `json:"timestamp_utc"`
	Hostname            string `json:"hostname,omitempty"`
	DeviceOrdinal       int    `json:"device_ordinal"`
	DeviceName          string `json:"device_name"`
	GPUUUID             string `json:"gpu_uuid,omitempty"`
	DriverVersion       string `json:"driver_version"`
	DriverVersionInt    int    `json:"driver_version_int"`
	CUDAVersion         string `json:"cuda_version"`
	ComputeCapability   string `json:"compute_capability"`
	SMArch              string `json:"sm_arch"`
	SMClockMHz          int    `json:"sm_clock_mhz"`
	MaxSMClockMHz       int    `json:"max_sm_clock_mhz"`
	MultiprocessorCount int    `json:"multiprocessor_count"`
	Toolchain           string `json:"toolchain"`
}

// BitMismatch captures the complete exact input words, expected mmaarith word,
// and observed hardware word for ANY single-bit divergence so it can be
// classified as an sm_103a vs sm_100a architectural delta or a port bug.
type BitMismatch struct {
	Stage          string   `json:"stage"`
	Distribution   string   `json:"distribution,omitempty"`
	Kind           string   `json:"kind"`
	Name           string   `json:"name,omitempty"`
	Tile           int      `json:"tile"`
	Row            int      `json:"row"`
	Col            int      `json:"col"`
	IDesc          string   `json:"idesc"`
	A              []string `json:"a,omitempty"`
	B              []string `json:"b,omitempty"`
	ScaleA         string   `json:"scale_a,omitempty"`
	ScaleB         string   `json:"scale_b,omitempty"`
	ScaleAID       uint8    `json:"scale_a_id,omitempty"`
	ScaleBID       uint8    `json:"scale_b_id,omitempty"`
	C              string   `json:"c"`
	ANeg           bool     `json:"a_neg"`
	BNeg           bool     `json:"b_neg"`
	EnableD        bool     `json:"enable_d"`
	Expected       string   `json:"expected_mmaarith"`
	Observed       string   `json:"observed_hw"`
	HostEmu        string   `json:"expected_hostemu,omitempty"`
	Classification string   `json:"classification_hint"`
}

// Stage6ASummary summarizes Stage 6A preregistered direct comparison results.
type Stage6ASummary struct {
	RandomLayoutF         []LayoutFCapture  `json:"random_layout_f,omitempty"`
	ObservedWords         map[string]string `json:"observed_words,omitempty"`
	LayoutHashes          map[string]string `json:"layout_hashes,omitempty"`
	PreregisteredSHA256   string            `json:"preregistered_sha256"`
	BF16Checked           int               `json:"bf16_checked"`
	BF16Mismatches        int               `json:"bf16_mismatches"`
	F16Checked            int               `json:"f16_checked"`
	F16Mismatches         int               `json:"f16_mismatches"`
	MXF8Checked           int               `json:"mxf8_checked"`
	MXF8Mismatches        int               `json:"mxf8_mismatches"`
	N256TwoChunkDots      int               `json:"n256_two_chunk_dots"`
	N256TwoChunkMismatch  int               `json:"n256_two_chunk_mismatches"`
	Lane5DescCellsChecked int               `json:"lane5_desc_cells_checked"`
	Lane5DescMismatch     int               `json:"lane5_desc_mismatches"`
	Lane5HostEmuCells     int               `json:"lane5_hostemu_cells_checked,omitempty"`
	Lane5HostEmuVerified  bool              `json:"lane5_hostemu_verified"`
}

// Stage6BDistStats records differential fuzzing totals for one (kind, distribution).
type Stage6BDistStats struct {
	HardwareSHA256  string       `json:"hardware_sha256,omitempty"`
	ReferenceSHA256 string       `json:"reference_sha256,omitempty"`
	Sample          []WordSample `json:"first_tile_sample,omitempty"`
	Seed            uint64       `json:"seed"`
	Kind            string       `json:"kind"`
	Distribution    string       `json:"distribution"`
	K               int          `json:"k,omitempty"`
	Steps           int          `json:"steps,omitempty"`
	Tiles           int          `json:"tiles"`
	DotsChecked     int64        `json:"dots_checked"`
	NonzeroC        int64        `json:"nonzero_c_steps,omitempty"`
	Mismatches      int64        `json:"mismatches"`
}

// Stage6BSummary summarizes Stage 6B high-volume differential fuzzer results.
type Stage6BSummary struct {
	Seed            uint64             `json:"seed"`
	Seeds           []uint64           `json:"seeds,omitempty"`
	TilesPerDist    int                `json:"tiles_per_dist"`
	TotalDots       int64              `json:"total_dots_checked"`
	TotalMismatches int64              `json:"total_mismatches"`
	PerDistribution []Stage6BDistStats `json:"per_distribution"`
}

// HardwareRunReceipt is the top-level provenance + verification + mismatch JSON
// written on every GB300 / B200 hardware run.
type HardwareRunReceipt struct {
	SchemaVersion int                `json:"schema_version"`
	Mode          string             `json:"mode"`
	Provenance    HardwareProvenance `json:"provenance"`
	Stage6A       *Stage6ASummary    `json:"stage_6a,omitempty"`
	Stage6B       *Stage6BSummary    `json:"stage_6b,omitempty"`
	Mismatches    []BitMismatch      `json:"mismatches"`
	Passed        bool               `json:"passed"`
}

// CompareF16Tile compares all 32,768 observed words against mmaarith for tile
// and logs up to maxLog full BitMismatch records.
func CompareF16Tile(stage, dist string, tileIdx int, tile *F16FuzzTile, observed []uint32, maxLog int) (total, mismatches int, records []BitMismatch) {
	expected := EvalF16FuzzTile(tile)
	kind := "f16"
	if tile.BF16 {
		kind = "bf16"
	}
	for m := 0; m < SM103ProbeTileM; m++ {
		for n := 0; n < SM103ProbeTileN; n++ {
			idx := m*SM103ProbeTileN + n
			total++
			if observed[idx] == expected[idx] {
				continue
			}
			mismatches++
			if len(records) < maxLog {
				var aRow, bRow [16]uint16
				copy(aRow[:], tile.A[m*16:m*16+16])
				copy(bRow[:], tile.B[n*16:n*16+16])
				records = append(records, BitMismatch{
					Stage:          stage,
					Distribution:   dist,
					Kind:           kind,
					Tile:           tileIdx,
					Row:            m,
					Col:            n,
					IDesc:          fmtU32(tile.IDesc),
					A:              hexSliceU16(aRow),
					B:              hexSliceU16(bRow),
					C:              fmtU32(tile.C[idx]),
					ANeg:           tile.ANeg,
					BNeg:           tile.BNeg,
					EnableD:        tile.EnableD,
					Expected:       fmtU32(expected[idx]),
					Observed:       fmtU32(observed[idx]),
					Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
				})
			}
		}
	}
	return total, mismatches, records
}

// CompareMXF8Tile compares all 32,768 observed words against mmaarith for tile
// and logs up to maxLog full BitMismatch records.
func CompareMXF8Tile(stage, dist string, tileIdx int, tile *MXF8FuzzTile, observed []uint32, maxLog int) (total, mismatches int, records []BitMismatch) {
	expected := EvalMXF8FuzzTile(tile)
	for m := 0; m < SM103ProbeTileM; m++ {
		for n := 0; n < SM103ProbeTileN; n++ {
			idx := m*SM103ProbeTileN + n
			total++
			if observed[idx] == expected[idx] {
				continue
			}
			mismatches++
			if len(records) < maxLog {
				var aRow, bRow [32]byte
				copy(aRow[:], tile.A[m*32:m*32+32])
				copy(bRow[:], tile.B[n*32:n*32+32])
				records = append(records, BitMismatch{
					Stage:          stage,
					Distribution:   dist,
					Kind:           "mxf8",
					Tile:           tileIdx,
					Row:            m,
					Col:            n,
					IDesc:          fmtU32(tile.IDesc),
					A:              hexSliceU8(aRow),
					B:              hexSliceU8(bRow),
					ScaleA:         fmtU8(tile.ScaleA[m]),
					ScaleB:         fmtU8(tile.ScaleB[n]),
					ScaleAID:       tile.ScaleAD,
					ScaleBID:       tile.ScaleBD,
					C:              fmtU32(tile.C[idx]),
					ANeg:           tile.ANeg,
					BNeg:           tile.BNeg,
					EnableD:        tile.EnableD,
					Expected:       fmtU32(expected[idx]),
					Observed:       fmtU32(observed[idx]),
					Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
				})
			}
		}
	}
	return total, mismatches, records
}
