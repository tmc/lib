package tcgen05

import "fmt"

// BlockFP8GEMM emits an SM100a GEMM for E4M3 operands and FP32 block scales.
// A uses one scale per row and 128 K values. B shares a scale across 128
// output columns and 128 K values. Both operands are row-major, with K
// contiguous. The result is row-major FP32.
type BlockFP8GEMM struct {
	Name string
	N, K int

	// Multimem reduces each partial output element atomically into a
	// multicast address with multimem.red.relaxed.sys.global.add.f32
	// instead of writing a unicast store. Under host emulation it
	// accumulates into out for multi-rank TP/EP equivalence checks.
	Multimem bool
}

// SharedBytes returns the dynamic shared memory required by CUDA.
func (g BlockFP8GEMM) SharedBytes() int { return 26624 }

// CUDA returns CUDA source without Prelude. Launch with 128 threads per
// block and grid dimensions (N/64, ceil(M/128), 1). Each block computes a
// 128-by-64 output tile. Its m argument gives the number of A rows.
func (g BlockFP8GEMM) CUDA() (string, error) {
	if !cIdent(g.Name) || g.N <= 0 || g.N%64 != 0 || g.K <= 0 || g.K%128 != 0 {
		return "", fmt.Errorf("block FP8 gemm: invalid kernel name %q or shape N=%d K=%d", g.Name, g.N, g.K)
	}
	helpers := ""
	store := "out[(size_t)row * N + col + c] = sum[c];"
	if g.Multimem {
		helpers = multimemRedHelper
		store = "eg_multimem_red_add_f32(&out[(size_t)row * N + col + c], sum[c]);"
	}
	return ummaHelpers + helpers + blockFP8MMA + fmt.Sprintf(blockFP8Kernel, g.Name, g.N, g.K, store), nil
}

const multimemRedHelper = `#ifndef EG_MULTIMEM_HELPERS
#define EG_MULTIMEM_HELPERS
// eg_multimem_red_add_f32 atomically adds v into the NVSwitch multicast address
// mc_addr across participating ranks. Under EG_HOST_EMU it accumulates into the
// shared host buffer representing the multicast reduction target.
EG_DEV void eg_multimem_red_add_f32(float* mc_addr, float v) {
#if defined(EG_HOST_EMU)
    *mc_addr += v;
#else
    asm volatile("multimem.red.relaxed.sys.global.add.f32 [%0], %1;" :: "l"(mc_addr), "f"(v) : "memory");
#endif
}
#endif
`

const blockFP8MMA = `
EG_DEV void eg_block_fp8_mma(uint32_t d, uint64_t a, uint64_t b, uint32_t accumulate, uint32_t sfa, uint32_t sfb) {
    // M=128, N=64, E4M3 operands and UE8M0 scale byte zero.
    constexpr uint32_t idesc = (8u << 24) | (1u << 23) | (8u << 17);
#if defined(EG_HOST_EMU)
    eg_emu_umma_mma(eg_umma_kind_mxf8f6f4, d, a, b, idesc, (int)accumulate, sfa, sfb);
#else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%5], [%6], p;\n}"
                 :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(sfa), "r"(sfb) : "memory");
#endif
}
`

const blockFP8Kernel = `
extern "C" __global__ void __launch_bounds__(128) %s(
    int m, const uint8_t* a, const uint8_t* b, const float* sa, const float* sb, float* out) {
    constexpr int N = %d, K = %d, KB = K / 128;
    EG_DYNAMIC_SMEM(unsigned char, smem);
    uint64_t* const bar = reinterpret_cast<uint64_t*>(smem);
    uint32_t* const slot = reinterpret_cast<uint32_t*>(bar + 1);
    unsigned char* const ap = eg_umma_align1024(smem + 128);
    unsigned char* const bp = ap + 16384;
    uint32_t* const sf = reinterpret_cast<uint32_t*>(bp + 8192);
    const int t = threadIdx.x, warp = t >> 5;
    const int row = blockIdx.y * 128 + t, col = blockIdx.x * 64;
    if (t == 0) {
        eg_umma_bar_init(bar, 1);
        eg_umma_bar_fence_init();
    }
    if (warp == 0) eg_umma_alloc(slot, 128);
    sf[t] = 0x7f7f7f7fu; // UE8M0 unit scales. FP32 scales apply after each K block.
    eg_fence_proxy_async();
    eg_umma_fence_before();
    __syncthreads();
    eg_umma_fence_after();
    const uint32_t d = *slot;
    float sum[64] = {};
    for (int h = 0; h < KB; ++h) {
        const int k = h * 128 + t;
        for (int r = 0; r < 128; ++r) {
            const int ar = blockIdx.y * 128 + r;
            const int x = t ^ ((r & 7) << 4);
            ap[r * 128 + x] = ar < m ? a[(size_t)ar * K + k] : 0;
            if (r < 64) bp[r * 128 + x] = b[(size_t)(col + r) * K + k];
        }
        eg_fence_proxy_async();
        __syncthreads();
        if (t == 0) {
            eg_umma_cp_scales(d + 64, eg_umma_desc_plain(sf, 128, 128));
            eg_umma_cp_scales(d + 68, eg_umma_desc_plain(sf, 128, 128));
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                eg_block_fp8_mma(d, eg_umma_desc_sw128(ap + s * 32), eg_umma_desc_sw128(bp + s * 32), s != 0, d + 64, d + 68);
            }
            eg_umma_commit(bar);
        }
        eg_umma_bar_wait(bar, h & 1);
        __syncthreads();
        eg_umma_fence_after();
        const float scale = row < m ? sa[(size_t)row * KB + h] * sb[(col / 128) * KB + h] : 0;
        #pragma unroll
        for (int c = 0; c < 64; c += 16) {
            uint32_t r[16];
            eg_umma_ld16(r, d + ((uint32_t)(32 * warp) << 16) + c);
            #pragma unroll
            for (int j = 0; j < 16; ++j) sum[c + j] = fmaf(__uint_as_float(r[j]), scale, sum[c + j]);
        }
        eg_umma_fence_before();
        __syncthreads();
    }
    if (row < m) {
        for (int c = 0; c < 64; ++c) %s
    }
    if (warp == 0) {
        eg_umma_fence_after();
        eg_umma_dealloc(d, 128);
    }
}
`
