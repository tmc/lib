// tcgen05.cu is the source of the tcgen05.* fixtures. Each build defines
// CTA_GROUP (1 or 2) and optionally BLOCK_SCALE (2 or 4, the scale_vec) and
// holds one kernel, umma, issuing from one elected thread: an f16 MMA with A
// in shared memory, an f16 MMA with A in tensor memory, optionally a scale
// copy and a block-scaled NVFP4 MMA, and a commit; then every warp reads
// back its accumulator rows. Operand values are arbitrary: the fixtures
// record how ptxas lowers the instructions, not what they compute.
#include <cstdint>

#define STR2(x) #x
#define STR(x) STR2(x)
#define G "cta_group::" STR(CTA_GROUP)

extern "C" __global__ void
#if CTA_GROUP == 2
__cluster_dims__(2, 1, 1)
#endif
umma(uint64_t adesc, uint64_t bdesc, uint32_t idesc, float* out) {
    __shared__ uint32_t slot;
    __shared__ __align__(8) uint64_t mbar;
    const int warp = threadIdx.x / 32;
    if (warp == 0) {
        asm volatile("tcgen05.alloc." G ".sync.aligned.shared::cta.b32 [%0], 128;"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&slot)) : "memory");
    }
    __syncthreads();
    const uint32_t d = slot;
    if (warp == 0) {
        uint32_t leader;
        asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(leader));
        if (leader) {
            asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                         "tcgen05.mma." G ".kind::f16 [%0], %1, %2, %3, p;\n}"
                         :: "r"(d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(0) : "memory");
            asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                         "tcgen05.mma." G ".kind::f16 [%0], [%1], %2, %3, p;\n}"
                         :: "r"(d), "r"(d + 64), "l"(bdesc), "r"(idesc) : "memory");
#ifdef BLOCK_SCALE
            asm volatile("tcgen05.cp." G ".32x128b.warpx4 [%0], %1;" :: "r"(d + 96), "l"(adesc) : "memory");
            asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                         "tcgen05.mma." G ".kind::mxf4nvf4.block_scale.scale_vec::" STR(BLOCK_SCALE) "X [%0], %1, %2, %3, [%4], [%5], p;\n}"
                         :: "r"(d), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(d + 96), "r"(d + 112) : "memory");
#endif
            const uint32_t m = (uint32_t)__cvta_generic_to_shared(&mbar);
#if CTA_GROUP == 2
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                         :: "r"(m), "h"((uint16_t)3) : "memory");
#else
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                         :: "r"(m) : "memory");
#endif
        }
    }
    __syncthreads();
    uint32_t v;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v) : "r"(d + ((uint32_t)(warp * 32) << 16)));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    out[blockIdx.x * blockDim.x + threadIdx.x] = __uint_as_float(v);
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc." G ".sync.aligned.b32 %0, 128;\n"
                     "tcgen05.relinquish_alloc_permit." G ".sync.aligned;" :: "r"(d) : "memory");
    }
}
