package probe

// ChainProbeCUDA extends the probe with a K loop that keeps D in TMEM.
// Operands have 32 bytes per row for all three formats. Each step owns its
// operand bytes and scale atoms in global memory. The barrier separates
// steps so neither the shared tile nor the TMEM scale columns are reused
// until the previous instruction has consumed them.
const ChainProbeCUDA = `
static __device__ __forceinline__ void tmem_mma_mxf4(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                                    uint32_t enable_d, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%5], [%6], p;\n}"
        :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(enable_d), "r"(sfa), "r"(sfb) : "memory");
}

extern "C" __global__ void __launch_bounds__(128) probe_chain(
    const uint8_t* __restrict__ input, uint32_t kind, uint32_t idesc,
    uint32_t steps, uint32_t* __restrict__ output
) {
    constexpr uint32_t a_bytes = 128 * 32, b_bytes = 16 * 32;
    constexpr uint32_t scale_bytes = 512;
    const uint32_t bytes = a_bytes + b_bytes + (kind != 0 ? 2 * scale_bytes : 0);
    const uint32_t tid = threadIdx.x, warp = tid >> 5;
    input += (size_t)blockIdx.x * steps * bytes;
    output += blockIdx.x * 128 * 16;
    extern __shared__ uint8_t dyn_smem[];
    uint8_t* a = align_smem_1024(dyn_smem);
    uint8_t* b = a + a_bytes;
    uint8_t* sa = b + b_bytes;
    uint8_t* sb = sa + scale_bytes;
    uint64_t* mbar = (uint64_t*)(sb + scale_bytes);
    uint32_t* slot = (uint32_t*)(mbar + 1);

    if (warp == 0) tmem_alloc(slot, 32u);
    if (tid == 0) mbar_init(mbar);
    __syncthreads();
    const uint32_t tm = *slot;
    const uint64_t da = make_sdesc(a, 128u, 256u, 0u);
    const uint64_t db = make_sdesc(b, 128u, 256u, 0u);

    for (uint32_t step = 0; step < steps; ++step, input += bytes) {
        for (uint32_t i = tid; i < a_bytes + b_bytes; i += 128u) {
            // Eight rows of two successive 16-byte K segments.
            const uint32_t r = i / 32, k = i % 32;
            const uint32_t dst = (r / 8) * 256 + (k / 16) * 128 + (r % 8) * 16 + k % 16;
            a[dst] = input[i];
        }
        if (kind != 0) {
            for (uint32_t i = tid; i < scale_bytes; i += 128u) {
                sa[i] = input[a_bytes + b_bytes + i];
                sb[i] = input[a_bytes + b_bytes + scale_bytes + i];
            }
        }
        sync_before_mma();
        if (tid == 0) {
            if (kind == 0) {
                tmem_mma_f16(tm, da, db, idesc, step != 0);
            } else {
                tmem_cp_scales_32x128b(tm + 16, make_sdesc(sa, 128u, 128u, 0u));
                tmem_cp_scales_32x128b(tm + 20, make_sdesc(sb, 128u, 128u, 0u));
                if (kind == 1)
                    tmem_mma_mxf8(tm, da, db, idesc, step != 0, tm + 16, tm + 20);
                else
                    tmem_mma_mxf4(tm, da, db, idesc, step != 0, tm + 16, tm + 20);
            }
            tmem_commit(mbar);
        }
        mbar_wait(mbar, step & 1u);
        __syncthreads();
    }

    uint32_t words[16];
    tmem_ld16(words, ((warp * 32u) << 16) | tm);
    #pragma unroll
    for (uint32_t i = 0; i < 16; ++i) output[tid * 16 + i] = words[i];
    __syncthreads();
    if (warp == 0) tmem_dealloc(tm, 32u);
}
`
