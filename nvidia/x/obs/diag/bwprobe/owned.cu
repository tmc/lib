// owned.cu: a copy whose counted bytes L2 cannot serve. See owned.go.
//
// bw_owned copies as bw_copy does (kernel.cu), in 4 KiB chunks per warp,
// reading and writing through L2 only, for a window of device time set
// through ctl, and writes the same eight words per block. What differs is
// which chunks it touches. Block b owns chunks [b*slice, (b+1)*slice) of
// src and of dst, and no other block of any launch on the same buffers
// touches them. The block's warps advance together: each round, warp w
// copies chunk (i+w) mod slice of the block's slice, and the block waits
// at a barrier before the next round. A block therefore comes back to a
// chunk only after it has copied its whole slice, so if the slice is
// larger than L2 no counted chunk is one another warp or block has just
// brought into L2.
//
// With passes > 0 a block stops after copying passes*slice chunks, even
// before the deadline.
//
// bw_owned_fill writes pseudo-random words to p, so the buffers hold
// neither zeros nor one repeated word.

typedef unsigned long long u64;
typedef unsigned int u32;

#define BW_OUT 8
#define BW_VEC 8 // 16-byte vectors per lane per chunk: 4 KiB per warp

static __device__ __forceinline__ u64 bw_now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

static __device__ __forceinline__ u32 bw_smid() {
    u32 s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

extern "C" __global__ void __launch_bounds__(1024) bw_owned(const u32* src, u32* dst, u64 slice, u64 passes,
                                                            u64* ctl, u64 lead, u64 window, u64* out) {
    // sh: 0 deadline, 1 start, 2 chunks, 3 first, 4 last, 5 %smid at the
    // start, 6 the round's %globaltimer.
    __shared__ u64 sh[7];
    if (threadIdx.x == 0) {
        u64 t = bw_now();
        u64 d = t + lead + window;
        u64 old = atomicCAS(ctl, 0ull, d);
        sh[0] = old ? old : d;
        sh[1] = t;
        sh[2] = 0;
        sh[3] = ~0ull;
        sh[4] = 0;
        sh[5] = bw_smid();
    }
    const u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const u64 base = (u64)blockIdx.x * slice;
    const u64 stop = passes ? passes * slice : ~0ull;
    u64 units = 0, first = ~0ull, last = 0;
#pragma unroll 1
    for (u64 i = 0;; i += warps) {
        __syncthreads();
        if (threadIdx.x == 0) sh[6] = bw_now();
        __syncthreads();
        const u64 t0 = sh[6], d = sh[0], w0 = d - window;
        if (t0 >= d || i >= stop) break;
        const u64 c = base + (i + warp) % slice;
        const u32* s = src + (c * 32 * BW_VEC + lane) * 4;
        u32* o = dst + (c * 32 * BW_VEC + lane) * 4;
        u32 v[BW_VEC][4];
#pragma unroll
        for (int k = 0; k < BW_VEC; k++)
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v[k][0]), "=r"(v[k][1]), "=r"(v[k][2]), "=r"(v[k][3])
                         : "l"(s + k * 32 * 4));
#pragma unroll
        for (int k = 0; k < BW_VEC; k++)
            asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(o + k * 32 * 4), "r"(v[k][0]), "r"(v[k][1]), "r"(v[k][2]), "r"(v[k][3])
                         : "memory");
        if (lane == 0) {
            u64 t1 = bw_now();
            if (t0 >= w0 && t1 <= d) {
                units++;
                if (first == ~0ull) first = t0;
                last = t1;
            }
        }
    }
    if (lane == 0) {
        atomicAdd(&sh[2], units);
        atomicMin(&sh[3], first);
        atomicMax(&sh[4], last);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    u64* o = out + (u64)blockIdx.x * BW_OUT;
    o[0] = sh[5] + 1;
    o[1] = (u64)bw_smid() + 1;
    o[2] = sh[1];
    o[3] = bw_now();
    o[4] = sh[2];
    o[5] = sh[2] ? sh[3] : 0;
    o[6] = sh[4];
    o[7] = sh[0];
}

extern "C" __global__ void bw_owned_fill(u32* p, u64 words, u32 seed) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (u64)gridDim.x * blockDim.x) {
        u32 x = (u32)i ^ (u32)(i >> 32) * 0x9e3779b9u ^ seed;
        x ^= x >> 16;
        x *= 0x85ebca6bu;
        x ^= x >> 13;
        x *= 0xc2b2ae35u;
        x ^= x >> 16;
        p[i] = x;
    }
}
