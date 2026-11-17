// mix.cu: a read-only stream and a dependent multiply-add chain. See mix.go.
//
// Both kernels share the window and the out layout of kernel.cu and
// owned.cu: the first block to start sets the deadline in ctl, every
// block works until it, a chunk counts if it started inside the window
// and ended by the deadline, and thread 0 of block b writes eight words
// to out[8b..8b+7].
//
// bw_stream reads and writes nothing else. A lane's chunk is BW_LOADS
// independent 16-byte loads (ld.global.v4, the default cache operator),
// stride bytes apart; the 32 lanes of a warp read 512 contiguous bytes at
// each of the BW_LOADS addresses, so a chunk is 4 KiB read. This is the
// access of a thread of the memory steps of cudaplan's two-stage test
// (twoMemPTX: LOADS 16-byte loads at a stride of 32 MiB, consecutive
// threads 16 bytes apart). Block b reads region j of its slice at
// src + b*bstride + j*stride, for j < BW_LOADS, and in each region the
// cols columns of 512 bytes from there. Its warps advance together:
// each round, warp w reads column (i+w) mod cols of every region, and
// the block waits at a barrier before the next round, so it comes back
// to a column only after reading its whole slice. With passes > 0 a block
// stops after passes*cols columns, even before the deadline. The loaded
// words are folded into one, written to sink only if it has one value,
// so that the loads are kept.
//
// bw_dep runs, on every lane, one chain of dependent multiply-adds,
// x = x*0.5 + 1, BW_DEP_UNROLL to a loop step, the loop of cudaplan's
// two-stage compute steps (twoCompPTX). A chunk is BW_DEP_STEPS steps.
// Inside the loop it touches no memory; it writes sink only if its
// result has one value.

typedef unsigned long long u64;
typedef unsigned int u32;

#define BW_OUT 8
#define BW_LOADS 8      // 16-byte loads per lane per chunk: 4 KiB per warp
#define BW_COL 512      // bytes a warp reads at each load
#define BW_DEP_UNROLL 16
#define BW_DEP_STEPS 64 // multiply-adds per lane per chunk: 64 * 16 = 1024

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

// bw_begin takes the deadline for the block: sh[0] deadline, sh[1] start,
// sh[2] chunks, sh[3] first, sh[4] last, sh[5] %smid at the start.
static __device__ __forceinline__ void bw_begin(u64* sh, u64* ctl, u64 lead, u64 window) {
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
    __syncthreads();
}

static __device__ __forceinline__ void bw_end(u64* sh, u64* out, u64 units, u64 first, u64 last) {
    if ((threadIdx.x & 31) == 0) {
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

extern "C" __global__ void __launch_bounds__(1024) bw_stream(const char* src, u64 bstride, u64 stride, u64 cols,
                                                             u64 passes, u64* ctl, u64 lead, u64 window, u64* out,
                                                             u32* sink) {
    // sh[6] is the round's %globaltimer.
    __shared__ u64 sh[7];
    bw_begin(sh, ctl, lead, window);
    const u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const char* base = src + (u64)blockIdx.x * bstride + lane * 16;
    const u64 stop = passes ? passes * cols : ~0ull;
    u64 units = 0, first = ~0ull, last = 0;
    u32 fold = 0;
#pragma unroll 1
    for (u64 i = 0;; i += warps) {
        __syncthreads();
        if (threadIdx.x == 0) sh[6] = bw_now();
        __syncthreads();
        const u64 t0 = sh[6], d = sh[0], w0 = d - window;
        if (t0 >= d || i >= stop) break;
        const char* s = base + ((i + warp) % cols) * BW_COL;
        u32 v[BW_LOADS][4];
#pragma unroll
        for (int j = 0; j < BW_LOADS; j++)
            asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3])
                         : "l"(s + j * stride));
#pragma unroll
        for (int j = 0; j < BW_LOADS; j++) fold ^= v[j][0] ^ v[j][1] ^ v[j][2] ^ v[j][3];
        if (lane == 0) {
            u64 t1 = bw_now();
            if (t0 >= w0 && t1 <= d) {
                units++;
                if (first == ~0ull) first = t0;
                last = t1;
            }
        }
    }
    if (fold == 0x9e3779b9u) sink[0] = fold;
    bw_end(sh, out, units, first, last);
}

extern "C" __global__ void __launch_bounds__(1024) bw_dep(u64* ctl, u64 lead, u64 window, u64* out, u32* sink) {
    __shared__ u64 sh[6];
    bw_begin(sh, ctl, lead, window);
    const u32 lane = threadIdx.x & 31;
    const u64 d = sh[0], w0 = d - window;
    float x = 1.0f + (float)threadIdx.x / 1024.0f;
    u64 units = 0, first = ~0ull, last = 0;
#pragma unroll 1
    for (;;) {
        u64 t0 = 0;
        if (lane == 0) t0 = bw_now();
        t0 = __shfl_sync(0xffffffffu, t0, 0);
        if (t0 >= d) break;
#pragma unroll 1
        for (int i = 0; i < BW_DEP_STEPS; i++) {
#pragma unroll
            for (int j = 0; j < BW_DEP_UNROLL; j++) asm volatile("fma.rn.f32 %0, %0, 0f3F000000, 0f3F800000;" : "+f"(x));
        }
        if (lane == 0) {
            u64 t1 = bw_now();
            if (t0 >= w0 && t1 <= d) {
                units++;
                if (first == ~0ull) first = t0;
                last = t1;
            }
        }
    }
    if (x == 1234.5f) sink[0] = __float_as_uint(x);
    bw_end(sh, out, units, first, last);
}
