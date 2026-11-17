// kernel.cu: the bandwidth probe's kernels. See doc.go.
//
// Both kernels run for a window of device time rather than over a fixed
// amount of work. The first block of any launch that shares ctl to start
// sets ctl[0] to the deadline: its %globaltimer plus lead plus window.
// Every block of every such launch then works until the deadline. A launch
// started on another stream after the first therefore stops at the same
// time, and the window [deadline-window, deadline] is when the host
// expects both to be running; the blocks' timestamps say whether they
// were.
//
// Each warp works in chunks. A chunk of bw_copy reads 32*BW_VEC vectors of
// 16 bytes, L2 only, and writes them to the same offset of dst; a chunk of
// bw_fma runs BW_FMA_ITERS steps of BW_FMA_ACC independent multiply-adds
// on every lane. A chunk counts if it started inside the window and ended
// by the deadline. Warp w of the launch starts at chunk w and steps by
// the number of warps plus one, modulo chunks.
//
// Thread 0 of block b writes out[8b..8b+7]:
//
//	0  %smid at the start, plus one
//	1  %smid at the end, plus one
//	2  %globaltimer when the block started
//	3  %globaltimer when the block ended
//	4  chunks counted, over the block's warps
//	5  %globaltimer when the first counted chunk began
//	6  %globaltimer when the last counted chunk ended
//	7  the deadline
//
// The host clears ctl[0] before each launch or pair of launches.

typedef unsigned long long u64;
typedef unsigned int u32;

#define BW_OUT 8
#define BW_VEC 8       // 16-byte vectors per lane per chunk: 4 KiB per warp
#define BW_FMA_ITERS 64
#define BW_FMA_ACC 8   // flops per chunk: 32 * 64 * 8 * 2 = 32768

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

// bw_copy copies chunks of src to dst for the window. src and dst hold
// chunks*32*BW_VEC vectors of 16 bytes each.
extern "C" __global__ void __launch_bounds__(1024) bw_copy(const u32* src, u32* dst, u64 chunks,
                                                           u64* ctl, u64 lead, u64 window, u64* out) {
    __shared__ u64 sh[6];
    bw_begin(sh, ctl, lead, window);
    const u32 lane = threadIdx.x & 31;
    const u64 step = (u64)gridDim.x * (blockDim.x >> 5) + 1;
    u64 c = ((u64)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) % chunks;
    const u64 d = sh[0], w0 = d - window;
    u64 units = 0, first = ~0ull, last = 0;
#pragma unroll 1
    for (;;) {
        u64 t0 = 0;
        if (lane == 0) t0 = bw_now();
        t0 = __shfl_sync(0xffffffffu, t0, 0);
        if (t0 >= d) break;
        const u32* s = src + (c * 32 * BW_VEC + lane) * 4;
        u32* o = dst + (c * 32 * BW_VEC + lane) * 4;
        u32 v[BW_VEC][4];
#pragma unroll
        for (int i = 0; i < BW_VEC; i++)
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v[i][0]), "=r"(v[i][1]), "=r"(v[i][2]), "=r"(v[i][3])
                         : "l"(s + i * 32 * 4));
#pragma unroll
        for (int i = 0; i < BW_VEC; i++)
            asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(o + i * 32 * 4), "r"(v[i][0]), "r"(v[i][1]), "r"(v[i][2]), "r"(v[i][3])
                         : "memory");
        if (lane == 0) {
            u64 t1 = bw_now();
            if (t0 >= w0 && t1 <= d) {
                units++;
                if (first == ~0ull) first = t0;
                last = t1;
            }
        }
        c = (c + step) % chunks;
    }
    bw_end(sh, out, units, first, last);
}

// bw_fma runs chunks of multiply-adds on registers for the window. It
// reads nothing; it writes dst[0] only if its result has one value, so
// that the compiler keeps the work. src and chunks are unused and the
// arguments match bw_copy's.
extern "C" __global__ void __launch_bounds__(1024) bw_fma(const u32* src, u32* dst, u64 chunks,
                                                          u64* ctl, u64 lead, u64 window, u64* out) {
    __shared__ u64 sh[6];
    bw_begin(sh, ctl, lead, window);
    const u32 lane = threadIdx.x & 31;
    const u64 d = sh[0], w0 = d - window;
    float a[BW_FMA_ACC];
#pragma unroll
    for (int j = 0; j < BW_FMA_ACC; j++) a[j] = (float)(threadIdx.x + j);
    const float m = 0.999999f, k = 0.5f;
    u64 units = 0, first = ~0ull, last = 0;
#pragma unroll 1
    for (;;) {
        u64 t0 = 0;
        if (lane == 0) t0 = bw_now();
        t0 = __shfl_sync(0xffffffffu, t0, 0);
        if (t0 >= d) break;
#pragma unroll 1
        for (int i = 0; i < BW_FMA_ITERS; i++) {
#pragma unroll
            for (int j = 0; j < BW_FMA_ACC; j++) a[j] = fmaf(a[j], m, k);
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
    float sum = 0;
#pragma unroll
    for (int j = 0; j < BW_FMA_ACC; j++) sum += a[j];
    if (sum == 1234.5f) dst[0] = __float_as_uint(sum);
    bw_end(sh, out, units, first, last);
}
