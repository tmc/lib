// wmix.cu: a stream that writes part of the bytes it moves. See wmix.go.
//
// bw_wmix shares the window and the out layout of the other kernels: the
// first block to start sets the deadline in ctl, every block works until
// it, a chunk counts if it started inside the window and ended by the
// deadline, and thread 0 of block b writes eight words to out[8b..8b+7].
//
// Its access is bw_stream's (mix.cu): each round, warp w of block b takes
// column c = (i+w) mod cols of each of BW_OPS regions, region j at
// b*bstride + j*stride, and its 32 lanes move 512 contiguous bytes there,
// 16 bytes a lane. A chunk is one warp's round: BW_OPS such operations,
// 4 KiB moved. Each operation is either a load from src (ld.global.v4,
// the default cache operator, as bw_stream) or a store to dst at the same
// offset (st.global.cg.v4, as bw_owned). Which is set by mask: in the
// block's round n, operation j is a store if bit (n mod 4)*BW_OPS + j of
// mask is set, so over any 4 consecutive rounds a warp makes popcount(mask)
// stores out of 32 operations. A store's 16 bytes per lane are values
// that depend on no load, and never zero. With dst = src the stores land
// in the columns the loads skip, interleaved with them in one buffer.
//
// The warps of a block advance together behind a barrier, so a block
// comes back to an address only after touching its whole slice. With
// passes > 0 a block stops after passes*cols columns.
//
// For the counted chunks of block b, tally[2b] is the bytes loaded and
// tally[2b+1] the bytes stored.
//
// bw_nonzero adds to count[0] the 32-bit words of p[0..words) that are
// not zero.

typedef unsigned long long u64;
typedef unsigned int u32;

#define BW_OUT 8
#define BW_OPS 8   // operations per lane per chunk: 4 KiB per warp
#define BW_COL 512 // bytes a warp moves in one operation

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

extern "C" __global__ void __launch_bounds__(1024) bw_wmix(const char* src, char* dst, u64 bstride, u64 stride, u64 cols,
                                                           u32 mask, u64 passes, u64* ctl, u64 lead, u64 window,
                                                           u64* out, u64* tally, u32* sink) {
    // sh: 0 deadline, 1 start, 2 chunks, 3 first, 4 last, 5 %smid at the
    // start, 6 the round's %globaltimer, 7 bytes stored in counted chunks.
    __shared__ u64 sh[8];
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
        sh[7] = 0;
    }
    __syncthreads();
    const u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const u64 off = (u64)blockIdx.x * bstride + lane * 16;
    const char* s0 = src + off;
    char* d0 = dst + off;
    const u64 stop = passes ? passes * cols : ~0ull;
    u64 units = 0, first = ~0ull, last = 0, stored = 0;
    u32 fold = 0;
#pragma unroll 1
    for (u64 i = 0, n = 0;; i += warps, n++) {
        __syncthreads();
        if (threadIdx.x == 0) sh[6] = bw_now();
        __syncthreads();
        const u64 t0 = sh[6], d = sh[0], w0 = d - window;
        if (t0 >= d || i >= stop) break;
        const u64 c = ((i + warp) % cols) * BW_COL;
        const u32 m = (mask >> ((n & 3) * BW_OPS)) & 0xffu;
        u32 v[BW_OPS][4];
#pragma unroll
        for (int j = 0; j < BW_OPS; j++) {
            v[j][0] = v[j][1] = v[j][2] = v[j][3] = 0;
            if (m & (1u << j)) {
                asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(d0 + c + j * stride), "r"(0x9e3779b9u), "r"((u32)n | 1u), "r"(lane | 1u), "r"(warp | 1u)
                             : "memory");
            } else {
                asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3])
                             : "l"(s0 + c + j * stride));
            }
        }
#pragma unroll
        for (int j = 0; j < BW_OPS; j++) fold ^= v[j][0] ^ v[j][1] ^ v[j][2] ^ v[j][3];
        if (lane == 0) {
            u64 t1 = bw_now();
            if (t0 >= w0 && t1 <= d) {
                units++;
                stored += (u64)__popc(m) * BW_COL;
                if (first == ~0ull) first = t0;
                last = t1;
            }
        }
    }
    if (fold == 0x9e3779b9u) sink[0] = fold;
    if (lane == 0) {
        atomicAdd(&sh[2], units);
        atomicAdd(&sh[7], stored);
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
    tally[2 * (u64)blockIdx.x] = sh[2] * BW_OPS * BW_COL - sh[7];
    tally[2 * (u64)blockIdx.x + 1] = sh[7];
}

extern "C" __global__ void bw_nonzero(const u32* p, u64 words, u64* count) {
    u64 n = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (u64)gridDim.x * blockDim.x) n += p[i] != 0;
    atomicAdd(count, n);
}
