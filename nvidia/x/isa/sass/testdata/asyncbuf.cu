// Fixture kernels for the asynchronous-copy wait analysis. gen-asyncbuf.sh
// compiles this file; the .sass and .cubin.hex beside it are its output.
//
// Each kernel prefetches the next tile with cp.async while it reads the
// current one, the shape every pipelined shared-memory loop has. The copy is
// still in flight at the read, so the analysis must decide whether the two
// touch the same shared bytes:
//
//	double_buffer	tile k&1 is read while tile (k+1)&1 is filled: disjoint
//	double_buffer_same	the fill targets tile k&1, the one being read: a race
//	triple_buffer	three tiles, read s while s+2 is filled: disjoint
//	triple_buffer_late	read s+2, the tile being filled: a race
//	indirect_buffer	the tile read comes from global memory: undecidable
//
// The rest read a neighbouring warp's column, so a proof must hold across
// threads, which rests on two facts the analysis checks rather than
// assumes:
//
//	neighbor_buffer	double_buffer reading another warp's column: disjoint
//	warp_stage	the tile index is flipped by odd warps only, under a
//			divergent branch, so warps disagree on it: not decidable
//	no_barrier	each thread waits for its own copy, but no barrier
//			follows before another thread reads it: not decidable
//	own_column	each thread reads only what it copied, after its own
//			wait and with no barrier: disjoint from other threads
//	first_warp	only the first warp fills the 32-row tiles, which
//			every thread reads: disjoint only because the copies
//			run under threadIdx.x < 32
//
// __launch_bounds__(128) bounds threadIdx.x, which the disjointness proof needs.
// The loops are not unrolled, so the tile offsets are computed from k, as in
// a loop too large for the compiler to unroll.

#define T 128

__device__ __forceinline__ void copy16(void *smem, const void *gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

#define DOUBLE(name, FILL)                                                     \
extern "C" __global__ void __launch_bounds__(T)                                \
name(float4 *out, const float4 *in, int n) {                                   \
    __shared__ float4 buf[2][T];                                               \
    int t = threadIdx.x;                                                       \
    float4 acc = make_float4(0, 0, 0, 0);                                      \
    copy16(&buf[0][t], &in[t]);                                                \
    commit();                                                                  \
    _Pragma("unroll 1")                                                        \
    for (int k = 0; k < n; k++) {                                              \
        wait_all();                                                            \
        __syncthreads();                                                       \
        if (k + 1 < n) {                                                       \
            copy16(&buf[FILL][t], &in[(k + 1) * T + t]);                       \
            commit();                                                          \
        }                                                                      \
        float4 v = buf[k & 1][t];                                              \
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;                \
        __syncthreads();                                                       \
    }                                                                          \
    out[blockIdx.x * T + t] = acc;                                             \
}

DOUBLE(double_buffer, (k + 1) & 1)
DOUBLE(double_buffer_same, k & 1)

#define STEP(r, f)                                                             \
    wait_all();                                                                \
    __syncthreads();                                                           \
    copy16(&buf[f][t], &in[(k + 2) * T + t]);                                  \
    commit();                                                                  \
    {                                                                          \
        float4 v = buf[r][t];                                                  \
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;                \
    }                                                                          \
    k++;

#define TRIPLE(name, R0, R1, R2)                                               \
extern "C" __global__ void __launch_bounds__(T)                                \
name(float4 *out, const float4 *in, int n) {                                   \
    __shared__ float4 buf[3][T];                                               \
    int t = threadIdx.x;                                                       \
    float4 acc = make_float4(0, 0, 0, 0);                                      \
    copy16(&buf[0][t], &in[t]);                                                \
    copy16(&buf[1][t], &in[T + t]);                                            \
    commit();                                                                  \
    _Pragma("unroll 1")                                                        \
    for (int k = 0; k + 3 <= n;) {                                             \
        STEP(R0, 2)                                                            \
        STEP(R1, 0)                                                            \
        STEP(R2, 1)                                                            \
    }                                                                          \
    out[blockIdx.x * T + t] = acc;                                             \
}

TRIPLE(triple_buffer, 0, 1, 2)
TRIPLE(triple_buffer_late, 2, 0, 1)

extern "C" __global__ void __launch_bounds__(T)
indirect_buffer(float4 *out, const float4 *in, const int *sel, int n) {
    __shared__ float4 buf[2][T];
    int t = threadIdx.x;
    float4 acc = make_float4(0, 0, 0, 0);
    copy16(&buf[0][t], &in[t]);
    commit();
#pragma unroll 1
    for (int k = 0; k < n; k++) {
        wait_all();
        __syncthreads();
        if (k + 1 < n) {
            copy16(&buf[(k + 1) & 1][t], &in[(k + 1) * T + t]);
            commit();
        }
        float4 v = buf[sel[k] & 1][t];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        __syncthreads();
    }
    out[blockIdx.x * T + t] = acc;
}

extern "C" __global__ void __launch_bounds__(T)
neighbor_buffer(float4 *out, const float4 *in, int n) {
    __shared__ float4 buf[2][T];
    int t = threadIdx.x;
    float4 acc = make_float4(0, 0, 0, 0);
    copy16(&buf[0][t], &in[t]);
    commit();
#pragma unroll 1
    for (int k = 0; k < n; k++) {
        wait_all();
        __syncthreads();
        if (k + 1 < n) {
            copy16(&buf[(k + 1) & 1][t], &in[(k + 1) * T + t]);
            commit();
        }
        float4 v = buf[k & 1][(t + 32) & (T - 1)];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        __syncthreads();
    }
    out[blockIdx.x * T + t] = acc;
}

extern "C" __global__ void __launch_bounds__(T)
warp_stage(float4 *out, const float4 *in, const int *flip, int n) {
    __shared__ float4 buf[2][T];
    int t = threadIdx.x;
    float4 acc = make_float4(0, 0, 0, 0);
    int s = 0;
    copy16(&buf[0][t], &in[t]);
    commit();
#pragma unroll 1
    for (int k = 0; k < n; k++) {
        wait_all();
        __syncthreads();
        if ((t >> 5) & 1) {
            s ^= flip[k];
        }
        if (k + 1 < n) {
            copy16(&buf[s ^ 1][t], &in[(k + 1) * T + t]);
            commit();
        }
        float4 v = buf[s][(t + 32) & (T - 1)];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        __syncthreads();
    }
    out[blockIdx.x * T + t] = acc;
}

extern "C" __global__ void __launch_bounds__(T)
no_barrier(float4 *out, const float4 *in, int n) {
    __shared__ float4 buf[2][T];
    int t = threadIdx.x;
    float4 acc = make_float4(0, 0, 0, 0);
    copy16(&buf[0][t], &in[t]);
    commit();
#pragma unroll 1
    for (int k = 0; k < n; k++) {
        wait_all();
        if (k + 1 < n) {
            copy16(&buf[(k + 1) & 1][t], &in[(k + 1) * T + t]);
            commit();
        }
        float4 v = buf[k & 1][(t + 32) & (T - 1)];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        __syncthreads();
    }
    out[blockIdx.x * T + t] = acc;
}

extern "C" __global__ void __launch_bounds__(T)
own_column(float4 *out, const float4 *in, int n) {
    __shared__ float4 buf[T];
    int t = threadIdx.x;
    copy16(&buf[t], &in[blockIdx.x * T + t]);
    commit();
    wait_all();
    float4 v = buf[t];
    out[blockIdx.x * T + t] = v;
}

extern "C" __global__ void __launch_bounds__(T)
first_warp(float4 *out, const float4 *in, int n) {
    __shared__ float4 buf[2][32];
    int t = threadIdx.x;
    float4 acc = make_float4(0, 0, 0, 0);
    if (t < 32) {
        copy16(&buf[0][t], &in[t]);
        commit();
    }
#pragma unroll 1
    for (int k = 0; k < n; k++) {
        wait_all();
        __syncthreads();
        if (t < 32 && k + 1 < n) {
            copy16(&buf[(k + 1) & 1][t], &in[(k + 1) * 32 + t]);
            commit();
        }
        float4 v = buf[k & 1][t & 31];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        __syncthreads();
    }
    out[blockIdx.x * T + t] = acc;
}
