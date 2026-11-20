// Shared helpers for the plant corpus. blockDim.x is a multiple of 32, at
// most 1024, and sh holds at least 32 floats.

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ float block_sum(float v, float* sh) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

__device__ float block_max(float v, float* sh) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -__uint_as_float(0x7f800000u);
    if (w == 0) v = warp_max(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

// round_frac rounds x to keep fraction bits, ties to even, as converting
// to a narrower format would (bf16: 7, fp16 and tf32: 10), ignoring range.
__device__ float round_frac(float x, int keep) {
    unsigned u = __float_as_uint(x);
    unsigned drop = 23 - keep;
    unsigned lsb = (u >> drop) & 1u;
    u += (1u << (drop - 1)) - 1u + lsb;
    u &= ~((1u << drop) - 1u);
    return __uint_as_float(u);
}

// bf16_load and bf16_store convert between float and bfloat16 bits;
// bf16_store rounds to nearest even.
__device__ float bf16_load(unsigned short h) { return __uint_as_float((unsigned)h << 16); }
__device__ unsigned short bf16_store(float x) { return (unsigned short)(__float_as_uint(round_frac(x, 7)) >> 16); }
