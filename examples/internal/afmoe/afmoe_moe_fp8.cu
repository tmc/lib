#include "afmoe_tile.cuh"

__device__ __forceinline__ float fp8_byte(unsigned char code) {
    unsigned bits = code & 127u;
    unsigned sign = (unsigned)(code & 128u) << 24;
    unsigned man = bits & 7u;
    unsigned exp = bits >> 3;
    if (exp == 0)
        return __uint_as_float(sign | __float_as_uint((float)man * 0x1p-9f));
    // The host rejects nonfinite BF16 weights and never emits NaN encodings.
    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ float fp8_round_bf16(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return __uint_as_float(u & 0xffff0000u);
    }
    return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

__device__ __forceinline__ float fp8_swiglu(float g, float u) {
    g = fp8_round_bf16(g);
    u = fp8_round_bf16(u);
    float silu = fp8_round_bf16(g / (1.0f + expf(-g)));
    return fp8_round_bf16(__fmul_rn(silu, u));
}

__device__ __forceinline__ const unsigned char* fp8_row(
    const unsigned long long* table, int expert, int row, int cols
) {
    return reinterpret_cast<const unsigned char*>(table[expert]) + (size_t)row * (cols + 4);
}

// Dot products for one weight row per matrix and a tile of grouped routes.
// Reuse the packed weight across every token and use the same 128-lane
// reduction tree as the BF16 routed experts.
template <int R, int T>
__device__ __forceinline__ void fp8_dot(
    const unsigned char* a, const unsigned char* b, const float* x,
    const size_t (&offsets)[T], int cols, float* scratch, float* result
) {
    float acc[R][T] = {};
    float scaleA = *reinterpret_cast<const float*>(a);
    float scaleB = R == 2 ? *reinterpret_cast<const float*>(b) : 0.0f;
    for (int j = threadIdx.x; j < cols; j += 128) {
        float w0 = __fmul_rn(scaleA, fp8_byte(a[4+j]));
        float w1 = R == 2 ? __fmul_rn(scaleB, fp8_byte(b[4+j])) : 0.0f;
#pragma unroll
        for (int t = 0; t < T; t++) {
            float v = x[offsets[t] + j];
            acc[0][t] = __fadd_rn(acc[0][t], __fmul_rn(v, w0));
            if (R == 2)
                acc[1][t] = __fadd_rn(acc[1][t], __fmul_rn(v, w1));
        }
    }
    if constexpr (T == 1) {
        int t = threadIdx.x;
#pragma unroll
        for (int r = 0; r < R; r++) scratch[128*r + t] = acc[r][0];
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float* p = scratch + 128*r;
                float sum = __fadd_rn(__fadd_rn(p[t], p[t+64]), __fadd_rn(p[t+32], p[t+96]));
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
                if (t == 0) result[r] = sum;
            }
        }
    } else {
        afmoe_tile_reduce<128>(acc, scratch, result);
    }
}

extern "C" __global__ void AFMoESelectedGateUpFP8(
    const float* x, const unsigned long long* gate, const unsigned long long* up,
    const int* ids, float* activation, int hidden, int inter, int topK, int* fault
) {
    int row = blockIdx.x, route = blockIdx.y;
    if (blockDim.x != 128 || row >= inter || route >= topK) return;
    int expert = ids[route];
    if (expert < 0 || expert >= 128) {
        if (threadIdx.x == 0) atomicOr(fault, 2);
        return;
    }
    size_t offsets[1] = {0};
    __shared__ float scratch[256], result[2];
    fp8_dot<2, 1>(fp8_row(gate, expert, row, hidden), fp8_row(up, expert, row, hidden),
        x, offsets, hidden, scratch, result);
    if (threadIdx.x == 0) activation[(size_t)route * inter + row] = fp8_swiglu(result[0], result[1]);
}

extern "C" __global__ void AFMoESelectedDownFP8(
    const float* activation, const unsigned long long* weights, const int* ids,
    float* output, int inter, int hidden, int topK, int* fault
) {
    int row = blockIdx.x, route = blockIdx.y;
    if (blockDim.x != 128 || row >= hidden || route >= topK) return;
    int expert = ids[route];
    if (expert < 0 || expert >= 128) {
        if (threadIdx.x == 0) atomicOr(fault, 2);
        return;
    }
    size_t offsets[1] = {(size_t)route * inter};
    __shared__ float scratch[128], result[1];
    fp8_dot<1, 1>(fp8_row(weights, expert, row, inter), nullptr,
        activation, offsets, inter, scratch, result);
    if (threadIdx.x == 0) output[(size_t)route * hidden + row] = fp8_round_bf16(result[0]);
}

extern "C" __global__ void AFMoESelectedGateUpTokensFP8(
    const float* x, const unsigned long long* gate, const unsigned long long* up,
    const int* offsets, const int* pairs, float* activation,
    int hidden, int inter, int topK, int experts
) {
    constexpr int T = AFMOE_TILE_TOKENS;
    int row = blockIdx.x, expert = blockIdx.y;
    if (blockDim.x != 128 || row >= inter || expert >= experts) return;
    int end = offsets[expert+1];
    __shared__ float scratch[256*T], result[2*T];
    for (int first = offsets[expert]; first < end; first += T) {
        size_t in[T];
#pragma unroll
        for (int i = 0; i < T; i++)
            in[i] = (size_t)(pairs[min(first+i, end-1)] / topK) * hidden;
        fp8_dot<2, T>(fp8_row(gate, expert, row, hidden), fp8_row(up, expert, row, hidden),
            x, in, hidden, scratch, result);
        int t = threadIdx.x;
        if (t < T && first+t < end)
            activation[(size_t)pairs[first+t] * inter + row] = fp8_swiglu(result[t], result[T+t]);
        __syncthreads();
    }
}

extern "C" __global__ void AFMoESelectedDownTokensFP8(
    const float* activation, const unsigned long long* weights,
    const int* offsets, const int* pairs, float* output, int inter, int hidden, int experts
) {
    constexpr int T = AFMOE_TILE_TOKENS;
    int row = blockIdx.x, expert = blockIdx.y;
    if (blockDim.x != 128 || row >= hidden || expert >= experts) return;
    int end = offsets[expert+1];
    __shared__ float scratch[128*T], result[T];
    for (int first = offsets[expert]; first < end; first += T) {
        size_t in[T];
#pragma unroll
        for (int i = 0; i < T; i++)
            in[i] = (size_t)pairs[min(first+i, end-1)] * inter;
        fp8_dot<1, T>(fp8_row(weights, expert, row, inter), nullptr,
            activation, in, inter, scratch, result);
        int t = threadIdx.x;
        if (t < T && first+t < end)
            output[(size_t)pairs[first+t] * hidden + row] = fp8_round_bf16(result[t]);
        __syncthreads();
    }
}
