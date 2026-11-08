#include <cuda_bf16.h>
#include "afmoe_tile.cuh"

// These baseline kernels store BF16-valued activations in float32 buffers.
// A scalar/tree reduction is not a bitwise identity claim for a library GEMM.
__device__ float afmoe_core_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ float afmoe_core_weight(unsigned short x) {
    return __uint_as_float(unsigned(x) << 16);
}

__device__ void afmoe_embedding_row(
    const unsigned short* table, float* out, int token, int hidden, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden)
        out[i] = afmoe_core_round(__fmul_rn(afmoe_core_weight(table[(unsigned long long)token * hidden + i]), scale));
}

extern "C" __global__ void AfmoeEmbedding(
    const unsigned short* table, float* out, int token, int hidden, float scale) {
    afmoe_embedding_row(table, out, token, hidden, scale);
}

// AfmoeEmbeddingAt embeds token_ptr[blockIdx.y] into row blockIdx.y of out
// (stride hidden). An invalid token leaves its row unchanged.
extern "C" __global__ void AfmoeEmbeddingAt(
    const unsigned short* table, float* out, const int* token_ptr, int vocab, int hidden, float scale) {
    int token = token_ptr[blockIdx.y];
    out += (unsigned long long)blockIdx.y * hidden;
    if (token < 0 || token >= vocab) return;
    afmoe_embedding_row(table, out, token, hidden, scale);
}

__device__ void afmoe_linear_row(
    const unsigned short* weight, const float* x, float* out,
    int rows, int cols, int round_output) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float partial[256];
    int t = threadIdx.x;
    float sum = 0.0f;
    for (int col = t; col < cols; col += blockDim.x)
        sum = __fadd_rn(sum, __fmul_rn(afmoe_core_weight(weight[(unsigned long long)row * cols + col]), x[col]));
    partial[t] = sum;
    __syncthreads();
    if (blockDim.x == 256) {
        if (t < 64)
            partial[t] = __fadd_rn(__fadd_rn(partial[t], partial[t + 128]), __fadd_rn(partial[t + 64], partial[t + 192]));
        __syncthreads();
    } else {
        for (int stride = blockDim.x / 2; stride >= 64; stride /= 2) {
            if (t < stride)
                partial[t] = __fadd_rn(partial[t], partial[t + stride]);
            __syncthreads();
        }
    }
    if (t < 32) {
        if (blockDim.x >= 64)
            sum = __fadd_rn(partial[t], partial[t + 32]);
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, stride));
        if (t == 0)
            out[row] = round_output ? afmoe_core_round(sum) : sum;
    }
}

extern "C" __global__ void AfmoeLinear(
    const unsigned short* weight, const float* x, float* out,
    int rows, int cols, int round_output) {
    afmoe_linear_row(weight, x, out, rows, cols, round_output);
}

extern "C" __global__ void AfmoeLinearAt(
    const unsigned short* weight, const float* x, float* out,
    const int* pos_ptr, int max_pos, int rows, int cols, int round_output) {
    int pos = pos_ptr[0];
    if (pos < 0 || pos >= max_pos) return;
    afmoe_linear_row(weight, x, out + (unsigned long long)pos * rows, rows, cols, round_output);
}

extern "C" __global__ void AfmoeResidual(
    float* out, const float* x, const float* y, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) out[i] = afmoe_core_round(__fadd_rn(x[i], y[i]));
}

extern "C" __global__ void AfmoeArgmax(
    const float* logits, int* token, int width) {
    __shared__ float values[256];
    __shared__ int indices[256];
    __shared__ int invalid[256];
    float best = -__int_as_float(0x7f800000);
    int index = width;
    int bad = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = logits[i];
        bad |= !isfinite(v);
        if (v > best || (v == best && i < index)) {
            best = v;
            index = i;
        }
    }
    values[threadIdx.x] = best;
    indices[threadIdx.x] = index;
    invalid[threadIdx.x] = bad;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) {
            int other = threadIdx.x + stride;
            if (values[other] > values[threadIdx.x] ||
                (values[other] == values[threadIdx.x] && indices[other] < indices[threadIdx.x])) {
                values[threadIdx.x] = values[other];
                indices[threadIdx.x] = indices[other];
            }
            invalid[threadIdx.x] |= invalid[other];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) token[0] = invalid[0] ? -1 : indices[0];
}

// AfmoeLinearTokens is AfmoeLinear for tokens token-major rows of x (stride
// cols) into out (stride rows). Block (blockIdx.x, blockIdx.y) computes
// tokens [AFMOE_TILE_TOKENS*blockIdx.x, ...) of rows
// [AFMOE_TILE_ROWS*blockIdx.y, ...) as afmoe_tile.cuh describes; thread l
// is AfmoeLinear's lane l, so every output is bit-identical to an AfmoeLinear
// launch for that token. Launch with exactly 256 threads.
extern "C" __global__ void __launch_bounds__(256, 2) AfmoeLinearTokens(
    const unsigned short* weight, const float* x, float* out,
    int rows, int cols, int tokens, int round_output) {
    const int R = AFMOE_TILE_ROWS, T = AFMOE_TILE_TOKENS;
    int t0 = blockIdx.x * T, r0 = blockIdx.y * R;
    if (blockDim.x != 256 || t0 >= tokens || r0 >= rows) return;
    unsigned woff[R], xoff[T];
    afmoe_tile_offsets(woff, r0, rows, cols);
    afmoe_tile_offsets(xoff, t0, tokens, cols);
    float acc[R][T];
    afmoe_tile_dot<256, R, T, 1, false>(weight, weight, woff, x, xoff, cols, acc);
    __shared__ float scratch[AFMOE_TILE_SCRATCH];
    __shared__ float result[R * T];
    afmoe_tile_reduce<256>(acc, scratch, result);
    int r = threadIdx.x / T, t = threadIdx.x % T;
    if (threadIdx.x < R * T && r0 + r < rows && t0 + t < tokens) {
        float s = result[threadIdx.x];
        out[(unsigned long long)(t0 + t) * rows + r0 + r] = round_output ? afmoe_core_round(s) : s;
    }
}
