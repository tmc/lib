// Ordered residual mix with an eight-column fold and separate tail reduction.
#include <cuda_bf16.h>
#include <math.h>

namespace {
constexpr unsigned width = 2304;
constexpr unsigned head = 2048;
constexpr unsigned threads = 256;
constexpr unsigned warps = threads / 32;
constexpr unsigned max_sources = 5;
constexpr unsigned source_reduce_width = 8;
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float reciprocal_sqrt(float x) {
    float out;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float block_sum(float x, float *workspace) {
    const unsigned lane = threadIdx.x % 32;
    for (unsigned shift = 16; shift != 0; shift /= 2)
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, shift));
    if (lane == 0)
        workspace[threadIdx.x / 32] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = lane < warps ? workspace[lane] : 0.0f;
        for (unsigned shift = warps / 2; shift != 0; shift /= 2)
            total = __fadd_rn(total, __shfl_xor_sync(0xffffffff, total, shift));
        if (lane == 0)
            workspace[warps] = total;
    }
    __syncthreads();
    const float total = workspace[warps];
    __syncthreads();
    return total;
}

// Pinned TTGIR blocked layout has eight consecutive head columns per
// thread. The PTX folds even and odd columns separately before the warp.
__device__ __forceinline__ float fold_head(const float *x) {
    const float even = __fadd_rn(__fadd_rn(x[0], x[2]), __fadd_rn(x[4], x[6]));
    const float odd = __fadd_rn(__fadd_rn(x[1], x[3]), __fadd_rn(x[5], x[7]));
    return __fadd_rn(even, odd);
}

__device__ __forceinline__ unsigned column(unsigned t, unsigned i) {
    return i < head / threads ? t * (head / threads) + i : head + t;
}

__device__ __forceinline__ float value(const bf16 *stack, const bf16 *last,
                                      const bf16 *addend, unsigned num_stack,
                                      unsigned source, unsigned col) {
    if (source < num_stack)
        return __bfloat162float(stack[source * width + col]);
    const float x = __bfloat162float(last[col]);
    if (!addend)
        return x;
    return __fadd_rn(x, __bfloat162float(addend[col]));
}
} // namespace

// Each CTA evaluates one FP32 pre-scaled query, one logical token.
// Exactly one destination pointer is non-null. The BF16 arm also requires Norm.
extern "C" __global__ __launch_bounds__(threads)
void attnres_ordered_2304(const bf16 *stack, const bf16 *last, const bf16 *addend,
                         const float *queries, const bf16 *norm, float *fp32_out,
                         bf16 *bf16_out, unsigned num_stack, float eps,
                         float norm_eps) {
    if (num_stack >= max_sources || !last || !queries ||
        ((fp32_out != nullptr) == (bf16_out != nullptr)) ||
        (bf16_out && !norm) || (num_stack && !stack))
        return;
    __shared__ float workspace[warps + 1];
    const unsigned t = threadIdx.x;
    const unsigned row = blockIdx.x * width;
    const float *q = queries + row;

    float scores[max_sources], rms[max_sources], peak = -INFINITY;
    for (unsigned n = 0; n <= num_stack; ++n) {
        float ss[head / threads], dot[head / threads];
        #pragma unroll
        for (unsigned i = 0; i < head / threads; ++i) {
            const unsigned d = column(t, i);
            const float x = value(stack, last, addend, num_stack, n, d);
            ss[i] = __fmul_rn(x, x);
            dot[i] = __fmul_rn(q[d], x);
        }
        const float x = value(stack, last, addend, num_stack, n, head + t);
        const float sq_head = block_sum(fold_head(ss), workspace);
        const float sq_tail = block_sum(__fmul_rn(x, x), workspace);
        const float dot_head = block_sum(fold_head(dot), workspace);
        const float dot_tail = block_sum(__fmul_rn(q[head + t], x), workspace);
        const float squares = __fadd_rn(sq_head, sq_tail);
        const float dots = __fadd_rn(dot_head, dot_tail);
        rms[n] = reciprocal_sqrt(__fmaf_rn(squares, 1.0f / width, eps));
        scores[n] = __fmul_rn(dots, rms[n]);
        peak = fmaxf(peak, scores[n]);
    }
    float weights[max_sources] = {};
    float exp_score[source_reduce_width] = {};
    for (unsigned n = 0; n <= num_stack; ++n) {
        exp_score[n] = expf(__fsub_rn(scores[n], peak));
        weights[n] = __fmul_rn(exp_score[n], rms[n]);
    }
    // Zero-padding follows Triton's next_power_of_2(num_stack + 1).
    // Padding smaller counts to eight leaves the same nonzero addition tree.
    #pragma unroll
    for (unsigned span = source_reduce_width / 2; span != 0; span /= 2) {
        #pragma unroll
        for (unsigned n = 0; n < span; ++n)
            exp_score[n] = __fadd_rn(exp_score[n], exp_score[n + span]);
    }
    const float inv_total = __fdiv_rn(1.0f, exp_score[0]);

    float mix[width / threads];
    float ss_head[head / threads], ss_tail = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < width / threads; ++i) {
        const unsigned d = column(t, i);
        float acc = 0.0f;
        for (unsigned n = 0; n <= num_stack; ++n) {
            const float x = value(stack, last, addend, num_stack, n, d);
            acc = __fmaf_rn(weights[n], x, acc);
        }
        mix[i] = __fmul_rn(acc, inv_total);
        if (fp32_out) {
            fp32_out[row + d] = mix[i];
        } else if (i < head / threads) {
            ss_head[i] = __fmul_rn(mix[i], mix[i]);
        } else {
            ss_tail = __fmul_rn(mix[i], mix[i]);
        }
    }
    if (fp32_out)
        return;

    const float sq_head = block_sum(fold_head(ss_head), workspace);
    const float sq_tail = block_sum(ss_tail, workspace);
    const float ss = __fadd_rn(sq_head, sq_tail);
    const float r = reciprocal_sqrt(__fadd_rn(__fdiv_rn(ss, float(width)), norm_eps));
    #pragma unroll
    for (unsigned i = 0; i < width / threads; ++i) {
        const unsigned d = column(t, i);
        const float scaled = __fmul_rn(__fmul_rn(mix[i], r), __bfloat162float(norm[row + d]));
        bf16_out[row + d] = __float2bfloat16_rn(scaled);
    }
}
