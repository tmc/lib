#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

namespace relative_gated_partial {

using bf16 = unsigned short;
constexpr float log2e = 1.4426950408889634f;

__device__ int smaller(int lhs, int rhs) { return lhs < rhs ? lhs : rhs; }

__device__ float read(bf16 x) { return __uint_as_float(unsigned(x) << 16); }
__device__ bf16 encode(float x) {
    bf16 y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
__device__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ float div_full(float x, float y) {
    float z;
    asm("div.full.f32 %0, %1, %2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}
__device__ unsigned pair(bf16 a, bf16 b) { return unsigned(a) | (unsigned(b) << 16); }

__device__ void mma(float &c0, float &c1, float &c2, float &c3,
                    unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
}

template <bool Maximum>
__device__ float reduce(float x, float *tmp) {
    const int lane = threadIdx.x;
    tmp[lane] = x;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (lane < step)
            tmp[lane] = Maximum ? fmaxf(tmp[lane], tmp[lane + step])
                                : tmp[lane] + tmp[lane + step];
        __syncthreads();
    }
    const float result = tmp[0];
    __syncthreads();
    return result;
}
}  // namespace relative_gated_partial

extern "C" __global__ void relative_gated_partial_bf16(
    const unsigned short *q, const unsigned short *k, const unsigned short *v,
    const unsigned short *relative, float *partials, float *lse, int pos) {
    using namespace relative_gated_partial;
    using namespace relative_gated_config;
    const int head = blockIdx.x, split = blockIdx.y, chan = threadIdx.x;
    const int kv_head = head / (heads / kv_heads);
    const int visible = smaller(pos + 1, window), first = pos + 1 - visible;
    const int tile = (first / dim + split) * dim;
    const int position = tile + chan;
    const bool valid = position >= first && position <= pos;

    const int row = split * heads + head;
    __shared__ float tmp[dim], scores[dim], full_prob[dim];
    __shared__ bf16 prob[dim];
    const int warp = chan / 32, warp_lane = chan % 32;
    const int group = warp_lane / 4, coord = warp_lane % 4;
    const int p = coord * 2;
    const bf16 *query = q + head * dim;
    for (int block = warp * 32; block < (warp + 1) * 32; block += 8) {
        const int j = tile + block + group;
        const bool in_range = j >= first && j <= pos;
        const bf16 *key = k + ((j % window) * kv_heads + kv_head) * dim;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int step = 0; step < dim; step += 16) {
            const unsigned a0 = group == 0 ? pair(query[step + p], query[step + p + 1]) : 0;
            const unsigned a2 = group == 0 ? pair(query[step + p + 8], query[step + p + 9]) : 0;
            const unsigned b0 = in_range ? pair(key[step + p], key[step + p + 1]) : 0;
            const unsigned b1 = in_range ? pair(key[step + p + 8], key[step + p + 9]) : 0;
            mma(c0, c1, c2, c3, a0, a2, b0, b1);
        }
        if (group == 0) {
            scores[block + p] = c0;
            scores[block + p + 1] = c1;
        }
    }
    __syncthreads();
    float score = -__int_as_float(0x7f800000);
    if (valid)
        score = __fmaf_rn(scores[chan], scale * log2e,
                          read(relative[head * visible + (position - first)]) * log2e);
    const float peak = reduce<true>(score, tmp);
    const float probability = valid ? exp2_approx(score - peak) : 0;
    full_prob[chan] = probability;
    __syncthreads();
    float sum8 = 0;
    if (chan < 16) {
        const float *p = full_prob + 8 * chan;
        sum8 = ((p[0] + p[2]) + (p[4] + p[6])) + ((p[1] + p[3]) + (p[5] + p[7]));
    }
    const float total = reduce<false>(sum8, tmp);
    prob[chan] = encode(probability);
    __syncthreads();
    if (chan == 0)
        lse[row] = total > 0 ? peak + log2f(total) : -__int_as_float(0x7f800000);
    const float denominator = total > 0 ? total : 1;
    for (int block = warp * 32; block < (warp + 1) * 32; block += 8) {
        const int d = block + group;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int step = 0; step < dim; step += 16) {
            const int at = step + p;
            const int i0 = tile + at, i1 = i0 + 1, i8 = i0 + 8, i9 = i8 + 1;
            const unsigned a0 = group == 0 ? pair(prob[at], prob[at + 1]) : 0;
            const unsigned a2 = group == 0 ? pair(prob[at + 8], prob[at + 9]) : 0;
            const bf16 v0 = i0 >= first && i0 <= pos ? v[((i0 % window) * kv_heads + kv_head) * dim + d] : 0;
            const bf16 v1 = i1 >= first && i1 <= pos ? v[((i1 % window) * kv_heads + kv_head) * dim + d] : 0;
            const bf16 v8 = i8 >= first && i8 <= pos ? v[((i8 % window) * kv_heads + kv_head) * dim + d] : 0;
            const bf16 v9 = i9 >= first && i9 <= pos ? v[((i9 % window) * kv_heads + kv_head) * dim + d] : 0;
            mma(c0, c1, c2, c3, a0, a2, pair(v0, v1), pair(v8, v9));
        }
        if (group == 0) {
            partials[row * dim + block + p] = div_full(c0, denominator);
            partials[row * dim + block + p + 1] = div_full(c1, denominator);
        }
    }
}

namespace relative_gated_merge {

using bf16 = unsigned short;
constexpr float log2e = 1.4426950408889634f;
constexpr float ln2 = 0.6931471805599453f;

__device__ float read(bf16 x) { return __uint_as_float(unsigned(x) << 16); }
__device__ bf16 encode(float x) {
    bf16 y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
__device__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ float log2_approx(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ float reciprocal(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ float sigmoid(float x) { return reciprocal(1 + exp2_approx(-x * log2e)); }

}  // namespace relative_gated_merge

extern "C" __global__ void relative_gated_merge_bf16(
    const float *partials, const float *lse, const unsigned short *gate,
    const unsigned short *sink, unsigned short *output) {
    using namespace relative_gated_merge;
    using namespace relative_gated_config;
    const int head = blockIdx.x, chan = threadIdx.x;
    const int elem = head * dim + chan;
    float peak = -__int_as_float(0x7f800000);
    for (int split = 0; split < splits; ++split)
        peak = fmaxf(peak, lse[split * heads + head]);
    float weight[splits], tree[16] = {};
    for (int split = 0; split < splits; ++split) {
        weight[split] = exp2_approx(lse[split * heads + head] - peak);
        tree[split] = weight[split];
    }
    for (int step = 8; step; step /= 2)
        for (int split = 0; split < step; ++split)
            tree[split] += tree[split + step];
    const float total = tree[0];
    for (int split = splits; split < 16; ++split) tree[split] = 0;
    for (int split = 0; split < splits; ++split) {
        const float p = __fdividef(weight[split], total);
        tree[split] = partials[split * heads * dim + elem] * p;
    }
    for (int step = 8; step; step /= 2)
        for (int split = 0; split < step; ++split)
            tree[split] += tree[split + step];
    const float out = tree[0];
    const float normalizer = (log2_approx(total) + peak) * ln2;
    output[elem] = encode((out * sigmoid(read(gate[elem]))) *
                          sigmoid(normalizer - read(sink[head])));
}
