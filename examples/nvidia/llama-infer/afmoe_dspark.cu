#include <cuda_bf16.h>

// D-Spark (Draft-Spark / EAGLE-style speculative drafter for AFMoE) CUDA kernels.
// Consumes pre-final-norm hidden-state taps from the top 3 decoder layers
// ([N-3, N-2, N-1], e.g. 29..31 on 32-layer Trinity-Mini),
// fuses them with the scaled token embedding of the last token, runs the D-Spark
// SwiGLU FFN and device-side greedy argmax without host round-trips.

__device__ __forceinline__ float afmoe_dspark_round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float afmoe_dspark_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(unsigned(bits) << 16);
}

__device__ __forceinline__ float afmoe_dspark_silu_bf16(float x) {
    float g = afmoe_dspark_round_bf16(x);
    float sig = 1.0f / (1.0f + expf(-g));
    return afmoe_dspark_round_bf16(__fmul_rn(g, sig));
}

// afmoe_dspark_fuse_taps_bf16 normalizes each of the 3 layer taps of width
// hidden_size with RMSNorm, projects the concatenated 3*hidden_size normalized
// taps through fuse_weight [hidden_size, 3*hidden_size] (stored as BF16 bits),
// and adds the scaled token embedding token_embed [hidden_size] with BF16
// boundary rounding into out [hidden_size].
// Launch with gridDim.x = hidden_size, blockDim.x = 256.
extern "C" __global__ void afmoe_dspark_fuse_taps_bf16(
    const float* __restrict__ taps,
    const float* __restrict__ tap_norm_weights,
    const unsigned short* __restrict__ fuse_weight,
    const float* __restrict__ token_embed,
    float* __restrict__ out,
    int hidden_size,
    float eps) {
    int row = blockIdx.x;
    if (row >= hidden_size || hidden_size <= 0 || blockDim.x != 256) {
        return;
    }

    __shared__ float shared_red[256];
    __shared__ float inv_rms[3];

    // Step 1: Compute RMSNorm inverse scale for each of the 3 layer taps.
    for (int t = 0; t < 3; t++) {
        const float* tap = taps + (unsigned long long)t * hidden_size;
        float sum_sq = 0.0f;
        for (int col = threadIdx.x; col < hidden_size; col += blockDim.x) {
            float v = afmoe_dspark_round_bf16(tap[col]);
            sum_sq = __fadd_rn(sum_sq, __fmul_rn(v, v));
        }
        shared_red[threadIdx.x] = sum_sq;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                shared_red[threadIdx.x] = __fadd_rn(shared_red[threadIdx.x], shared_red[threadIdx.x + stride]);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float var = __fdiv_rn(shared_red[0], (float)hidden_size);
            inv_rms[t] = rsqrtf(__fadd_rn(var, eps));
        }
        __syncthreads();
    }

    // Step 2: Dot product of row of fuse_weight [hidden_size, 3*hidden_size]
    // with [RMSNorm(tap_0), RMSNorm(tap_1), RMSNorm(tap_2)].
    int total_cols = 3 * hidden_size;
    const unsigned short* w_row = fuse_weight + (unsigned long long)row * total_cols;
    float acc = 0.0f;
    for (int t = 0; t < 3; t++) {
        const float* tap = taps + (unsigned long long)t * hidden_size;
        const float* nw = tap_norm_weights + (unsigned long long)t * hidden_size;
        const unsigned short* w_tap = w_row + (unsigned long long)t * hidden_size;
        float scale = inv_rms[t];
        for (int col = threadIdx.x; col < hidden_size; col += blockDim.x) {
            float v = afmoe_dspark_round_bf16(tap[col]);
            float normed = afmoe_dspark_round_bf16(__fmul_rn(v, scale));
            float weighted = afmoe_dspark_round_bf16(__fmul_rn(normed, afmoe_dspark_round_bf16(nw[col])));
            float w = afmoe_dspark_bf16_to_f32(w_tap[col]);
            acc = __fadd_rn(acc, __fmul_rn(w, weighted));
        }
    }

    shared_red[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_red[threadIdx.x] = __fadd_rn(shared_red[threadIdx.x], shared_red[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float projected = afmoe_dspark_round_bf16(shared_red[0]);
        float emb = afmoe_dspark_round_bf16(token_embed[row]);
        out[row] = afmoe_dspark_round_bf16(__fadd_rn(projected, emb));
    }
}

// afmoe_dspark_swiglu_gemv_bf16 computes a fused 1-row/CTA Gate + Up projection
// followed by SwiGLU activation:
//   out[row] = bf16(silu(bf16(gate_row . x)) * bf16(up_row . x))
// Launch with gridDim.x = intermediate_size, blockDim.x = 256.
extern "C" __global__ void afmoe_dspark_swiglu_gemv_bf16(
    const unsigned short* __restrict__ gate_weight,
    const unsigned short* __restrict__ up_weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    int intermediate_size,
    int hidden_size) {
    int row = blockIdx.x;
    if (row >= intermediate_size || hidden_size <= 0 || blockDim.x != 256) {
        return;
    }

    __shared__ float gate_red[256];
    __shared__ float up_red[256];

    const unsigned short* gw = gate_weight + (unsigned long long)row * hidden_size;
    const unsigned short* uw = up_weight + (unsigned long long)row * hidden_size;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (int col = threadIdx.x; col < hidden_size; col += blockDim.x) {
        float xv = x[col];
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_dspark_bf16_to_f32(gw[col]), xv));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_dspark_bf16_to_f32(uw[col]), xv));
    }
    gate_red[threadIdx.x] = g_sum;
    up_red[threadIdx.x] = u_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            gate_red[threadIdx.x] = __fadd_rn(gate_red[threadIdx.x], gate_red[threadIdx.x + stride]);
            up_red[threadIdx.x] = __fadd_rn(up_red[threadIdx.x], up_red[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float g = afmoe_dspark_silu_bf16(gate_red[0]);
        float u = afmoe_dspark_round_bf16(up_red[0]);
        out[row] = afmoe_dspark_round_bf16(__fmul_rn(g, u));
    }
}

// afmoe_dspark_argmax_logit_bf16 finds the greedy argmax over vocab_size logits
// and writes the winning token ID directly into draft_tokens[step] on device
// without a host round-trip. Ties break toward the lower token ID.
// Launch with gridDim.x = 1, blockDim.x = 256.
extern "C" __global__ void afmoe_dspark_argmax_logit_bf16(
    const float* __restrict__ logits,
    int* __restrict__ draft_tokens,
    int step,
    int max_steps,
    int vocab_size) {
    if (step < 0 || step >= max_steps || vocab_size <= 0 || blockDim.x != 256) {
        return;
    }

    __shared__ float best_vals[256];
    __shared__ int best_ids[256];
    __shared__ int any_invalid[256];

    float local_best = -__int_as_float(0x7f800000);
    int local_id = vocab_size;
    int bad = 0;

    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = afmoe_dspark_round_bf16(logits[i]);
        bad |= !isfinite(v);
        if (v > local_best || (v == local_best && i < local_id)) {
            local_best = v;
            local_id = i;
        }
    }

    best_vals[threadIdx.x] = local_best;
    best_ids[threadIdx.x] = local_id;
    any_invalid[threadIdx.x] = bad;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int other = threadIdx.x + stride;
            if (best_vals[other] > best_vals[threadIdx.x] ||
                (best_vals[other] == best_vals[threadIdx.x] && best_ids[other] < best_ids[threadIdx.x])) {
                best_vals[threadIdx.x] = best_vals[other];
                best_ids[threadIdx.x] = best_ids[other];
            }
            any_invalid[threadIdx.x] |= any_invalid[other];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        draft_tokens[step] = any_invalid[0] ? -1 : best_ids[0];
    }
}
