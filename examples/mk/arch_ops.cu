// Model-agnostic CUDA C++ architectural variation primitives:
//   - mk_qk_rmsnorm_rope_var: Fused per-head QK-RMSNorm + unified RoPE
//     (Standard, Partial rotary dim, Piecewise/Smooth, YaRN mscale, NoPE)
//     with device-pointer position d_pos for CUDA Graph capture compatibility.
//   - mk_moe_route_universal: Unified warp-cooperative MoE router supporting
//     ScoreSoftmax and ScoreSigmoid, additive expert_bias for selection while
//     preserving unbiased weights, Group-Limited Top-K routing, weight
//     normalization, scaling, and sticky fault detection.
//   - mk_attn_gated_output_bf16: Fused post-attention sigmoid output gate
//     (attn_out[i] * sigmoid(gate[i])) prior to o_proj.
//   - mk_mla_kv_decompress_rope: Multi-Head Latent Attention (MLA) low-rank
//     KV latent normalization, up-projection, RoPE key broadcast, and K/V split.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#ifndef MK_WARP_SIZE
#define MK_WARP_SIZE 32
#endif

#ifndef MK_MAX_EXPERTS
#define MK_MAX_EXPERTS 256
#endif

#ifndef MK_MAX_GROUPS
#define MK_MAX_GROUPS 64
#endif

// Fault codes latched into d_fault.
#define MK_ARCH_FAULT_NONE        0
#define MK_ARCH_FAULT_NAN_INF     1
#define MK_ARCH_FAULT_INVALID_ARG 2
#define MK_ARCH_FAULT_RANGE       3

namespace mk_arch_device {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = fmaxf(val, other);
    }
    return val;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// rope_turns returns pos*inv_freq/2π, the RoPE angle in turns, reduced to
// [-0.5, 0.5]. The products keep their rounding error (1/2π and pos*f as
// hi+lo), so the result is within about 2^-24 turns for pos below 2^24,
// where rounding the angle to float first loses 2^-8 radians at 131072.
// It matches eg_rope_turns in nvidia/x/tcgen05.
__device__ __forceinline__ float rope_turns(float pos, float inv_freq) {
    const float inv_2pi_hi = 0.159154937f;    // float(1/2π)
    const float inv_2pi_lo = 6.42063824e-09f; // 1/2π - inv_2pi_hi
    const float f_hi = __fmul_rn(inv_freq, inv_2pi_hi);
    const float f_lo = fmaf(inv_freq, inv_2pi_lo, fmaf(inv_freq, inv_2pi_hi, -f_hi));
    const float t_hi = __fmul_rn(pos, f_hi);
    const float t_lo = fmaf(pos, f_lo, fmaf(pos, f_hi, -t_hi));
    return __fadd_rn(t_hi - rintf(t_hi), t_lo);
}

// sincos_2pi sets *s and *c to sin and cos of turns*2π, for turns in
// [-1, 1]. CUDA 13.5 issues PTX 9.5 sin/cos.approx.2pi.ftz.f32 (two MUFU
// ops, 2^-20 max error); older toolkits use sincospif.
__device__ __forceinline__ void sincos_2pi(float turns, float* s, float* c) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm("sin.approx.2pi.ftz.f32 %0, %1;" : "=f"(*s) : "f"(turns));
    asm("cos.approx.2pi.ftz.f32 %0, %1;" : "=f"(*c) : "f"(turns));
#else
    sincospif(2.0f * turns, s, c);
#endif
}

} // namespace mk_arch_device

extern "C" {

// -----------------------------------------------------------------------------
// 1. mk_qk_rmsnorm_rope_var
// Fused per-head QK-RMSNorm (optional via apply_qk_norm) + unified RoPE kernel.
//
// Supports:
//   - Full or Partial rotary dimension (0 <= rotary_dim <= head_dim, even).
//     Elements in [rotary_dim, head_dim) pass through unrotated.
//   - Precomputed inverse-frequency table d_inv_freq[rotary_dim / 2] and
//     attention magnitude factor mscale so Standard, Partial, PiecewiseSmooth,
//     YaRN, and NoPE schedules execute in a single unified kernel.
//   - Device-pointer position const int* d_pos for CUDA Graph capture.
//
// Grid:  (num_q_heads + num_kv_heads, num_tokens, 1)
// Block: (32, 1, 1) -- one warp per head
// -----------------------------------------------------------------------------
__global__ void mk_qk_rmsnorm_rope_var(
    float* __restrict__ q,                    // [num_tokens, num_q_heads, head_dim]
    float* __restrict__ k,                    // [num_tokens, num_kv_heads, head_dim]
    const float* __restrict__ q_norm_weight,  // [head_dim] or nullptr
    const float* __restrict__ k_norm_weight,  // [head_dim] or nullptr
    const float* __restrict__ d_inv_freq,     // [rotary_dim / 2] or nullptr when rotary_dim == 0
    const int* __restrict__ d_pos,            // [num_tokens] device-side token positions
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int apply_qk_norm,
    float rms_eps,
    float mscale,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
        if (d_fault != nullptr && threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
            atomicCAS(d_fault, 0, MK_ARCH_FAULT_INVALID_ARG);
        }
        return;
    }

    const int head_idx = blockIdx.x;
    const int token_idx = blockIdx.y;
    const int total_heads = num_q_heads + num_kv_heads;
    if (head_idx >= total_heads) {
        return;
    }

    const bool is_q = (head_idx < num_q_heads);
    float* head_ptr = is_q
        ? (q + ((size_t)token_idx * num_q_heads + head_idx) * head_dim)
        : (k + ((size_t)token_idx * num_kv_heads + (head_idx - num_q_heads)) * head_dim);
    const float* norm_w = is_q ? q_norm_weight : k_norm_weight;

    const int lane = threadIdx.x & (MK_WARP_SIZE - 1);

    // Optional per-head RMSNorm scale factor before RoPE rotation.
    float inv_rms = 1.0f;
    if (apply_qk_norm != 0) {
        float sum_sq = 0.0f;
        for (int d = lane; d < head_dim; d += MK_WARP_SIZE) {
            float v = head_ptr[d];
            if (!isfinite(v)) {
                if (d_fault != nullptr) {
                    atomicCAS(d_fault, 0, MK_ARCH_FAULT_NAN_INF);
                }
                return;
            }
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = mk_arch_device::warp_reduce_sum(sum_sq);
        inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + rms_eps);
    }

    if (rotary_dim == 0 || d_inv_freq == nullptr) {
        if (apply_qk_norm != 0) {
            for (int d = lane; d < head_dim; d += MK_WARP_SIZE) {
                float w = (norm_w != nullptr) ? norm_w[d] : 1.0f;
                head_ptr[d] = head_ptr[d] * inv_rms * w;
            }
        }
        return;
    }

    // Normalize non-rotated tail [rotary_dim, head_dim) in place when QK-RMSNorm is active.
    if (apply_qk_norm != 0 && rotary_dim < head_dim) {
        for (int d = rotary_dim + lane; d < head_dim; d += MK_WARP_SIZE) {
            float w = (norm_w != nullptr) ? norm_w[d] : 1.0f;
            head_ptr[d] = head_ptr[d] * inv_rms * w;
        }
    }

    const int pos = (d_pos != nullptr) ? d_pos[token_idx] : token_idx;
    const float pos_f = static_cast<float>(pos);
    const int half_rot = rotary_dim >> 1;

    // Fused normalize + rotate pairs (2*i, 2*i+1) in [0, rotary_dim) in registers without global round-trip.
    for (int pair_idx = lane; pair_idx < half_rot; pair_idx += MK_WARP_SIZE) {
        int d0 = 2 * pair_idx;
        int d1 = d0 + 1;
        float x0 = head_ptr[d0];
        float x1 = head_ptr[d1];
        if (!isfinite(x0) || !isfinite(x1)) {
            if (d_fault != nullptr) {
                atomicCAS(d_fault, 0, MK_ARCH_FAULT_NAN_INF);
            }
            return;
        }
        if (apply_qk_norm != 0) {
            float w0 = (norm_w != nullptr) ? norm_w[d0] : 1.0f;
            float w1 = (norm_w != nullptr) ? norm_w[d1] : 1.0f;
            x0 = x0 * inv_rms * w0;
            x1 = x1 * inv_rms * w1;
        }
        float s = 0.0f;
        float c = 0.0f;
        mk_arch_device::sincos_2pi(mk_arch_device::rope_turns(pos_f, d_inv_freq[pair_idx]), &s, &c);
        c *= mscale;
        s *= mscale;
        head_ptr[d0] = x0 * c - x1 * s;
        head_ptr[d1] = x0 * s + x1 * c;
    }
}

// -----------------------------------------------------------------------------
// 2. mk_moe_route_universal
// Unified warp-cooperative MoE router kernel supporting:
//   - score_kind == 0 (ScoreSoftmax) and score_kind == 1 (ScoreSigmoid)
//   - Optional additive expert_bias[num_experts] used ONLY for expert selection
//     (and group scoring), while final routing weights come from unbiased scores.
//   - Group-Limited Top-K routing (num_groups >= 1, topk_group <= num_groups):
//     partitions E experts into G groups, scores each group by the sum of its
//     top-2 biased scores (or single max if group size == 1), masks out experts
//     outside the top topk_group groups, selects top_k experts overall,
//     optionally normalizes unbiased weights (route_norm != 0), and multiplies
//     by route_scale.
//   - Sticky NaN/Inf/range fault reporting via d_fault.
//
// Grid:  (num_tokens, 1, 1)
// Block: (32, 1, 1) -- warp-cooperative per token
// -----------------------------------------------------------------------------
__global__ void mk_moe_route_universal(
    const float* __restrict__ logits,       // [num_tokens, num_experts]
    const float* __restrict__ expert_bias,  // [num_experts] or nullptr
    int32_t* __restrict__ top_indices,      // [num_tokens, top_k]
    float* __restrict__ top_weights,        // [num_tokens, top_k]
    int num_tokens,
    int num_experts,
    int top_k,
    int score_kind,                         // 0 = softmax, 1 = sigmoid
    int num_groups,                         // >= 1
    int topk_group,                         // <= num_groups
    int route_norm,                         // 0 or 1
    float route_scale,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }

    const int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) {
        return;
    }

    const int lane = threadIdx.x & (MK_WARP_SIZE - 1);

    if (num_experts <= 0 || num_experts > MK_MAX_EXPERTS ||
        top_k <= 0 || top_k > num_experts ||
        num_groups <= 0 || num_groups > MK_MAX_GROUPS ||
        (num_experts % num_groups) != 0 ||
        topk_group <= 0 || topk_group > num_groups) {
        if (lane == 0 && d_fault != nullptr) {
            atomicCAS(d_fault, 0, MK_ARCH_FAULT_INVALID_ARG);
        }
        return;
    }

    __shared__ float smem_unbiased[MK_MAX_EXPERTS];
    __shared__ float smem_sel[MK_MAX_EXPERTS];
    __shared__ float smem_top_w[MK_MAX_EXPERTS];
    __shared__ float smem_group_score[MK_MAX_GROUPS];
    __shared__ uint8_t smem_group_active[MK_MAX_GROUPS];

    const float* row_logits = logits + (size_t)token_idx * num_experts;
    int32_t* out_idx = top_indices + (size_t)token_idx * top_k;
    float* out_w = top_weights + (size_t)token_idx * top_k;

    // Step 1: Validate finite logits & compute unbiased scores + biased selection scores.
    float local_max = -FLT_MAX;
    int local_bad = 0;
    for (int e = lane; e < num_experts; e += MK_WARP_SIZE) {
        float x = row_logits[e];
        if (!isfinite(x)) {
            local_bad = 1;
        }
        if (expert_bias != nullptr && !isfinite(expert_bias[e])) {
            local_bad = 1;
        }
        local_max = fmaxf(local_max, x);
    }
    if (__any_sync(0xffffffffu, local_bad != 0)) {
        if (lane == 0 && d_fault != nullptr) {
            atomicCAS(d_fault, 0, MK_ARCH_FAULT_NAN_INF);
        }
        return;
    }

    if (score_kind == 0) {
        // Softmax over all experts.
        float max_logit = mk_arch_device::warp_reduce_max(local_max);
        float local_sum = 0.0f;
        for (int e = lane; e < num_experts; e += MK_WARP_SIZE) {
            float p = expf(row_logits[e] - max_logit);
            smem_unbiased[e] = p;
            local_sum += p;
        }
        float inv_sum = 1.0f / mk_arch_device::warp_reduce_sum(local_sum);
        for (int e = lane; e < num_experts; e += MK_WARP_SIZE) {
            float p = smem_unbiased[e] * inv_sum;
            smem_unbiased[e] = p;
            float b = (expert_bias != nullptr) ? expert_bias[e] : 0.0f;
            smem_sel[e] = p + b;
        }
    } else {
        // Sigmoid per expert.
        for (int e = lane; e < num_experts; e += MK_WARP_SIZE) {
            float p = mk_arch_device::sigmoid_f32(row_logits[e]);
            smem_unbiased[e] = p;
            float b = (expert_bias != nullptr) ? expert_bias[e] : 0.0f;
            smem_sel[e] = p + b;
        }
    }
    __syncwarp();

    // Step 2: Group-Limited masking when num_groups > 1 and topk_group < num_groups.
    const int experts_per_group = num_experts / num_groups;
    for (int g = lane; g < num_groups; g += MK_WARP_SIZE) {
        smem_group_active[g] = 1;
        int base = g * experts_per_group;
        float top1 = -FLT_MAX;
        float top2 = -FLT_MAX;
        for (int i = 0; i < experts_per_group; ++i) {
            float v = smem_sel[base + i];
            if (v > top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        smem_group_score[g] = (experts_per_group >= 2) ? (top1 + top2) : top1;
    }
    __syncwarp();

    if (num_groups > 1 && topk_group < num_groups) {
        for (int g = lane; g < num_groups; g += MK_WARP_SIZE) {
            float my_g = smem_group_score[g];
            int rank = 0;
            for (int j = 0; j < num_groups; ++j) {
                float other_g = smem_group_score[j];
                if (other_g > my_g || (other_g == my_g && j < g)) {
                    rank++;
                }
            }
            smem_group_active[g] = (rank < topk_group) ? 1 : 0;
        }
        __syncwarp();
        for (int e = lane; e < num_experts; e += MK_WARP_SIZE) {
            int g = e / experts_per_group;
            if (smem_group_active[g] == 0) {
                smem_sel[e] = -FLT_MAX;
            }
        }
        __syncwarp();
    }

    // Step 3: Parallel warp-cooperative top_k selection using biased selection scores,
    // gathering unbiased weights into smem_top_w[0..top_k-1].
    int selected_count = 0;
    for (int e = lane; e < num_experts; e += MK_WARP_SIZE) {
        float my_s = smem_sel[e];
        if (my_s <= -FLT_MAX) {
            continue;
        }
        int rank = 0;
        for (int j = 0; j < num_experts; ++j) {
            float other_s = smem_sel[j];
            if (other_s > my_s || (other_s == my_s && j < e)) {
                rank++;
            }
        }
        if (rank < top_k) {
            out_idx[rank] = e;
            smem_top_w[rank] = smem_unbiased[e];
            selected_count++;
        }
    }
    __syncwarp();

    int total_selected = selected_count;
#pragma unroll
    for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        total_selected += __shfl_xor_sync(0xffffffffu, total_selected, offset);
    }
    if (total_selected < top_k) {
        if (lane == 0 && d_fault != nullptr) {
            atomicCAS(d_fault, 0, MK_ARCH_FAULT_RANGE);
        }
        return;
    }

    float local_w_sum = 0.0f;
    for (int k = lane; k < top_k; k += MK_WARP_SIZE) {
        local_w_sum += smem_top_w[k];
    }
    float weight_sum = mk_arch_device::warp_reduce_sum(local_w_sum);
    float norm_factor = (route_norm != 0 && weight_sum > 0.0f) ? (1.0f / weight_sum) : 1.0f;
    float final_scale = norm_factor * route_scale;
    for (int k = lane; k < top_k; k += MK_WARP_SIZE) {
        out_w[k] = smem_top_w[k] * final_scale;
    }
}

// -----------------------------------------------------------------------------
// 3. mk_attn_gated_output_bf16
// Fused post-attention sigmoid output gate (attn_out[i] * sigmoid(gate[i]))
// prior to o_proj.
// -----------------------------------------------------------------------------
__global__ void mk_attn_gated_output_bf16(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int n_elems,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) {
        return;
    }
    float a = __bfloat162float(attn_out[idx]);
    float g = __bfloat162float(gate[idx]);
    if (!isfinite(a) || !isfinite(g)) {
        if (d_fault != nullptr) {
            atomicCAS(d_fault, 0, MK_ARCH_FAULT_NAN_INF);
        }
        return;
    }
    float y = a * mk_arch_device::sigmoid_f32(g);
    out[idx] = __float2bfloat16_rn(y);
}

// -----------------------------------------------------------------------------
// 4. mk_mla_kv_decompress_rope
// Multi-Head Latent Attention (MLA) compressed latent KV projection & split:
//   - Optional RMSNorm over c_kv[kv_lora_rank]
//   - Up-projects normalized c_kv via w_ukv into per-head k_nope[qk_nope_head_dim]
//     and v[v_head_dim]
//   - Applies RoPE to shared decoupled k_pe[qk_rope_head_dim] and appends it to
//     each head's k_nope to form full per-head K[qk_nope_head_dim + qk_rope_head_dim].
//
// Grid:  (num_heads, num_tokens, 1)
// Block: (32, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_mla_kv_decompress_rope(
    const float* __restrict__ c_kv,           // [num_tokens, kv_lora_rank]
    const float* __restrict__ k_pe,           // [num_tokens, qk_rope_head_dim]
    const float* __restrict__ kv_norm_weight, // [kv_lora_rank] or nullptr
    const float* __restrict__ w_ukv,          // [num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank]
    const float* __restrict__ d_inv_freq,     // [qk_rope_head_dim / 2]
    const int* __restrict__ d_pos,            // [num_tokens]
    float* __restrict__ k_out,                // [num_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim]
    float* __restrict__ v_out,                // [num_tokens, num_heads, v_head_dim]
    int num_heads,
    int kv_lora_rank,
    int qk_nope_head_dim,
    int qk_rope_head_dim,
    int v_head_dim,
    float rms_eps,
    float mscale,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    const int head_idx = blockIdx.x;
    const int token_idx = blockIdx.y;
    if (head_idx >= num_heads) {
        return;
    }
    const int lane = threadIdx.x & (MK_WARP_SIZE - 1);

    const float* token_ckv = c_kv + (size_t)token_idx * kv_lora_rank;
    const float* token_kpe = k_pe + (size_t)token_idx * qk_rope_head_dim;

    // Compute RMSNorm scale over c_kv[kv_lora_rank].
    float sum_sq = 0.0f;
    for (int r = lane; r < kv_lora_rank; r += MK_WARP_SIZE) {
        float v = token_ckv[r];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = mk_arch_device::warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(kv_lora_rank) + rms_eps);

    const int head_proj_Rows = qk_nope_head_dim + v_head_dim;
    const int full_k_dim = qk_nope_head_dim + qk_rope_head_dim;
    const float* head_w = w_ukv + (size_t)head_idx * head_proj_Rows * kv_lora_rank;
    float* head_k = k_out + ((size_t)token_idx * num_heads + head_idx) * full_k_dim;
    float* head_v = v_out + ((size_t)token_idx * num_heads + head_idx) * v_head_dim;

    // Up-project k_nope and v from normalized c_kv.
    for (int row = lane; row < head_proj_Rows; row += MK_WARP_SIZE) {
        const float* w_row = head_w + (size_t)row * kv_lora_rank;
        float acc = 0.0f;
        for (int r = 0; r < kv_lora_rank; ++r) {
            float nw = (kv_norm_weight != nullptr) ? kv_norm_weight[r] : 1.0f;
            float c_val = token_ckv[r] * inv_rms * nw;
            acc = fmaf(w_row[r], c_val, acc);
        }
        if (row < qk_nope_head_dim) {
            head_k[row] = acc;
        } else {
            head_v[row - qk_nope_head_dim] = acc;
        }
    }

    // Rotate decoupled k_pe and write into head_k[qk_nope_head_dim : full_k_dim].
    const int pos = (d_pos != nullptr) ? d_pos[token_idx] : token_idx;
    const float pos_f = static_cast<float>(pos);
    const int half_rope = qk_rope_head_dim >> 1;
    for (int pair_idx = lane; pair_idx < half_rope; pair_idx += MK_WARP_SIZE) {
        float x0 = token_kpe[2 * pair_idx];
        float x1 = token_kpe[2 * pair_idx + 1];
        float inv_freq = (d_inv_freq != nullptr) ? d_inv_freq[pair_idx] : 0.0f;
        float s = 0.0f;
        float c = 0.0f;
        mk_arch_device::sincos_2pi(mk_arch_device::rope_turns(pos_f, inv_freq), &s, &c);
        c *= mscale;
        s *= mscale;
        head_k[qk_nope_head_dim + 2 * pair_idx]     = x0 * c - x1 * s;
        head_k[qk_nope_head_dim + 2 * pair_idx + 1] = x0 * s + x1 * c;
    }
}

} // extern "C"
