// Model-agnostic CUDA C++ kernels for recurrent, linear-attention, and
// state-space hybrid layers with O(1) speculative verification rollback:
//   - mk_causal_conv1d_silu: Depthwise short causal 1D convolution
//     (kernel_size <= 4) + SiLU activation with circular/shift conv-state
//     updates and per-step speculative checkpointing into spec_conv_ring.
//   - mk_recurrent_gated_delta_step: Single-step O(1) and multi-token
//     speculative (M = K + 1) Gated DeltaRule / Linear-Attention recurrent
//     state update:
//       S_t = alpha_t * S_{t-1} + beta_t * (k_t (x) (v_t - S_{t-1}^T k_t))
//       o_t = S_t^T q_t
//     with per-token checkpoint writes into spec_state_ring[j, H, D_k, D_v].
//   - mk_recurrent_state_commit_or_rollback: Device-driven O(1) commit or
//     rollback inside a captured CUDA Graph, copying spec_state_ring[accepted]
//     and spec_conv_ring[accepted] back into live recurrent and conv1d states.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#ifndef MK_SSM_MAX_CONV_KERNEL
#define MK_SSM_MAX_CONV_KERNEL 4
#endif

// Sticky fault codes latched into d_fault.
#define MK_SSM_FAULT_NONE        0
#define MK_SSM_FAULT_NAN_INF     1
#define MK_SSM_FAULT_INVALID_ARG 2
#define MK_SSM_FAULT_RANGE       3

namespace mk_ssm_device {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

} // namespace mk_ssm_device

extern "C" {

// -----------------------------------------------------------------------------
// 1. mk_causal_conv1d_silu
// Depthwise short causal 1D convolution (1 <= kernel_size <= 4) followed by
// SiLU activation. Maintains live conv_state[channels, kernel_size - 1] and
// optionally checkpoints the post-token conv history after each speculative
// token j in [0, num_tokens) into spec_conv_ring[j, channels, kernel_size - 1]
// so draft rejections restore the conv history in O(1).
//
// Grid:  ((channels + 255) / 256, 1, 1)
// Block: (256, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_causal_conv1d_silu(
    const float* __restrict__ conv_in,     // [num_tokens, channels]
    const float* __restrict__ conv_weight, // [channels, kernel_size]
    const float* __restrict__ conv_bias,   // [channels] or nullptr
    float* __restrict__ conv_state,        // [channels, kernel_size - 1]
    float* __restrict__ spec_conv_ring,    // [num_tokens, channels, kernel_size - 1] or nullptr
    float* __restrict__ conv_out,          // [num_tokens, channels]
    int num_tokens,
    int channels,
    int kernel_size,
    int save_spec_ring,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (num_tokens <= 0 || channels <= 0 ||
        kernel_size <= 0 || kernel_size > MK_SSM_MAX_CONV_KERNEL) {
        if (d_fault != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            atomicCAS(d_fault, 0, MK_SSM_FAULT_INVALID_ARG);
        }
        return;
    }

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }

    const int history_len = kernel_size - 1;
    const float* w_row = conv_weight + (size_t)c * kernel_size;
    float w_reg[MK_SSM_MAX_CONV_KERNEL];
#pragma unroll
    for (int m = 0; m < MK_SSM_MAX_CONV_KERNEL; ++m) {
        w_reg[m] = (m < kernel_size) ? w_row[m] : 0.0f;
    }

    float hist[MK_SSM_MAX_CONV_KERNEL - 1];
    float* state_row = (conv_state != nullptr && history_len > 0)
        ? (conv_state + (size_t)c * history_len)
        : nullptr;
#pragma unroll
    for (int m = 0; m < MK_SSM_MAX_CONV_KERNEL - 1; ++m) {
        hist[m] = (state_row != nullptr && m < history_len) ? state_row[m] : 0.0f;
    }

    const float bias_val = (conv_bias != nullptr) ? conv_bias[c] : 0.0f;

    for (int j = 0; j < num_tokens; ++j) {
        float x = conv_in[(size_t)j * channels + c];
        if (!isfinite(x)) {
            if (d_fault != nullptr) {
                atomicCAS(d_fault, 0, MK_SSM_FAULT_NAN_INF);
            }
            return;
        }

        float acc = bias_val;
        for (int m = 0; m < history_len; ++m) {
            acc = fmaf(hist[m], w_reg[m], acc);
        }
        acc = fmaf(x, w_reg[history_len], acc);

        float y = mk_ssm_device::silu_f32(acc);
        conv_out[(size_t)j * channels + c] = y;

        // Shift causal history window and insert x as newest history entry.
        if (history_len > 0) {
            for (int m = 0; m < history_len - 1; ++m) {
                hist[m] = hist[m + 1];
            }
            hist[history_len - 1] = x;

            if (save_spec_ring != 0 && spec_conv_ring != nullptr) {
                float* ring_slot = spec_conv_ring +
                    ((size_t)j * channels + c) * history_len;
                for (int m = 0; m < history_len; ++m) {
                    ring_slot[m] = hist[m];
                }
            }
        }
    }

    if (state_row != nullptr) {
        for (int m = 0; m < history_len; ++m) {
            state_row[m] = hist[m];
        }
    }
}

// -----------------------------------------------------------------------------
// 2. mk_recurrent_gated_delta_step
// Single-step O(1) and multi-token speculative (M = K + 1) Gated DeltaRule /
// Linear-Attention recurrent state update:
//   S_t = alpha_t * S_{t-1} + beta_t * (k_t (x) (v_t - S_{t-1}^T k_t))
//   o_t = S_t^T q_t
//
// During a speculative verify pass of M = K + 1 tokens
// ([bonus_prev, draft_0, ..., draft_{K-1}]), checkpoints S_{t_0 + j} into
// spec_state_ring[j, H, D_k, D_v] for each step j in [0, K].
//
// Grid:  (num_heads, 1, 1)
// Block: (min(val_dim, 256), 1, 1) -- each thread owns one or more columns dv
// -----------------------------------------------------------------------------
__global__ void mk_recurrent_gated_delta_step(
    const float* __restrict__ q,          // [num_tokens, num_heads, key_dim]
    const float* __restrict__ k,          // [num_tokens, num_heads, key_dim]
    const float* __restrict__ v,          // [num_tokens, num_heads, val_dim]
    const float* __restrict__ alpha,      // [num_tokens, num_heads]
    const float* __restrict__ beta,       // [num_tokens, num_heads]
    float* __restrict__ state,            // [num_heads, key_dim, val_dim]
    float* __restrict__ spec_state_ring,  // [num_tokens, num_heads, key_dim, val_dim] or nullptr
    float* __restrict__ out,              // [num_tokens, num_heads, val_dim]
    int num_tokens,
    int num_heads,
    int key_dim,
    int val_dim,
    int save_spec_ring,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (num_tokens <= 0 || num_heads <= 0 || key_dim <= 0 || val_dim <= 0) {
        if (d_fault != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            atomicCAS(d_fault, 0, MK_SSM_FAULT_INVALID_ARG);
        }
        return;
    }

    const int h = blockIdx.x;
    if (h >= num_heads) {
        return;
    }

    const size_t head_state_elems = (size_t)key_dim * val_dim;
    const size_t total_state_elems = (size_t)num_heads * head_state_elems;
    float* head_state = state + (size_t)h * head_state_elems;

    for (int j = 0; j < num_tokens; ++j) {
        const size_t qk_base = ((size_t)j * num_heads + h) * key_dim;
        const size_t v_base  = ((size_t)j * num_heads + h) * val_dim;
        const float* q_jh = q + qk_base;
        const float* k_jh = k + qk_base;
        const float* v_jh = v + v_base;
        float* out_jh = out + v_base;

        const float a_jh = alpha[(size_t)j * num_heads + h];
        const float b_jh = beta[(size_t)j * num_heads + h];
        if (!isfinite(a_jh) || !isfinite(b_jh)) {
            if (d_fault != nullptr) {
                atomicCAS(d_fault, 0, MK_SSM_FAULT_NAN_INF);
            }
            return;
        }

        float* ring_head = (save_spec_ring != 0 && spec_state_ring != nullptr)
            ? (spec_state_ring + (size_t)j * total_state_elems + (size_t)h * head_state_elems)
            : nullptr;

        for (int dv = threadIdx.x; dv < val_dim; dv += blockDim.x) {
            float v_val = v_jh[dv];
            if (!isfinite(v_val)) {
                if (d_fault != nullptr) {
                    atomicCAS(d_fault, 0, MK_SSM_FAULT_NAN_INF);
                }
                return;
            }

            // 1. Retrieve (S_{t-1}^T k_t)[dv] = sum_{dk} S_{t-1}[dk, dv] * k_t[dk].
            float retrieved = 0.0f;
            for (int dk = 0; dk < key_dim; ++dk) {
                retrieved = fmaf(head_state[(size_t)dk * val_dim + dv], k_jh[dk], retrieved);
            }

            // 2. Delta rule writing term: beta_t * (v_t[dv] - retrieved).
            float delta = b_jh * (v_val - retrieved);

            // 3. Update S_t[dk, dv], checkpoint spec_state_ring[j], and accumulate o_t[dv] = (S_t^T q_t)[dv].
            float o_acc = 0.0f;
            for (int dk = 0; dk < key_dim; ++dk) {
                size_t idx = (size_t)dk * val_dim + dv;
                float s_new = fmaf(k_jh[dk], delta, a_jh * head_state[idx]);
                head_state[idx] = s_new;
                if (ring_head != nullptr) {
                    ring_head[idx] = s_new;
                }
                o_acc = fmaf(s_new, q_jh[dk], o_acc);
            }
            out_jh[dv] = o_acc;
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 3. mk_recurrent_state_commit_or_rollback
// Given device-computed accepted_count (0 <= accepted <= K, where
// max_verify_tokens = K + 1), copies spec_state_ring[accepted] back into live
// recurrent state S and spec_conv_ring[accepted] back into live conv_state in
// a single kernel launch inside the speculative CUDA Graph.
//
// Grid:  ((max(state_elems, conv_elems) + 255) / 256, 1, 1)
// Block: (256, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_recurrent_state_commit_or_rollback(
    float* __restrict__ state,                  // [num_heads, key_dim, val_dim]
    const float* __restrict__ spec_state_ring,  // [max_verify_tokens, num_heads, key_dim, val_dim]
    float* __restrict__ conv_state,             // [channels, kernel_size - 1] or nullptr
    const float* __restrict__ spec_conv_ring,   // [max_verify_tokens, channels, kernel_size - 1] or nullptr
    const int* __restrict__ d_accepted_count,   // device scalar in [0, max_verify_tokens - 1]
    int* __restrict__ d_committed_pos,          // optional device counter incremented by accepted + 1
    int state_elems,
    int conv_elems,
    int max_verify_tokens,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (state_elems <= 0 || conv_elems < 0 || max_verify_tokens <= 0) {
        if (d_fault != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            atomicCAS(d_fault, 0, MK_SSM_FAULT_INVALID_ARG);
        }
        return;
    }

    const int accepted = (d_accepted_count != nullptr) ? *d_accepted_count : 0;
    if (accepted < 0 || accepted >= max_verify_tokens) {
        if (d_fault != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            atomicCAS(d_fault, 0, MK_SSM_FAULT_RANGE);
        }
        return;
    }

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    if (state != nullptr && spec_state_ring != nullptr) {
        const float* src_state = spec_state_ring + (size_t)accepted * state_elems;
        for (int i = tid; i < state_elems; i += stride) {
            state[i] = src_state[i];
        }
    }

    if (conv_elems > 0 && conv_state != nullptr && spec_conv_ring != nullptr) {
        const float* src_conv = spec_conv_ring + (size_t)accepted * conv_elems;
        for (int i = tid; i < conv_elems; i += stride) {
            conv_state[i] = src_conv[i];
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0 && d_committed_pos != nullptr) {
        *d_committed_pos += (accepted + 1);
    }
}

} // extern "C"
