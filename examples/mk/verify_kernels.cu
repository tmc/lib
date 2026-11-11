// Model-agnostic CUDA C++ kernels for long-context tiled FlashDecode,
// circular sliding-window ring KV cache with speculative undo log,
// multi-query/GQA multi-token and tree-speculative verification attention,
// multi-layer hidden-state tap capture, lightweight drafter fusion/step,
// and device-side whole-step speculative accept/reject + sticky fault latch.

#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38F
#endif
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#endif

#ifndef MK_FLASH_TILE_KV
#define MK_FLASH_TILE_KV 64
#endif

#ifndef MK_WARP_SIZE
#define MK_WARP_SIZE 32
#endif

namespace {

__device__ __forceinline__ float mk_warp_reduce_max(float val) {
    for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = fmaxf(val, other);
    }
    return val;
}

__device__ __forceinline__ float mk_warp_reduce_sum(float val) {
    for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

}  // namespace

extern "C" {

// -----------------------------------------------------------------------------
// 1. mk_flash_decode_tiled
// Tiled online-softmax FlashDecode kernel with fixed 1 KiB shared memory per CTA
// (tile size = 64 KV positions: 64 * sizeof(float) scores + 64 * sizeof(float)
// weights + 128 * sizeof(float) reduction scratch = 1024 bytes).
// Supports arbitrary context lengths (>12K to 131K+) without dynamic smem overflow.
// Grid:  (num_q_heads, batch_size, 1)
// Block: (128, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_flash_decode_tiled(
    const float* __restrict__ q,          // [batch, num_q_heads, head_dim]
    const float* __restrict__ k_cache,    // [batch, max_seq_len, num_kv_heads, head_dim]
    const float* __restrict__ v_cache,    // [batch, max_seq_len, num_kv_heads, head_dim]
    float* __restrict__ out,              // [batch, num_q_heads, head_dim]
    int seq_len,
    int max_seq_len,
    int window_size,                      // >0 for sliding ring cache, <=0 for full linear cache
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float sm_scale,
    const int32_t* __restrict__ fault_latch
) {
    if (fault_latch != nullptr && *fault_latch != 0) {
        return;
    }

    // Fixed 1 KiB shared memory allocation (256 floats = 1024 bytes).
    __shared__ float smem_buf[256];
    float* smem_scores = smem_buf;                  // [64]
    float* smem_probs = smem_buf + 64;              // [64]
    float* smem_red = smem_buf + 128;               // [128]

    const int q_head = blockIdx.x;
    const int batch_idx = blockIdx.y;
    if (q_head >= num_q_heads) {
        return;
    }

    const int gqa_ratio = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const int kv_head = (gqa_ratio > 0) ? (q_head / gqa_ratio) : 0;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    const float* q_vec = q + ((size_t)batch_idx * num_q_heads + q_head) * head_dim;
    float* out_vec = out + ((size_t)batch_idx * num_q_heads + q_head) * head_dim;

    const int start_pos = (window_size > 0 && seq_len > window_size) ? (seq_len - window_size) : 0;
    const int ring_mod = (window_size > 0) ? window_size : max_seq_len;

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;

    // Each thread tracks a slice of head_dim in registers (up to 4 elements for head_dim <= 512).
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int tile_base = start_pos; tile_base < seq_len; tile_base += MK_FLASH_TILE_KV) {
        const int tile_count = min(MK_FLASH_TILE_KV, seq_len - tile_base);

        // Step 1: Compute scaled dot-product Q * K^T for up to 64 KV positions in this tile.
        for (int t = tid; t < tile_count; t += num_threads) {
            const int logical_pos = tile_base + t;
            const int phys_slot = (window_size > 0) ? (logical_pos % window_size) : logical_pos;
            const float* k_vec = k_cache +
                (((size_t)batch_idx * ring_mod + phys_slot) * num_kv_heads + kv_head) * head_dim;

            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += q_vec[d] * k_vec[d];
            }
            smem_scores[t] = dot * sm_scale;
        }
        __syncthreads();

        // Step 2: Find tile maximum across valid tile_count scores.
        float local_max = -FLT_MAX;
        for (int t = tid; t < tile_count; t += num_threads) {
            local_max = fmaxf(local_max, smem_scores[t]);
        }
        smem_red[tid] = local_max;
        __syncthreads();

        for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_red[tid] = fmaxf(smem_red[tid], smem_red[tid + stride]);
            }
            __syncthreads();
        }
        const float tile_max = smem_red[0];
        const float new_max = fmaxf(running_max, tile_max);
        const float rescale_old = (running_max == -FLT_MAX) ? 0.0f : expf(running_max - new_max);

        // Step 3: Compute unnormalized exp weights and tile sum.
        float local_sum = 0.0f;
        for (int t = tid; t < tile_count; t += num_threads) {
            float p = expf(smem_scores[t] - new_max);
            smem_probs[t] = p;
            local_sum += p;
        }
        smem_red[tid] = local_sum;
        __syncthreads();

        for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_red[tid] += smem_red[tid + stride];
            }
            __syncthreads();
        }
        const float tile_sum = smem_red[0];

        // Step 4: Rescale running accumulator and accumulate tile V contribution.
        acc0 *= rescale_old;
        acc1 *= rescale_old;
        acc2 *= rescale_old;
        acc3 *= rescale_old;

        for (int t = 0; t < tile_count; ++t) {
            const float prob = smem_probs[t];
            const int logical_pos = tile_base + t;
            const int phys_slot = (window_size > 0) ? (logical_pos % window_size) : logical_pos;
            const float* v_vec = v_cache +
                (((size_t)batch_idx * ring_mod + phys_slot) * num_kv_heads + kv_head) * head_dim;

            if (tid < head_dim) {
                acc0 += prob * v_vec[tid];
            }
            if (tid + num_threads < head_dim) {
                acc1 += prob * v_vec[tid + num_threads];
            }
            if (tid + 2 * num_threads < head_dim) {
                acc2 += prob * v_vec[tid + 2 * num_threads];
            }
            if (tid + 3 * num_threads < head_dim) {
                acc3 += prob * v_vec[tid + 3 * num_threads];
            }
        }

        running_sum = running_sum * rescale_old + tile_sum;
        running_max = new_max;
        __syncthreads();
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    if (tid < head_dim) {
        out_vec[tid] = acc0 * inv_sum;
    }
    if (tid + num_threads < head_dim) {
        out_vec[tid + num_threads] = acc1 * inv_sum;
    }
    if (tid + 2 * num_threads < head_dim) {
        out_vec[tid + 2 * num_threads] = acc2 * inv_sum;
    }
    if (tid + 3 * num_threads < head_dim) {
        out_vec[tid + 3 * num_threads] = acc3 * inv_sum;
    }
}

// -----------------------------------------------------------------------------
// 2. mk_kv_ring_write
// Circular sliding-window ring KV write (`phys_slot = pos % window_size`) with
// speculative undo-log preservation. Before overwriting `phys_slot` for
// speculative token index `spec_idx`, the previous K/V contents and previous
// logical position tag are saved into `undo_k`, `undo_v`, and `undo_pos`.
// Grid:  (num_spec_tokens, num_kv_heads, 1)
// Block: (head_dim, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_kv_ring_write(
    float* __restrict__ k_ring,           // [window_size, num_kv_heads, head_dim]
    float* __restrict__ v_ring,           // [window_size, num_kv_heads, head_dim]
    int32_t* __restrict__ slot_pos_tag,   // [window_size]
    float* __restrict__ undo_k,           // [max_spec_tokens, num_kv_heads, head_dim]
    float* __restrict__ undo_v,           // [max_spec_tokens, num_kv_heads, head_dim]
    int32_t* __restrict__ undo_pos,       // [max_spec_tokens]
    int32_t* __restrict__ undo_phys_slot, // [max_spec_tokens]
    const float* __restrict__ k_new,      // [num_spec_tokens, num_kv_heads, head_dim]
    const float* __restrict__ v_new,      // [num_spec_tokens, num_kv_heads, head_dim]
    int base_pos,
    int num_spec_tokens,
    int window_size,
    int num_kv_heads,
    int head_dim,
    int save_undo
) {
    const int spec_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    if (spec_idx >= num_spec_tokens || kv_head >= num_kv_heads || window_size <= 0) {
        return;
    }

    const int logical_pos = base_pos + spec_idx;
    const int phys_slot = logical_pos % window_size;
    const size_t ring_offset = ((size_t)phys_slot * num_kv_heads + kv_head) * head_dim;
    const size_t spec_offset = ((size_t)spec_idx * num_kv_heads + kv_head) * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        if (save_undo != 0 && undo_k != nullptr && undo_v != nullptr) {
            undo_k[spec_offset + d] = k_ring[ring_offset + d];
            undo_v[spec_offset + d] = v_ring[ring_offset + d];
        }
        k_ring[ring_offset + d] = k_new[spec_offset + d];
        v_ring[ring_offset + d] = v_new[spec_offset + d];
    }

    if (kv_head == 0 && threadIdx.x == 0) {
        if (save_undo != 0) {
            if (undo_pos != nullptr && slot_pos_tag != nullptr) {
                undo_pos[spec_idx] = slot_pos_tag[phys_slot];
            }
            if (undo_phys_slot != nullptr) {
                undo_phys_slot[spec_idx] = phys_slot;
            }
        }
        if (slot_pos_tag != nullptr) {
            slot_pos_tag[phys_slot] = logical_pos;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. mk_kv_ring_rollback
// Restores overwritten circular ring KV slots on draft rejection.
// Any speculative token index `spec_idx > accepted_count` (because index
// `accepted_count` is the accepted bonus token row or last valid verify row)
// has its overwritten ring slot restored in reverse order.
// Grid:  (1, num_kv_heads, 1)
// Block: (head_dim, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_kv_ring_rollback(
    float* __restrict__ k_ring,                 // [window_size, num_kv_heads, head_dim]
    float* __restrict__ v_ring,                 // [window_size, num_kv_heads, head_dim]
    int32_t* __restrict__ slot_pos_tag,         // [window_size]
    const float* __restrict__ undo_k,           // [max_spec_tokens, num_kv_heads, head_dim]
    const float* __restrict__ undo_v,           // [max_spec_tokens, num_kv_heads, head_dim]
    const int32_t* __restrict__ undo_pos,       // [max_spec_tokens]
    const int32_t* __restrict__ undo_phys_slot, // [max_spec_tokens]
    const int32_t* __restrict__ accepted_count_ptr,
    int num_spec_tokens,
    int num_kv_heads,
    int head_dim
) {
    const int kv_head = blockIdx.y;
    if (kv_head >= num_kv_heads) {
        return;
    }

    const int accepted_count = (accepted_count_ptr != nullptr) ? *accepted_count_ptr : 0;
    // Keep tokens [0 .. accepted_count] (accepted drafts + 1 bonus token at index accepted_count).
    // Roll back indices from num_spec_tokens - 1 down to accepted_count + 1.
    const int first_rollback_idx = accepted_count + 1;

    for (int spec_idx = num_spec_tokens - 1; spec_idx >= first_rollback_idx; --spec_idx) {
        const int phys_slot = undo_phys_slot[spec_idx];
        const size_t ring_offset = ((size_t)phys_slot * num_kv_heads + kv_head) * head_dim;
        const size_t spec_offset = ((size_t)spec_idx * num_kv_heads + kv_head) * head_dim;

        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            k_ring[ring_offset + d] = undo_k[spec_offset + d];
            v_ring[ring_offset + d] = undo_v[spec_offset + d];
        }
        if (kv_head == 0 && threadIdx.x == 0 && slot_pos_tag != nullptr && undo_pos != nullptr) {
            slot_pos_tag[phys_slot] = undo_pos[spec_idx];
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 4. mk_attention_verify_mqa
// Multi-Query / GQA multi-token speculative verification attention:
// evaluates M = K + 1 query tokens in parallel against the prefix KV cache and
// the M speculative KV positions.
// Supports both linear causal masking (`k_pos <= base_pos + q_idx`) when
// `tree_mask == nullptr`, and arbitrary tree-speculative ancestor bitmasks
// (`(tree_mask[q_idx] >> k_tree_idx) & 1`) when `tree_mask != nullptr`.
// Grid:  (num_q_heads, num_verify_tokens, 1)
// Block: (128, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_attention_verify_mqa(
    const float* __restrict__ q,          // [num_verify_tokens, num_q_heads, head_dim]
    const float* __restrict__ k_cache,    // [max_seq_len, num_kv_heads, head_dim]
    const float* __restrict__ v_cache,    // [max_seq_len, num_kv_heads, head_dim]
    const uint16_t* __restrict__ tree_mask, // optional [num_verify_tokens] bitmask over [0..num_verify_tokens-1]
    float* __restrict__ out,              // [num_verify_tokens, num_q_heads, head_dim]
    int base_pos,
    int num_verify_tokens,
    int window_size,                      // >0 for sliding ring cache, <=0 for full cache
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float sm_scale,
    const int32_t* __restrict__ fault_latch
) {
    if (fault_latch != nullptr && *fault_latch != 0) {
        return;
    }

    __shared__ float smem_buf[256];
    float* smem_scores = smem_buf;      // [64]
    float* smem_probs = smem_buf + 64;  // [64]
    float* smem_red = smem_buf + 128;   // [128]

    const int q_head = blockIdx.x;
    const int q_idx = blockIdx.y;
    if (q_head >= num_q_heads || q_idx >= num_verify_tokens) {
        return;
    }

    const int gqa_ratio = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const int kv_head = (gqa_ratio > 0) ? (q_head / gqa_ratio) : 0;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    const float* q_vec = q + ((size_t)q_idx * num_q_heads + q_head) * head_dim;
    float* out_vec = out + ((size_t)q_idx * num_q_heads + q_head) * head_dim;

    const int total_len = base_pos + num_verify_tokens;
    const int query_logical_pos = base_pos + q_idx;
    const int start_pos = (window_size > 0 && query_logical_pos + 1 > window_size)
        ? (query_logical_pos + 1 - window_size)
        : 0;

    const uint16_t mask_bits = (tree_mask != nullptr) ? tree_mask[q_idx] : 0u;

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int tile_base = start_pos; tile_base < total_len; tile_base += MK_FLASH_TILE_KV) {
        const int tile_count = min(MK_FLASH_TILE_KV, total_len - tile_base);

        for (int t = tid; t < tile_count; t += num_threads) {
            const int k_pos = tile_base + t;
            bool allowed = false;
            if (k_pos < base_pos) {
                allowed = true;
            } else {
                const int k_tree_idx = k_pos - base_pos;
                if (tree_mask != nullptr) {
                    allowed = ((mask_bits >> k_tree_idx) & 1u) != 0u;
                } else {
                    allowed = (k_pos <= query_logical_pos);
                }
            }

            if (!allowed) {
                smem_scores[t] = -FLT_MAX;
            } else {
                const int phys_slot = (window_size > 0) ? (k_pos % window_size) : k_pos;
                const float* k_vec = k_cache + ((size_t)phys_slot * num_kv_heads + kv_head) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_vec[d] * k_vec[d];
                }
                smem_scores[t] = dot * sm_scale;
            }
        }
        __syncthreads();

        float local_max = -FLT_MAX;
        for (int t = tid; t < tile_count; t += num_threads) {
            local_max = fmaxf(local_max, smem_scores[t]);
        }
        smem_red[tid] = local_max;
        __syncthreads();

        for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_red[tid] = fmaxf(smem_red[tid], smem_red[tid + stride]);
            }
            __syncthreads();
        }
        const float tile_max = smem_red[0];
        const float new_max = fmaxf(running_max, tile_max);
        const float rescale_old = (running_max == -FLT_MAX || new_max == -FLT_MAX)
            ? 0.0f
            : expf(running_max - new_max);

        float local_sum = 0.0f;
        for (int t = tid; t < tile_count; t += num_threads) {
            float s = smem_scores[t];
            float p = (s <= -FLT_MAX * 0.5f || new_max == -FLT_MAX) ? 0.0f : expf(s - new_max);
            smem_probs[t] = p;
            local_sum += p;
        }
        smem_red[tid] = local_sum;
        __syncthreads();

        for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_red[tid] += smem_red[tid + stride];
            }
            __syncthreads();
        }
        const float tile_sum = smem_red[0];

        acc0 *= rescale_old;
        acc1 *= rescale_old;
        acc2 *= rescale_old;
        acc3 *= rescale_old;

        for (int t = 0; t < tile_count; ++t) {
            const float prob = smem_probs[t];
            if (prob == 0.0f) {
                continue;
            }
            const int k_pos = tile_base + t;
            const int phys_slot = (window_size > 0) ? (k_pos % window_size) : k_pos;
            const float* v_vec = v_cache + ((size_t)phys_slot * num_kv_heads + kv_head) * head_dim;

            if (tid < head_dim) {
                acc0 += prob * v_vec[tid];
            }
            if (tid + num_threads < head_dim) {
                acc1 += prob * v_vec[tid + num_threads];
            }
            if (tid + 2 * num_threads < head_dim) {
                acc2 += prob * v_vec[tid + 2 * num_threads];
            }
            if (tid + 3 * num_threads < head_dim) {
                acc3 += prob * v_vec[tid + 3 * num_threads];
            }
        }

        running_sum = running_sum * rescale_old + tile_sum;
        running_max = new_max;
        __syncthreads();
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    if (tid < head_dim) {
        out_vec[tid] = acc0 * inv_sum;
    }
    if (tid + num_threads < head_dim) {
        out_vec[tid + num_threads] = acc1 * inv_sum;
    }
    if (tid + 2 * num_threads < head_dim) {
        out_vec[tid + 2 * num_threads] = acc2 * inv_sum;
    }
    if (tid + 3 * num_threads < head_dim) {
        out_vec[tid + 3 * num_threads] = acc3 * inv_sum;
    }
}

// -----------------------------------------------------------------------------
// 5. mk_tap_capture
// Captures pre-final-norm hidden states at configurable tap layer slots
// (e.g., [N-3, N-2, N-1]) for all M = K + 1 verification rows.
// Grid:  (num_tokens, 1, 1)
// Block: (256, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_tap_capture(
    const float* __restrict__ hidden_states, // [num_tokens, hidden_dim]
    float* __restrict__ tap_buffer,          // [num_tokens, num_taps, hidden_dim]
    int tap_slot,
    int num_taps,
    int num_tokens,
    int hidden_dim
) {
    const int token_idx = blockIdx.x;
    if (token_idx >= num_tokens || tap_slot < 0 || tap_slot >= num_taps) {
        return;
    }

    const float* src = hidden_states + (size_t)token_idx * hidden_dim;
    float* dst = tap_buffer + ((size_t)token_idx * num_taps + tap_slot) * hidden_dim;

    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

// -----------------------------------------------------------------------------
// 6. mk_drafter_fuse & mk_drafter_step
// Fuses concatenated multi-layer tap vectors (selected from row `selected_tap_row`)
// with the current token embedding and advances the lightweight speculative drafter.
// -----------------------------------------------------------------------------
__global__ void mk_drafter_fuse(
    const float* __restrict__ tap_buffer,     // [num_verify_tokens, num_taps, hidden_dim]
    const int32_t* __restrict__ selected_row, // device scalar: index of accepted tap row
    const float* __restrict__ token_embed,    // [hidden_dim]
    const float* __restrict__ fuse_weights,   // [hidden_dim, (num_taps + 1) * hidden_dim] or diagonal [num_taps + 1, hidden_dim]
    float* __restrict__ fused_state,          // [hidden_dim]
    int num_taps,
    int hidden_dim
) {
    const int row = (selected_row != nullptr) ? *selected_row : 0;
    const float* tap_row = tap_buffer + (size_t)row * num_taps * hidden_dim;

    for (int d = threadIdx.x + blockIdx.x * blockDim.x; d < hidden_dim; d += blockDim.x * gridDim.x) {
        float acc = token_embed[d] * fuse_weights[num_taps * hidden_dim + d];
        for (int t = 0; t < num_taps; ++t) {
            acc += tap_row[(size_t)t * hidden_dim + d] * fuse_weights[(size_t)t * hidden_dim + d];
        }
        // SiLU gating activation for lightweight drafter state update.
        float sig = 1.0f / (1.0f + expf(-acc));
        fused_state[d] = acc * sig;
    }
}

__global__ void mk_drafter_step(
    float* __restrict__ drafter_state,        // [hidden_dim]
    const float* __restrict__ step_weights,   // [hidden_dim]
    const float* __restrict__ lm_head,        // [vocab_size, hidden_dim]
    const float* __restrict__ token_embed,    // [vocab_size, hidden_dim]
    int32_t* __restrict__ draft_tokens_out,   // [draft_k]
    int step_idx,
    int hidden_dim,
    int vocab_size,
    const int32_t* __restrict__ fault_latch
) {
    if (fault_latch != nullptr && *fault_latch != 0) {
        return;
    }

    __shared__ float smem_val[MK_WARP_SIZE];
    __shared__ int32_t smem_idx[MK_WARP_SIZE];
    __shared__ int32_t smem_best;

    const int tid = threadIdx.x;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float v = drafter_state[d] * step_weights[d];
        drafter_state[d] = v;
    }
    __syncthreads();

    float best_logit = -FLT_MAX;
    int32_t best_tok = 0;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        const float* row = lm_head + (size_t)v * hidden_dim;
        float dot = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) {
            dot += row[d] * drafter_state[d];
        }
        if (dot > best_logit) {
            best_logit = dot;
            best_tok = v;
        }
    }

    const int lane = tid & (MK_WARP_SIZE - 1);
    const int warp_id = tid / MK_WARP_SIZE;
    for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_val = __shfl_xor_sync(0xffffffffu, best_logit, offset);
        int32_t other_tok = __shfl_xor_sync(0xffffffffu, best_tok, offset);
        if (other_val > best_logit || (other_val == best_logit && other_tok < best_tok)) {
            best_logit = other_val;
            best_tok = other_tok;
        }
    }

    if (lane == 0) {
        smem_val[warp_id] = best_logit;
        smem_idx[warp_id] = best_tok;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int num_warps = (blockDim.x + MK_WARP_SIZE - 1) / MK_WARP_SIZE;
        float w_val = (lane < num_warps) ? smem_val[lane] : -FLT_MAX;
        int32_t w_tok = (lane < num_warps) ? smem_idx[lane] : 0;
        for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            float other_val = __shfl_xor_sync(0xffffffffu, w_val, offset);
            int32_t other_tok = __shfl_xor_sync(0xffffffffu, w_tok, offset);
            if (other_val > w_val || (other_val == w_val && other_tok < w_tok)) {
                w_val = other_val;
                w_tok = other_tok;
            }
        }
        if (lane == 0) {
            draft_tokens_out[step_idx] = w_tok;
            smem_best = w_tok;
        }
    }
    __syncthreads();

    // Feed the drafted token back: the next step drafts from its embedding.
    const float* next_embed = token_embed + (size_t)smem_best * hidden_dim;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        drafter_state[d] += 0.25f * next_embed[d];
    }
}

// -----------------------------------------------------------------------------
// 7. mk_spec_verify_accept
// Device-side greedy ArgMax across M = K + 1 verification rows, draft accept/reject
// comparison, bonus token emission, KV cache frontier update
// (`committed_pos += accepted + 1`), and active tap row selection (`accepted` index).
// Grid:  (1, 1, 1)
// Block: (256, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_spec_verify_accept(
    const float* __restrict__ target_logits,  // [draft_k + 1, vocab_size]
    const int32_t* __restrict__ draft_tokens, // [draft_k]
    int32_t* __restrict__ verify_argmax,      // [draft_k + 1]
    int32_t* __restrict__ committed_tokens,   // [draft_k + 1]
    int32_t* __restrict__ accepted_count_out, // scalar [1]: number of accepted draft tokens (0..draft_k)
    int32_t* __restrict__ bonus_token_out,    // scalar [1]: target_argmax[accepted_count]
    int32_t* __restrict__ selected_tap_row,   // scalar [1]: accepted_count
    int32_t* __restrict__ committed_pos_io,   // scalar [1]: updated by += accepted_count + 1
    int draft_k,
    int vocab_size,
    const int32_t* __restrict__ fault_latch
) {
    if (fault_latch != nullptr && *fault_latch != 0) {
        if (threadIdx.x == 0) {
            if (accepted_count_out != nullptr) *accepted_count_out = 0;
            if (bonus_token_out != nullptr) *bonus_token_out = 0;
            if (selected_tap_row != nullptr) *selected_tap_row = 0;
        }
        return;
    }

    __shared__ float smem_val[MK_WARP_SIZE];
    __shared__ int32_t smem_idx[MK_WARP_SIZE];

    const int tid = threadIdx.x;
    const int lane = tid & (MK_WARP_SIZE - 1);
    const int warp_id = tid / MK_WARP_SIZE;
    const int num_warps = (blockDim.x + MK_WARP_SIZE - 1) / MK_WARP_SIZE;
    const int num_rows = draft_k + 1;

    // Step 1: Parallel ArgMax for each of the K + 1 verification rows.
    for (int r = 0; r < num_rows; ++r) {
        const float* row_logits = target_logits + (size_t)r * vocab_size;
        float best_val = -FLT_MAX;
        int32_t best_idx = 0;

        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float val = row_logits[v];
            if (val > best_val) {
                best_val = val;
                best_idx = v;
            }
        }

        for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            float other_val = __shfl_xor_sync(0xffffffffu, best_val, offset);
            int32_t other_idx = __shfl_xor_sync(0xffffffffu, best_idx, offset);
            if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        if (lane == 0) {
            smem_val[warp_id] = best_val;
            smem_idx[warp_id] = best_idx;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w_val = (lane < num_warps) ? smem_val[lane] : -FLT_MAX;
            int32_t w_idx = (lane < num_warps) ? smem_idx[lane] : 0;
            for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
                float other_val = __shfl_xor_sync(0xffffffffu, w_val, offset);
                int32_t other_idx = __shfl_xor_sync(0xffffffffu, w_idx, offset);
                if (other_val > w_val || (other_val == w_val && other_idx < w_idx)) {
                    w_val = other_val;
                    w_idx = other_idx;
                }
            }
            if (lane == 0) {
                verify_argmax[r] = w_idx;
            }
        }
        __syncthreads();
    }

    // Step 2: Sequential prefix match on thread 0 and device state commit.
    if (tid == 0) {
        int accepted = 0;
        for (int i = 0; i < draft_k; ++i) {
            const int32_t target_tok = verify_argmax[i];
            committed_tokens[i] = target_tok;
            if (target_tok == draft_tokens[i]) {
                accepted++;
            } else {
                break;
            }
        }
        const int32_t bonus_tok = verify_argmax[accepted];
        committed_tokens[accepted] = bonus_tok;

        if (accepted_count_out != nullptr) {
            *accepted_count_out = accepted;
        }
        if (bonus_token_out != nullptr) {
            *bonus_token_out = bonus_tok;
        }
        if (selected_tap_row != nullptr) {
            *selected_tap_row = accepted;
        }
        if (committed_pos_io != nullptr) {
            *committed_pos_io += (accepted + 1);
        }
    }
}

// -----------------------------------------------------------------------------
// 8. mk_spec_fault_latch
// Sticky fault reduction across layers (`if (fault != 0) halted = 1`) so an
// entire speculative step executes inside a single captured CUDA graph with
// zero host synchronization or conditional stream breaks.
// Grid:  (1, 1, 1)
// Block: (256, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_spec_fault_latch(
    const int32_t* __restrict__ layer_faults, // [num_layers]
    const float* __restrict__ check_tensor,   // optional tensor to scan for NaN/Inf [num_elements]
    int num_layers,
    int num_elements,
    int32_t* __restrict__ halted_latch,       // sticky scalar [1]: set to 1 if any fault != 0
    int32_t* __restrict__ first_fault_layer   // scalar [1]: records first faulting layer or -1
) {
    __shared__ int32_t smem_fault;
    __shared__ int32_t smem_layer;

    if (threadIdx.x == 0) {
        smem_fault = (halted_latch != nullptr && *halted_latch != 0) ? 1 : 0;
        smem_layer = (first_fault_layer != nullptr) ? *first_fault_layer : -1;
    }
    __syncthreads();

    for (int l = threadIdx.x; l < num_layers; l += blockDim.x) {
        if (layer_faults != nullptr && layer_faults[l] != 0) {
            atomicExch(&smem_fault, 1);
            if (smem_layer < 0) {
                atomicMin(&smem_layer, l);
            }
        }
    }

    if (check_tensor != nullptr && num_elements > 0) {
        for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
            float v = check_tensor[i];
            if (isnan(v) || isinf(v)) {
                atomicExch(&smem_fault, 1);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (smem_fault != 0 && halted_latch != nullptr) {
            *halted_latch = 1;
        }
        if (first_fault_layer != nullptr && smem_fault != 0 && *first_fault_layer < 0) {
            *first_fault_layer = (smem_layer >= 0) ? smem_layer : 0;
        }
    }
}

}  // extern "C"
