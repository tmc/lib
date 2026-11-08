#include <cuda_bf16.h>

// Storage is float32 containing BF16-rounded values at every activation boundary.
__device__ __forceinline__ float afmoe_ring_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// afmoe_kv_ring_write_with_undo writes draft_tokens K/V rows starting at logical
// position pos into a ring buffer of capacity window_cap rows:
//   slot = (pos + t) % window_cap, for t in [0, draft_tokens).
// When pos + t >= window_cap and undo_k/undo_v are non-null, the overwritten
// K/V row at slot is first saved into undo_k[t], undo_v[t] so speculative
// rejection can restore the ring buffer losslessly.
extern "C" __global__ void afmoe_kv_ring_write_with_undo(
    float* ring_k,
    float* ring_v,
    float* undo_k,
    float* undo_v,
    const float* new_k,
    const float* new_v,
    int pos,
    int draft_tokens,
    int window_cap,
    int kv_width) {
    if (!ring_k || !ring_v || !new_k || !new_v) return;
    if (pos < 0 || draft_tokens <= 0 || window_cap <= 0 || kv_width <= 0 || draft_tokens > window_cap) return;

    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= draft_tokens || d >= kv_width) return;

    int logical_pos = pos + t;
    int slot = logical_pos % window_cap;
    unsigned long long ring_idx = (unsigned long long)slot * kv_width + d;
    unsigned long long step_idx = (unsigned long long)t * kv_width + d;

    if (undo_k && undo_v) {
        if (logical_pos >= window_cap) {
            undo_k[step_idx] = ring_k[ring_idx];
            undo_v[step_idx] = ring_v[ring_idx];
        } else {
            undo_k[step_idx] = 0.0f;
            undo_v[step_idx] = 0.0f;
        }
    }

    ring_k[ring_idx] = afmoe_ring_bf16(new_k[step_idx]);
    ring_v[ring_idx] = afmoe_ring_bf16(new_v[step_idx]);
}

// afmoe_kv_ring_rollback_undo restores undo_k[t], undo_v[t] back into
// slot = (pos + t) % window_cap for rejected speculative draft tokens
// t in [accepted, draft_tokens). Slots with pos + t < window_cap had no prior
// ring occupant and are cleared back to 0.0f.
extern "C" __global__ void afmoe_kv_ring_rollback_undo(
    float* ring_k,
    float* ring_v,
    const float* undo_k,
    const float* undo_v,
    int pos,
    int accepted,
    int draft_tokens,
    int window_cap,
    int kv_width) {
    if (!ring_k || !ring_v || !undo_k || !undo_v) return;
    if (pos < 0 || accepted < 0 || draft_tokens <= 0 || accepted >= draft_tokens || window_cap <= 0 || kv_width <= 0 || draft_tokens > window_cap) return;

    int t = accepted + blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= draft_tokens || d >= kv_width) return;

    int logical_pos = pos + t;
    int slot = logical_pos % window_cap;
    unsigned long long ring_idx = (unsigned long long)slot * kv_width + d;
    unsigned long long step_idx = (unsigned long long)t * kv_width + d;

    if (logical_pos >= window_cap) {
        ring_k[ring_idx] = undo_k[step_idx];
        ring_v[ring_idx] = undo_v[step_idx];
    } else {
        ring_k[ring_idx] = 0.0f;
        ring_v[ring_idx] = 0.0f;
    }
}

// afmoe_attention_decode_ring_at computes device-indexed GQA decode attention
// over a ring or full KV cache up to 131,072 (128K) tokens using fixed 1 KiB
// (256 floats) shared memory per CTA instead of extern __shared__ float scores[count].
//
// step_state points to either [step_pos] (pos_offset == 0) or [step_token, step_pos]
// (pos_offset == 1). For sliding_attention layers (window > 0), logical indices
// span [start, pos] where start = max(0, pos - window + 1) and count = min(pos + 1, window).
// Each logical token tok in [start, pos] maps to phys_slot = tok % cap_rows.
extern "C" __global__ void afmoe_attention_decode_ring_at(
    const float* q,
    const float* keys,
    const float* values,
    float* out,
    const int* step_state,
    int pos_offset,
    int max_pos,
    int cap_rows,
    int heads,
    int kv_heads,
    int head_dim,
    int window) {
    if (!q || !keys || !values || !out || !step_state) return;
    if (pos_offset < 0 || pos_offset > 1 || max_pos <= 0 || cap_rows <= 0 || heads <= 0 || kv_heads <= 0 || head_dim <= 0) return;

    int pos = step_state[pos_offset];
    if (pos < 0 || pos >= max_pos) return;

    int h = blockIdx.x;
    if (h >= heads) return;

    int start = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    int count = pos - start + 1;
    int kvh = h / (heads / kv_heads);
    int stride = kv_heads * head_dim;
    float scale = 1.0f / sqrtf(float(head_dim));

    // Fixed 1 KiB shared memory tile (256 floats) holds one chunk of Q*K^T scores.
    __shared__ float tile_scores[256];

    for (int d_base = 0; d_base < head_dim; d_base += blockDim.x) {
        int d = d_base + threadIdx.x;
        float m = -__int_as_float(0x7f800000);
        float l = 0.0f;
        float acc = 0.0f;

        for (int base = 0; base < count; base += 256) {
            int tile_len = count - base;
            if (tile_len > 256) tile_len = 256;

            for (int t = threadIdx.x; t < tile_len; t += blockDim.x) {
                int logical_tok = start + base + t;
                int phys_slot = logical_tok % cap_rows;
                const float* k_row = keys + (unsigned long long)phys_slot * stride + kvh * head_dim;
                float dot = 0.0f;
                for (int j = 0; j < head_dim; ++j) {
                    dot = __fadd_rn(dot, __fmul_rn(q[h * head_dim + j], k_row[j]));
                }
                tile_scores[t] = afmoe_ring_bf16(__fmul_rn(afmoe_ring_bf16(dot), scale));
            }
            __syncthreads();

            if (d < head_dim) {
                for (int t = 0; t < tile_len; ++t) {
                    int logical_tok = start + base + t;
                    int phys_slot = logical_tok % cap_rows;
                    float score = tile_scores[t];
                    float v = values[(unsigned long long)phys_slot * stride + kvh * head_dim + d];
                    float m_new = fmaxf(m, score);
                    float alpha = expf(m - m_new);
                    float beta = expf(score - m_new);
                    l = __fadd_rn(__fmul_rn(l, alpha), beta);
                    acc = __fadd_rn(__fmul_rn(acc, alpha), __fmul_rn(beta, v));
                    m = m_new;
                }
            }
            __syncthreads();
        }

        if (d < head_dim) {
            out[h * head_dim + d] = afmoe_ring_bf16(acc / l);
        }
    }
}
