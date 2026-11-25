#include <cuda_bf16.h>

// Storage is float32; every activation boundary explicitly rounds to BF16.
__device__ __forceinline__ float afmoe_verify_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// afmoe_attention_verify_mqa computes multi-token grouped-query attention over
// (num_tokens, num_q_heads) in a single launch.
// Grid:  (num_q_heads, num_tokens, 1)
// Block: (32, 1, 1) -- one warp per (tok_idx, q_head)
//
// Query token tok_idx at sequence position pos = start_pos + tok_idx attends
// causally over KV rows t in [start .. pos], where:
//   start = (window > 0 && pos >= window) ? (pos - window + 1) : 0
// Each warp computes Q.K dot products via warp-parallel d = 0..head_dim-1
// reductions and maintains an online softmax accumulator (m_i, l_i, acc[d]),
// then normalizes, optionally multiplies by sigmoid(gate[tok_idx, q_head, d]),
// and rounds to BF16.
extern "C" __global__ void afmoe_attention_verify_mqa(
    const float* q,
    const float* keys,
    const float* values,
    const float* gate,
    float* out,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int max_pos,
    int window,
    float scale) {
    int q_head = blockIdx.x;
    int tok_idx = blockIdx.y;
    if (q_head >= num_q_heads || tok_idx >= num_tokens) return;
    if (num_tokens <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        head_dim > 256 || (num_q_heads % num_kv_heads) != 0) {
        return;
    }
    int pos = start_pos + tok_idx;
    if (start_pos < 0 || pos < 0 || pos >= max_pos) return;

    int start = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    int group_size = num_q_heads / num_kv_heads;
    int kv_head = q_head / group_size;
    int q_stride = num_q_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;

    const float* q_row = q + (unsigned long long)tok_idx * q_stride + q_head * head_dim;
    float* out_row = out + (unsigned long long)tok_idx * q_stride + q_head * head_dim;
    const float* gate_row = (gate != nullptr)
        ? (gate + (unsigned long long)tok_idx * q_stride + q_head * head_dim)
        : nullptr;

    float attn_scale = (scale > 0.0f) ? scale : (1.0f / sqrtf(float(head_dim)));
    int lane = threadIdx.x & 31;

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int idx = 0; idx < 8; ++idx) {
        int d = lane + idx * 32;
        q_reg[idx] = (d < head_dim) ? q_row[d] : 0.0f;
        acc[idx] = 0.0f;
    }

    float neg_inf = -__int_as_float(0x7f800000);
    float m_i = neg_inf;
    float l_i = 0.0f;

    for (int t = start; t <= pos; ++t) {
        const float* k_row = keys + (unsigned long long)t * kv_stride + kv_head * head_dim;
        const float* v_row = values + (unsigned long long)t * kv_stride + kv_head * head_dim;

        float partial = 0.0f;
        #pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            int d = lane + idx * 32;
            if (d < head_dim) {
                partial = __fadd_rn(partial, __fmul_rn(q_reg[idx], k_row[d]));
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial = __fadd_rn(partial, __shfl_xor_sync(0xffffffffu, partial, offset));
        }
        float score = afmoe_verify_bf16(__fmul_rn(afmoe_verify_bf16(partial), attn_scale));

        float m_prev = m_i;
        m_i = fmaxf(m_i, score);
        float alpha = (m_prev == neg_inf) ? 0.0f : expf(__fsub_rn(m_prev, m_i));
        float p = expf(__fsub_rn(score, m_i));
        l_i = __fadd_rn(__fmul_rn(l_i, alpha), p);

        #pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            int d = lane + idx * 32;
            if (d < head_dim) {
                acc[idx] = __fadd_rn(__fmul_rn(acc[idx], alpha), __fmul_rn(p, v_row[d]));
            }
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int idx = 0; idx < 8; ++idx) {
        int d = lane + idx * 32;
        if (d < head_dim) {
            float val = afmoe_verify_bf16(__fmul_rn(acc[idx], inv_l));
            if (gate_row != nullptr) {
                float sig = afmoe_verify_bf16(1.0f / (1.0f + expf(-gate_row[d])));
                val = afmoe_verify_bf16(__fmul_rn(val, sig));
            }
            out_row[d] = val;
        }
    }
}

// afmoe_kv_rollback_clear zeroes rejected speculative KV cache rows in
// [commit_pos, draft_end_pos) and rewinds d_pos[0] = commit_pos.
extern "C" __global__ void afmoe_kv_rollback_clear(
    float* keys,
    float* values,
    int* d_pos,
    int commit_pos,
    int draft_end_pos,
    int max_pos,
    int kv_stride) {
    if (commit_pos < 0 || draft_end_pos < commit_pos || max_pos <= 0 || kv_stride <= 0) {
        return;
    }
    int end_pos = draft_end_pos < max_pos ? draft_end_pos : max_pos;
    int start_pos = commit_pos < end_pos ? commit_pos : end_pos;
    unsigned long long base = (unsigned long long)start_pos * kv_stride;
    unsigned long long total = (unsigned long long)(end_pos - start_pos) * kv_stride;
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = tid; i < total; i += stride) {
        if (keys != nullptr) keys[base + i] = 0.0f;
        if (values != nullptr) values[base + i] = 0.0f;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_pos != nullptr) {
        d_pos[0] = commit_pos;
    }
}

// afmoe_tap_hidden_concat copies the pre-final-norm hidden state x[M, H] at
// tap_slot in {0, 1, 2} ([N-3, N-2, N-1]) into tap_out[M, num_taps * H]
// at column offset tap_slot * H.
extern "C" __global__ void afmoe_tap_hidden_concat(
    const float* x,
    float* tap_out,
    int num_tokens,
    int hidden_size,
    int tap_slot,
    int num_taps) {
    if (x == nullptr || tap_out == nullptr || num_tokens <= 0 || hidden_size <= 0 ||
        num_taps <= 0 || tap_slot < 0 || tap_slot >= num_taps) {
        return;
    }
    unsigned long long total = (unsigned long long)num_tokens * hidden_size;
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = tid; i < total; i += stride) {
        int tok = int(i / hidden_size);
        int d = int(i % hidden_size);
        unsigned long long dst = (unsigned long long)tok * (num_taps * hidden_size) +
                                 (unsigned long long)tap_slot * hidden_size + d;
        tap_out[dst] = afmoe_verify_bf16(x[i]);
    }
}
