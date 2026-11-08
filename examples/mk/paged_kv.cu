// Model-agnostic CUDA C++ kernels for Paged FP8 (OCP E4M3 data + UE8M0 block-32 scale)
// Key-Value caching with Copy-on-Write block tables, tiled online-softmax FlashDecode,
// and multi-token / tree-masked GQA speculative verification attention.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#ifndef MK_PAGED_FLASH_TILE_KV
#define MK_PAGED_FLASH_TILE_KV 64
#endif

#ifndef MK_PAGED_WARP_SIZE
#define MK_PAGED_WARP_SIZE 32
#endif

#ifndef MK_FP8_BLOCK_SIZE
#define MK_FP8_BLOCK_SIZE 32
#endif

namespace {

__device__ __forceinline__ float mk_warp_reduce_max(float val) {
    for (int offset = MK_PAGED_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = fmaxf(val, other);
    }
    return val;
}

__device__ __forceinline__ float mk_warp_reduce_sum(float val) {
    for (int offset = MK_PAGED_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Encodes an IEEE-754 float32 into an OCP FP8 E4M3 byte (1 sign, 4 exp, 3 mantissa, bias 7).
// Out-of-range finite values saturate to +/-448.0 (0x7E / 0xFE); NaN encodes to 0x7F / 0xFF.
__device__ __forceinline__ uint8_t mk_encode_fp8_e4m3(float v) {
    uint32_t bits = __float_as_uint(v);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7fffffffu;

    if (abs_bits > 0x7f800000u) {
        return sign | 0x7fu;
    }
    if (abs_bits == 0u) {
        return sign;
    }
    if (abs_bits == 0x7f800000u) {
        return sign | 0x7eu;
    }

    float abs_val = __uint_as_float(abs_bits);
    if (abs_val >= 448.0f) {
        return sign | 0x7eu;
    }

    // Subnormal range: abs_val < 2^-6 = 0.015625f, step = 2^-9 = 1/512.
    if (abs_val < 0.015625f) {
        float scaled = abs_val * 512.0f;
        int mant = __float2int_rn(scaled);
        if (mant <= 0) {
            return sign;
        }
        if (mant >= 8) {
            return sign | 0x08u;
        }
        return sign | (uint8_t)mant;
    }

    int f_exp = (int)((abs_bits >> 23) & 0xffu) - 127;
    int e4 = f_exp + 7;
    uint32_t f_mant = abs_bits & 0x7fffffu;

    uint32_t trunc = f_mant >> 20;
    uint32_t rem = f_mant & 0xfffffu;
    uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (trunc & 1u) != 0u)) {
        trunc++;
        if (trunc >= 8u) {
            trunc = 0u;
            e4++;
        }
    }

    if (e4 > 15 || (e4 == 15 && trunc >= 7u)) {
        return sign | 0x7eu;
    }
    if (e4 <= 0) {
        return sign;
    }
    return sign | (uint8_t)(e4 << 3) | (uint8_t)(trunc & 0x07u);
}

// Decodes an OCP FP8 E4M3 byte into an IEEE-754 float32 value.
__device__ __forceinline__ float mk_decode_fp8_e4m3(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24;
    uint32_t exp = (b >> 3) & 0x0fu;
    uint32_t mant = b & 0x07u;

    if (exp == 0x0fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7fc00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        float val = (float)mant * (1.0f / 512.0f);
        return (sign != 0u) ? -val : val;
    }

    uint32_t f_exp = (exp - 7u + 127u) << 23;
    uint32_t f_mant = mant << 20;
    return __uint_as_float(sign | f_exp | f_mant);
}

// Computes the OCP MX UE8M0 shared block scale exponent (bias 127) for a 32-element block.
__device__ __forceinline__ uint8_t mk_encode_e8m0_scale(float max_abs) {
    if (isnan(max_abs) || isinf(max_abs)) {
        return 0xffu;
    }
    if (max_abs <= 0.0f) {
        return 127u;
    }
    float ratio = max_abs / 448.0f;
    int exp = (int)ceilf(log2f(ratio)) + 127;
    if (exp < 0) {
        exp = 0;
    }
    if (exp > 254) {
        exp = 254;
    }
    return (uint8_t)exp;
}

// Decodes an E8M0 biased exponent into a float32 power-of-two scale factor 2^(exp - 127).
__device__ __forceinline__ float mk_decode_e8m0_scale(uint8_t exp) {
    if (exp == 0xffu) {
        return __uint_as_float(0x7fc00000u);
    }
    return ldexpf(1.0f, (int)exp - 127);
}

}  // namespace

extern "C" {

// -----------------------------------------------------------------------------
// 1. mk_paged_kv_append_fp8
// Appends 1 or M tokens of FP32 Key and Value states into a non-contiguous
// physical page pool:
//   k_pages / v_pages : [num_pages, page_size, num_kv_heads, head_dim] in E4M3 (uint8)
//   k_scales / v_scales: [num_pages, page_size, num_kv_heads, head_dim / 32] in E8M0 (uint8)
// indexed via `block_table[batch_idx, logical_page]`, quantizing each 32-element
// head-dimension block on the fly.
// Grid:  (num_append_tokens, num_kv_heads, batch_size)
// Block: (head_dim, 1, 1)  -- head_dim is a multiple of 32
// -----------------------------------------------------------------------------
__global__ void mk_paged_kv_append_fp8(
    uint8_t* __restrict__ k_pages,          // [num_pages, page_size, num_kv_heads, head_dim]
    uint8_t* __restrict__ k_scales,         // [num_pages, page_size, num_kv_heads, head_dim / 32]
    uint8_t* __restrict__ v_pages,          // [num_pages, page_size, num_kv_heads, head_dim]
    uint8_t* __restrict__ v_scales,         // [num_pages, page_size, num_kv_heads, head_dim / 32]
    const int32_t* __restrict__ block_table,// [batch_size, max_logical_pages]
    const int32_t* __restrict__ base_pos_per_seq, // [batch_size] starting logical token position
    const float* __restrict__ k_new,        // [batch_size, num_append_tokens, num_kv_heads, head_dim]
    const float* __restrict__ v_new,        // [batch_size, num_append_tokens, num_kv_heads, head_dim]
    int num_append_tokens,
    int page_size,
    int max_logical_pages,
    int num_kv_heads,
    int head_dim
) {
    const int tok_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int batch_idx = blockIdx.z;
    const int tid = threadIdx.x;

    if (tok_idx >= num_append_tokens || kv_head >= num_kv_heads || page_size <= 0 || (head_dim % MK_FP8_BLOCK_SIZE) != 0) {
        return;
    }

    const int base_pos = (base_pos_per_seq != nullptr) ? base_pos_per_seq[batch_idx] : 0;
    const int logical_pos = base_pos + tok_idx;
    const int logical_page = logical_pos / page_size;
    const int page_offset = logical_pos % page_size;

    if (logical_page < 0 || logical_page >= max_logical_pages) {
        return;
    }

    const int phys_page = block_table[(size_t)batch_idx * max_logical_pages + logical_page];
    if (phys_page < 0) {
        return;
    }

    const int scale_blocks = head_dim / MK_FP8_BLOCK_SIZE;
    const size_t src_base = (((size_t)batch_idx * num_append_tokens + tok_idx) * num_kv_heads + kv_head) * head_dim;
    const size_t dst_data_base = (((size_t)phys_page * page_size + page_offset) * num_kv_heads + kv_head) * head_dim;
    const size_t dst_scale_base = (((size_t)phys_page * page_size + page_offset) * num_kv_heads + kv_head) * scale_blocks;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        const int block_32 = d / MK_FP8_BLOCK_SIZE;
        const int lane = d & (MK_FP8_BLOCK_SIZE - 1);

        const float kv = k_new[src_base + d];
        const float vv = v_new[src_base + d];

        const float k_abs = fabsf(kv);
        const float v_abs = fabsf(vv);

        const float k_max = mk_warp_reduce_max(k_abs);
        const float v_max = mk_warp_reduce_max(v_abs);

        const uint8_t k_exp = mk_encode_e8m0_scale(k_max);
        const uint8_t v_exp = mk_encode_e8m0_scale(v_max);

        const float k_inv_scale = ldexpf(1.0f, 127 - (int)k_exp);
        const float v_inv_scale = ldexpf(1.0f, 127 - (int)v_exp);

        k_pages[dst_data_base + d] = mk_encode_fp8_e4m3(kv * k_inv_scale);
        v_pages[dst_data_base + d] = mk_encode_fp8_e4m3(vv * v_inv_scale);

        if (lane == 0) {
            k_scales[dst_scale_base + block_32] = k_exp;
            v_scales[dst_scale_base + block_32] = v_exp;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. mk_paged_flash_decode_fp8
// Tiled online-softmax FlashDecode kernel over paged FP8 (E4M3 + E8M0) KV cache.
// Gathers non-contiguous physical pages via `block_table`, dequantizes
// `E4M3 * 2^(e8m0 - 127)` in registers on the fly, and computes attention using
// a fixed 1 KiB shared memory allocation (256 floats = 1024 bytes).
// Grid:  (num_q_heads, batch_size, 1)
// Block: (128, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_paged_flash_decode_fp8(
    const float* __restrict__ q,              // [batch_size, num_q_heads, head_dim]
    const uint8_t* __restrict__ k_pages,      // [num_pages, page_size, num_kv_heads, head_dim]
    const uint8_t* __restrict__ k_scales,     // [num_pages, page_size, num_kv_heads, head_dim / 32]
    const uint8_t* __restrict__ v_pages,      // [num_pages, page_size, num_kv_heads, head_dim]
    const uint8_t* __restrict__ v_scales,     // [num_pages, page_size, num_kv_heads, head_dim / 32]
    const int32_t* __restrict__ block_table,  // [batch_size, max_logical_pages]
    const int32_t* __restrict__ seq_lens,     // [batch_size]
    float* __restrict__ out,                  // [batch_size, num_q_heads, head_dim]
    int page_size,
    int max_logical_pages,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float sm_scale,
    const int32_t* __restrict__ fault_latch
) {
    if (fault_latch != nullptr && *fault_latch != 0) {
        return;
    }

    // Fixed 1 KiB shared memory footprint (64 scores + 64 probs + 128 reduction = 256 floats).
    __shared__ float smem_buf[256];
    float* smem_scores = smem_buf;       // [64]
    float* smem_probs = smem_buf + 64;   // [64]
    float* smem_red = smem_buf + 128;    // [128]

    const int q_head = blockIdx.x;
    const int batch_idx = blockIdx.y;
    if (q_head >= num_q_heads || page_size <= 0) {
        return;
    }

    const int seq_len = (seq_lens != nullptr) ? seq_lens[batch_idx] : 0;
    const int gqa_ratio = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const int kv_head = (gqa_ratio > 0) ? (q_head / gqa_ratio) : 0;
    const int scale_blocks = head_dim / MK_FP8_BLOCK_SIZE;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    const float* q_vec = q + ((size_t)batch_idx * num_q_heads + q_head) * head_dim;
    float* out_vec = out + ((size_t)batch_idx * num_q_heads + q_head) * head_dim;
    const int32_t* seq_table = block_table + (size_t)batch_idx * max_logical_pages;

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int tile_base = 0; tile_base < seq_len; tile_base += MK_PAGED_FLASH_TILE_KV) {
        const int tile_count = min(MK_PAGED_FLASH_TILE_KV, seq_len - tile_base);

        // Step 1: Gather K pages via block_table and compute Q * K^T with on-the-fly FP8 dequantization.
        for (int t = tid; t < tile_count; t += num_threads) {
            const int logical_pos = tile_base + t;
            const int logical_page = logical_pos / page_size;
            const int page_offset = logical_pos % page_size;
            const int phys_page = seq_table[logical_page];

            const size_t slot_idx = ((size_t)phys_page * page_size + page_offset) * num_kv_heads + kv_head;
            const uint8_t* k_data = k_pages + slot_idx * head_dim;
            const uint8_t* k_sc = k_scales + slot_idx * scale_blocks;

            float dot = 0.0f;
            for (int b = 0; b < scale_blocks; ++b) {
                const float block_scale = mk_decode_e8m0_scale(k_sc[b]);
                const int base_d = b * MK_FP8_BLOCK_SIZE;
                float block_dot = 0.0f;
                for (int i = 0; i < MK_FP8_BLOCK_SIZE; ++i) {
                    block_dot += q_vec[base_d + i] * mk_decode_fp8_e4m3(k_data[base_d + i]);
                }
                dot += block_dot * block_scale;
            }
            smem_scores[t] = dot * sm_scale;
        }
        __syncthreads();

        // Step 2: Tile maximum reduction.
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

        // Step 3: Unnormalized exp weights and tile sum.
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

        // Step 4: Rescale accumulator and accumulate dequantized V values.
        acc0 *= rescale_old;
        acc1 *= rescale_old;
        acc2 *= rescale_old;
        acc3 *= rescale_old;

        for (int t = 0; t < tile_count; ++t) {
            const float prob = smem_probs[t];
            const int logical_pos = tile_base + t;
            const int logical_page = logical_pos / page_size;
            const int page_offset = logical_pos % page_size;
            const int phys_page = seq_table[logical_page];

            const size_t slot_idx = ((size_t)phys_page * page_size + page_offset) * num_kv_heads + kv_head;
            const uint8_t* v_data = v_pages + slot_idx * head_dim;
            const uint8_t* v_sc = v_scales + slot_idx * scale_blocks;

            if (tid < head_dim) {
                const int d0 = tid;
                const float sc0 = mk_decode_e8m0_scale(v_sc[d0 / MK_FP8_BLOCK_SIZE]);
                acc0 += prob * (mk_decode_fp8_e4m3(v_data[d0]) * sc0);
            }
            if (tid + num_threads < head_dim) {
                const int d1 = tid + num_threads;
                const float sc1 = mk_decode_e8m0_scale(v_sc[d1 / MK_FP8_BLOCK_SIZE]);
                acc1 += prob * (mk_decode_fp8_e4m3(v_data[d1]) * sc1);
            }
            if (tid + 2 * num_threads < head_dim) {
                const int d2 = tid + 2 * num_threads;
                const float sc2 = mk_decode_e8m0_scale(v_sc[d2 / MK_FP8_BLOCK_SIZE]);
                acc2 += prob * (mk_decode_fp8_e4m3(v_data[d2]) * sc2);
            }
            if (tid + 3 * num_threads < head_dim) {
                const int d3 = tid + 3 * num_threads;
                const float sc3 = mk_decode_e8m0_scale(v_sc[d3 / MK_FP8_BLOCK_SIZE]);
                acc3 += prob * (mk_decode_fp8_e4m3(v_data[d3]) * sc3);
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
// 3. mk_paged_verify_mqa_fp8
// Multi-token / tree-masked GQA speculative verification attention over paged
// FP8 (E4M3 + E8M0) KV block tables for M = K + 1 query tokens in parallel.
// Supports both linear causal masking (`k_pos <= base_pos + q_idx`) when
// `tree_mask == nullptr`, and arbitrary tree ancestor masks (`tree_mask[q_idx]`)
// over speculative positions `[base_pos .. base_pos + num_verify_tokens - 1]`.
// Grid:  (num_q_heads, num_verify_tokens, batch_size)
// Block: (128, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_paged_verify_mqa_fp8(
    const float* __restrict__ q,              // [batch_size, num_verify_tokens, num_q_heads, head_dim]
    const uint8_t* __restrict__ k_pages,      // [num_pages, page_size, num_kv_heads, head_dim]
    const uint8_t* __restrict__ k_scales,     // [num_pages, page_size, num_kv_heads, head_dim / 32]
    const uint8_t* __restrict__ v_pages,      // [num_pages, page_size, num_kv_heads, head_dim]
    const uint8_t* __restrict__ v_scales,     // [num_pages, page_size, num_kv_heads, head_dim / 32]
    const int32_t* __restrict__ block_table,  // [batch_size, max_logical_pages]
    const int32_t* __restrict__ base_pos_per_seq, // [batch_size]
    const uint16_t* __restrict__ tree_mask,   // optional [num_verify_tokens] bitmask
    float* __restrict__ out,                  // [batch_size, num_verify_tokens, num_q_heads, head_dim]
    int num_verify_tokens,
    int page_size,
    int max_logical_pages,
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
    float* smem_scores = smem_buf;       // [64]
    float* smem_probs = smem_buf + 64;   // [64]
    float* smem_red = smem_buf + 128;    // [128]

    const int q_head = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int batch_idx = blockIdx.z;
    if (q_head >= num_q_heads || q_idx >= num_verify_tokens || page_size <= 0) {
        return;
    }

    const int base_pos = (base_pos_per_seq != nullptr) ? base_pos_per_seq[batch_idx] : 0;
    const int total_len = base_pos + num_verify_tokens;
    const int query_logical_pos = base_pos + q_idx;
    const uint16_t mask_bits = (tree_mask != nullptr) ? tree_mask[q_idx] : 0u;

    const int gqa_ratio = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const int kv_head = (gqa_ratio > 0) ? (q_head / gqa_ratio) : 0;
    const int scale_blocks = head_dim / MK_FP8_BLOCK_SIZE;
    const int tid = threadIdx.x;
    const int num_threads = blockDim.x;

    const size_t q_offset = (((size_t)batch_idx * num_verify_tokens + q_idx) * num_q_heads + q_head) * head_dim;
    const float* q_vec = q + q_offset;
    float* out_vec = out + q_offset;
    const int32_t* seq_table = block_table + (size_t)batch_idx * max_logical_pages;

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int tile_base = 0; tile_base < total_len; tile_base += MK_PAGED_FLASH_TILE_KV) {
        const int tile_count = min(MK_PAGED_FLASH_TILE_KV, total_len - tile_base);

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
                const int logical_page = k_pos / page_size;
                const int page_offset = k_pos % page_size;
                const int phys_page = seq_table[logical_page];

                const size_t slot_idx = ((size_t)phys_page * page_size + page_offset) * num_kv_heads + kv_head;
                const uint8_t* k_data = k_pages + slot_idx * head_dim;
                const uint8_t* k_sc = k_scales + slot_idx * scale_blocks;

                float dot = 0.0f;
                for (int b = 0; b < scale_blocks; ++b) {
                    const float block_scale = mk_decode_e8m0_scale(k_sc[b]);
                    const int base_d = b * MK_FP8_BLOCK_SIZE;
                    float block_dot = 0.0f;
                    for (int i = 0; i < MK_FP8_BLOCK_SIZE; ++i) {
                        block_dot += q_vec[base_d + i] * mk_decode_fp8_e4m3(k_data[base_d + i]);
                    }
                    dot += block_dot * block_scale;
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
            const int logical_page = k_pos / page_size;
            const int page_offset = k_pos % page_size;
            const int phys_page = seq_table[logical_page];

            const size_t slot_idx = ((size_t)phys_page * page_size + page_offset) * num_kv_heads + kv_head;
            const uint8_t* v_data = v_pages + slot_idx * head_dim;
            const uint8_t* v_sc = v_scales + slot_idx * scale_blocks;

            if (tid < head_dim) {
                const int d0 = tid;
                const float sc0 = mk_decode_e8m0_scale(v_sc[d0 / MK_FP8_BLOCK_SIZE]);
                acc0 += prob * (mk_decode_fp8_e4m3(v_data[d0]) * sc0);
            }
            if (tid + num_threads < head_dim) {
                const int d1 = tid + num_threads;
                const float sc1 = mk_decode_e8m0_scale(v_sc[d1 / MK_FP8_BLOCK_SIZE]);
                acc1 += prob * (mk_decode_fp8_e4m3(v_data[d1]) * sc1);
            }
            if (tid + 2 * num_threads < head_dim) {
                const int d2 = tid + 2 * num_threads;
                const float sc2 = mk_decode_e8m0_scale(v_sc[d2 / MK_FP8_BLOCK_SIZE]);
                acc2 += prob * (mk_decode_fp8_e4m3(v_data[d2]) * sc2);
            }
            if (tid + 3 * num_threads < head_dim) {
                const int d3 = tid + 3 * num_threads;
                const float sc3 = mk_decode_e8m0_scale(v_sc[d3 / MK_FP8_BLOCK_SIZE]);
                acc3 += prob * (mk_decode_fp8_e4m3(v_data[d3]) * sc3);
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

}  // extern "C"
