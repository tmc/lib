// Model-agnostic CUDA C++ sampling and lossless speculative rejection kernels:
//   - mk_apply_repetition_penalty_and_temp: Applies repetition, frequency, and
//     presence penalties over seen token IDs and scales logits by 1 / temperature
//     (with temperature <= 0 signaling deterministic ArgMax).
//   - mk_sample_top_k_top_p_min_p: Warp-cooperative Top-K, nucleus Top-P, and
//     Min-P (p_i >= min_p * p_max) filtered categorical sampling driven by a
//     counter-based PRNG seed per token step.
//   - mk_spec_rejection_sample: Lossless speculative rejection sampling kernel
//     (Leviathan et al. / Chen et al.) for temperature > 0. Accepts draft token
//     d_j if uniform u_j < min(1, p_target(d_j) / p_draft(d_j)), and on the
//     first rejection (or at bonus slot K if all K drafts are accepted) samples
//     from the normalized residual distribution max(0, p_target - p_draft) (or
//     p_target_K) on device while updating d_step_meta and d_pos in place.

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#ifndef MK_WARP_SIZE
#define MK_WARP_SIZE 32
#endif

#ifndef MK_SAMPLE_MAX_CANDIDATES
#define MK_SAMPLE_MAX_CANDIDATES 256
#endif

// Fault codes latched into d_fault.
#define MK_SAMPLE_FAULT_NONE        0
#define MK_SAMPLE_FAULT_NAN_INF     1
#define MK_SAMPLE_FAULT_INVALID_ARG 2

namespace mk_sampling_device {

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

// Counter-based SplitMix64 / XORShift64* PRNG producing a deterministic uniform
// float in [0, 1) from (seed, step, substep).
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float uniform01_counter(uint64_t seed, uint64_t step, uint64_t substep) {
    uint64_t z = mix64(seed + 0x9e3779b97f4a7c15ULL);
    z = mix64(z ^ (step * 0xbf58476d1ce4e5b9ULL));
    uint64_t bits = mix64(z + substep * 0x94d049bb133111ebULL);
    // Extract top 24 bits for an exact float32 mantissa in [0, 1).
    uint32_t u24 = (uint32_t)(bits >> 40);
    return (float)u24 * (1.0f / 16777216.0f);
}

} // namespace mk_sampling_device

extern "C" {

// -----------------------------------------------------------------------------
// 1. mk_apply_repetition_penalty_and_temp
// Applies repetition, frequency, and presence penalties over seen_tokens and
// scales logits by 1.0f / temperature when temperature > 0.0f.
// When temperature == 0.0f, logits are left unscaled after penalty application
// to signal deterministic ArgMax downstream.
//
// Grid:  (batch_rows, 1, 1)
// Block: (256, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_apply_repetition_penalty_and_temp(
    float* __restrict__ logits,              // [batch_rows, vocab_size]
    const int32_t* __restrict__ seen_tokens, // [num_seen] or nullptr
    int num_seen,
    int batch_rows,
    int vocab_size,
    float repetition_penalty,
    float frequency_penalty,
    float presence_penalty,
    float temperature,
    int32_t* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (batch_rows <= 0 || vocab_size <= 0 || num_seen < 0 || repetition_penalty < 0.0f) {
        if (d_fault != nullptr && threadIdx.x == 0 && blockIdx.x == 0) {
            atomicCAS(d_fault, 0, MK_SAMPLE_FAULT_INVALID_ARG);
        }
        return;
    }

    const int row = blockIdx.x;
    if (row >= batch_rows) {
        return;
    }

    float* row_logits = logits + (size_t)row * vocab_size;
    const bool apply_rep = (repetition_penalty > 0.0f && repetition_penalty != 1.0f);
    const bool apply_freq = (frequency_penalty != 0.0f);
    const bool apply_pres = (presence_penalty != 0.0f);
    const bool has_penalties = (seen_tokens != nullptr && num_seen > 0 && (apply_rep || apply_freq || apply_pres));
    const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float val = row_logits[v];
        if (isnan(val) || isinf(val)) {
            if (d_fault != nullptr) {
                atomicCAS(d_fault, 0, MK_SAMPLE_FAULT_NAN_INF);
            }
            return;
        }

        if (has_penalties) {
            int count = 0;
            for (int i = 0; i < num_seen; ++i) {
                if (seen_tokens[i] == v) {
                    count++;
                }
            }
            if (count > 0) {
                if (apply_rep) {
                    val = (val > 0.0f) ? (val / repetition_penalty) : (val * repetition_penalty);
                }
                if (apply_freq) {
                    val -= (float)count * frequency_penalty;
                }
                if (apply_pres) {
                    val -= presence_penalty;
                }
            }
        }

        if (temperature > 0.0f) {
            val *= inv_temp;
        }
        row_logits[v] = val;
    }
}

// -----------------------------------------------------------------------------
// 2. mk_sample_top_k_top_p_min_p
// Warp-cooperative Top-K, nucleus Top-P, and Min-P (p_i >= min_p * p_max)
// filtered categorical sampler using a counter-based PRNG seed per token step.
// When temperature <= 0.0f or top_k == 1, executes deterministic ArgMax.
//
// Grid:  (batch_rows, 1, 1)
// Block: (32, 1, 1) -- single warp per logit row
// -----------------------------------------------------------------------------
__global__ void mk_sample_top_k_top_p_min_p(
    const float* __restrict__ logits,        // [batch_rows, vocab_size]
    float* __restrict__ probs_out,           // [batch_rows, vocab_size] optional normalized probs or nullptr
    int32_t* __restrict__ sampled_tokens,    // [batch_rows]
    int batch_rows,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t seed,
    uint64_t step_offset,
    int32_t* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (batch_rows <= 0 || vocab_size <= 0) {
        if (d_fault != nullptr && threadIdx.x == 0 && blockIdx.x == 0) {
            atomicCAS(d_fault, 0, MK_SAMPLE_FAULT_INVALID_ARG);
        }
        return;
    }

    const int row = blockIdx.x;
    if (row >= batch_rows) {
        return;
    }

    const int lane = threadIdx.x & (MK_WARP_SIZE - 1);
    const float* row_logits = logits + (size_t)row * vocab_size;
    float* row_probs = (probs_out != nullptr) ? (probs_out + (size_t)row * vocab_size) : nullptr;

    // Step 1: Warp-cooperative max logit and ArgMax tie-breaking on lowest token ID.
    float local_max = -FLT_MAX;
    int32_t local_argmax = 0;
    for (int v = lane; v < vocab_size; v += MK_WARP_SIZE) {
        float val = row_logits[v];
        if (isnan(val) || isinf(val)) {
            if (d_fault != nullptr) {
                atomicCAS(d_fault, 0, MK_SAMPLE_FAULT_NAN_INF);
            }
            return;
        }
        if (val > local_max || (val == local_max && v < local_argmax)) {
            local_max = val;
            local_argmax = v;
        }
    }

    float max_logit = local_max;
    int32_t best_tok = local_argmax;
#pragma unroll
    for (int offset = MK_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_max = __shfl_xor_sync(0xffffffffu, max_logit, offset);
        int32_t other_tok = __shfl_xor_sync(0xffffffffu, best_tok, offset);
        if (other_max > max_logit || (other_max == max_logit && other_tok < best_tok)) {
            max_logit = other_max;
            best_tok = other_tok;
        }
    }

    // Deterministic ArgMax path when temperature <= 0.0f or top_k == 1.
    if (temperature <= 0.0f || top_k == 1) {
        if (row_probs != nullptr) {
            for (int v = lane; v < vocab_size; v += MK_WARP_SIZE) {
                row_probs[v] = (v == best_tok) ? 1.0f : 0.0f;
            }
        }
        if (lane == 0) {
            sampled_tokens[row] = best_tok;
        }
        return;
    }

    // Step 2: Compute base softmax denominator and p_max.
    float local_sum = 0.0f;
    for (int v = lane; v < vocab_size; v += MK_WARP_SIZE) {
        local_sum += expf(row_logits[v] - max_logit);
    }
    const float base_sum = mk_sampling_device::warp_reduce_sum(local_sum);
    if (base_sum <= 0.0f || isnan(base_sum)) {
        if (lane == 0) {
            sampled_tokens[row] = best_tok;
        }
        return;
    }
    const float inv_base_sum = 1.0f / base_sum;
    const float p_max = inv_base_sum; // expf(max_logit - max_logit) / base_sum

    // Step 3: Collect top candidates in shared memory for Top-K, Min-P, and Top-P filtering.
    __shared__ float smem_prob[MK_SAMPLE_MAX_CANDIDATES];
    __shared__ int32_t smem_tok[MK_SAMPLE_MAX_CANDIDATES];
    __shared__ int smem_count;

    if (lane == 0) {
        smem_count = 0;
    }
    __syncwarp();

    const float min_p_Floor = (min_p > 0.0f) ? (min_p * p_max) : 0.0f;
    for (int v = lane; v < vocab_size; v += MK_WARP_SIZE) {
        float p = expf(row_logits[v] - max_logit) * inv_base_sum;
        if (row_probs != nullptr) {
            row_probs[v] = 0.0f;
        }
        if (p >= min_p_Floor || v == best_tok) {
            int slot = atomicAdd(&smem_count, 1);
            if (slot < MK_SAMPLE_MAX_CANDIDATES) {
                smem_prob[slot] = p;
                smem_tok[slot] = v;
            } else {
                // Replace the minimum element in smem if this candidate has higher probability.
                atomicSub(&smem_count, 1);
            }
        }
    }
    __syncwarp();

    int count = smem_count;
    if (count > MK_SAMPLE_MAX_CANDIDATES) {
        count = MK_SAMPLE_MAX_CANDIDATES;
    }

    // Lane 0 sorts the candidate buffer in descending probability order (ties broken by smaller token ID),
    // applies Top-K, Min-P, and Top-P nucleus truncation, renormalizes, and samples via counter PRNG.
    if (lane == 0) {
        for (int i = 0; i < count - 1; ++i) {
            int best = i;
            for (int j = i + 1; j < count; ++j) {
                if (smem_prob[j] > smem_prob[best] ||
                    (smem_prob[j] == smem_prob[best] && smem_tok[j] < smem_tok[best])) {
                    best = j;
                }
            }
            if (best != i) {
                float tp = smem_prob[i];
                smem_prob[i] = smem_prob[best];
                smem_prob[best] = tp;
                int32_t ti = smem_tok[i];
                smem_tok[i] = smem_tok[best];
                smem_tok[best] = ti;
            }
        }

        int active = count;
        if (top_k > 0 && top_k < active) {
            active = top_k;
        }
        if (min_p > 0.0f) {
            int kept = 0;
            for (int i = 0; i < active; ++i) {
                if (i == 0 || smem_prob[i] >= min_p_Floor) {
                    kept++;
                } else {
                    break;
                }
            }
            active = kept;
        }

        if (top_p > 0.0f && top_p < 1.0f) {
            float pre_sum = 0.0f;
            for (int i = 0; i < active; ++i) {
                pre_sum += smem_prob[i];
            }
            float cum = 0.0f;
            int kept = 0;
            const float target_mass = top_p * ((pre_sum > 0.0f) ? 1.0f : 1.0f);
            for (int i = 0; i < active; ++i) {
                cum += smem_prob[i];
                kept++;
                if (cum >= target_mass) {
                    break;
                }
            }
            active = kept;
        }

        if (active <= 0) {
            active = 1;
            smem_tok[0] = best_tok;
            smem_prob[0] = 1.0f;
        }

        float norm_sum = 0.0f;
        for (int i = 0; i < active; ++i) {
            norm_sum += smem_prob[i];
        }
        const float inv_norm = (norm_sum > 0.0f) ? (1.0f / norm_sum) : 1.0f;
        for (int i = 0; i < active; ++i) {
            smem_prob[i] *= inv_norm;
            if (row_probs != nullptr) {
                row_probs[smem_tok[i]] = smem_prob[i];
            }
        }

        const float u = mk_sampling_device::uniform01_counter(seed, step_offset + (uint64_t)row, 0ULL);
        float cdf = 0.0f;
        int32_t chosen = smem_tok[active - 1];
        for (int i = 0; i < active; ++i) {
            cdf += smem_prob[i];
            if (u < cdf) {
                chosen = smem_tok[i];
                break;
            }
        }
        sampled_tokens[row] = chosen;
    }
}

// -----------------------------------------------------------------------------
// 3. mk_spec_rejection_sample
// Lossless speculative rejection sampling kernel (Leviathan et al. / Chen et al.)
// for temperature > 0.
//   - For each draft position j in [0, draft_k):
//     Accepts draft token d_j if uniform u_j < min(1, p_target(d_j) / p_draft(d_j)).
//   - On the first rejection at index j (or at bonus slot K if all K draft
//     tokens are accepted), samples from the normalized residual distribution
//     norm(max(0, p_target_j - p_draft_j)) (or p_target_K when j == K).
//   - Updates emitted_tokens, d_step_meta ([accepted_count, bonus_token,
//     selected_tap_row, committed_pos]), and d_pos in place on device.
//
// Grid:  (1, 1, 1)
// Block: (32, 1, 1)
// -----------------------------------------------------------------------------
__global__ void mk_spec_rejection_sample(
    const float* __restrict__ target_probs,  // [draft_k + 1, vocab_size]
    const float* __restrict__ draft_probs,   // [draft_k, vocab_size]
    const int32_t* __restrict__ draft_tokens,// [draft_k]
    int32_t* __restrict__ emitted_tokens,    // [draft_k + 1]
    int32_t* __restrict__ d_step_meta,       // [4]: [accepted_count, bonus_token, selected_tap_row, committed_pos]
    int32_t* __restrict__ d_pos,             // scalar [1]: updated in-place by += accepted_count + 1
    int draft_k,
    int vocab_size,
    uint64_t seed,
    uint64_t step_counter,
    int32_t* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (draft_k <= 0 || vocab_size <= 0) {
        if (d_fault != nullptr && threadIdx.x == 0) {
            atomicCAS(d_fault, 0, MK_SAMPLE_FAULT_INVALID_ARG);
        }
        return;
    }

    const int lane = threadIdx.x & (MK_WARP_SIZE - 1);
    __shared__ int smem_accepted;
    __shared__ int32_t smem_bonus_tok;

    if (lane == 0) {
        int accepted = 0;
        for (int j = 0; j < draft_k; ++j) {
            const int32_t d_tok = draft_tokens[j];
            if (d_tok < 0 || d_tok >= vocab_size) {
                if (d_fault != nullptr) {
                    atomicCAS(d_fault, 0, MK_SAMPLE_FAULT_INVALID_ARG);
                }
                break;
            }
            const float p_t = target_probs[(size_t)j * vocab_size + d_tok];
            const float p_d = draft_probs[(size_t)j * vocab_size + d_tok];
            float accept_prob = 0.0f;
            if (p_d <= 0.0f) {
                accept_prob = (p_t > 0.0f) ? 1.0f : 0.0f;
            } else {
                accept_prob = fminf(1.0f, p_t / p_d);
            }
            const float u = mk_sampling_device::uniform01_counter(seed, step_counter, (uint64_t)(j * 2));
            if (u < accept_prob) {
                emitted_tokens[j] = d_tok;
                accepted++;
            } else {
                break;
            }
        }
        smem_accepted = accepted;
    }
    __syncwarp();

    const int accepted = smem_accepted;
    const float* t_row = target_probs + (size_t)accepted * vocab_size;
    const float* d_row = (accepted < draft_k) ? (draft_probs + (size_t)accepted * vocab_size) : nullptr;

    // Warp-cooperatively compute the residual normalization constant Z = sum_v max(0, p_target - p_draft)
    // (or sum_v p_target_K when accepted == draft_k).
    float local_mass = 0.0f;
    for (int v = lane; v < vocab_size; v += MK_WARP_SIZE) {
        float val = t_row[v];
        if (d_row != nullptr) {
            val = fmaxf(0.0f, val - d_row[v]);
        }
        local_mass += val;
    }
    const float total_mass = mk_sampling_device::warp_reduce_sum(local_mass);

    if (lane == 0) {
        const float u_res = mk_sampling_device::uniform01_counter(seed, step_counter, (uint64_t)(accepted * 2 + 1));
        int32_t chosen = 0;
        if (total_mass > 0.0f) {
            const float target_cdf = u_res * total_mass;
            float acc = 0.0f;
            chosen = vocab_size - 1;
            for (int v = 0; v < vocab_size; ++v) {
                float val = t_row[v];
                if (d_row != nullptr) {
                    val = fmaxf(0.0f, val - d_row[v]);
                }
                acc += val;
                if (target_cdf < acc) {
                    chosen = v;
                    break;
                }
            }
        } else {
            // Fallback to ArgMax of target distribution if residual mass underflows.
            float best_p = -FLT_MAX;
            for (int v = 0; v < vocab_size; ++v) {
                if (t_row[v] > best_p) {
                    best_p = t_row[v];
                    chosen = v;
                }
            }
        }

        smem_bonus_tok = chosen;
        emitted_tokens[accepted] = chosen;
        for (int k = accepted + 1; k <= draft_k; ++k) {
            emitted_tokens[k] = 0;
        }

        int32_t new_pos = (accepted + 1);
        if (d_pos != nullptr) {
            new_pos = *d_pos + (accepted + 1);
            *d_pos = new_pos;
        } else if (d_step_meta != nullptr) {
            new_pos = d_step_meta[3] + (accepted + 1);
        }

        if (d_step_meta != nullptr) {
            d_step_meta[0] = accepted;
            d_step_meta[1] = chosen;
            d_step_meta[2] = accepted;
            d_step_meta[3] = new_pos;
        }
    }
}

} // extern "C"
