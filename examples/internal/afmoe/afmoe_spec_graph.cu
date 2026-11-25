// Whole-Step Speculative Loop CUDA Graph & Zero-Host-Wait Device Control kernels
// for AFMoE (Trinity-Mini / D-Spark speculative decoding and greedy decoding).
//
// Kernel entry points:
//   - afmoe_clear_layer_faults: clears per-layer MoE fault words at graph start
//     while preserving the sticky device fault latch.
//   - afmoe_device_fault_latch_at: OR-reduces per-layer MoE fault words into the
//     sticky fault latch and optionally clears per-layer fault words.
//   - afmoe_argmax_tokens_f32: deterministic parallel ArgMax over
//     (num_tokens, vocab_size) FP32 logits, breaking ties by lowest token ID.
//   - afmoe_device_argmax_bf16: deterministic parallel ArgMax over
//     (num_tokens, vocab_size) BF16 logits, breaking ties by lowest token ID.
//   - afmoe_spec_accept_and_advance / afmoe_device_spec_accept_at: single-CTA
//     device controller that latches MoE layer faults into d_sticky_fault,
//     enforces fail-stop halt semantics on fault or EOS, compares draft tokens
//     against target argmax predictions, commits accepted + bonus tokens to the
//     output tape, advances d_step_meta = [step_token, pos], and selects row m
//     of d_verify_taps[K+1, 3*H] ([N-3..N-1] pre-norm taps) into d_active_tap[3*H].

__device__ __forceinline__ float afmoe_spec_bf16_to_f32(unsigned short x) {
    return __uint_as_float((unsigned int)x << 16);
}

// afmoe_clear_layer_faults zeros d_layer_faults[0..num_moe_layers-1] at the
// beginning of a whole-step graph replay without modifying d_sticky_fault.
extern "C" __global__ void afmoe_clear_layer_faults(
    int* d_layer_faults,
    int num_moe_layers
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (d_layer_faults != nullptr && i < num_moe_layers) {
        d_layer_faults[i] = 0;
    }
}

// afmoe_latch_faults_device OR-reduces d_layer_faults[0..num_moe_layers-1] into
// d_sticky_fault[0]. When sticky_words >= 3 and d_sticky_fault transitions from
// 0 to non-zero, d_sticky_fault[1] records (first_fault_moe_layer + 1) and
// d_sticky_fault[2] records that layer's fault word so the host can report the
// exact layer fault after a multi-step zero-host-wait epoch.
__device__ __forceinline__ int afmoe_latch_faults_device(
    const int* d_layer_faults,
    int num_moe_layers,
    int* d_sticky_fault,
    int sticky_words
) {
    __shared__ int s_fault_or;
    __shared__ int s_first_layer;
    if (threadIdx.x == 0) {
        s_fault_or = 0;
        s_first_layer = num_moe_layers > 0 ? num_moe_layers : 0;
    }
    __syncthreads();

    if (d_layer_faults != nullptr && num_moe_layers > 0) {
        for (int i = threadIdx.x; i < num_moe_layers; i += blockDim.x) {
            int w = d_layer_faults[i];
            if (w != 0) {
                atomicOr(&s_fault_or, w);
                atomicMin(&s_first_layer, i);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int first_code = 0;
        if (s_fault_or != 0 && d_layer_faults != nullptr && s_first_layer < num_moe_layers) {
            first_code = d_layer_faults[s_first_layer];
        }
        int latched = s_fault_or;
        if (d_sticky_fault != nullptr && sticky_words >= 1) {
            int prev = d_sticky_fault[0];
            if (s_fault_or != 0) {
                prev = atomicOr(&d_sticky_fault[0], s_fault_or);
                if (prev == 0 && sticky_words >= 3 && d_sticky_fault[1] == 0) {
                    d_sticky_fault[1] = s_first_layer + 1;
                    d_sticky_fault[2] = first_code;
                }
            }
            latched = prev | s_fault_or;
        }
        s_fault_or = latched;
    }
    __syncthreads();
    return s_fault_or;
}

extern "C" __global__ void afmoe_device_fault_latch_at(
    int* d_layer_faults,
    int num_moe_layers,
    int* d_sticky_fault,
    int sticky_words,
    int clear_after_latch
) {
    if (blockIdx.x != 0) return;
    afmoe_latch_faults_device(d_layer_faults, num_moe_layers, d_sticky_fault, sticky_words);
    __syncthreads();
    if (clear_after_latch && d_layer_faults != nullptr && num_moe_layers > 0) {
        for (int i = threadIdx.x; i < num_moe_layers; i += blockDim.x) {
            d_layer_faults[i] = 0;
        }
    }
}

__device__ __forceinline__ void afmoe_argmax_row_reduce(
    float best_val,
    int best_idx,
    int bad,
    int vocab_size,
    int* out_token
) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ int s_bad[256];

    int tid = threadIdx.x;
    if (tid >= 256) return;
    s_val[tid] = best_val;
    s_idx[tid] = best_idx;
    s_bad[tid] = bad;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int other = tid + stride;
            float v_other = s_val[other];
            float v_curr = s_val[tid];
            int i_other = s_idx[other];
            int i_curr = s_idx[tid];
            if (v_other > v_curr || (v_other == v_curr && i_other < i_curr)) {
                s_val[tid] = v_other;
                s_idx[tid] = i_other;
            }
            s_bad[tid] |= s_bad[other];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_token[0] = (s_bad[0] != 0 || s_idx[0] < 0 || s_idx[0] >= vocab_size) ? -1 : s_idx[0];
    }
}

// afmoe_argmax_tokens_f32 computes deterministic ArgMax for num_tokens rows of
// vocab_size FP32 logits (e.g. vocab_size = 200192), breaking ties by lowest
// token ID and writing -1 if any logit in the row is non-finite. Launch with
// grid = (num_tokens, 1, 1) and block = (256, 1, 1).
extern "C" __global__ void afmoe_argmax_tokens_f32(
    const float* d_logits,
    int* d_target_argmax,
    int num_tokens,
    int vocab_size
) {
    int token_idx = blockIdx.x;
    if (d_logits == nullptr || d_target_argmax == nullptr || token_idx >= num_tokens || vocab_size <= 0 || blockDim.x != 256) {
        return;
    }
    const float* row = d_logits + (unsigned long long)token_idx * (unsigned long long)vocab_size;
    float best_val = -__int_as_float(0x7f800000);
    int best_idx = vocab_size;
    int bad = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        bad |= !isfinite(v);
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    afmoe_argmax_row_reduce(best_val, best_idx, bad, vocab_size, d_target_argmax + token_idx);
}

// afmoe_device_argmax_bf16 computes deterministic ArgMax for num_tokens rows of
// vocab_size BF16 logits (stored as uint16), breaking ties by lowest token ID
// and writing -1 if any logit in the row is non-finite. Launch with
// grid = (num_tokens, 1, 1) and block = (256, 1, 1).
extern "C" __global__ void afmoe_device_argmax_bf16(
    const unsigned short* d_logits_bf16,
    int* d_target_argmax,
    int num_tokens,
    int vocab_size
) {
    int token_idx = blockIdx.x;
    if (d_logits_bf16 == nullptr || d_target_argmax == nullptr || token_idx >= num_tokens || vocab_size <= 0 || blockDim.x != 256) {
        return;
    }
    const unsigned short* row = d_logits_bf16 + (unsigned long long)token_idx * (unsigned long long)vocab_size;
    float best_val = -__int_as_float(0x7f800000);
    int best_idx = vocab_size;
    int bad = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = afmoe_spec_bf16_to_f32(row[i]);
        bad |= !isfinite(v);
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    afmoe_argmax_row_reduce(best_val, best_idx, bad, vocab_size, d_target_argmax + token_idx);
}

__device__ __forceinline__ void afmoe_spec_accept_impl(
    const int* d_draft_tokens,
    const int* d_target_argmax,
    int draft_count,
    int vocab_size,
    const float* d_verify_taps,
    float* d_active_tap,
    int hidden_size,
    const int* d_layer_faults,
    int num_moe_layers,
    int* d_sticky_fault,
    int sticky_words,
    int* d_halted,
    const int* d_eos_tokens,
    int num_eos_tokens,
    int* d_step_meta,
    int step_meta_words,
    int max_seq_len,
    int* d_output_tokens,
    int* d_output_len,
    int max_output_tokens
) {
    if (blockIdx.x != 0) return;

    int sticky = afmoe_latch_faults_device(d_layer_faults, num_moe_layers, d_sticky_fault, sticky_words);

    __shared__ int s_accepted_m;
    __shared__ int s_abort;

    if (threadIdx.x == 0) {
        s_accepted_m = 0;
        s_abort = 0;

        int halted = (d_halted != nullptr) ? d_halted[0] : 0;
        if (sticky != 0 || halted != 0 || d_target_argmax == nullptr || d_step_meta == nullptr ||
            d_output_tokens == nullptr || d_output_len == nullptr || draft_count < 0 || step_meta_words < 2) {
            s_abort = 1;
            if (step_meta_words >= 4 && d_step_meta != nullptr) {
                d_step_meta[2] = 0;
                d_step_meta[3] = 0;
            }
        } else {
            int m = draft_count;
            for (int i = 0; i < draft_count; i++) {
                int target_tok = d_target_argmax[i];
                if (target_tok < 0 || (vocab_size > 0 && target_tok >= vocab_size)) {
                    if (d_sticky_fault != nullptr && sticky_words >= 1) {
                        atomicOr(&d_sticky_fault[0], 8);
                    }
                    s_abort = 1;
                    break;
                }
                int draft_tok = (d_draft_tokens != nullptr) ? d_draft_tokens[i] : -1;
                if (target_tok != draft_tok) {
                    m = i;
                    break;
                }
            }
            if (!s_abort) {
                int bonus_tok = d_target_argmax[m];
                if (bonus_tok < 0 || (vocab_size > 0 && bonus_tok >= vocab_size)) {
                    if (d_sticky_fault != nullptr && sticky_words >= 1) {
                        atomicOr(&d_sticky_fault[0], 8);
                    }
                    s_abort = 1;
                }
            }
            if (!s_abort) {
                int old_pos = d_step_meta[1];
                int old_out_len = d_output_len[0];
                int rem_out = max_output_tokens - old_out_len;
                int rem_seq = max_seq_len - old_pos;
                if (old_pos < 0 || old_out_len < 0 || rem_out <= 0 || rem_seq <= 0) {
                    if (d_halted != nullptr) {
                        d_halted[0] = 1;
                    }
                    s_abort = 1;
                    if (step_meta_words >= 4) {
                        d_step_meta[2] = 0;
                        d_step_meta[3] = 0;
                    }
                } else {
                    int max_emit = rem_out < rem_seq ? rem_out : rem_seq;
                    int halt_after = 0;
                    if (m + 1 >= max_emit) {
                        if (m + 1 > max_emit) {
                            m = max_emit - 1;
                        }
                        halt_after = 1;
                    }
                    if (d_eos_tokens != nullptr && num_eos_tokens > 0) {
                        for (int j = 0; j <= m; j++) {
                            int tok = d_target_argmax[j];
                            int is_eos = 0;
                            for (int e = 0; e < num_eos_tokens; e++) {
                                if (tok == d_eos_tokens[e]) {
                                    is_eos = 1;
                                    break;
                                }
                            }
                            if (is_eos) {
                                m = j;
                                halt_after = 1;
                                break;
                            }
                        }
                    }
                    int emitted = m + 1;
                    for (int j = 0; j < emitted; j++) {
                        d_output_tokens[old_out_len + j] = d_target_argmax[j];
                    }
                    d_output_len[0] = old_out_len + emitted;
                    d_step_meta[0] = d_target_argmax[m];
                    d_step_meta[1] = old_pos + emitted;
                    if (step_meta_words >= 4) {
                        d_step_meta[2] = emitted;
                        d_step_meta[3] = m;
                    }
                    if (halt_after && d_halted != nullptr) {
                        d_halted[0] = 1;
                    }
                    s_accepted_m = m;
                }
            } else if (step_meta_words >= 4) {
                d_step_meta[2] = 0;
                d_step_meta[3] = 0;
            }
        }
    }
    __syncthreads();

    if (s_abort) return;

    int tap_width = 3 * hidden_size;
    if (d_verify_taps != nullptr && d_active_tap != nullptr && tap_width > 0) {
        const float* src_tap = d_verify_taps + (unsigned long long)s_accepted_m * (unsigned long long)tap_width;
        for (int idx = threadIdx.x; idx < tap_width; idx += blockDim.x) {
            d_active_tap[idx] = src_tap[idx];
        }
    }
}

extern "C" __global__ void afmoe_spec_accept_and_advance(
    const int* d_draft_tokens,
    const int* d_target_argmax,
    int draft_count,
    int vocab_size,
    const float* d_verify_taps,
    float* d_active_tap,
    int hidden_size,
    const int* d_layer_faults,
    int num_moe_layers,
    int* d_sticky_fault,
    int sticky_words,
    int* d_halted,
    const int* d_eos_tokens,
    int num_eos_tokens,
    int* d_step_meta,
    int step_meta_words,
    int max_seq_len,
    int* d_output_tokens,
    int* d_output_len,
    int max_output_tokens
) {
    afmoe_spec_accept_impl(
        d_draft_tokens, d_target_argmax, draft_count, vocab_size,
        d_verify_taps, d_active_tap, hidden_size,
        d_layer_faults, num_moe_layers, d_sticky_fault, sticky_words,
        d_halted, d_eos_tokens, num_eos_tokens,
        d_step_meta, step_meta_words, max_seq_len,
        d_output_tokens, d_output_len, max_output_tokens
    );
}

extern "C" __global__ void afmoe_device_spec_accept_at(
    const int* d_draft_tokens,
    const int* d_target_argmax,
    int draft_count,
    int vocab_size,
    const float* d_verify_taps,
    float* d_active_tap,
    int hidden_size,
    const int* d_layer_faults,
    int num_moe_layers,
    int* d_sticky_fault,
    int sticky_words,
    int* d_halted,
    const int* d_eos_tokens,
    int num_eos_tokens,
    int* d_step_meta,
    int step_meta_words,
    int max_seq_len,
    int* d_output_tokens,
    int* d_output_len,
    int max_output_tokens
) {
    afmoe_spec_accept_impl(
        d_draft_tokens, d_target_argmax, draft_count, vocab_size,
        d_verify_taps, d_active_tap, hidden_size,
        d_layer_faults, num_moe_layers, d_sticky_fault, sticky_words,
        d_halted, d_eos_tokens, num_eos_tokens,
        d_step_meta, step_meta_words, max_seq_len,
        d_output_tokens, d_output_len, max_output_tokens
    );
}
