package spec

import (
	"fmt"
	"strings"
)

// VerifyStageSourceConfig configures [EmitVerifyStageDeviceFunc].
type VerifyStageSourceConfig struct {
	VerifyStageName    string
	LogitsCType        string
	LogitsBF16         bool
	DraftNodes         int
	VocabSize          int
	BitmaskWords       int
	PerPositionBitmask bool
	HeadReadySlot      int
	HeadBlocks         int
}

// VerifyNegInfPrelude returns the portable negative-infinity constant definition
// emitted ahead of speculative verification megakernel stages.
const VerifyNegInfPrelude = `#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
`

// SpecPhiloxDevicePrelude returns the device Philox-4x32-10 RNG helper source.
func SpecPhiloxDevicePrelude() string {
	return philoxDevice
}

// EmitVerifyStageDeviceFunc emits the EG_DEV speculative tree-verification and
// grammar-masked Philox sampling stage device function(s).
func EmitVerifyStageDeviceFunc(cfg VerifyStageSourceConfig) string {
	logitsCType := cfg.LogitsCType
	readLogit := "logits[(size_t)m * V + v]"
	if cfg.LogitsBF16 {
		readLogit = "eg_bf16_to_f32(logits[(size_t)m * V + v])"
	}

	var b strings.Builder
	fmt.Fprintf(&b, "// %s: grammar bitmask + Philox-4x32-10 + speculative tree verification epilogue (M=%d, V=%d).\n",
		cfg.VerifyStageName, cfg.DraftNodes, cfg.VocabSize)
	fmt.Fprintf(&b, "EG_DEV void eg_spec_grammar_verify_sample_dev(\n")
	fmt.Fprintf(&b, "    dim3 eg_bidx,\n")
	fmt.Fprintf(&b, "    dim3 eg_gdim,\n")
	fmt.Fprintf(&b, "    const %s* __restrict__ logits,\n", logitsCType)
	fmt.Fprintf(&b, "    const uint32_t* __restrict__ vocab_bitmask,\n")
	fmt.Fprintf(&b, "    const int32_t* __restrict__ tree_parent_idx,\n")
	fmt.Fprintf(&b, "    const int32_t* __restrict__ draft_token_ids,\n")
	fmt.Fprintf(&b, "    const float* __restrict__ draft_probs,\n")
	fmt.Fprintf(&b, "    int32_t* __restrict__ accepted_tokens,\n")
	fmt.Fprintf(&b, "    int32_t* __restrict__ num_accepted,\n")
	fmt.Fprintf(&b, "    int32_t* __restrict__ next_bonus_token,\n")
	fmt.Fprintf(&b, "    float temperature,\n")
	fmt.Fprintf(&b, "    uint64_t philox_seed,\n")
	fmt.Fprintf(&b, "    uint64_t philox_offset,\n")
	fmt.Fprintf(&b, "    unsigned long long* __restrict__ ready,\n")
	fmt.Fprintf(&b, "    unsigned int epoch,\n")
	fmt.Fprintf(&b, "    unsigned* eg_abort) {\n")
	fmt.Fprintf(&b, "    (void)eg_bidx;\n")
	fmt.Fprintf(&b, "    (void)eg_gdim;\n")
	fmt.Fprintf(&b, "    constexpr int M = %d, V = %d, W = %d;\n", cfg.DraftNodes, cfg.VocabSize, cfg.BitmaskWords)
	fmt.Fprintf(&b, "    constexpr bool PER_POS_MASK = %v;\n", cfg.PerPositionBitmask)
	fmt.Fprintf(&b, "    const int tid = threadIdx.x;\n")
	fmt.Fprintf(&b, "    unsigned eg_cause = 0u;\n")
	fmt.Fprintf(&b, "    if (tid == 0) {\n")
	fmt.Fprintf(&b, "        eg_cause = eg_ready_wait(&ready[%d], epoch, %d, eg_abort);\n", cfg.HeadReadySlot, cfg.HeadBlocks)
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    if (eg_ready_gate(eg_cause) != 0u) return;\n\n")
	b.WriteString(`    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ int32_t s_argmax[256];
    __shared__ float row_max[M];
    __shared__ float row_sum[M];
    __shared__ int32_t row_argmax[M];

    const bool greedy = !(temperature > 0.0f);
    const float inv_temp = greedy ? 1.0f : (1.0f / temperature);

    // Per draft position m in [0, M-1]: apply optional vocab_bitmask and online softmax.
    for (int m = 0; m < M; ++m) {
        const uint32_t* mask_row = (vocab_bitmask != nullptr)
            ? (vocab_bitmask + (PER_POS_MASK ? (size_t)m * W : 0u))
            : nullptr;
        float local_max = -INFINITY;
        float local_sum = 0.0f;
        int32_t local_argmax = -1;
        for (int v = tid; v < V; v += 256) {
`)
	fmt.Fprintf(&b, "            float val = %s;\n", readLogit)
	b.WriteString(`            if (vocab_bitmask != nullptr) {
                if (!PER_POS_MASK && (((vocab_bitmask[v >> 5] >> (v & 31)) & 1u) == 0u)) {
                    val = -INFINITY;
                } else if (PER_POS_MASK && (((mask_row[v >> 5] >> (v & 31)) & 1u) == 0u)) {
                    val = -INFINITY;
                }
            }
            if (val > -INFINITY) {
                const float scaled = greedy ? val : (val * inv_temp);
                if (local_argmax < 0) {
                    local_max = scaled;
                    local_sum = 1.0f;
                    local_argmax = v;
                } else if (scaled > local_max) {
                    local_sum = local_sum * expf(local_max - scaled) + 1.0f;
                    local_max = scaled;
                    local_argmax = v;
                } else {
                    local_sum += expf(scaled - local_max);
                }
            }
        }
        s_max[tid] = local_max;
        s_sum[tid] = local_sum;
        s_argmax[tid] = local_argmax;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ma = s_max[tid], mb = s_max[tid + stride];
                const float da = s_sum[tid], db = s_sum[tid + stride];
                const int32_t ida = s_argmax[tid], idb = s_argmax[tid + stride];
                if (idb >= 0) {
                    if (ida < 0) {
                        s_max[tid] = mb;
                        s_sum[tid] = db;
                        s_argmax[tid] = idb;
                    } else {
                        const float m_new = fmaxf(ma, mb);
                        s_max[tid] = m_new;
                        s_sum[tid] = da * expf(ma - m_new) + db * expf(mb - m_new);
                        if (mb > ma || (mb == ma && idb < ida)) {
                            s_argmax[tid] = idb;
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            row_max[m] = s_max[0];
            row_sum[m] = s_sum[0];
            row_argmax[m] = s_argmax[0];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int m = 0; m < M; ++m) {
            accepted_tokens[m] = -1;
        }
        const uint32_t k0 = (uint32_t)philox_seed;
        const uint32_t k1 = (uint32_t)(philox_seed >> 32);
        const uint32_t c0 = (uint32_t)philox_offset;
        const uint32_t c1 = (uint32_t)(philox_offset >> 32);
        uint32_t draws = 0u;

        auto token_prob = [&](int m, int v) -> float {
            if (v < 0 || v >= V || row_argmax[m] < 0) return 0.0f;
            if (vocab_bitmask != nullptr) {
                const uint32_t* mask_row = vocab_bitmask + (PER_POS_MASK ? (size_t)m * W : 0u);
                if (((mask_row[v >> 5] >> (v & 31)) & 1u) == 0u) return 0.0f;
            }
`)
	fmt.Fprintf(&b, "            const float raw = %s;\n", readLogit)
	b.WriteString(`            if (!(raw > -INFINITY)) return 0.0f;
            if (greedy) return (v == row_argmax[m]) ? 1.0f : 0.0f;
            const float d = row_sum[m];
            if (!(d > 0.0f)) return 0.0f;
            return expf((raw * inv_temp) - row_max[m]) / d;
        };

        int32_t cur_parent = -1;
        int32_t search_start = 0;
        int32_t acc_count = 0;
        int32_t last_node = 0;
        int32_t rej_tokens[M];
        float rej_probs[M];
        int32_t num_rej = 0;

        for (int step = 0; step < M; ++step) {
            int32_t accepted_node = -1;
            num_rej = 0;
            for (int m = search_start; m < M; ++m) {
                const int32_t par = (tree_parent_idx != nullptr) ? tree_parent_idx[m] : (m - 1);
                if (par != cur_parent) continue;
                last_node = m;
                const int32_t draft_id = (draft_token_ids != nullptr) ? draft_token_ids[m] : -1;
                const float q_prob = (draft_probs != nullptr) ? draft_probs[m] : 1.0f;
                float p_prob = token_prob(m, draft_id);
                for (int r = 0; r < num_rej; ++r) {
                    if (rej_tokens[r] == draft_id) {
                        p_prob = fmaxf(0.0f, p_prob - rej_probs[r]);
                    }
                }
                bool accept = false;
                if (greedy) {
                    accept = (draft_id >= 0 && draft_id < V && draft_id == row_argmax[m]);
                } else {
                    uint32_t w[4];
                    eg_philox4x32(c0, c1, draws++, (uint32_t)m, k0, k1, w);
                    const float u = eg_philox_uniform(w[0]);
                    if (draft_id >= 0 && draft_id < V && p_prob > 0.0f) {
                        accept = (q_prob <= 0.0f) ? true : (u * q_prob <= p_prob);
                    }
                }
                if (accept) {
                    accepted_tokens[acc_count++] = draft_id;
                    accepted_node = m;
                    break;
                }
                rej_tokens[num_rej] = draft_id;
                rej_probs[num_rej] = fmaxf(0.0f, q_prob);
                ++num_rej;
            }
            if (accepted_node < 0) {
                break;
            }
            cur_parent = accepted_node;
            search_start = accepted_node + 1;
            num_rej = 0;
        }

        const int32_t bonus_node = (num_rej > 0) ? last_node : ((cur_parent >= 0) ? cur_parent : 0);
        int32_t bonus_token = row_argmax[bonus_node];
        if (bonus_token >= 0 && !greedy) {
            uint32_t w[4];
            eg_philox4x32(c0, c1, draws++, (uint32_t)bonus_node, k0, k1, w);
            const float u = eg_philox_uniform(w[0]);
            float total_resid = 0.0f;
            for (int v = 0; v < V; ++v) {
                float rv = token_prob(bonus_node, v);
                for (int r = 0; r < num_rej; ++r) {
                    if (rej_tokens[r] == v) {
                        rv = fmaxf(0.0f, rv - rej_probs[r]);
                    }
                }
                total_resid += rv;
            }
            const bool use_resid = (total_resid > 0.0f);
            const float norm_total = use_resid ? total_resid : 1.0f;
            const float target = u * norm_total;
            float cum = 0.0f;
            int32_t last_valid = bonus_token;
            for (int v = 0; v < V; ++v) {
                float rv = token_prob(bonus_node, v);
                if (use_resid) {
                    for (int r = 0; r < num_rej; ++r) {
                        if (rej_tokens[r] == v) {
                            rv = fmaxf(0.0f, rv - rej_probs[r]);
                        }
                    }
                }
                if (rv <= 0.0f) continue;
                last_valid = v;
                cum += rv;
                if (cum > target) {
                    bonus_token = v;
                    last_valid = -1;
                    break;
                }
            }
            if (last_valid >= 0) {
                bonus_token = last_valid;
            }
        }
        *num_accepted = acc_count;
        *next_bonus_token = bonus_token;
    }
}
`)
	if cfg.VerifyStageName != "eg_spec_grammar_verify_sample" && cfg.VerifyStageName != "" {
		fmt.Fprintf(&b, "\nEG_DEV void %s_dev(\n", cfg.VerifyStageName)
		fmt.Fprintf(&b, "    dim3 eg_bidx,\n    dim3 eg_gdim,\n")
		fmt.Fprintf(&b, "    const %s* __restrict__ logits,\n", logitsCType)
		fmt.Fprintf(&b, "    const uint32_t* __restrict__ vocab_bitmask,\n")
		fmt.Fprintf(&b, "    const int32_t* __restrict__ tree_parent_idx,\n")
		fmt.Fprintf(&b, "    const int32_t* __restrict__ draft_token_ids,\n")
		fmt.Fprintf(&b, "    const float* __restrict__ draft_probs,\n")
		fmt.Fprintf(&b, "    int32_t* __restrict__ accepted_tokens,\n")
		fmt.Fprintf(&b, "    int32_t* __restrict__ num_accepted,\n")
		fmt.Fprintf(&b, "    int32_t* __restrict__ next_bonus_token,\n")
		fmt.Fprintf(&b, "    float temperature,\n    uint64_t philox_seed,\n    uint64_t philox_offset,\n")
		fmt.Fprintf(&b, "    unsigned long long* __restrict__ ready,\n    unsigned int epoch,\n    unsigned* eg_abort) {\n")
		fmt.Fprintf(&b, "    eg_spec_grammar_verify_sample_dev(eg_bidx, eg_gdim, logits, vocab_bitmask, tree_parent_idx, draft_token_ids, draft_probs, accepted_tokens, num_accepted, next_bonus_token, temperature, philox_seed, philox_offset, ready, epoch, eg_abort);\n}\n")
	}
	return b.String()
}

// FormatFusedVerifyMegakernelEntry formats the persistent fused verify+sample
// megakernel entry header and splices entryBody.
func FormatFusedVerifyMegakernelEntry(name string, numStages, totalBlocks, readyWords int, lineInfo bool, params []string, entryBody string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "\n// %s: persistent %d-stage megakernel (%d blocks, %d ready counter words).\n",
		name, numStages, totalBlocks, readyWords)
	if lineInfo {
		fmt.Fprintf(&b, "#line 1 %q\n", name+".cu")
	}
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
		name, strings.Join(params, ",\n    "))
	b.WriteString(entryBody)
	return b.String()
}
