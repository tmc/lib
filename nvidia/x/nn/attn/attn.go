package attn

import (
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

// ErrInvalidConfig reports an attention shape that the kernels cannot execute.
var ErrInvalidConfig = errors.New("cudaattn: invalid configuration")

// Config defines the dimensional configuration for Multi-Head or Grouped Query Attention.
type Config struct {
	NumQHeads  int
	NumKVHeads int
	HeadDim    int
	Scale      float32
}

// DefaultConfig creates an attention configuration with the standard 1/sqrt(headDim) softmax scale.
func DefaultConfig(numQHeads, numKVHeads, headDim int) Config {
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	return Config{
		NumQHeads:  numQHeads,
		NumKVHeads: numKVHeads,
		HeadDim:    headDim,
		Scale:      scale,
	}
}

// Validate checks the shape invariants shared by the dense and paged kernels.
// HeadDim must be even because PagedRoPEStoreKV applies split-half rotary
// embeddings. The kernels otherwise support arbitrary positive head sizes.
func (c Config) Validate() error {
	if c.NumQHeads <= 0 || c.NumKVHeads <= 0 || c.HeadDim <= 0 || c.HeadDim%2 != 0 ||
		c.NumQHeads%c.NumKVHeads != 0 || !(c.Scale > 0) || math.IsNaN(float64(c.Scale)) || math.IsInf(float64(c.Scale), 0) {
		return ErrInvalidConfig
	}
	return nil
}

// PagedSharedMemoryBytes returns the dynamic shared-memory requirement for a
// paged decode block. Threads must be a positive power of two.
func PagedSharedMemoryBytes(maxSeqLen, threads int) (int, error) {
	if maxSeqLen <= 0 || threads <= 0 || threads > 1024 || threads&(threads-1) != 0 {
		return 0, ErrInvalidConfig
	}
	return 4 * (maxSeqLen + threads), nil
}

// DecodeSharedMemoryBytes returns the dynamic shared-memory requirement for a
// single-sequence decode block covering seqLen tokens with the given block
// width. The block reduces its per-thread maximum and sum through a scratch
// buffer of one float per thread, which sits after the scores.
//
// A single-thread block skips the reduction and never touches the scratch
// buffer, so callers launching with a width of one may still allocate only
// 4*seqLen bytes.
func DecodeSharedMemoryBytes(seqLen, threads int) (int, error) {
	if seqLen <= 0 || threads <= 0 || threads > 1024 {
		return 0, ErrInvalidConfig
	}
	return 4 * (seqLen + threads), nil
}

// CausalFlashAttentionTemplate is the embedded CUDA C++ source for causal
// single-sequence decode attention. Launch one block per query head with any
// block width. Use [BatchedPagedAttentionTemplate] for multiple sequences.
//
// It defines two entry points that compute the same function.
// CausalFlashAttentionDecode takes the position cur_pos as an argument and
// needs shared memory from [DecodeSharedMemoryBytes] for cur_pos+1 tokens.
// CausalFlashAttentionDecodeDevicePos reads it from pos_ptr[0] in device
// memory, clamped to [0, max_seq_len-1], so a captured CUDA graph can replay it
// at every position without a parameter update. Its shared memory must cover
// max_seq_len tokens.
const CausalFlashAttentionTemplate = `
static __device__ __forceinline__ void causal_flash_attention_decode(
    const float* __restrict__ q,       // [num_q_heads, head_dim]
    const float* __restrict__ k_cache, // [max_seq_len, num_kv_heads, head_dim]
    const float* __restrict__ v_cache, // [max_seq_len, num_kv_heads, head_dim]
    float* __restrict__ out,           // [num_q_heads, head_dim]
    int cur_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    int head_idx = blockIdx.x; // query head index
    if (head_idx >= num_q_heads) return;

    int kv_group_size = num_q_heads / num_kv_heads;
    int kv_head_idx = head_idx / kv_group_size;

    extern __shared__ float smem[];
    float* s_scores = smem;                   // size: cur_pos + 1
    float* reduce = smem + (cur_pos + 1);     // size: blockDim.x

    const float* q_ptr = q + head_idx * head_dim;

    // Step 1: Q * K^T for all tokens 0..cur_pos, and the block-wide maximum.
    // Each thread visits a strided subset, so its own maximum covers only that
    // subset and must be reduced across the block before it can be used: a
    // per-thread maximum would make every score exponentiate against a
    // different reference.
    float thread_max = -1e20f;
    for (int t = threadIdx.x; t <= cur_pos; t += blockDim.x) {
        const float* k_ptr = k_cache + (t * num_kv_heads + kv_head_idx) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            dot += q_ptr[d] * k_ptr[d];
        }
        dot *= scale;
        s_scores[t] = dot;
        thread_max = fmaxf(thread_max, dot);
    }
    // A single-thread block already holds the whole maximum, and touching
    // reduce[] would read past a buffer sized for scores alone. Skipping the
    // reduction keeps the kernel correct for callers still allocating the
    // pre-reduction shared-memory size.
    float max_score = thread_max;
    if (blockDim.x > 1) {
        reduce[threadIdx.x] = thread_max;
        __syncthreads();
        // Pairwise tree reduction. The half/remainder split is correct for any
        // blockDim.x, so the kernel carries no power-of-two precondition.
        for (int n = blockDim.x; n > 1; ) {
            int half = (n + 1) >> 1;
            if (threadIdx.x < n - half) {
                reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + half]);
            }
            __syncthreads();
            n = half;
        }
        max_score = reduce[0];
        __syncthreads();
    }

    // Step 2: exponentiate against the block maximum and reduce the sum the
    // same way, so every thread divides by the same normaliser.
    float thread_sum = 0.0f;
    for (int t = threadIdx.x; t <= cur_pos; t += blockDim.x) {
        float e = expf(s_scores[t] - max_score);
        s_scores[t] = e;
        thread_sum += e;
    }
    float sum_exp = thread_sum;
    if (blockDim.x > 1) {
        reduce[threadIdx.x] = thread_sum;
        __syncthreads();
        for (int n = blockDim.x; n > 1; ) {
            int half = (n + 1) >> 1;
            if (threadIdx.x < n - half) {
                reduce[threadIdx.x] += reduce[threadIdx.x + half];
            }
            __syncthreads();
            n = half;
        }
        sum_exp = reduce[0];
        __syncthreads();
    }

    // Step 3: Weighted sum over V
    float* out_ptr = out + head_idx * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t <= cur_pos; t++) {
            const float* v_ptr = v_cache + (t * num_kv_heads + kv_head_idx) * head_dim;
            acc += s_scores[t] * v_ptr[d];
        }
        if (sum_exp > 0.0f) {
            acc /= sum_exp;
        }
        out_ptr[d] = acc;
    }
}

extern "C" __global__ void CausalFlashAttentionDecode(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int cur_pos,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    causal_flash_attention_decode(q, k_cache, v_cache, out, cur_pos, num_q_heads, num_kv_heads, head_dim, scale);
}

// The position lives in device memory so that a CUDA graph can capture this
// launch once and replay it at every position. Clamping keeps the scores
// inside a shared buffer sized for max_seq_len tokens whatever pos_ptr holds.
extern "C" __global__ void CausalFlashAttentionDecodeDevicePos(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    const int* __restrict__ pos_ptr,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    int cur_pos = pos_ptr[0];
    if (cur_pos < 0) cur_pos = 0;
    if (cur_pos >= max_seq_len) cur_pos = max_seq_len - 1;
    causal_flash_attention_decode(q, k_cache, v_cache, out, cur_pos, num_q_heads, num_kv_heads, head_dim, scale);
}
`

// RoPEAngleSource is CUDA C++ source for the two device functions the paged
// RoPE kernels compute their angles with. rope_turns(pos, inv_freq) returns
// the angle pos*inv_freq in turns (1 turn = 2π), reduced to [-0.5, 0.5]
// without first rounding the angle to float; sincos_2pi(turns, &s, &c) sets
// the sine and cosine of that many turns. They match eg_rope_turns and
// eg_sincos_2pi_f32 in [github.com/tmc/lib/nvidia/x/tile/tcgen05].
// [BatchedPagedAttentionTemplate] begins with it.
const RoPEAngleSource = `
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
`

// BatchedPagedAttentionTemplate is the embedded CUDA C++ kernel for
// multi-sequence paged KV-cache attention.
//
// PagedRoPEStoreKV and PackedPagedRoPEStoreKV rotate q and k by inv_freq, a
// device table of head_dim/2 inverse frequencies: pair i (dimensions i and
// i+head_dim/2) turns by pos*inv_freq[i]. The table carries any rope
// scaling; the kernels apply none of their own.
const BatchedPagedAttentionTemplate = RoPEAngleSource + `
// status is set to 1 when device metadata names an invalid sequence length or
// physical block. Callers must initialize it to zero and inspect it after the
// dispatch. Invalid rows are filled with NaNs, never plausible output.

extern "C" __global__ void BatchedPagedAttentionDecode(
    const float* __restrict__ q,              // [num_seqs, num_q_heads, head_dim]
    const float* __restrict__ k_blocks,       // [total_blocks, block_size, num_kv_heads, head_dim]
    const float* __restrict__ v_blocks,       // [total_blocks, block_size, num_kv_heads, head_dim]
    const int* __restrict__ block_tables,     // [num_seqs, max_blocks_per_seq]
    const int* __restrict__ seq_lens,         // [num_seqs]
    float* __restrict__ out,                  // [num_seqs, num_q_heads, head_dim]
    int max_blocks_per_seq,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int num_seqs,
    int total_blocks,
    int max_seq_len,
    int* __restrict__ status
) {
    int seq_idx = blockIdx.y;
    int head_idx = blockIdx.x;
	if (seq_idx >= num_seqs || head_idx >= num_q_heads) return;
	if (blockDim.x == 0 || (blockDim.x & (blockDim.x - 1)) != 0 || block_size <= 0 || max_blocks_per_seq <= 0 || total_blocks <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
		if (threadIdx.x == 0) atomicExch(status, 1);
		return;
	}

    int seq_len = seq_lens[seq_idx];
	float* out_ptr = out + (seq_idx * num_q_heads + head_idx) * head_dim;
	if (seq_len <= 0 || seq_len > max_seq_len || num_q_heads % num_kv_heads != 0 ||
		(seq_len - 1) / block_size + 1 > max_blocks_per_seq) {
		if (threadIdx.x == 0) atomicExch(status, 1);
		for (int d = threadIdx.x; d < head_dim; d += blockDim.x) out_ptr[d] = nanf("");
		return;
	}

    int kv_group_size = num_q_heads / num_kv_heads;
    int kv_head_idx = head_idx / kv_group_size;
    const int* seq_block_table = block_tables + seq_idx * max_blocks_per_seq;

    extern __shared__ float smem[];
	float* s_scores = smem; // seq_len floats
	float* reduce = s_scores + seq_len; // blockDim.x floats

    const float* q_ptr = q + (seq_idx * num_q_heads + head_idx) * head_dim;

    // Step 1: Compute Q * K^T through paged block lookups
	for (int t = 0; t < seq_len; t++) {
        int block_idx = seq_block_table[t / block_size];
        int block_offset = t % block_size;
		bool valid = block_idx >= 0 && block_idx < total_blocks;
		float dot = 0.0f;
		if (valid) {
			const float* k_ptr = k_blocks + ((block_idx * block_size + block_offset) * num_kv_heads + kv_head_idx) * head_dim;
			for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dot += q_ptr[d] * k_ptr[d];
		}
		reduce[threadIdx.x] = dot;
		__syncthreads();
		for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
			if (threadIdx.x < stride) reduce[threadIdx.x] += reduce[threadIdx.x + stride];
			__syncthreads();
		}
		if (threadIdx.x == 0) {
			if (!valid) atomicExch(status, 1);
			s_scores[t] = valid ? reduce[0] * scale : nanf("");
		}
		__syncthreads();
    }

	// One thread normalizes the scores. This is intentionally conservative:
	// unlike the old kernel it is mathematically correct for every block size.
	if (threadIdx.x == 0) {
		float max_score = -3.402823466e+38F;
		for (int t = 0; t < seq_len; t++) max_score = fmaxf(max_score, s_scores[t]);
		float sum_exp = 0.0f;
		for (int t = 0; t < seq_len; t++) {
			s_scores[t] = expf(s_scores[t] - max_score);
			sum_exp += s_scores[t];
		}
		for (int t = 0; t < seq_len; t++) s_scores[t] /= sum_exp;
	}
    __syncthreads();

    // Step 3: Weighted sum over Paged V
	for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
		float acc = 0.0f;
		for (int t = 0; t < seq_len; t++) {
			int block_idx = seq_block_table[t / block_size];
			int block_offset = t % block_size;
			if (block_idx < 0 || block_idx >= total_blocks) {
				acc = nanf("");
				break;
			}
			const float* v_ptr = v_blocks + ((block_idx * block_size + block_offset) * num_kv_heads + kv_head_idx) * head_dim;
			acc += s_scores[t] * v_ptr[d];
        }
        out_ptr[d] = acc;
    }
}

// BatchedPagedAttentionCausal consumes compact packed-token metadata. Token
// positions and causal lengths are independent: positions identify the query,
// while causal lengths bound the KV prefix visible to it. Status is per stable
// request row, so one bad row cannot make another row's output look failed.
extern "C" __global__ void BatchedPagedAttentionCausal(
    const float* __restrict__ q,
    const float* __restrict__ k_blocks,
    const float* __restrict__ v_blocks,
    const int* __restrict__ block_tables,
    const int* __restrict__ final_seq_lens,
    const unsigned long long* __restrict__ row_generations,
    const int* __restrict__ token_rows,
    const int* __restrict__ token_positions,
    const int* __restrict__ causal_lens,
    const unsigned long long* __restrict__ token_generations,
    float* __restrict__ out,
    int max_blocks_per_seq,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int num_tokens,
    int metadata_rows,
    int total_blocks,
    int max_seq_len,
    int* __restrict__ row_status
) {
    int token_idx = blockIdx.y;
    int head_idx = blockIdx.x;
    if (token_idx >= num_tokens || head_idx >= num_q_heads) return;

    int row = token_rows[token_idx];
    float* out_ptr = out + (token_idx * num_q_heads + head_idx) * head_dim;
    bool valid_row = row >= 0 && row < metadata_rows;
    int position = valid_row ? token_positions[token_idx] : -1;
    int seq_len = valid_row ? causal_lens[token_idx] : 0;
    bool valid = valid_row && blockDim.x > 0 && (blockDim.x & (blockDim.x - 1)) == 0 &&
        block_size > 0 && max_blocks_per_seq > 0 && total_blocks > 0 &&
        num_kv_heads > 0 && head_dim > 0 && num_q_heads % num_kv_heads == 0 &&
        position >= 0 && position < final_seq_lens[row] &&
        seq_len > 0 && seq_len <= final_seq_lens[row] && seq_len <= max_seq_len &&
		(seq_len + block_size - 1) / block_size <= max_blocks_per_seq &&
        token_generations[token_idx] != 0 && token_generations[token_idx] == row_generations[row];
    if (!valid) {
        if (threadIdx.x == 0 && metadata_rows > 0) atomicExch(row_status + (valid_row ? row : 0), 1);
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) out_ptr[d] = nanf("");
        return;
    }

    int kv_head_idx = head_idx / (num_q_heads / num_kv_heads);
    const int* table = block_tables + row * max_blocks_per_seq;
    const float* q_ptr = q + (token_idx * num_q_heads + head_idx) * head_dim;
    extern __shared__ float smem[];
    float* scores = smem;
    float* reduce = scores + seq_len;

    for (int t = 0; t < seq_len; t++) {
        int block_idx = table[t / block_size];
        int block_offset = t % block_size;
        bool valid_block = block_idx >= 0 && block_idx < total_blocks;
        float dot = 0.0f;
        if (valid_block) {
            const float* k_ptr = k_blocks + ((block_idx * block_size + block_offset) * num_kv_heads + kv_head_idx) * head_dim;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dot += q_ptr[d] * k_ptr[d];
        }
        reduce[threadIdx.x] = dot;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) reduce[threadIdx.x] += reduce[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            if (!valid_block) atomicExch(row_status + row, 1);
            scores[t] = valid_block ? reduce[0] * scale : nanf("");
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float max_score = -3.402823466e+38F;
        for (int t = 0; t < seq_len; t++) max_score = fmaxf(max_score, scores[t]);
        float sum_exp = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            scores[t] = expf(scores[t] - max_score);
            sum_exp += scores[t];
        }
        for (int t = 0; t < seq_len; t++) scores[t] /= sum_exp;
    }
    __syncthreads();

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            int block_idx = table[t / block_size];
            int block_offset = t % block_size;
            if (block_idx < 0 || block_idx >= total_blocks) {
                acc = nanf("");
                break;
            }
            const float* v_ptr = v_blocks + ((block_idx * block_size + block_offset) * num_kv_heads + kv_head_idx) * head_dim;
            acc += scores[t] * v_ptr[d];
        }
        out_ptr[d] = acc;
    }
}

extern "C" __global__ void PagedRoPEStoreKV(
	const float* __restrict__ q,
	const float* __restrict__ k,
	const float* __restrict__ v,
	float* __restrict__ q_rope,
	float* __restrict__ k_blocks,
	float* __restrict__ v_blocks,
	const int* __restrict__ block_tables,
	const int* __restrict__ seq_indices,
	const int* __restrict__ positions,
	int num_tokens,
	int max_blocks_per_seq,
	int block_size,
	int num_q_heads,
	int num_kv_heads,
	int head_dim,
	int num_seqs,
	int total_blocks,
	const float* __restrict__ inv_freq,
	int* __restrict__ status
) {
	int token = blockIdx.y;
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (token >= num_tokens) return;
	int seq = seq_indices[token];
	int pos = positions[token];
	int block_number = pos >= 0 && block_size > 0 ? pos / block_size : -1;
	if (seq < 0 || seq >= num_seqs || pos < 0 || block_size <= 0 || max_blocks_per_seq <= 0 ||
		head_dim <= 0 || (head_dim & 1) != 0 || num_q_heads <= 0 || num_kv_heads <= 0 || inv_freq == nullptr ||
		block_number >= max_blocks_per_seq) {
		if (i == 0) atomicExch(status, 1);
		return;
	}
	int slot = block_tables[seq * max_blocks_per_seq + block_number];
	if (slot < 0 || slot >= total_blocks) {
		if (i == 0) atomicExch(status, 1);
		return;
	}
	int half = head_dim / 2;
	int q_dim = num_q_heads * head_dim;
	if (i < q_dim) {
		int d = i % head_dim;
		int pair_d = d < half ? d + half : d - half;
		int freq_d = d < half ? d : pair_d;
		float sin_val, cos_val;
		sincos_2pi(rope_turns((float)pos, inv_freq[freq_d]), &sin_val, &cos_val);
		float a = q[token * q_dim + i];
		float b = q[token * q_dim + (i - d) + pair_d];
		q_rope[token * q_dim + i] = d < half ? a * cos_val - b * sin_val : b * sin_val + a * cos_val;
	}
	int kv_dim = num_kv_heads * head_dim;
	if (i < kv_dim) {
		int d = i % head_dim;
		int pair_d = d < half ? d + half : d - half;
		int freq_d = d < half ? d : pair_d;
		float sin_val, cos_val;
		sincos_2pi(rope_turns((float)pos, inv_freq[freq_d]), &sin_val, &cos_val);
		float a = k[token * kv_dim + i];
		float b = k[token * kv_dim + (i - d) + pair_d];
		float rotated = d < half ? a * cos_val - b * sin_val : b * sin_val + a * cos_val;
		int dst = ((slot * block_size + pos % block_size) * num_kv_heads * head_dim) + i;
		k_blocks[dst] = rotated;
		v_blocks[dst] = v[token * kv_dim + i];
	}
}

// PackedPagedRoPEStoreKV writes only generation-valid packed tokens into the
// private physical pages already pinned by the batch transaction.
extern "C" __global__ void PackedPagedRoPEStoreKV(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ q_rope,
    float* __restrict__ k_blocks,
    float* __restrict__ v_blocks,
    const int* __restrict__ block_tables,
    const int* __restrict__ final_seq_lens,
    const unsigned long long* __restrict__ row_generations,
    const int* __restrict__ token_rows,
    const int* __restrict__ token_positions,
    const unsigned long long* __restrict__ token_generations,
    int num_tokens,
    int metadata_rows,
    int max_blocks_per_seq,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int total_blocks,
    const float* __restrict__ inv_freq,
    int* __restrict__ row_status
) {
    int token = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;
    int row = token_rows[token];
    bool valid_row = row >= 0 && row < metadata_rows;
    int pos = valid_row ? token_positions[token] : -1;
    int block_number = pos >= 0 && block_size > 0 ? pos / block_size : -1;
    bool valid = valid_row && pos >= 0 && pos < final_seq_lens[row] && block_size > 0 &&
        max_blocks_per_seq > 0 && block_number < max_blocks_per_seq && head_dim > 0 &&
        (head_dim & 1) == 0 && num_q_heads > 0 && num_kv_heads > 0 && inv_freq != nullptr &&
        token_generations[token] != 0 && token_generations[token] == row_generations[row];
    int slot = valid ? block_tables[row * max_blocks_per_seq + block_number] : -1;
    valid = valid && slot >= 0 && slot < total_blocks && row_status[row] == 0;
    if (!valid) {
        if (i == 0 && metadata_rows > 0) atomicExch(row_status + (valid_row ? row : 0), 1);
        int q_dim = num_q_heads * head_dim;
        if (i < q_dim) q_rope[token * q_dim + i] = nanf("");
        return;
    }
    int half = head_dim / 2;
    int q_dim = num_q_heads * head_dim;
    if (i < q_dim) {
        int d = i % head_dim;
        int pair_d = d < half ? d + half : d - half;
        int freq_d = d < half ? d : pair_d;
        float sin_val, cos_val;
        sincos_2pi(rope_turns((float)pos, inv_freq[freq_d]), &sin_val, &cos_val);
        float a = q[token * q_dim + i];
        float b = q[token * q_dim + (i - d) + pair_d];
        q_rope[token * q_dim + i] = d < half ? a * cos_val - b * sin_val : b * sin_val + a * cos_val;
    }
    int kv_dim = num_kv_heads * head_dim;
    if (i < kv_dim) {
        int d = i % head_dim;
        int pair_d = d < half ? d + half : d - half;
        int freq_d = d < half ? d : pair_d;
        float sin_val, cos_val;
        sincos_2pi(rope_turns((float)pos, inv_freq[freq_d]), &sin_val, &cos_val);
        float a = k[token * kv_dim + i];
        float b = k[token * kv_dim + (i - d) + pair_d];
        float rotated = d < half ? a * cos_val - b * sin_val : b * sin_val + a * cos_val;
        int dst = ((slot * block_size + pos % block_size) * num_kv_heads * head_dim) + i;
        k_blocks[dst] = rotated;
        v_blocks[dst] = v[token * kv_dim + i];
    }
}
`

// Compile builds the JIT FlashAttention decode module.
func Compile(major, minor int) (*nvrtc.CompiledModule, error) {
	opts := []nvrtc.Option{
		nvrtc.WithName("flash_attn.cu"),
		nvrtc.WithPhysicalArch(major, minor),
	}
	mod, err := nvrtc.Compile(CausalFlashAttentionTemplate, opts...)
	if err != nil {
		return nil, fmt.Errorf("cudaattn: compile: %w", err)
	}
	return mod, nil
}

// CompilePaged builds the JIT Batched Paged Attention decode module.
func CompilePaged(major, minor int) (*nvrtc.CompiledModule, error) {
	opts := []nvrtc.Option{
		nvrtc.WithName("paged_attn.cu"),
		nvrtc.WithPhysicalArch(major, minor),
	}
	mod, err := nvrtc.Compile(BatchedPagedAttentionTemplate, opts...)
	if err != nil {
		return nil, fmt.Errorf("cudaattn: compile paged: %w", err)
	}
	return mod, nil
}
