// Decode-step kernels for the captured AFMoE decode graph. This source is
// compiled after afmoe_attention.cu in one program and uses its afmoe_bf16
// and afmoe_rope. Every kernel reads the step's token or position from device
// memory, so graph replays need no host parameter changes.
//
// All kernels except AfmoeAttentionScoresAt and AfmoeAttentionOutputAt are
// bit-identical fusions of the scalar kernels they replace: each output
// element is computed by the same arithmetic in the same order, with the
// same 256-thread reduction tree.

// afmoe_decode_tree_sum adds the 256 per-thread partial sums with
// afmoe_head_norm's tree and returns the total to every thread. reduction
// holds 257 floats (indices 0..255 for the tree, 256 for the broadcast total)
// and is free for reuse on return.
__device__ float afmoe_decode_tree_sum(float sum, float* reduction) {
    int t = threadIdx.x;
    reduction[t] = sum;
    __syncthreads();
    if (blockDim.x == 256) {
        if (t < 64)
            reduction[t] = __fadd_rn(__fadd_rn(reduction[t], reduction[t + 128]), __fadd_rn(reduction[t + 64], reduction[t + 192]));
        __syncthreads();
    } else {
        for (int n = blockDim.x / 2; n >= 64; n /= 2) {
            if (t < n)
                reduction[t] = __fadd_rn(reduction[t], reduction[t + n]);
            __syncthreads();
        }
    }
    if (t < 32) {
        if (blockDim.x >= 64)
            sum = __fadd_rn(reduction[t], reduction[t + 32]);
#pragma unroll
        for (int n = 16; n > 0; n >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, n));
        if (t == 0)
            reduction[256] = sum;
    }
    __syncthreads();
    return reduction[256];
}

// afmoe_decode_norm is afmoe_head_norm for one row of n values at in. As
// there, in and out are identical or disjoint.
__device__ void afmoe_decode_norm(
    const float* in, float* out, const float* weight, int n, float eps, float* reduction) {
    float sum = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float v = in[d];
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    float scale = rsqrtf(__fadd_rn(afmoe_decode_tree_sum(sum, reduction) / n, eps));
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float normalized = afmoe_bf16(__fmul_rn(in[d], scale));
        out[d] = afmoe_bf16(__fmul_rn(normalized, weight[d]));
    }
}

// afmoe_decode_norm_rope normalizes one head row of head_dim values in place
// and, if do_rope is true, rotates it at pos. For head_dim <= 256 the
// normalized head passes through shared memory instead of global memory.
__device__ void afmoe_decode_norm_rope(
    float* row, const float* weight, int head_dim, int pos, float eps, float theta, bool do_rope, float* reduction) {
    if (head_dim <= 256 && blockDim.x == 256) {
        int d = threadIdx.x;
        float v = d < head_dim ? row[d] : 0.0f;
        float scale = rsqrtf(__fadd_rn(afmoe_decode_tree_sum(__fmul_rn(v, v), reduction) / head_dim, eps));
        if (d < head_dim) {
            float normalized = afmoe_bf16(__fmul_rn(v, scale));
            v = afmoe_bf16(__fmul_rn(normalized, weight[d]));
            if (!do_rope) row[d] = v;
            else reduction[d] = v;
        }
        if (!do_rope) return;
        __syncthreads();
        int half = head_dim / 2;
        if (d < half) {
            float inv = 1.0f / powf(theta, float(2 * d) / head_dim);
            float angle = __fmul_rn(float(pos), inv);
            float c = afmoe_bf16(cosf(angle));
            float s = afmoe_bf16(sinf(angle));
            float a = reduction[d], b = reduction[d + half];
            row[d] = afmoe_bf16(__fadd_rn(afmoe_bf16(__fmul_rn(a, c)), afmoe_bf16(__fmul_rn(-b, s))));
            row[d + half] = afmoe_bf16(__fadd_rn(afmoe_bf16(__fmul_rn(b, c)), afmoe_bf16(__fmul_rn(a, s))));
        }
        return;
    }
    afmoe_decode_norm(row, row, weight, head_dim, eps, reduction);
    if (!do_rope) return;
    __syncthreads();
    for (int pair = threadIdx.x; pair < head_dim / 2; pair += blockDim.x)
        afmoe_rope(row, 1, head_dim, pos, theta, pair);
}

// AfmoeEmbedNormAt is AfmoeEmbeddingAt into x followed by AfmoeHeadNorm of
// x into out with one head of width hidden. An invalid token leaves x
// unchanged and still normalizes it, as the separate launches do. Launch one
// block of 256 threads.
extern "C" __global__ void AfmoeEmbedNormAt(
    const unsigned short* table, float* x, float* out, const float* weight,
    const int* token_ptr, int vocab, int hidden, float scale, float eps) {
    __shared__ float reduction[257];
    int token = token_ptr[0];
    bool valid = token >= 0 && token < vocab;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float v = x[d];
        if (valid) {
            v = afmoe_bf16(__fmul_rn(__uint_as_float(unsigned(table[(unsigned long long)token * hidden + d]) << 16), scale));
            x[d] = v;
        }
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    float s = rsqrtf(__fadd_rn(afmoe_decode_tree_sum(sum, reduction) / hidden, eps));
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float normalized = afmoe_bf16(__fmul_rn(x[d], s));
        out[d] = afmoe_bf16(__fmul_rn(normalized, weight[d]));
    }
}

// AfmoeAddNorm computes, for one row of n values,
//
//	post = HeadNorm(y, wy); x = Residual(x, post); out = HeadNorm(x, wx)
//
// replacing three launches. y, x and out are pairwise disjoint. Launch one
// block of 256 threads per row: block b computes row b of rows of n values.
extern "C" __global__ void AfmoeAddNorm(
    const float* y, const float* wy, float* x, const float* wx, float* out, int n, float eps) {
    __shared__ float reduction[257];
    unsigned long long row = (unsigned long long)blockIdx.x * n;
    y += row, x += row, out += row;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float v = y[d];
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    float scale = rsqrtf(__fadd_rn(afmoe_decode_tree_sum(sum, reduction) / n, eps));
    sum = 0.0f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float post = afmoe_bf16(__fmul_rn(afmoe_bf16(__fmul_rn(y[d], scale)), wy[d]));
        float v = afmoe_bf16(__fadd_rn(x[d], post));
        x[d] = v;
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    scale = rsqrtf(__fadd_rn(afmoe_decode_tree_sum(sum, reduction) / n, eps));
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float normalized = afmoe_bf16(__fmul_rn(x[d], scale));
        out[d] = afmoe_bf16(__fmul_rn(normalized, wx[d]));
    }
}

// AfmoeQKVGAt is four AfmoeLinear launches with BF16-rounded output, one
// block per output row: q_rows rows of wq into q, kv_rows rows of wk and wv
// into row pos of keys and values (AfmoeLinearAt), and q_rows rows of wg
// into gate. Launch 2*q_rows + 2*kv_rows blocks of 256 threads.
extern "C" __global__ void AfmoeQKVGAt(
    const unsigned short* wq, const unsigned short* wk, const unsigned short* wv, const unsigned short* wg,
    const float* x, float* q, float* keys, float* values, float* gate,
    const int* pos_ptr, int max_pos, int q_rows, int kv_rows, int cols) {
    int row = blockIdx.x;
    const unsigned short* weight;
    float* out;
    if (row < q_rows) {
        weight = wq, out = q;
    } else if ((row -= q_rows) < 2 * kv_rows) {
        int pos = pos_ptr[0];
        if (pos < 0 || pos >= max_pos) return;
        bool v = row >= kv_rows;
        row -= v ? kv_rows : 0;
        weight = v ? wv : wk;
        out = (v ? values : keys) + (unsigned long long)pos * kv_rows;
    } else {
        row -= 2 * kv_rows;
        weight = wg, out = gate;
    }
    __shared__ float partial[256];
    int t = threadIdx.x;
    float sum = 0.0f;
    for (int col = t; col < cols; col += blockDim.x)
        sum = __fadd_rn(sum, __fmul_rn(__uint_as_float(unsigned(weight[(unsigned long long)row * cols + col]) << 16), x[col]));
    partial[t] = sum;
    __syncthreads();
    if (blockDim.x == 256) {
        if (t < 64)
            partial[t] = __fadd_rn(__fadd_rn(partial[t], partial[t + 128]), __fadd_rn(partial[t + 64], partial[t + 192]));
        __syncthreads();
    } else {
        for (int stride = blockDim.x / 2; stride >= 64; stride /= 2) {
            if (t < stride)
                partial[t] = __fadd_rn(partial[t], partial[t + stride]);
            __syncthreads();
        }
    }
    if (t < 32) {
        if (blockDim.x >= 64)
            sum = __fadd_rn(partial[t], partial[t + 32]);
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, stride));
        if (t == 0)
            out[row] = afmoe_bf16(sum);
    }
}

// AfmoeQKNormRoPEAt replaces AfmoeHeadNorm of the heads query heads at q,
// AfmoeHeadNormAt of the kv_heads key heads at row pos of keys and, if rope
// is nonzero, AfmoeRoPEAt of both. Block b < heads handles query head b and
// the rest key head b-heads. An invalid pos skips everything but the query
// norm, as the separate launches do. Launch heads+kv_heads blocks of 256
// threads.
extern "C" __global__ void AfmoeQKNormRoPEAt(
    float* q, float* keys, const float* q_weight, const float* k_weight,
    const int* pos_ptr, int max_pos, int heads, int kv_heads, int head_dim,
    float eps, float theta, int rope) {
    __shared__ float reduction[257];
    int pos = pos_ptr[0];
    bool valid = pos >= 0 && pos < max_pos;
    int b = blockIdx.x;
    float* row;
    const float* weight;
    if (b < heads) {
        row = q + (unsigned long long)b * head_dim, weight = q_weight;
    } else {
        if (!valid) return;
        row = keys + ((unsigned long long)pos * kv_heads + b - heads) * head_dim, weight = k_weight;
    }
    afmoe_decode_norm_rope(row, weight, head_dim, pos, eps, theta, rope && valid, reduction);
}

// AfmoeQKNormRoPETokens is AfmoeQKNormRoPEAt for blockIdx.y token-major rows
// of q (heads heads each) and keys (kv_heads heads each) at positions pos +
// blockIdx.y. It replaces AfmoeHeadNorm of both and, if rope is nonzero,
// AfmoeRoPETokens of both. Launch grid (heads+kv_heads, tokens) of 256
// threads.
extern "C" __global__ void AfmoeQKNormRoPETokens(
    float* q, float* keys, const float* q_weight, const float* k_weight,
    int pos, int heads, int kv_heads, int head_dim, float eps, float theta, int rope) {
    __shared__ float reduction[257];
    int t = blockIdx.y, b = blockIdx.x;
    float* row;
    const float* weight;
    if (b < heads)
        row = q + ((unsigned long long)t * heads + b) * head_dim, weight = q_weight;
    else
        row = keys + ((unsigned long long)t * kv_heads + b - heads) * head_dim, weight = k_weight;
    afmoe_decode_norm_rope(row, weight, head_dim, pos + t, eps, theta, rope != 0, reduction);
}

// afmoe_argmax_better is AfmoeArgmax's order: larger value, then lower index.
// On finite values it selects the lowest index equal to the maximum, so any
// reduction tree gives AfmoeArgmax's index.
__device__ __forceinline__ bool afmoe_argmax_better(float v, int i, float best, int index) {
    return v > best || (v == best && i < index);
}

// afmoe_argmax_block reduces each thread's (best, index, bad) over the block
// with AfmoeArgmax's tree. Thread 0 receives the result.
__device__ void afmoe_argmax_block(float* best, int* index, int* bad, float* values, int* indices, int* invalid) {
    int t = threadIdx.x;
    values[t] = *best;
    indices[t] = *index;
    invalid[t] = *bad;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride /= 2) {
        if (t < stride) {
            int other = t + stride;
            if (afmoe_argmax_better(values[other], indices[other], values[t], indices[t])) {
                values[t] = values[other];
                indices[t] = indices[other];
            }
            invalid[t] |= invalid[other];
        }
        __syncthreads();
    }
    if (t < 32) {
        float v = values[t];
        int idx = indices[t];
        int inv = invalid[t];
#pragma unroll
        for (int stride = 16; stride > 0; stride /= 2) {
            float ov = __shfl_down_sync(0xffffffffu, v, stride);
            int oidx = __shfl_down_sync(0xffffffffu, idx, stride);
            int oinv = __shfl_down_sync(0xffffffffu, inv, stride);
            if (afmoe_argmax_better(ov, oidx, v, idx)) {
                v = ov;
                idx = oidx;
            }
            inv |= oinv;
        }
        if (t == 0) {
            *best = v;
            *index = idx;
            *bad = inv;
        }
    }
}

// AfmoeArgmaxBlocks is AfmoeArgmax spread over gridDim.x blocks of 256
// threads. Each block writes its (value bits, index, nonfinite) triple to
// partial[3*blockIdx.x:]; the last block to finish, found by atomicInc on
// *counter, reduces the triples and writes token[0]. atomicInc wraps
// *counter back to zero, so a zeroed counter stays valid across launches
// and graph replays. Launches sharing partial and counter must not overlap.
extern "C" __global__ void AfmoeArgmaxBlocks(
    const float* logits, int width, int* partial, unsigned* counter, int* token) {
    __shared__ float values[256];
    __shared__ int indices[256];
    __shared__ int invalid[256];
    __shared__ bool last;
    float best = -__int_as_float(0x7f800000);
    int index = width;
    int bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        bad |= !isfinite(v);
        if (afmoe_argmax_better(v, i, best, index)) {
            best = v;
            index = i;
        }
    }
    afmoe_argmax_block(&best, &index, &bad, values, indices, invalid);
    if (threadIdx.x == 0) {
        partial[3 * blockIdx.x] = __float_as_int(best);
        partial[3 * blockIdx.x + 1] = index;
        partial[3 * blockIdx.x + 2] = bad;
        __threadfence();
        last = atomicInc(counter, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    best = -__int_as_float(0x7f800000);
    index = width;
    bad = 0;
    for (int b = threadIdx.x; b < gridDim.x; b += blockDim.x) {
        float v = __int_as_float(__ldcg(partial + 3 * b));
        int i = __ldcg(partial + 3 * b + 1);
        bad |= __ldcg(partial + 3 * b + 2);
        if (afmoe_argmax_better(v, i, best, index)) {
            best = v;
            index = i;
        }
    }
    afmoe_argmax_block(&best, &index, &bad, values, indices, invalid);
    if (threadIdx.x == 0) token[0] = bad ? -1 : index;
}

// AFMOE_DECODE_GROUP is the most query heads per KV head the split
// attention kernels support, and AFMOE_DECODE_DIM the largest head_dim.
#define AFMOE_DECODE_GROUP 8
#define AFMOE_DECODE_DIM 128

// AfmoeAttentionScoresAt is the first half of a split replacement for
// AfmoeAttentionDecodeAt. Block (g, y) handles KV head g and its query heads;
// each warp computes, for keys t = warp, warp+W, ... of the window (W warps
// in the grid), the scaled scores of all of that group's query heads, as
//
//	scores[h*score_stride + t] = bf16(bf16(q_h . k_t) * scale)
//
// One lane holds four dimensions, so the dot product is a warp tree sum
// rather than AfmoeAttentionDecodeAt's sequential one. Requires head_dim a
// multiple of 4 and at most 128, at most 8 query heads per KV head, 16-byte
// aligned q and keys, and blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256) AfmoeAttentionScoresAt(
    const float* q, const float* keys, float* scores, const int* pos_ptr, int max_pos,
    int heads, int kv_heads, int head_dim, int window, int score_stride) {
    int pos = pos_ptr[0];
    if (pos < 0 || pos >= max_pos) return;
    int start = window > 0 && pos >= window ? pos - window + 1 : 0;
    int count = pos - start + 1;
    int group = heads / kv_heads, kvh = blockIdx.x, stride = kv_heads * head_dim;
    int lane = threadIdx.x & 31, warps = blockDim.x / 32;
    int d = 4 * lane;
    bool active = d < head_dim;
    float4 query[AFMOE_DECODE_GROUP];
#pragma unroll
    for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
        query[g] = make_float4(0, 0, 0, 0);
        if (g < group && active)
            query[g] = *(const float4*)(q + (kvh * group + g) * head_dim + d);
    }
    float scale = 1.0f / sqrtf(float(head_dim));
    for (int t = blockIdx.y * warps + threadIdx.x / 32; t < count; t += gridDim.y * warps) {
        float4 k = make_float4(0, 0, 0, 0);
        if (active)
            k = *(const float4*)(keys + (unsigned long long)(start + t) * stride + kvh * head_dim + d);
        float dot[AFMOE_DECODE_GROUP];
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
            dot[g] = fmaf(query[g].w, k.w, fmaf(query[g].z, k.z, fmaf(query[g].y, k.y, query[g].x * k.x)));
#pragma unroll
        for (int off = 16; off; off /= 2) {
#pragma unroll
            for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
                dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], off);
        }
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
            if (lane == g && g < group)
                scores[(kvh * group + g) * score_stride + t] = afmoe_bf16(__fmul_rn(afmoe_bf16(dot[g]), scale));
    }
}


// AfmoeAttentionOutputAt is the second half. Block (g, y) of a grid of
// kv_heads x head_dim/8 blocks computes dimensions [8y, 8y+8) of KV head
// g's query heads. Each block first computes, per query head, the maximum
// score M and S = sum expf(score - M) over the window, then, with 128
// threads per dimension quad striding over the window,
//
//	out = bf16(sum_t bf16(expf(score_t - M) / S) * v_t)
//
// and, if gate is nonnull, applies AfmoeAttentionGate to it.
//
// This keeps AfmoeAttentionDecodeAt's softmax: the same maximum, the same
// expf of max-subtracted scores and the same BF16 probabilities divided by
// one normalizer. It changes only the order of the f32 sums S and the
// probability-weighted values (strided partial sums, then trees). Because
// probabilities and values are BF16, each product is exact in f32.
// Requires head_dim a multiple of 8 and the rest as AfmoeAttentionScoresAt.
extern "C" __global__ void __launch_bounds__(256) AfmoeAttentionOutputAt(
    const float* scores, const float* values, float* out, const float* gate,
    const int* pos_ptr, int max_pos, int heads, int kv_heads, int head_dim, int window, int score_stride) {
    __shared__ float max_score[AFMOE_DECODE_GROUP], total[AFMOE_DECODE_GROUP];
    __shared__ float sums[8][AFMOE_DECODE_GROUP * 8];
    int pos = pos_ptr[0];
    if (pos < 0 || pos >= max_pos) return;
    int start = window > 0 && pos >= window ? pos - window + 1 : 0;
    int count = pos - start + 1;
    int group = heads / kv_heads, kvh = blockIdx.x, stride = kv_heads * head_dim;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const float* head_scores = scores + (unsigned long long)kvh * group * score_stride;
    if (warp < group) {
        const float* row = head_scores + (unsigned long long)warp * score_stride;
        float m = -__int_as_float(0x7f800000);
        for (int t = lane; t < count; t += 32)
            m = fmaxf(m, row[t]);
        for (int off = 16; off; off /= 2)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        float s = 0.0f;
        for (int t = lane; t < count; t += 32)
            s += expf(row[t] - m);
        for (int off = 16; off; off /= 2)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) {
            max_score[warp] = m;
            total[warp] = s;
        }
    }
    __syncthreads();

    // Thread pairs share a key: the even thread reads dimensions d0..d0+3,
    // the odd one d0+4..d0+7.
    int quad = threadIdx.x & 1, lanes = blockDim.x / 2;
    int d0 = 8 * blockIdx.y;
    const float* v_base = values + kvh * head_dim + d0 + 4 * quad;
    float acc[AFMOE_DECODE_GROUP][4];
#pragma unroll
    for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    for (int t = threadIdx.x / 2; t < count; t += lanes) {
        float4 v = *(const float4*)(v_base + (unsigned long long)(start + t) * stride);
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
            if (g < group) {
                float p = afmoe_bf16(expf(head_scores[(unsigned long long)g * score_stride + t] - max_score[g]) / total[g]);
                acc[g][0] = fmaf(p, v.x, acc[g][0]);
                acc[g][1] = fmaf(p, v.y, acc[g][1]);
                acc[g][2] = fmaf(p, v.z, acc[g][2]);
                acc[g][3] = fmaf(p, v.w, acc[g][3]);
            }
        }
    }
    // Sum the warp's 16 key lanes of each quad, then the 8 warps.
#pragma unroll
    for (int off = 2; off < 32; off *= 2) {
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[g][c] += __shfl_xor_sync(0xffffffffu, acc[g][c], off);
        }
    }
    if (lane < 2) {
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                sums[warp][g * 8 + 4 * lane + c] = acc[g][c];
        }
    }
    __syncthreads();
    if (threadIdx.x < group * 8) {
        float s = sums[0][threadIdx.x];
        for (int w = 1; w < 8; ++w)
            s += sums[w][threadIdx.x];
        int i = (kvh * group + threadIdx.x / 8) * head_dim + d0 + threadIdx.x % 8;
        float o = afmoe_bf16(s);
        if (gate) {
            float sigmoid = afmoe_bf16(1.0f / (1.0f + expf(-gate[i])));
            o = afmoe_bf16(__fmul_rn(o, sigmoid));
        }
        out[i] = o;
    }
}

// AfmoePagedQKNormRoPEAppend normalizes query heads in q (B * heads * head_dim)
// and appends k_new and v_new (B * kv_heads * head_dim) into physical page blocks
// keys and values (num_blocks * block_size * kv_heads * head_dim) at position
// pos = seq_lens[seq] - 1 via block_table[seq * block_table_stride + pos / block_size],
// normalizing the written key head and, if rope is nonzero, rotating both Q and K at pos.
// Launch grid (heads + kv_heads, B, 1) of 256 threads.
extern "C" __global__ void AfmoePagedQKNormRoPEAppend(
    float* q, const float* k_new, const float* v_new, float* keys, float* values,
    const float* q_weight, const float* k_weight, const int* block_table, const int* seq_lens,
    int block_table_stride, int block_size, int num_blocks, int heads, int kv_heads, int head_dim,
    float eps, float theta, int rope) {
    __shared__ float reduction[257];
    int seq = blockIdx.y;
    int pos = seq_lens[seq] - 1;
    int max_pos = num_blocks * block_size;
    bool valid = pos >= 0 && pos < max_pos && block_size > 0;
    int b = blockIdx.x;
    if (b < heads) {
        float* row = q + ((unsigned long long)seq * heads + b) * head_dim;
        afmoe_decode_norm_rope(row, q_weight, head_dim, pos, eps, theta, rope != 0 && valid, reduction);
        return;
    }
    if (!valid) return;
    int logical_blk = pos / block_size;
    if (logical_blk < 0 || logical_blk >= block_table_stride) return;
    int phys_blk = block_table[(unsigned long long)seq * block_table_stride + logical_blk];
    if (phys_blk < 0 || phys_blk >= num_blocks) return;
    int phys_pos = phys_blk * block_size + (pos % block_size);
    int kvh = b - heads;
    unsigned long long src_off = ((unsigned long long)seq * kv_heads + kvh) * head_dim;
    unsigned long long dst_off = ((unsigned long long)phys_pos * kv_heads + kvh) * head_dim;
    float* k_row = keys + dst_off;
    float* v_row = values + dst_off;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_row[d] = k_new[src_off + d];
        v_row[d] = v_new[src_off + d];
    }
    __syncthreads();
    afmoe_decode_norm_rope(k_row, k_weight, head_dim, pos, eps, theta, rope != 0, reduction);
}

// AfmoePagedAttentionScoresAt computes split decode attention scores for a batch
// of B sequences (seq = blockIdx.z) reading keys from physical pages via block_table.
// Launch grid (kv_heads, splits, B) of 256 threads.
extern "C" __global__ void __launch_bounds__(256) AfmoePagedAttentionScoresAt(
    const float* q, const float* keys, float* scores, const int* block_table, const int* seq_lens,
    int block_table_stride, int block_size, int num_blocks, int heads, int kv_heads, int head_dim,
    int window, int score_stride) {
    int seq = blockIdx.z;
    int pos = seq_lens[seq] - 1;
    int max_pos = num_blocks * block_size;
    if (pos < 0 || pos >= max_pos || block_size <= 0) return;
    int start = window > 0 && pos >= window ? pos - window + 1 : 0;
    int count = pos - start + 1;
    int group = heads / kv_heads, kvh = blockIdx.x, stride = kv_heads * head_dim;
    int lane = threadIdx.x & 31, warps = blockDim.x / 32;
    int d = 4 * lane;
    bool active = d < head_dim;
    const float* q_seq = q + (unsigned long long)seq * heads * head_dim;
    float* scores_seq = scores + (unsigned long long)seq * heads * score_stride;
    const int* bt_seq = block_table + (unsigned long long)seq * block_table_stride;
    float4 query[AFMOE_DECODE_GROUP];
#pragma unroll
    for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
        query[g] = make_float4(0, 0, 0, 0);
        if (g < group && active)
            query[g] = *(const float4*)(q_seq + (kvh * group + g) * head_dim + d);
    }
    float scale = 1.0f / sqrtf(float(head_dim));
    for (int t = blockIdx.y * warps + threadIdx.x / 32; t < count; t += gridDim.y * warps) {
        int key_pos = start + t;
        int logical_blk = key_pos / block_size;
        int phys_blk = (logical_blk >= 0 && logical_blk < block_table_stride) ? bt_seq[logical_blk] : -1;
        float4 k = make_float4(0, 0, 0, 0);
        if (active && phys_blk >= 0 && phys_blk < num_blocks) {
            int phys_pos = phys_blk * block_size + (key_pos % block_size);
            k = *(const float4*)(keys + (unsigned long long)phys_pos * stride + kvh * head_dim + d);
        }
        float dot[AFMOE_DECODE_GROUP];
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
            dot[g] = fmaf(query[g].w, k.w, fmaf(query[g].z, k.z, fmaf(query[g].y, k.y, query[g].x * k.x)));
#pragma unroll
        for (int off = 16; off; off /= 2) {
#pragma unroll
            for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
                dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], off);
        }
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
            if (lane == g && g < group)
                scores_seq[(kvh * group + g) * score_stride + t] = afmoe_bf16(__fmul_rn(afmoe_bf16(dot[g]), scale));
    }
}

// AfmoePagedAttentionOutputAt computes split decode softmax + V reduction + gate
// for a batch of B sequences (seq = blockIdx.z) reading values from physical pages
// via block_table. Launch grid (kv_heads, head_dim/8, B) of 256 threads.
extern "C" __global__ void __launch_bounds__(256) AfmoePagedAttentionOutputAt(
    const float* scores, const float* values, float* out, const float* gate,
    const int* block_table, const int* seq_lens, int block_table_stride, int block_size, int num_blocks,
    int heads, int kv_heads, int head_dim, int window, int score_stride) {
    __shared__ float max_score[AFMOE_DECODE_GROUP], total[AFMOE_DECODE_GROUP];
    __shared__ float sums[8][AFMOE_DECODE_GROUP * 8];
    int seq = blockIdx.z;
    int pos = seq_lens[seq] - 1;
    int max_pos = num_blocks * block_size;
    if (pos < 0 || pos >= max_pos || block_size <= 0) return;
    int start = window > 0 && pos >= window ? pos - window + 1 : 0;
    int count = pos - start + 1;
    int group = heads / kv_heads, kvh = blockIdx.x, stride = kv_heads * head_dim;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const float* scores_seq = scores + (unsigned long long)seq * heads * score_stride;
    float* out_seq = out + (unsigned long long)seq * heads * head_dim;
    const float* gate_seq = gate ? gate + (unsigned long long)seq * heads * head_dim : 0;
    const int* bt_seq = block_table + (unsigned long long)seq * block_table_stride;
    const float* head_scores = scores_seq + (unsigned long long)kvh * group * score_stride;
    if (warp < group) {
        const float* row = head_scores + (unsigned long long)warp * score_stride;
        float m = -__int_as_float(0x7f800000);
        for (int t = lane; t < count; t += 32)
            m = fmaxf(m, row[t]);
        for (int off = 16; off; off /= 2)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        float s = 0.0f;
        for (int t = lane; t < count; t += 32)
            s += expf(row[t] - m);
        for (int off = 16; off; off /= 2)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) {
            max_score[warp] = m;
            total[warp] = s;
        }
    }
    __syncthreads();

    int quad = threadIdx.x & 1, lanes = blockDim.x / 2;
    int d0 = 8 * blockIdx.y;
    const float* v_base = values + kvh * head_dim + d0 + 4 * quad;
    float acc[AFMOE_DECODE_GROUP][4];
#pragma unroll
    for (int g = 0; g < AFMOE_DECODE_GROUP; ++g)
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    for (int t = threadIdx.x / 2; t < count; t += lanes) {
        int key_pos = start + t;
        int logical_blk = key_pos / block_size;
        int phys_blk = (logical_blk >= 0 && logical_blk < block_table_stride) ? bt_seq[logical_blk] : -1;
        float4 v = make_float4(0, 0, 0, 0);
        if (phys_blk >= 0 && phys_blk < num_blocks) {
            int phys_pos = phys_blk * block_size + (key_pos % block_size);
            v = *(const float4*)(v_base + (unsigned long long)phys_pos * stride);
        }
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
            if (g < group) {
                float p = afmoe_bf16(expf(head_scores[(unsigned long long)g * score_stride + t] - max_score[g]) / total[g]);
                acc[g][0] = fmaf(p, v.x, acc[g][0]);
                acc[g][1] = fmaf(p, v.y, acc[g][1]);
                acc[g][2] = fmaf(p, v.z, acc[g][2]);
                acc[g][3] = fmaf(p, v.w, acc[g][3]);
            }
        }
    }
#pragma unroll
    for (int off = 2; off < 32; off *= 2) {
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[g][c] += __shfl_xor_sync(0xffffffffu, acc[g][c], off);
        }
    }
    if (lane < 2) {
#pragma unroll
        for (int g = 0; g < AFMOE_DECODE_GROUP; ++g) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                sums[warp][g * 8 + 4 * lane + c] = acc[g][c];
        }
    }
    __syncthreads();
    if (threadIdx.x < group * 8) {
        float s = sums[0][threadIdx.x];
        for (int w = 1; w < 8; ++w)
            s += sums[w][threadIdx.x];
        int i = (kvh * group + threadIdx.x / 8) * head_dim + d0 + threadIdx.x % 8;
        float o = afmoe_bf16(s);
        if (gate_seq) {
            float sigmoid = afmoe_bf16(1.0f / (1.0f + expf(-gate_seq[i])));
            o = afmoe_bf16(__fmul_rn(o, sigmoid));
        }
        out_seq[i] = o;
    }
}

// AfmoeBatchedArgmaxBlocks is AfmoeArgmaxBlocks for B sequences (seq = blockIdx.y).
// Launch grid (gridDim.x, B, 1) of 256 threads.
extern "C" __global__ void AfmoeBatchedArgmaxBlocks(
    const float* logits, int width, int* partial, unsigned* counter, int* tokens) {
    __shared__ float values[256];
    __shared__ int indices[256];
    __shared__ int invalid[256];
    __shared__ bool last;
    int seq = blockIdx.y;
    logits += (unsigned long long)seq * width;
    partial += (unsigned long long)seq * 3 * gridDim.x;
    counter += seq;
    tokens += seq;
    float best = -__int_as_float(0x7f800000);
    int index = width;
    int bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        bad |= !isfinite(v);
        if (afmoe_argmax_better(v, i, best, index)) {
            best = v;
            index = i;
        }
    }
    afmoe_argmax_block(&best, &index, &bad, values, indices, invalid);
    if (threadIdx.x == 0) {
        partial[3 * blockIdx.x] = __float_as_int(best);
        partial[3 * blockIdx.x + 1] = index;
        partial[3 * blockIdx.x + 2] = bad;
        __threadfence();
        last = atomicInc(counter, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    best = -__int_as_float(0x7f800000);
    index = width;
    bad = 0;
    for (int b = threadIdx.x; b < gridDim.x; b += blockDim.x) {
        float v = __int_as_float(__ldcg(partial + 3 * b));
        int i = __ldcg(partial + 3 * b + 1);
        bad |= __ldcg(partial + 3 * b + 2);
        if (afmoe_argmax_better(v, i, best, index)) {
            best = v;
            index = i;
        }
    }
    afmoe_argmax_block(&best, &index, &bad, values, indices, invalid);
    if (threadIdx.x == 0) tokens[0] = bad ? -1 : index;
}
