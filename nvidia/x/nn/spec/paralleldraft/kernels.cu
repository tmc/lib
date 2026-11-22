// SPDX-License-Identifier: Apache-2.0
//
// Parallel-drafter kernels. Each kernel's comment gives its launch shape.
// Kernels marked "exact" round every product and sum separately
// (__fmul_rn, __fadd_rn) in the order of the Go reference, so their output
// is bit-identical to it. The others reduce in a different order and match
// the reference within a tolerance.

#define PD_NEG_INF __int_as_float(0xff800000)

// pd_capture copies rows of target features, rows×width, into slot of a
// journal laid out [row][layers][width], starting at journal row start.
// Grid (ceil(width/256), rows), block 256. Exact.
extern "C" __global__ void pd_capture(const float *src, float *journal,
                                      unsigned int rows, unsigned int width,
                                      unsigned int layers, unsigned int slot,
                                      unsigned int start) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = blockIdx.y;
    if (c >= width || r >= rows) return;
    unsigned long long dst = ((unsigned long long)(start + r) * layers + slot) * width + c;
    journal[dst] = src[(unsigned long long)r * width + c];
}

// pd_mofa fuses features [rows][layers][width] with layer weights into
// out [rows][width], summing layers in order. Grid (ceil(width/256), rows),
// block 256. Exact.
extern "C" __global__ void pd_mofa(const float *features, const float *weights,
                                   float *out, unsigned int rows,
                                   unsigned int layers, unsigned int width) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = blockIdx.y;
    if (c >= width || r >= rows) return;
    const float *f = features + (unsigned long long)r * layers * width + c;
    float acc = 0.0f;
    for (unsigned int l = 0; l < layers; l++) {
        acc = __fadd_rn(acc, __fmul_rn(weights[l], f[(unsigned long long)l * width]));
    }
    out[(unsigned long long)r * width + c] = acc;
}

// pd_conv2 is the two-tap causal depthwise convolution over blocks of block
// rows. base is [2][width]; dyn is null or holds, every dyn_stride values,
// one row's [2][width/group] corrections. Grid (ceil(width/256), rows),
// block 256. Exact.
extern "C" __global__ void pd_conv2(const float *x, const float *base,
                                    const float *dyn, float *out,
                                    unsigned int rows, unsigned int width,
                                    unsigned int block, unsigned int group,
                                    unsigned int dyn_stride) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (c >= width || t >= rows) return;
    float k0 = base[c], k1 = base[width + c];
    if (dyn != 0) {
        unsigned int groups = width / group;
        const float *d = dyn + (unsigned long long)t * dyn_stride;
        k0 = __fadd_rn(k0, d[c / group]);
        k1 = __fadd_rn(k1, d[groups + c / group]);
    }
    float v = __fmul_rn(x[(unsigned long long)t * width + c], k0);
    if (t % block != 0) {
        v = __fadd_rn(v, __fmul_rn(x[(unsigned long long)(t - 1) * width + c], k1));
    }
    out[(unsigned long long)t * width + c] = v;
}

__device__ __forceinline__ float pd_block_sum(float v, float *scratch) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    unsigned int warps = (blockDim.x + 31) / 32;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = threadIdx.x < warps ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    v = scratch[0];
    __syncthreads();
    return v;
}

// pd_attend is block attention for a parallel drafter. Query i of a block of
// block rows sees every context key (prefix then memory, ctx keys) and the
// block keys its mode admits: 0 prefix-only (key 0), 1 causal (keys 0..i),
// 2 bidirectional. q is [block][heads][dim]; ck, cv are [ctx][kv][dim];
// bk, bv are [block][kv][dim]; out is [block][heads][dim].
// Grid (heads, block), block dim threads (a multiple of 32, at most 1024),
// dynamic shared memory 4·(ctx+block+32) bytes.
extern "C" __global__ void pd_attend(const float *q, const float *ck,
                                     const float *cv, const float *bk,
                                     const float *bv, float *out,
                                     unsigned int ctx, unsigned int block,
                                     unsigned int heads, unsigned int kv,
                                     unsigned int dim, unsigned int mode) {
    extern __shared__ float shared[];
    float *scratch = shared;
    float *scores = shared + 32;
    unsigned int head = blockIdx.x, i = blockIdx.y, d = threadIdx.x;
    unsigned int g = head / (heads / kv);
    float qd = q[((unsigned long long)i * heads + head) * dim + d];
    float scale = rsqrtf((float)dim);
    unsigned int keys = ctx + block;
    float peak = PD_NEG_INF;
    for (unsigned int j = 0; j < keys; j++) {
        bool visible = true;
        const float *k;
        if (j < ctx) {
            k = ck + ((unsigned long long)j * kv + g) * dim;
        } else {
            unsigned int b = j - ctx;
            visible = mode == 0 ? b == 0 : mode == 1 ? b <= i : true;
            k = bk + ((unsigned long long)b * kv + g) * dim;
        }
        float s = PD_NEG_INF;
        if (visible) s = pd_block_sum(qd * k[d], scratch) * scale;
        if (d == 0) scores[j] = s;
        peak = fmaxf(peak, s);
    }
    __syncthreads();
    float sum = 0.0f, acc = 0.0f;
    for (unsigned int j = 0; j < keys; j++) {
        float s = scores[j];
        if (s == PD_NEG_INF) continue;
        float p = __expf(s - peak);
        const float *v = j < ctx ? cv + ((unsigned long long)j * kv + g) * dim
                                 : bv + ((unsigned long long)(j - ctx) * kv + g) * dim;
        sum += p;
        acc += p * v[d];
    }
    out[((unsigned long long)i * heads + head) * dim + d] = acc / sum;
}

// pd_matvec computes out = m·x for m [rows][cols] row-major.
// Grid rows, block 256.
extern "C" __global__ void pd_matvec(const float *m, const float *x, float *out,
                                     unsigned int cols) {
    __shared__ float scratch[32];
    unsigned int r = blockIdx.x;
    const float *row = m + (unsigned long long)r * cols;
    float s = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) s += row[c] * x[c];
    s = pd_block_sum(s, scratch);
    if (threadIdx.x == 0) out[r] = s;
}

// pd_rmsnorm writes x·w/sqrt(mean(x²)+eps) for one row of n values.
// Grid 1, block 1024.
extern "C" __global__ void pd_rmsnorm(const float *x, const float *w, float *out,
                                      unsigned int n, float eps) {
    __shared__ float scratch[32];
    float s = 0.0f;
    for (unsigned int c = threadIdx.x; c < n; c += blockDim.x) s += x[c] * x[c];
    s = pd_block_sum(s, scratch);
    float scale = rsqrtf(s / (float)n + eps);
    for (unsigned int c = threadIdx.x; c < n; c += blockDim.x) out[c] = x[c] * scale * w[c];
}

// pd_markov_bias writes values[v] = logits[v] + W2[v]·W1[prev] for one draft
// row, prev = row == 0 ? anchor : proposal[row-1]. W1, W2 are [vocab][rank].
// Grid ceil(vocab/8), block 256 (one warp per token).
extern "C" __global__ void pd_markov_bias(const float *w1, const float *w2,
                                          const float *logits, const int *proposal,
                                          float *values, unsigned int vocab,
                                          unsigned int rank, unsigned int row,
                                          unsigned int anchor) {
    unsigned int v = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (v >= vocab) return;
    unsigned int prev = row == 0 ? anchor : (unsigned int)proposal[row - 1];
    const float *state = w1 + (unsigned long long)prev * rank;
    const float *w = w2 + (unsigned long long)v * rank;
    float s = 0.0f;
    for (unsigned int k = lane; k < rank; k += 32) s += w[k] * state[k];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) values[v] = logits[v] + s;
}

// pd_markov_confidence writes probability[row] = σ(c·[hidden, W1[prev]]),
// prev as in pd_markov_bias. Grid 1, block 256.
extern "C" __global__ void pd_markov_confidence(const float *w1, const float *confidence,
                                                const float *hidden, const int *proposal,
                                                float *probability, unsigned int width,
                                                unsigned int rank, unsigned int row,
                                                unsigned int anchor) {
    __shared__ float scratch[32];
    unsigned int prev = row == 0 ? anchor : (unsigned int)proposal[row - 1];
    const float *state = w1 + (unsigned long long)prev * rank;
    float s = 0.0f;
    for (unsigned int k = threadIdx.x; k < width + rank; k += blockDim.x) {
        s += confidence[k] * (k < width ? hidden[k] : state[k - width]);
    }
    s = pd_block_sum(s, scratch);
    if (threadIdx.x == 0) probability[row] = 1.0f / (1.0f + expf(-s));
}

// pd_argmax writes the index of the largest of n values to out[slot],
// lowest index on ties, -1 if all are NaN. Grid 1, block 1024.
extern "C" __global__ void pd_argmax(const float *values, int *out,
                                     unsigned int n, unsigned int slot) {
    __shared__ float best[32];
    __shared__ int index[32];
    float b = PD_NEG_INF;
    int bi = -1;
    for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = values[i];
        if (v != v) continue;
        if (bi < 0 || v > b) { b = v; bi = (int)i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, b, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (oi >= 0 && (bi < 0 || ov > b || (ov == b && oi < bi))) { b = ov; bi = oi; }
    }
    unsigned int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { best[warp] = b; index[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        unsigned int warps = (blockDim.x + 31) / 32;
        b = lane < warps ? best[lane] : PD_NEG_INF;
        bi = lane < warps ? index[lane] : -1;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (bi < 0 || ov > b || (ov == b && oi < bi))) { b = ov; bi = oi; }
        }
        if (lane == 0) out[slot] = bi;
    }
}

// pd_confidence_prefix writes to length the number of leading rows whose
// probability is at least threshold (all rows when threshold is 0).
// Grid 1, block 1.
extern "C" __global__ void pd_confidence_prefix(const float *probability,
                                                unsigned int *length,
                                                unsigned int rows, float threshold) {
    unsigned int n = rows;
    for (unsigned int r = 0; r < rows; r++) {
        if (probability[r] < threshold) { n = r; break; }
    }
    *length = n;
}

// pd_folded_latent writes DNeo's head latent for position p after token prev,
// prev = p == 0 ? anchor : proposal[p-1]:
// latent = a·E[prev] + b·L·(C[prev] ⊙ proj). C is [vocab][rank], E [vocab][folded],
// L [folded][rank]. Grid 1, block 256, dynamic shared memory 4·rank bytes.
extern "C" __global__ void pd_folded_latent(const float *proj, const float *codebook,
                                            const float *embed, const float *latent_proj,
                                            const float *dspark_scale, const float *df2_scale,
                                            const int *proposal, float *latent,
                                            unsigned int rank, unsigned int folded,
                                            unsigned int p, unsigned int anchor) {
    extern __shared__ float inter[];
    unsigned int prev = p == 0 ? anchor : (unsigned int)proposal[p - 1];
    const float *code = codebook + (unsigned long long)prev * rank;
    for (unsigned int k = threadIdx.x; k < rank; k += blockDim.x) inter[k] = code[k] * proj[k];
    __syncthreads();
    float a = dspark_scale[p], b = df2_scale[p];
    const float *e = embed + (unsigned long long)prev * folded;
    for (unsigned int f = threadIdx.x; f < folded; f += blockDim.x) {
        const float *row = latent_proj + (unsigned long long)f * rank;
        float s = 0.0f;
        for (unsigned int k = 0; k < rank; k++) s += row[k] * inter[k];
        latent[f] = a * e[f] + b * s;
    }
}

// pd_folded_logits writes logits[v] = (a+b)·base[v] + O[v]·latent for
// position p. O is [vocab][folded]. Grid ceil(vocab/8), block 256.
extern "C" __global__ void pd_folded_logits(const float *base, const float *latent,
                                            const float *out_proj, const float *dspark_scale,
                                            const float *df2_scale, float *logits,
                                            unsigned int vocab, unsigned int folded,
                                            unsigned int p) {
    unsigned int v = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (v >= vocab) return;
    const float *w = out_proj + (unsigned long long)v * folded;
    float s = 0.0f;
    for (unsigned int k = lane; k < folded; k += 32) s += w[k] * latent[k];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) logits[v] = s + (dspark_scale[p] + df2_scale[p]) * base[v];
}

// pd_accept_greedy compares gamma draft tokens with the target's gamma+1
// greedy predictions and writes result[0] = accepted count and
// result[1] = the bonus token (the target's prediction after the accepted
// run). Grid 1, block 1. Exact.
extern "C" __global__ void pd_accept_greedy(const int *target, const int *draft,
                                            unsigned int gamma, int *result) {
    unsigned int n = 0;
    while (n < gamma && draft[n] == target[n]) n++;
    result[0] = (int)n;
    result[1] = target[n];
}

// Backbone kernels: bfloat16 weights, float32 activations and sums.

__device__ __forceinline__ float pd_bf16(unsigned short b) {
    return __uint_as_float((unsigned int)b << 16);
}

#define PD_MAXR 16

// pd_gemm_bf16 computes y[r][o] = Σ_i w[o][i]·x[r][i] for rows ≤ 16 rows of x
// [rows][in] float32 and w [out][in] bfloat16; in is a multiple of 8 and w,
// x 16-byte aligned. Each weight is read once. Grid ceil(out/8), block 256
// (one warp per output).
extern "C" __global__ void pd_gemm_bf16(const unsigned short *w, const float *x, float *y,
                                        unsigned int rows, unsigned int in, unsigned int out) {
    unsigned int o = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (o >= out) return;
    float acc[PD_MAXR];
#pragma unroll
    for (int r = 0; r < PD_MAXR; r++) acc[r] = 0.0f;
    const unsigned short *wr = w + (unsigned long long)o * in;
    for (unsigned int i = lane * 8; i < in; i += 256) {
        uint4 p = *(const uint4 *)(wr + i);
        float wv[8] = {
            __uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u),
            __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u),
            __uint_as_float(p.z << 16), __uint_as_float(p.z & 0xffff0000u),
            __uint_as_float(p.w << 16), __uint_as_float(p.w & 0xffff0000u)};
#pragma unroll
        for (int r = 0; r < PD_MAXR; r++) {
            if (r >= rows) break;
            const float4 *xr = (const float4 *)(x + (unsigned long long)r * in + i);
            float4 a = xr[0], b = xr[1];
            acc[r] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w +
                      wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
        }
    }
#pragma unroll
    for (int r = 0; r < PD_MAXR; r++) {
        if (r >= rows) break;
        float v = acc[r];
        for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
        if (lane == 0) y[(unsigned long long)r * out + o] = v;
    }
}

// pd_rmsnorm_rows normalizes rows of n values: out = x·w/sqrt(mean(x²)+eps).
// out may equal x. Grid rows, block 256.
extern "C" __global__ void pd_rmsnorm_rows(const float *x, const float *w, float *out,
                                           unsigned int n, float eps) {
    __shared__ float scratch[32];
    const float *xr = x + (unsigned long long)blockIdx.x * n;
    float *orow = out + (unsigned long long)blockIdx.x * n;
    float s = 0.0f;
    for (unsigned int c = threadIdx.x; c < n; c += blockDim.x) s += xr[c] * xr[c];
    s = pd_block_sum(s, scratch);
    float scale = rsqrtf(s / (float)n + eps);
    for (unsigned int c = threadIdx.x; c < n; c += blockDim.x) orow[c] = xr[c] * scale * w[c];
}

// pd_head_norm_rope RMS-normalizes each head of x [rows][heads][dim] by w
// [dim] (skipped when w is null), then applies rotate-half RoPE at
// positions[row] with inv_freq [dim/2], in place. Grid (heads, rows),
// block dim (a multiple of 32).
extern "C" __global__ void pd_head_norm_rope(float *x, const float *w, const int *positions,
                                             const float *inv_freq, unsigned int heads,
                                             unsigned int dim, float eps) {
    __shared__ float scratch[32];
    __shared__ float v[1024];
    float *xh = x + ((unsigned long long)blockIdx.y * heads + blockIdx.x) * dim;
    unsigned int d = threadIdx.x;
    float a = xh[d];
    if (w != 0) {
        float s = pd_block_sum(a * a, scratch);
        a = a * rsqrtf(s / (float)dim + eps) * w[d];
    }
    v[d] = a;
    __syncthreads();
    unsigned int half = dim / 2, i = d < half ? d : d - half;
    float theta = (float)positions[blockIdx.y] * inv_freq[i];
    float c = cosf(theta), sn = sinf(theta);
    xh[d] = d < half ? a * c - v[d + half] * sn : a * c + v[d - half] * sn;
}

// pd_swiglu writes out[r][j] = silu(gu[r][j])·gu[r][ffn+j] for gate and up
// stacked in one row of 2·ffn values. Grid (ceil(ffn/256), rows), block 256.
extern "C" __global__ void pd_swiglu(const float *gu, float *out, unsigned int ffn) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ffn) return;
    const float *row = gu + (unsigned long long)blockIdx.y * 2 * ffn;
    float g = row[j];
    out[(unsigned long long)blockIdx.y * ffn + j] = g / (1.0f + expf(-g)) * row[ffn + j];
}

// pd_add writes out[i] = a[i] + b[i] for n values. out may alias a or b.
// Grid ceil(n/256), block 256.
extern "C" __global__ void pd_add(const float *a, const float *b, float *out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// pd_embed_bf16 writes out[r] = table[tokens[r]] as float32 for rows of
// width values. Grid (ceil(width/256), rows), block 256.
extern "C" __global__ void pd_embed_bf16(const unsigned short *table, const int *tokens,
                                         float *out, unsigned int width) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    out[(unsigned long long)blockIdx.y * width + c] =
        pd_bf16(table[(unsigned long long)tokens[blockIdx.y] * width + c]);
}

// pd_mofa_bf16 is pd_mofa over bfloat16 features held layer-major:
// out[r][c] = Σ_l w[l]·in[(l·stride + r)·width + c], l ascending, each
// product and sum rounded as MoFA rounds them. Grid (ceil(width/256), rows),
// block 256.
extern "C" __global__ void pd_mofa_bf16(const unsigned short *in, const float *w, float *out,
                                        unsigned int layers, unsigned int stride, unsigned int width) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    unsigned int r = blockIdx.y;
    float o = 0.0f;
    for (unsigned int l = 0; l < layers; l++) {
        o = __fadd_rn(o, __fmul_rn(w[l], pd_bf16(in[((unsigned long long)l * stride + r) * width + c])));
    }
    out[(unsigned long long)r * width + c] = o;
}
