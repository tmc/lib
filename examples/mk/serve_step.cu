// Kernels for the bfloat16 serving step (serve_step.go).
//
// The step keeps the residual stream in float32 and stores everything a
// matrix multiply reads (normalized activations, attention output, the
// SwiGLU product, and the KV cache) in bfloat16. Every accumulation is
// float32. cuBLASLt does the projections; these kernels do the rest.
//
// A batch is a list of rows. Row r is token tokens[r] at position pos[r] of
// the sequence in KV slot slots[r]. A row whose slot is negative is padding:
// it is computed by the projections but stores nothing and attends nothing.
//
// The KV cache holds, for each slot and layer, max_seq positions of
// kv_heads*head_dim values: element (slot, layer, p, h, d) is at
// ((slot*layers + layer)*max_seq + p)*kv_dim + h*head_dim + d.
//
// NVRTC compiles this file without an include path, so bfloat16 is handled
// as raw bits.

#define WARP 32
#define FULL 0xffffffffu

typedef unsigned short bf16;

__device__ __forceinline__ float bf(bf16 b) { return __uint_as_float(((unsigned)b) << 16); }

// tobf rounds to nearest even, as the hardware conversion does.
__device__ __forceinline__ bf16 tobf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}

// block_sum returns the sum of v over the block to every thread. red must
// hold one float per warp.
__device__ __forceinline__ float block_sum(float v, float* red) {
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : 0.0f;
    return warp_sum(v);
}

__device__ __forceinline__ float block_max(float v, float* red) {
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : -3.402823466e+38f;
    return warp_max(v);
}

// ServeEmbed writes the embedding of tokens[r] to row r of x.
// Grid: rows. Block: any.
extern "C" __global__ void ServeEmbed(const bf16* __restrict__ table, const int* __restrict__ tokens,
    float* __restrict__ x, int hidden) {
    int r = blockIdx.x;
    const bf16* e = table + (long long)tokens[r] * hidden;
    float* out = x + (long long)r * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) out[i] = bf(e[i]);
}

// ServeRMSNorm writes rmsnorm(x[i]) * w to out[r] in bfloat16, where i is
// rows[r], or r when rows is null.
// Grid: output rows. Block: a multiple of 32, at most 1024.
extern "C" __global__ void ServeRMSNorm(const float* __restrict__ x, const int* __restrict__ rows,
    const bf16* __restrict__ w, bf16* __restrict__ out, int hidden, float eps) {
    __shared__ float red[WARP];
    int r = blockIdx.x;
    const float* xr = x + (long long)(rows ? rows[r] : r) * hidden;
    bf16* o = out + (long long)r * hidden;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) ss += xr[i] * xr[i];
    float scale = rsqrtf(block_sum(ss, red) / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = tobf(xr[i] * scale * bf(w[i]));
}

// ServeRoPEStore rotates the query and key of every row in place, in the
// half-split (rotate_half) convention, and stores the row's key and value
// into its slot's cache at its position. qkv row r holds q_heads query heads
// then kv_heads key heads then kv_heads value heads.
// Grid: rows. Block: any.
extern "C" __global__ void ServeRoPEStore(float* __restrict__ qkv, const float* __restrict__ inv_freq,
    const int* __restrict__ slots, const int* __restrict__ pos,
    bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
    int q_heads, int kv_heads, int head_dim, int max_seq, int layer, int layers) {
    int r = blockIdx.x;
    int slot = slots[r];
    if (slot < 0) return;
    int p = pos[r], half = head_dim / 2, kv_dim = kv_heads * head_dim;
    float* row = qkv + (long long)r * (q_heads + 2 * kv_heads) * head_dim;
    long long base = (((long long)slot * layers + layer) * max_seq + p) * kv_dim;
    int pairs = (q_heads + kv_heads) * half;
    for (int t = threadIdx.x; t < pairs; t += blockDim.x) {
        int h = t / half, i = t % half;
        float s, c;
        sincosf((float)p * inv_freq[i], &s, &c);
        float* v = row + h * head_dim;
        float a = v[i], b = v[i + half];
        float ra = a * c - b * s, rb = b * c + a * s;
        if (h < q_heads) {
            v[i] = ra;
            v[i + half] = rb;
        } else {
            int kh = h - q_heads;
            k_cache[base + kh * head_dim + i] = tobf(ra);
            k_cache[base + kh * head_dim + i + half] = tobf(rb);
        }
    }
    const float* vrow = row + (q_heads + kv_heads) * head_dim;
    for (int t = threadIdx.x; t < kv_dim; t += blockDim.x) v_cache[base + t] = tobf(vrow[t]);
}

// ServeAttention computes causal attention for every row: the row's query
// heads attend positions 0..pos[r] of its slot. One block handles one row
// and one key/value head, and the group of query heads that share it.
//
// The block takes the positions tile at a time, so its shared memory does
// not grow with the sequence. For each tile, phase one scores each position
// against every query head of the group, one position per thread; phase
// two exponentiates against the running maximum and sums; phase three
// accumulates the values. When a tile raises the running maximum, the sums
// and accumulators so far are first scaled by exp(old - new).
//
// Grid: (kv_heads, rows). Block: a multiple of 32.
// Dynamic shared memory: group*(tile + head_dim*blockDim/32) floats.
// group is at most 8 and head_dim at most 128, a multiple of 8.
extern "C" __global__ void ServeAttention(const float* __restrict__ qkv,
    const bf16* __restrict__ k_cache, const bf16* __restrict__ v_cache,
    const int* __restrict__ slots, const int* __restrict__ pos, bf16* __restrict__ out,
    int q_heads, int kv_heads, int head_dim, int max_seq, int tile, int layer, int layers, float scale) {
    extern __shared__ float scores[];
    __shared__ float red[WARP];
    __shared__ float qs[8 * 128];
    int kh = blockIdx.x, r = blockIdx.y;
    int slot = slots[r];
    if (slot < 0) return;
    int n = pos[r] + 1, group = q_heads / kv_heads, kv_dim = kv_heads * head_dim;
    const float* q = qkv + (long long)r * (q_heads + 2 * kv_heads) * head_dim + kh * group * head_dim;
    for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) qs[t] = q[t] * scale;
    __syncthreads();
    long long base = ((long long)slot * layers + layer) * max_seq * kv_dim + kh * head_dim;
    const bf16* kb = k_cache + base;
    const bf16* vb = v_cache + base;
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;

    // m is the running maximum. A maximum shared over the group is a valid
    // softmax shift for each head.
    float m = -3.402823466e+38f;
    float local_sum[8];
    // Warps split the positions; each lane accumulates dimensions lane*2,
    // lane*2+1, and the same 64 further on, of every query head in the
    // group, so V is read once per block.
    float a0[2][8], a1[2][8];
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        local_sum[g] = 0.0f;
        a0[0][g] = a1[0][g] = a0[1][g] = a1[1][g] = 0.0f;
    }
    for (int t0 = 0; t0 < n; t0 += tile) {
        int tn = min(tile, n - t0);
        float local_max = -3.402823466e+38f;
        for (int i = threadIdx.x; i < tn; i += blockDim.x) {
            const uint4* k4 = reinterpret_cast<const uint4*>(kb + (long long)(t0 + i) * kv_dim);
            float acc[8];
            #pragma unroll
            for (int g = 0; g < 8; g++) acc[g] = 0.0f;
            for (int c = 0; c < head_dim / 8; c++) {
                uint4 u = k4[c];
                float k[8] = {
                    __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                    __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u),
                    __uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
                    __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u),
                };
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    if (g < group) {
                        const float* qg = qs + g * head_dim + c * 8;
                        #pragma unroll
                        for (int j = 0; j < 8; j++) acc[g] += qg[j] * k[j];
                    }
                }
            }
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                if (g < group) {
                    scores[g * tile + i] = acc[g];
                    local_max = fmaxf(local_max, acc[g]);
                }
            }
        }
        float tm = block_max(local_max, red);
        float mt = fmaxf(m, tm);
        float alpha = __expf(m - mt);
        m = mt;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            local_sum[g] *= alpha;
            a0[0][g] *= alpha;
            a1[0][g] *= alpha;
            a0[1][g] *= alpha;
            a1[1][g] *= alpha;
        }
        for (int i = threadIdx.x; i < tn; i += blockDim.x) {
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                if (g < group) {
                    float e = __expf(scores[g * tile + i] - m);
                    scores[g * tile + i] = e;
                    local_sum[g] += e;
                }
            }
        }
        __syncthreads();
        for (int i = wid; i < tn; i += nw) {
            const bf16* vp = vb + (long long)(t0 + i) * kv_dim;
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int d = lane * 2 + c * WARP * 2;
                if (d < head_dim) {
                    unsigned u = *reinterpret_cast<const unsigned*>(vp + d);
                    float v0 = __uint_as_float(u << 16), v1 = __uint_as_float(u & 0xffff0000u);
                    #pragma unroll
                    for (int g = 0; g < 8; g++) {
                        if (g < group) {
                            float w = scores[g * tile + i];
                            a0[c][g] += w * v0;
                            a1[c][g] += w * v1;
                        }
                    }
                }
            }
        }
        // The next tile overwrites the scores.
        __syncthreads();
    }

    __shared__ float sums[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        if (g < group) {
            float s = block_sum(local_sum[g], red);
            if (threadIdx.x == 0) sums[g] = s;
        }
    }
    float* part = scores + group * tile;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        int d = lane * 2 + c * WARP * 2;
        if (d < head_dim) {
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                if (g < group) {
                    part[(wid * group + g) * head_dim + d] = a0[c][g];
                    part[(wid * group + g) * head_dim + d + 1] = a1[c][g];
                }
            }
        }
    }
    __syncthreads();
    bf16* o = out + (long long)r * q_heads * head_dim + kh * group * head_dim;
    for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) {
        int g = t / head_dim;
        float a = 0.0f;
        for (int w = 0; w < nw; w++) a += part[w * group * head_dim + t];
        o[t] = tobf(a / sums[g]);
    }
}

// ServeSwiGLU writes silu(gate)*up in bfloat16. gu row r holds the gate
// projection then the up projection, inter values each.
// Grid: (ceil(inter/blockDim), rows). Block: any.
extern "C" __global__ void ServeSwiGLU(const float* __restrict__ gu, bf16* __restrict__ out, int inter) {
    int r = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const float* row = gu + (long long)r * 2 * inter;
    float g = row[i];
    out[(long long)r * inter + i] = tobf(g / (1.0f + __expf(-g)) * row[inter + i]);
}

// ServeL2Prefetch touches 128-byte cache lines across words uint4 elements so
// upcoming projection weights are resident in L2 before the matrix multiply.
// Grid: ceil(lines/blockDim). Block: 256.
extern "C" __global__ void ServeL2Prefetch(const uint4* __restrict__ weights, int vec4_count, unsigned int* __restrict__ sink) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx >= vec4_count) return;
    uint4 v = weights[idx];
    if ((v.x ^ v.y ^ v.z ^ v.w) == 0xffffffffu && sink != 0) {
        *sink = v.x;
    }
}

// ServeArgmax writes the index of the largest logit of each row, the lowest
// index on ties.
// Grid: rows. Block: 1024.
extern "C" __global__ void ServeArgmax(const float* __restrict__ logits, int* __restrict__ tokens, int vocab) {
    __shared__ float vals[WARP];
    __shared__ int idxs[WARP];
    int r = blockIdx.x;
    const float* row = logits + (long long)r * vocab;
    float best = -3.402823466e+38f;
    int index = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > best) {
            best = v;
            index = i;
        }
    }
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(FULL, best, o);
        int oi = __shfl_xor_sync(FULL, index, o);
        if (ov > best || (ov == best && oi < index)) {
            best = ov;
            index = oi;
        }
    }
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    if (lane == 0) {
        vals[wid] = best;
        idxs[wid] = index;
    }
    __syncthreads();
    if (wid == 0) {
        best = lane < nw ? vals[lane] : -3.402823466e+38f;
        index = lane < nw ? idxs[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(FULL, best, o);
            int oi = __shfl_xor_sync(FULL, index, o);
            if (ov > best || (ov == best && oi < index)) {
                best = ov;
                index = oi;
            }
        }
        if (lane == 0) tokens[r] = index == 0x7fffffff ? 0 : index;
    }
}
