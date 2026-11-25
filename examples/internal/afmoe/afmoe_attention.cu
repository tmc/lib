#include <cuda_bf16.h>

// Storage is float32; every activation boundary explicitly rounds to BF16.
// These baseline kernels follow eager AFMoE operation boundaries. Their scalar
// reductions are not a bit-identity claim for a fused SDPA/GEMM implementation.
__device__ float afmoe_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// in and out are identical or disjoint. Each thread rereads, in the second
// loop, only the elements it read in the first, so in-place and copying
// normalization compute the same values.
__device__ void afmoe_head_norm(
    const float* in, float* out, const float* weight, int heads, int head_dim, float eps) {
    int head = blockIdx.x;
    if (head >= heads) return;
    __shared__ float reduction[256];
    int t = threadIdx.x;
    float sum = 0.0f;
    for (int d = t; d < head_dim; d += blockDim.x) {
        float v = in[head * head_dim + d];
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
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
            reduction[0] = sum;
    }
    __syncthreads();
    float scale = rsqrtf(__fadd_rn(reduction[0] / head_dim, eps));
    for (int d = t; d < head_dim; d += blockDim.x) {
        int i = head * head_dim + d;
        float normalized = afmoe_bf16(__fmul_rn(in[i], scale));
        out[i] = afmoe_bf16(__fmul_rn(normalized, weight[d]));
    }
}

extern "C" __global__ void AfmoeHeadNorm(
    const float* in, float* out, const float* weight, int heads, int head_dim, float eps) {
    afmoe_head_norm(in, out, weight, heads, head_dim, eps);
}

extern "C" __global__ void AfmoeHeadNormAt(
    float* cache, const float* weight, const int* pos_ptr, int max_pos,
    int heads, int head_dim, float eps) {
    int pos = pos_ptr[0];
    if (pos < 0 || pos >= max_pos) return;
    float* row = cache + (unsigned long long)pos * heads * head_dim;
    afmoe_head_norm(row, row, weight, heads, head_dim, eps);
}

// afmoe_rope rotates one (d, d+half) pair of one token's heads. AfmoeRoPE and
// AfmoeRoPETokens share it, so their per-element arithmetic is the same.
__device__ __forceinline__ void afmoe_rope(
    float* x, int heads, int head_dim, int pos, float theta, int pair) {
    int half = head_dim / 2;
    if (pair >= heads * half) return;
    int h = pair / half;
    int d = pair % half;
    float inv = 1.0f / powf(theta, float(2 * d) / head_dim);
    float angle = __fmul_rn(float(pos), inv);
    float c = afmoe_bf16(cosf(angle));
    float s = afmoe_bf16(sinf(angle));
    int i = h * head_dim + d;
    int j = i + half;
    float a = x[i], b = x[j];
    x[i] = afmoe_bf16(__fadd_rn(afmoe_bf16(__fmul_rn(a, c)), afmoe_bf16(__fmul_rn(-b, s))));
    x[j] = afmoe_bf16(__fadd_rn(afmoe_bf16(__fmul_rn(b, c)), afmoe_bf16(__fmul_rn(a, s))));
}

extern "C" __global__ void AfmoeRoPE(
    float* x, int heads, int head_dim, int pos, float theta) {
    afmoe_rope(x, heads, head_dim, pos, theta, blockIdx.x * blockDim.x + threadIdx.x);
}

// AfmoeRoPETokens applies AfmoeRoPE to blockIdx.y token-major rows of x;
// row t has position pos + t.
extern "C" __global__ void AfmoeRoPETokens(
    float* x, int heads, int head_dim, int pos, float theta) {
    int t = blockIdx.y;
    afmoe_rope(x + (unsigned long long)t * heads * head_dim, heads, head_dim, pos + t, theta,
               blockIdx.x * blockDim.x + threadIdx.x);
}

extern "C" __global__ void AfmoeRoPEAt(
    float* x, const int* pos_ptr, int max_pos, int row_indexed,
    int heads, int head_dim, float theta) {
    int pos = pos_ptr[0];
    if (pos < 0 || pos >= max_pos) return;
    if (row_indexed) x += (unsigned long long)pos * heads * head_dim;
    afmoe_rope(x, heads, head_dim, pos, theta, blockIdx.x * blockDim.x + threadIdx.x);
}

__device__ void afmoe_attention_decode(
    const float* q, const float* keys, const float* values, float* out,
    int heads, int kv_heads, int head_dim, int pos, int window) {
    int h = blockIdx.x;
    if (h >= heads) return;
    int start = window > 0 && pos >= window ? pos - window + 1 : 0;
    int count = pos - start + 1;
    int kvh = h / (heads / kv_heads);
    int stride = kv_heads * head_dim;
    extern __shared__ float shared[];
    float* scores = shared;
    float* reduction = shared + count;
    float max_score = -__int_as_float(0x7f800000);
    float scale = 1.0f / sqrtf(float(head_dim));
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d)
            dot = __fadd_rn(dot, __fmul_rn(q[h * head_dim + d], keys[(start + t) * stride + kvh * head_dim + d]));
        float score = afmoe_bf16(__fmul_rn(afmoe_bf16(dot), scale));
        scores[t] = score;
        max_score = fmaxf(max_score, score);
    }
    reduction[threadIdx.x] = max_score;
    __syncthreads();
    for (int n = blockDim.x / 2; n; n /= 2) {
        if (threadIdx.x < n)
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + n]);
        __syncthreads();
    }
    max_score = reduction[0];
    float sum = 0.0f;
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        float p = expf(scores[t] - max_score);
        scores[t] = p;
        sum = __fadd_rn(sum, p);
    }
    __syncthreads();
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int n = blockDim.x / 2; n; n /= 2) {
        if (threadIdx.x < n)
            reduction[threadIdx.x] = __fadd_rn(reduction[threadIdx.x], reduction[threadIdx.x + n]);
        __syncthreads();
    }
    sum = reduction[0];
    for (int t = threadIdx.x; t < count; t += blockDim.x)
        scores[t] = afmoe_bf16(scores[t] / sum);
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float value = 0.0f;
        for (int t = 0; t < count; ++t)
            value = __fadd_rn(value, __fmul_rn(scores[t], values[(start + t) * stride + kvh * head_dim + d]));
        out[h * head_dim + d] = afmoe_bf16(value);
    }
}

extern "C" __global__ void AfmoeAttentionDecode(
    const float* q, const float* keys, const float* values, float* out,
    int heads, int kv_heads, int head_dim, int pos, int window) {
    afmoe_attention_decode(q, keys, values, out, heads, kv_heads, head_dim, pos, window);
}

// AfmoeAttentionTokens is AfmoeAttentionDecode for blockIdx.y token-major
// rows of q and out (stride heads*head_dim): row t is the query at position
// pos+t. Launch it with the dynamic shared memory of its last row, the
// largest; each row uses the part its own position needs.
extern "C" __global__ void AfmoeAttentionTokens(
    const float* q, const float* keys, const float* values, float* out,
    int heads, int kv_heads, int head_dim, int pos, int window) {
    unsigned long long row = (unsigned long long)blockIdx.y * heads * head_dim;
    afmoe_attention_decode(q + row, keys, values, out + row, heads, kv_heads, head_dim, pos + blockIdx.y, window);
}

extern "C" __global__ void AfmoeAttentionDecodeAt(
    const float* q, const float* keys, const float* values, float* out,
    const int* pos_ptr, int max_pos, int heads, int kv_heads, int head_dim, int window) {
    int pos = pos_ptr[0];
    if (pos < 0 || pos >= max_pos) return;
    afmoe_attention_decode(q, keys, values, out, heads, kv_heads, head_dim, pos, window);
}

extern "C" __global__ void AfmoeAttentionGate(float* out, const float* gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sigmoid = afmoe_bf16(1.0f / (1.0f + expf(-gate[i])));
    out[i] = afmoe_bf16(__fmul_rn(out[i], sigmoid));
}

// Tensor-core prompt attention. AfmoeAttentionPrefill computes what
// AfmoeAttentionTokens followed by AfmoeAttentionGate computes, with the same
// BF16 rounding points (score, normalized probability, output, sigmoid and
// gated output), but sums Q*K and P*V with BF16 mma.sync in FP32 and the
// softmax denominator online, so sums are in a different order and an
// output may differ by BF16 rounding. Q, K and V hold BF16 values in float32
// storage, so converting them to BF16 is exact.
//
// Block (kvh, y) owns KV head kvh and 64/group tokens from y*64/group, where
// group = heads/kv_heads. Each of its 4 warps owns 16 mma rows: 16/group
// tokens times the group query heads that share kvh. K and V stream through
// shared memory in AFMOE_FA_KEYS-key tiles, converted to BF16 (V
// transposed). A first pass over K finds each row's maximum score and
// softmax sum; a second recomputes the scores, rounds the normalized
// probabilities to BF16 and multiplies them by V.

#define AFMOE_FA_KEYS 64

__device__ __forceinline__ unsigned afmoe_fa_pack(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void afmoe_fa_mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int afmoe_attention_start(int pos, int window) {
    return window > 0 && pos >= window ? pos - window + 1 : 0;
}

template <int HD>
__device__ __forceinline__ void afmoe_attention_prefill(
    const float* __restrict__ q, const float* __restrict__ keys, const float* __restrict__ values,
    const float* __restrict__ gate, float* __restrict__ out,
    int heads, int kv_heads, int pos, int tokens, int window) {
    constexpr int KT = AFMOE_FA_KEYS, KS = HD + 8, VS = KT + 8, CACHE_TILES = 3;
    union SharedKV {
        unsigned short ks[KT * KS];
        unsigned short vt[HD * VS];
    };
    __shared__ __align__(16) SharedKV kv;
    __shared__ unsigned scache[CACHE_TILES][KT / 8][2][128];
    int group = heads / kv_heads, tpw = 16 / group;
    int kvh = blockIdx.x, tok0 = blockIdx.y * 4 * tpw;
    if (blockDim.x != 128 || kvh >= kv_heads || tok0 >= tokens) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
    int stride = kv_heads * HD, width = heads * HD;
    const float scale = 1.0f / sqrtf(float(HD));
    const float inf = __int_as_float(0x7f800000);

    // Rows g and g+8 of the warp's tile.
    int rtok[2], rhead[2], rpos[2], rstart[2];
    bool rvalid[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int r = g + 8 * i;
        rtok[i] = tok0 + warp * tpw + r / group;
        rhead[i] = kvh * group + r % group;
        rvalid[i] = rtok[i] < tokens;
        rpos[i] = pos + rtok[i];
        rstart[i] = afmoe_attention_start(rpos[i], window);
    }
    // Keys the block and the warp read.
    int kbeg = afmoe_attention_start(pos + tok0, window), kend = pos + min(tok0 + 4 * tpw, tokens) - 1;
    int wfirst = tok0 + warp * tpw, wlast = min(wfirst + tpw, tokens) - 1;
    bool wactive = wfirst <= wlast;
    int wbeg = afmoe_attention_start(pos + wfirst, window), wend = pos + wlast;

    unsigned qa[HD / 16][4];
#pragma unroll
    for (int kk = 0; kk < HD / 16; kk++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float2 lo = make_float2(0.0f, 0.0f), hi = lo;
            if (rvalid[i]) {
                const float* p = q + (unsigned long long)rtok[i] * width + rhead[i] * HD + kk * 16 + 2 * qd;
                lo = *reinterpret_cast<const float2*>(p);
                hi = *reinterpret_cast<const float2*>(p + 8);
            }
            qa[kk][i] = afmoe_fa_pack(lo.x, lo.y);
            qa[kk][2 + i] = afmoe_fa_pack(hi.x, hi.y);
        }
    }

    // load_k and load_v convert the tile of keys or values from k0 to BF16,
    // with zeros past kend.
    auto load_k = [&](int k0) {
        for (int i = tid; i < KT * (HD / 4); i += 128) {
            int key = i / (HD / 4), d = i % (HD / 4) * 4;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k0 + key <= kend)
                x = *reinterpret_cast<const float4*>(keys + (unsigned long long)(k0 + key) * stride + kvh * HD + d);
            *reinterpret_cast<uint2*>(kv.ks + key * KS + d) = make_uint2(afmoe_fa_pack(x.x, x.y), afmoe_fa_pack(x.z, x.w));
        }
    };
    auto load_v = [&](int k0) {
        for (int i = tid; i < KT / 2 * (HD / 4); i += 128) {
            int key = i / (HD / 4) * 2, d = i % (HD / 4) * 4;
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
            const float* p = values + (unsigned long long)(k0 + key) * stride + kvh * HD + d;
            if (k0 + key <= kend) a = *reinterpret_cast<const float4*>(p);
            if (k0 + key + 1 <= kend) b = *reinterpret_cast<const float4*>(p + stride);
            *reinterpret_cast<unsigned*>(kv.vt + (d + 0) * VS + key) = afmoe_fa_pack(a.x, b.x);
            *reinterpret_cast<unsigned*>(kv.vt + (d + 1) * VS + key) = afmoe_fa_pack(a.y, b.y);
            *reinterpret_cast<unsigned*>(kv.vt + (d + 2) * VS + key) = afmoe_fa_pack(a.z, b.z);
            *reinterpret_cast<unsigned*>(kv.vt + (d + 3) * VS + key) = afmoe_fa_pack(a.w, b.w);
        }
    };
    // scores sets s to the BF16 scores of the tile from k0, -inf where masked.
    auto scores = [&](int k0, float (&s)[KT / 8][4]) {
#pragma unroll
        for (int n = 0; n < KT / 8; n++) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < HD / 16; kk++) {
                const unsigned short* p = kv.ks + (n * 8 + g) * KS + kk * 16 + 2 * qd;
                afmoe_fa_mma(c, qa[kk], *reinterpret_cast<const unsigned*>(p), *reinterpret_cast<const unsigned*>(p + 8));
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int i = e >> 1, key = k0 + n * 8 + 2 * qd + (e & 1);
                bool valid = rvalid[i] && key >= rstart[i] && key <= rpos[i];
                s[n][e] = valid ? afmoe_bf16(__fmul_rn(afmoe_bf16(c[e]), scale)) : -inf;
            }
        }
    };

    // Pass 1: each thread's running maximum and sum over its columns.
    float mx[2] = {-inf, -inf}, sum[2] = {0.0f, 0.0f};
    for (int k0 = kbeg, tile = 0; k0 <= kend; k0 += KT, tile++) {
        __syncthreads();
        load_k(k0);
        __syncthreads();
        if (!wactive || k0 > wend || k0 + KT <= wbeg) continue;
        float s[KT / 8][4];
        scores(k0, s);
        if (tile < CACHE_TILES) {
#pragma unroll
            for (int n = 0; n < KT / 8; n++) {
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    scache[tile][n][p][tid] = (__float_as_uint(s[n][2 * p]) >> 16) | (__float_as_uint(s[n][2 * p + 1]) & 0xffff0000u);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float m = mx[i];
#pragma unroll
            for (int n = 0; n < KT / 8; n++) m = fmaxf(m, fmaxf(s[n][2 * i], s[n][2 * i + 1]));
            if (m == -inf) continue;
            float acc = __fmul_rn(sum[i], expf(mx[i] - m));
#pragma unroll
            for (int n = 0; n < KT / 8; n++)
                acc = __fadd_rn(__fadd_rn(acc, expf(s[n][2 * i] - m)), expf(s[n][2 * i + 1] - m));
            mx[i] = m;
            sum[i] = acc;
        }
    }
    // Combine the quad's partial maxima and sums.
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float m = mx[i];
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        float l = mx[i] == -inf ? 0.0f : __fmul_rn(sum[i], expf(mx[i] - m));
        l = __fadd_rn(l, __shfl_xor_sync(0xffffffffu, l, 1));
        l = __fadd_rn(l, __shfl_xor_sync(0xffffffffu, l, 2));
        if (m == -inf) m = 0.0f, l = 1.0f;  // a row past tokens
        mx[i] = m;
        sum[i] = l;
    }

    // Pass 2: the output is the sum over keys of BF16(p/sum) * V.
    float o[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[n][e] = 0.0f;
    for (int k0 = kbeg, tile = 0; k0 <= kend; k0 += KT, tile++) {
        float s[KT / 8][4];
        if (tile < CACHE_TILES) {
            if (wactive && k0 <= wend && k0 + KT > wbeg) {
#pragma unroll
                for (int n = 0; n < KT / 8; n++) {
#pragma unroll
                    for (int p = 0; p < 2; p++) {
                        unsigned u = scache[tile][n][p][tid];
                        s[n][2 * p] = __uint_as_float(u << 16);
                        s[n][2 * p + 1] = __uint_as_float(u & 0xffff0000u);
                    }
                }
            }
        } else {
            __syncthreads();
            load_k(k0);
            __syncthreads();
            if (wactive && k0 <= wend && k0 + KT > wbeg) scores(k0, s);
        }
        __syncthreads();
        load_v(k0);
        __syncthreads();
        if (!wactive || k0 > wend || k0 + KT <= wbeg) continue;
#pragma unroll
        for (int n = 0; n < KT / 8; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) s[n][e] = afmoe_bf16(expf(s[n][e] - mx[e >> 1]) / sum[e >> 1]);
        // The accumulator layout of keys 16j.. is the A layout of P.
#pragma unroll
        for (int j = 0; j < KT / 16; j++) {
            unsigned a[4] = {
                afmoe_fa_pack(s[2 * j][0], s[2 * j][1]), afmoe_fa_pack(s[2 * j][2], s[2 * j][3]),
                afmoe_fa_pack(s[2 * j + 1][0], s[2 * j + 1][1]), afmoe_fa_pack(s[2 * j + 1][2], s[2 * j + 1][3]),
            };
#pragma unroll
            for (int n = 0; n < HD / 8; n++) {
                const unsigned short* p = kv.vt + (n * 8 + g) * VS + j * 16 + 2 * qd;
                afmoe_fa_mma(o[n], a, *reinterpret_cast<const unsigned*>(p), *reinterpret_cast<const unsigned*>(p + 8));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        if (!rvalid[i]) continue;
        unsigned long long row = (unsigned long long)rtok[i] * width + rhead[i] * HD;
#pragma unroll
        for (int n = 0; n < HD / 8; n++) {
            int d = n * 8 + 2 * qd;
            float2 v = make_float2(afmoe_bf16(o[n][2 * i]), afmoe_bf16(o[n][2 * i + 1]));
            if (gate) {
                float2 gv = *reinterpret_cast<const float2*>(gate + row + d);
                v.x = afmoe_bf16(__fmul_rn(v.x, afmoe_bf16(1.0f / (1.0f + expf(-gv.x)))));
                v.y = afmoe_bf16(__fmul_rn(v.y, afmoe_bf16(1.0f / (1.0f + expf(-gv.y)))));
            }
            *reinterpret_cast<float2*>(out + row + d) = v;
        }
    }
}

// AfmoeAttentionPrefill is AfmoeAttentionTokens on tensor cores for heads of
// 128, followed by AfmoeAttentionGate when gate is not null. heads/kv_heads
// must divide 16. Launch grid (kv_heads, tokens over 64*kv_heads/heads) and
// 128 threads.
extern "C" __global__ void __launch_bounds__(128) AfmoeAttentionPrefill(
    const float* q, const float* keys, const float* values, const float* gate, float* out,
    int heads, int kv_heads, int pos, int tokens, int window) {
    afmoe_attention_prefill<128>(q, keys, values, gate, out, heads, kv_heads, pos, tokens, window);
}
