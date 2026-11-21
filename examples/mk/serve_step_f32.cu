// Kernels for the float32-compute serving step (serve_step_f32.go).
//
// NVRTC compiles this file appended to serve_step.cu, whose helpers it
// uses.
//
// These kernels run the step with every activation a matrix multiply
// reads, and the KV cache, in float32 rather than bfloat16; only the
// weights stay bfloat16. They mirror serve_step.cu's kernels, which stay
// as they are so the bfloat16 step's code does not change.

// ServeRMSNormF32 is ServeRMSNorm writing float32.
extern "C" __global__ void ServeRMSNormF32(const float* __restrict__ x, const int* __restrict__ rows,
    const bf16* __restrict__ w, float* __restrict__ out, int hidden, float eps) {
    __shared__ float red[WARP];
    int r = blockIdx.x;
    const float* xr = x + (long long)(rows ? rows[r] : r) * hidden;
    float* o = out + (long long)r * hidden;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) ss += xr[i] * xr[i];
    float scale = rsqrtf(block_sum(ss, red) / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = xr[i] * scale * bf(w[i]);
}

// ServeRoPEStoreF32 is ServeRoPEStore with a float32 cache.
extern "C" __global__ void ServeRoPEStoreF32(float* __restrict__ qkv, const float* __restrict__ inv_freq,
    const int* __restrict__ slots, const int* __restrict__ pos,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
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
            k_cache[base + kh * head_dim + i] = ra;
            k_cache[base + kh * head_dim + i + half] = rb;
        }
    }
    const float* vrow = row + (q_heads + kv_heads) * head_dim;
    for (int t = threadIdx.x; t < kv_dim; t += blockDim.x) v_cache[base + t] = vrow[t];
}

// ServeAttentionF32 is ServeAttention over a float32 cache, writing
// float32. Grid, block and shared memory are as for ServeAttention.
extern "C" __global__ void ServeAttentionF32(const float* __restrict__ qkv,
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    const int* __restrict__ slots, const int* __restrict__ pos, float* __restrict__ out,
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
    const float* kb = k_cache + base;
    const float* vb = v_cache + base;
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;

    float m = -3.402823466e+38f;
    float local_sum[8];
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
            const float4* k4 = reinterpret_cast<const float4*>(kb + (long long)(t0 + i) * kv_dim);
            float acc[8];
            #pragma unroll
            for (int g = 0; g < 8; g++) acc[g] = 0.0f;
            for (int c = 0; c < head_dim / 8; c++) {
                float4 u = k4[2 * c], w = k4[2 * c + 1];
                float k[8] = {u.x, u.y, u.z, u.w, w.x, w.y, w.z, w.w};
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
        float alpha = expf(m - mt);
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
                    float e = expf(scores[g * tile + i] - m);
                    scores[g * tile + i] = e;
                    local_sum[g] += e;
                }
            }
        }
        __syncthreads();
        for (int i = wid; i < tn; i += nw) {
            const float* vp = vb + (long long)(t0 + i) * kv_dim;
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int d = lane * 2 + c * WARP * 2;
                if (d < head_dim) {
                    float2 v = *reinterpret_cast<const float2*>(vp + d);
                    #pragma unroll
                    for (int g = 0; g < 8; g++) {
                        if (g < group) {
                            float w = scores[g * tile + i];
                            a0[c][g] += w * v.x;
                            a1[c][g] += w * v.y;
                        }
                    }
                }
            }
        }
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
    float* o = out + (long long)r * q_heads * head_dim + kh * group * head_dim;
    for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) {
        int g = t / head_dim;
        float a = 0.0f;
        for (int w = 0; w < nw; w++) a += part[w * group * head_dim + t];
        o[t] = a / sums[g];
    }
}

// ServeSwiGLUF32 is ServeSwiGLU writing float32.
extern "C" __global__ void ServeSwiGLUF32(const float* __restrict__ gu, float* __restrict__ out, int inter) {
    int r = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const float* row = gu + (long long)r * 2 * inter;
    float g = row[i];
    out[(long long)r * inter + i] = g / (1.0f + expf(-g)) * row[inter + i];
}

#define MATMUL_ROWS 8

// ServeMatmulW16 computes y[r][j] = sum_i x[r][i] * w[j][i] in float32 for
// rows r of float32 x and bfloat16 weights w of n rows of k values, adding
// to y when accumulate is nonzero. One warp computes one output column for
// up to MATMUL_ROWS rows, reading each weight once per row tile.
// k must be a multiple of 8, and x and w 16-byte aligned.
// Grid: (ceil(n / warps per block), ceil(rows / MATMUL_ROWS)). Block: a
// multiple of 32.
extern "C" __global__ void ServeMatmulW16(const float* __restrict__ x, const bf16* __restrict__ w,
    float* __restrict__ y, int rows, int n, int k, int accumulate) {
    int lane = threadIdx.x % WARP;
    int j = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int r0 = blockIdx.y * MATMUL_ROWS;
    if (j >= n) return;
    int nr = min(MATMUL_ROWS, rows - r0);
    const uint4* wr = reinterpret_cast<const uint4*>(w + (long long)j * k);
    float acc[MATMUL_ROWS];
    #pragma unroll
    for (int t = 0; t < MATMUL_ROWS; t++) acc[t] = 0.0f;
    for (int c = lane; c < k / 8; c += WARP) {
        uint4 u = wr[c];
        float wv[8] = {
            __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
            __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u),
            __uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
            __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u),
        };
        #pragma unroll
        for (int t = 0; t < MATMUL_ROWS; t++) {
            if (t < nr) {
                const float4* xr = reinterpret_cast<const float4*>(x + (long long)(r0 + t) * k) + 2 * c;
                float4 a = xr[0], b = xr[1];
                acc[t] += a.x * wv[0] + a.y * wv[1] + a.z * wv[2] + a.w * wv[3] +
                          b.x * wv[4] + b.y * wv[5] + b.z * wv[6] + b.w * wv[7];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MATMUL_ROWS; t++) {
        if (t < nr) {
            float v = warp_sum(acc[t]);
            if (lane == 0) {
                float* yp = y + (long long)(r0 + t) * n + j;
                *yp = accumulate ? *yp + v : v;
            }
        }
    }
}

// GEMM_BM and GEMM_BN are the rows and columns of y one ServeGemmW16
// block computes, GEMM_BK the k values it stages per step, and
// GEMM_THREADS its block size: each thread computes a 4-by-4 sub-tile.
#define GEMM_BM 64
#define GEMM_BN 64
#define GEMM_BK 16
#define GEMM_THREADS 256

// ServeGemmW16 computes what ServeMatmulW16 does, for many rows: it
// stages a GEMM_BM-row tile of x and a GEMM_BN-column tile of w in
// shared memory, widening w to float32 there, so each weight is read
// once per GEMM_BM rows rather than once per MATMUL_ROWS. Each output is
// a float32 sum over k in increasing order.
// k must be a multiple of 8, and x and w 16-byte aligned.
// Grid: (ceil(n / GEMM_BN), ceil(rows / GEMM_BM)). Block: GEMM_THREADS.
extern "C" __global__ void __launch_bounds__(GEMM_THREADS) ServeGemmW16(const float* __restrict__ x,
    const bf16* __restrict__ w, float* __restrict__ y, int rows, int n, int k, int accumulate) {
    __align__(16) __shared__ float xs[GEMM_BK][GEMM_BM];
    __align__(16) __shared__ float ws[GEMM_BK][GEMM_BN];
    int tid = threadIdx.x;
    int r0 = blockIdx.y * GEMM_BM, j0 = blockIdx.x * GEMM_BN;
    // Each thread loads four consecutive k values of one row of x and one
    // column of w per step.
    int lr = tid / (GEMM_BK / 4), lk = tid % (GEMM_BK / 4) * 4;
    // Each thread computes rows ty*4.. and columns tx*4.. of the tile.
    int tx = tid % (GEMM_BN / 4), ty = tid / (GEMM_BN / 4);
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int jj = 0; jj < 4; jj++) acc[i][jj] = 0.0f;
    for (int k0 = 0; k0 < k; k0 += GEMM_BK) {
        int kk = k0 + lk;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r0 + lr < rows && kk < k)
            a = *reinterpret_cast<const float4*>(x + (long long)(r0 + lr) * k + kk);
        xs[lk][lr] = a.x;
        xs[lk + 1][lr] = a.y;
        xs[lk + 2][lr] = a.z;
        xs[lk + 3][lr] = a.w;
        uint2 u = make_uint2(0, 0);
        if (j0 + lr < n && kk < k)
            u = *reinterpret_cast<const uint2*>(w + (long long)(j0 + lr) * k + kk);
        ws[lk][lr] = __uint_as_float(u.x << 16);
        ws[lk + 1][lr] = __uint_as_float(u.x & 0xffff0000u);
        ws[lk + 2][lr] = __uint_as_float(u.y << 16);
        ws[lk + 3][lr] = __uint_as_float(u.y & 0xffff0000u);
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < GEMM_BK; s++) {
            float4 xv = *reinterpret_cast<const float4*>(&xs[s][ty * 4]);
            float4 wv = *reinterpret_cast<const float4*>(&ws[s][tx * 4]);
            float xa[4] = {xv.x, xv.y, xv.z, xv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) acc[i][jj] = fmaf(xa[i], wa[jj], acc[i][jj]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = r0 + ty * 4 + i;
        if (r >= rows) continue;
        #pragma unroll
        for (int jj = 0; jj < 4; jj++) {
            int j = j0 + tx * 4 + jj;
            if (j >= n) continue;
            float* yp = y + (long long)r * n + j;
            *yp = accumulate ? *yp + acc[i][jj] : acc[i][jj];
        }
    }
}

// Online fp8 linears: e4m3 values with one float32 scale per row, amax/448.
// Weights carry one scale per output channel, quantized at load
// (QuantizeWeightRowsE4M3, fp8_rows.go); activations one per token,
// quantized here exactly as QuantizeActivationRowsE4M3 does.

// to_e4m3 converts v to float8_e4m3fn, rounding to nearest even and
// saturating finite values and infinities to ±448, as EncodeFP8E4M3
// (quantize.go) does; NaN becomes 0x7f.
__device__ __forceinline__ unsigned to_e4m3(float v) {
    unsigned u = __float_as_uint(v), sign = (u >> 24) & 0x80u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return sign | 0x7fu;
    if (a >= 0x43e00000u) return sign | 0x7eu;   // >= 448: saturate
    if (a < 0x3c800000u) {                      // below 2^-6: subnormal step 2^-9
        return sign | (unsigned)__float2int_rn(__uint_as_float(a) * 512.0f);
    }
    unsigned e = (a >> 23) - 120, m = (a >> 20) & 7u, rem = a & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
        if (++m == 8) { m = 0; ++e; }
    }
    if (e > 15 || (e == 15 && m == 7)) return sign | 0x7eu;
    return sign | (e << 3) | m;
}

// from_e4m3 returns the value of the e4m3 byte b. The bits (b & 0x7f) << 20
// are a float32 whose exponent field is b's and whose top mantissa bits are
// b's, normal or subnormal alike; multiplying by 2^120 rebiases it. Byte
// 0x7f, NaN, decodes as 480: neither quantizer here produces it from
// finite input.
__device__ __forceinline__ float from_e4m3(unsigned b) {
    float v = __uint_as_float((b & 0x7fu) << 20) * 0x1p120f;
    return (b & 0x80u) ? -v : v;
}

// amax_nan is fmaxf that keeps NaN, so a NaN input reaches the scale and
// the output rather than being dropped.
__device__ __forceinline__ float amax_nan(float a, float b) {
    return (a != a || b != b) ? __uint_as_float(0x7fc00000u) : fmaxf(a, b);
}

__device__ __forceinline__ float block_amax(float v, float* red) {
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = amax_nan(v, __shfl_xor_sync(FULL, v, o));
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : 0.0f;
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = amax_nan(v, __shfl_xor_sync(FULL, v, o));
    return v;
}

// act_scale returns the e4m3 scale of an activation row whose largest
// magnitude is amax, amax/448, and act_mul the multiplier that quantizes
// it, 1/scale, or 0 for an all-zero row, whose scale is 0.
__device__ __forceinline__ float act_scale(float amax) { return amax / 448.0f; }
__device__ __forceinline__ float act_mul(float s) { return s == 0.0f ? 0.0f : 1.0f / s; }

// quant_act quantizes an activation v with multiplier mul. A product that
// is NaN, 0 times an infinite multiplier in a row whose scale is a tiny
// subnormal, stores 0 where SGLang's clamp would store -448.
__device__ __forceinline__ unsigned quant_act(float v, float mul) {
    float p = v * mul;
    return p != p ? 0u : to_e4m3(fminf(fmaxf(p, -448.0f), 448.0f));
}

// ServeQuantRowsFP8 quantizes each row r of k float32 values in x to e4m3
// in q, with its scale in scale[r]. Grid: rows. Block: a multiple of 32.
extern "C" __global__ void ServeQuantRowsFP8(const float* __restrict__ x, unsigned char* __restrict__ q,
    float* __restrict__ scale, int k) {
    __shared__ float red[WARP];
    const float* xr = x + (long long)blockIdx.x * k;
    unsigned char* qr = q + (long long)blockIdx.x * k;
    float m = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) m = amax_nan(m, fabsf(xr[i]));
    float s = act_scale(block_amax(m, red)), mul = act_mul(s);
    for (int i = threadIdx.x; i < k; i += blockDim.x) qr[i] = (unsigned char)quant_act(xr[i], mul);
    if (threadIdx.x == 0) scale[blockIdx.x] = s;
}

// ServeGemvFP8 computes y[r][j] = xs[r] * ws[j] * sum_i e4m3(xq[r][i]) *
// e4m3(w[j][i]) for up to MATMUL_ROWS rows r of quantized activations and
// n rows of k quantized weights, adding to y when accumulate is nonzero.
// Each product of two e4m3 values is exact in float32, so the sum differs
// from the exact one only by rounding in the order each lane adds and the
// warp reduces. One warp computes one output column, reading each weight
// once per row tile. k must be a multiple of 16, and xq and w 16-byte
// aligned. Grid and block as for ServeMatmulW16.
extern "C" __global__ void ServeGemvFP8(const unsigned char* __restrict__ xq, const float* __restrict__ xs,
    const unsigned char* __restrict__ w, const float* __restrict__ ws,
    float* __restrict__ y, int rows, int n, int k, int accumulate) {
    int lane = threadIdx.x % WARP;
    int j = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    int r0 = blockIdx.y * MATMUL_ROWS;
    if (j >= n) return;
    int nr = min(MATMUL_ROWS, rows - r0);
    const uint4* wr = reinterpret_cast<const uint4*>(w + (long long)j * k);
    float acc[MATMUL_ROWS];
    #pragma unroll
    for (int t = 0; t < MATMUL_ROWS; t++) acc[t] = 0.0f;
    for (int c = lane; c < k / 16; c += WARP) {
        uint4 u = wr[c];
        unsigned wb[4] = {u.x, u.y, u.z, u.w};
        float wv[16];
        #pragma unroll
        for (int b = 0; b < 16; b++) wv[b] = from_e4m3((wb[b / 4] >> (8 * (b % 4))) & 0xffu);
        #pragma unroll
        for (int t = 0; t < MATMUL_ROWS; t++) {
            if (t < nr) {
                uint4 v = reinterpret_cast<const uint4*>(xq + (long long)(r0 + t) * k)[c];
                unsigned xb[4] = {v.x, v.y, v.z, v.w};
                float a = acc[t];
                #pragma unroll
                for (int b = 0; b < 16; b++) a = fmaf(from_e4m3((xb[b / 4] >> (8 * (b % 4))) & 0xffu), wv[b], a);
                acc[t] = a;
            }
        }
    }
    float sw = ws[j];
    #pragma unroll
    for (int t = 0; t < MATMUL_ROWS; t++) {
        if (t < nr) {
            float v = warp_sum(acc[t]) * xs[r0 + t] * sw;
            if (lane == 0) {
                float* yp = y + (long long)(r0 + t) * n + j;
                *yp = accumulate ? *yp + v : v;
            }
        }
    }
}
