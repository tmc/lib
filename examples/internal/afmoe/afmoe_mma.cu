// Tensor-core prompt prefill kernels. Each computes the projections of the
// prompt-batched kernels in afmoe_core.cu and afmoe_moe.cu with BF16
// mma.sync and FP32 accumulation, so sums are in a different order than the
// scalar kernels and outputs may differ from them by BF16 rounding. Every
// output keeps the scalar kernels' rounding points: a linear output is
// rounded to BF16 once, and a gate/up activation rounds gate, up, SiLU and
// the product as afmoe_moe_swiglu does.
//
// A block of 128 threads (4 warps) owns 64*WM weight rows and up to
// AFMOE_MMA_TOK tokens. More tokens take more blocks, adjacent in launch
// order, which read the same weights at about the same time, so memory
// supplies each weight about once and L2 the rest. In the mma, weight rows
// are the M dimension and tokens the N dimension, so tokens pad to 8, not
// 16. Weight and activation K-slices of AFMOE_MMA_BK columns stream through
// shared memory with cp.async in AFMOE_MMA_STAGES stages. Activations are
// float32 storage of BF16 values, so converting a pair to bf16x2 is exact.
// Weight rows are K-contiguous BF16. K must be a multiple of 8 and every row
// 16-byte aligned; the host checks both.
//
// The host defines AFMOE_MMA_BK, AFMOE_MMA_TOK and AFMOE_MMA_STAGES as
// afmoeMMABK, afmoeMMATok and afmoeMMAStages.

// Shared row strides, padded so fragment loads are free of bank conflicts.
#define AFMOE_MMA_WS (AFMOE_MMA_BK + 8)
#define AFMOE_MMA_XS (AFMOE_MMA_BK + 8)

// afmoe_mma_round is afmoe_moe_round: float to BF16 value, round to nearest
// even, quieting NaNs.
__device__ __forceinline__ float afmoe_mma_round(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return __uint_as_float(u & 0xffff0000u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// afmoe_mma_swiglu is afmoe_moe_swiglu.
__device__ __forceinline__ float afmoe_mma_swiglu(float gate, float up) {
    gate = afmoe_mma_round(gate);
    up = afmoe_mma_round(up);
    float silu = afmoe_mma_round(gate / (1.0f + expf(-gate)));
    return afmoe_mma_round(__fmul_rn(silu, up));
}

// afmoe_mma_copy starts a 16-byte copy from global to shared memory, or
// zero-fills dst if valid is false. On GB10 the L1-allocating form streams
// weights about 25% faster than cp.async.cg.
__device__ __forceinline__ void afmoe_mma_copy(void* dst, const void* src, bool valid) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    int n = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(n));
}

__device__ __forceinline__ void afmoe_mma_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void afmoe_mma_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ unsigned afmoe_mma_pack(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void afmoe_mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// afmoe_mma_layout gives the shared memory of a block whose warps own WM
// 16-row mma tiles each.
template <int WM>
struct afmoe_mma_layout {
    static constexpr int rows = 64 * WM;
    static constexpr int wbytes = rows * AFMOE_MMA_WS * 2;
    static constexpr int stage = wbytes + AFMOE_MMA_TOK * AFMOE_MMA_XS * 4;
    static constexpr int bytes = AFMOE_MMA_STAGES * stage;
};

// afmoe_mma_tile computes weight rows [r0, r0+64*WM) of nrows (gate/up:
// pairs [r0, r0+64) of nrows, with WM = 2) for tokens [0, n), n at most
// AFMOE_MMA_TOK, and K columns. Token t reads input row in(t) of x and
// writes output row out(t) with stride ostride, where in(t) =
// pairs[begin+t]/div and out(t) = pairs[begin+t] when pairs is set, and
// both are begin+t when it is not.
//
// Warp w owns shared weight rows [16*WM*w, 16*WM*(w+1)). Without GU these
// are weight rows r0 + the shared row. With GU, the warp's first 16 rows are
// gate rows r0+16w.. of w0 and the next 16 the same up rows of w1, so each
// thread holds the gate and up sums of the same (row, token).
template <int WM, bool GU>
__device__ __forceinline__ void afmoe_mma_tile(
    const unsigned short* __restrict__ w0, const unsigned short* __restrict__ w1, int r0, int nrows, int K,
    const float* __restrict__ x, const int* __restrict__ pairs, int begin, int n, int div,
    float* __restrict__ out, int ostride, int round, unsigned char* smem
) {
    using L = afmoe_mma_layout<WM>;
    constexpr int BK = AFMOE_MMA_BK, TOK = AFMOE_MMA_TOK, S = AFMOE_MMA_STAGES;
    constexpr int WS = AFMOE_MMA_WS, XS = AFMOE_MMA_XS;
    constexpr int WLOAD = L::rows * (BK / 8) / 128;  // 16-byte weight copies per thread
    constexpr int XLOAD = TOK * (BK / 4) / 128;      // 16-byte activation copies per thread
    static_assert(!GU || WM == 2, "gate/up blocks pair two row tiles");
    static_assert(BK % 16 == 0 && 128 % (BK / 4) == 0 && TOK % 8 == 0 && TOK <= 128, "unsupported tiling");
    static_assert(WLOAD * 128 == L::rows * (BK / 8) && XLOAD * 128 == TOK * (BK / 4), "copies must split evenly");
    __shared__ int outRow[TOK];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;

    const unsigned short* wsrc[WLOAD];
#pragma unroll
    for (int j = 0; j < WLOAD; j++) {
        int s = tid / (BK / 8) + j * (128 / (BK / 8));
        const unsigned short* base = w0;
        int row = r0 + s;
        if (GU) {
            int w = s / (16 * WM), i = (s / 16) % WM;
            base = i ? w1 : w0;
            row = r0 + 16 * w + s % 16;
        }
        wsrc[j] = base + (unsigned long long)min(row, nrows - 1) * K;
    }
    int wcol = (tid % (BK / 8)) * 8, xcol = (tid % (BK / 4)) * 4;
    int ktiles = (K + BK - 1) / BK;
    int chunks = (n + 7) >> 3, xrows = chunks * 8;
    if (tid < n) outRow[tid] = pairs ? pairs[begin + tid] : begin + tid;
    const float* xsrc[XLOAD];
#pragma unroll
    for (int j = 0; j < XLOAD; j++) {
        int t = min(tid / (BK / 4) + j * (128 / (BK / 4)), n - 1);
        int in = pairs ? pairs[begin + t] / div : begin + t;
        xsrc[j] = x + (unsigned long long)in * K;
    }
    {
        auto load = [&](int kt) {
            unsigned char* st = smem + (kt % S) * L::stage;
            unsigned short* ws = reinterpret_cast<unsigned short*>(st);
            float* xs = reinterpret_cast<float*>(st + L::wbytes);
            int k0 = kt * BK;
#pragma unroll
            for (int j = 0; j < WLOAD; j++) {
                int s = tid / (BK / 8) + j * (128 / (BK / 8)), k = k0 + wcol;
                afmoe_mma_copy(ws + s * WS + wcol, wsrc[j] + (k < K ? k : 0), k < K);
            }
#pragma unroll
            for (int j = 0; j < XLOAD; j++) {
                int r = tid / (BK / 4) + j * (128 / (BK / 4)), k = k0 + xcol;
                if (r < xrows) afmoe_mma_copy(xs + r * XS + xcol, xsrc[j] + (k < K ? k : 0), k < K);
            }
        };

        float acc[WM][TOK / 8][4];
#pragma unroll
        for (int i = 0; i < WM; i++)
#pragma unroll
            for (int c = 0; c < TOK / 8; c++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[i][c][e] = 0.0f;

#pragma unroll
        for (int s = 0; s < S - 1; s++) {
            if (s < ktiles) load(s);
            afmoe_mma_commit();
        }
        for (int kt = 0; kt < ktiles; kt++) {
            afmoe_mma_wait<S - 2>();
            __syncthreads();
            if (kt + S - 1 < ktiles) load(kt + S - 1);
            afmoe_mma_commit();
            const unsigned char* st = smem + (kt % S) * L::stage;
            const unsigned short* ws = reinterpret_cast<const unsigned short*>(st);
            const float* xs = reinterpret_cast<const float*>(st + L::wbytes);
            if (chunks == TOK / 8) {
#pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    unsigned a[WM][4];
#pragma unroll
                    for (int i = 0; i < WM; i++) {
                        const unsigned short* p = ws + (warp * 16 * WM + i * 16 + g) * WS + kk + 2 * q;
                        a[i][0] = *reinterpret_cast<const unsigned*>(p);
                        a[i][1] = *reinterpret_cast<const unsigned*>(p + 8 * WS);
                        a[i][2] = *reinterpret_cast<const unsigned*>(p + 8);
                        a[i][3] = *reinterpret_cast<const unsigned*>(p + 8 * WS + 8);
                    }
#pragma unroll
                    for (int c = 0; c < TOK / 8; c++) {
                        const float* p = xs + (c * 8 + g) * XS + kk + 2 * q;
                        float2 v0 = *reinterpret_cast<const float2*>(p);
                        float2 v1 = *reinterpret_cast<const float2*>(p + 8);
                        unsigned b0 = afmoe_mma_pack(v0.x, v0.y), b1 = afmoe_mma_pack(v1.x, v1.y);
#pragma unroll
                        for (int i = 0; i < WM; i++) afmoe_mma(acc[i][c], a[i], b0, b1);
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    unsigned a[WM][4];
#pragma unroll
                    for (int i = 0; i < WM; i++) {
                        const unsigned short* p = ws + (warp * 16 * WM + i * 16 + g) * WS + kk + 2 * q;
                        a[i][0] = *reinterpret_cast<const unsigned*>(p);
                        a[i][1] = *reinterpret_cast<const unsigned*>(p + 8 * WS);
                        a[i][2] = *reinterpret_cast<const unsigned*>(p + 8);
                        a[i][3] = *reinterpret_cast<const unsigned*>(p + 8 * WS + 8);
                    }
#pragma unroll
                    for (int c = 0; c < TOK / 8; c++) {
                        if (c == 0 || c < chunks) {
                            const float* p = xs + (c * 8 + g) * XS + kk + 2 * q;
                            float2 v0 = *reinterpret_cast<const float2*>(p);
                            float2 v1 = *reinterpret_cast<const float2*>(p + 8);
                            unsigned b0 = afmoe_mma_pack(v0.x, v0.y), b1 = afmoe_mma_pack(v1.x, v1.y);
#pragma unroll
                            for (int i = 0; i < WM; i++) afmoe_mma(acc[i][c], a[i], b0, b1);
                        }
                    }
                }
            }
        }
        afmoe_mma_wait<0>();
        // With K = 0 the loop runs no barrier, so this one orders outRow.
        __syncthreads();

        // acc[i][c][2*h + e] is shared row (tile i, g + 8h), token 8c + 2q + e.
#pragma unroll
        for (int c = 0; c < TOK / 8; c++) {
            if (c >= chunks) continue;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                int t = c * 8 + 2 * q + e;
                if (t >= n) continue;
                unsigned long long o = (unsigned long long)outRow[t] * ostride;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    if (GU) {
                        int row = r0 + warp * 16 + g + 8 * h;
                        if (row < nrows) out[o + row] = afmoe_mma_swiglu(acc[0][c][2 * h + e], acc[1][c][2 * h + e]);
                    } else {
#pragma unroll
                        for (int i = 0; i < WM; i++) {
                            int row = r0 + warp * 16 * WM + i * 16 + g + 8 * h;
                            float v = acc[i][c][2 * h + e];
                            if (row < nrows) out[o + row] = round ? afmoe_mma_round(v) : v;
                        }
                    }
                }
            }
        }
    }
}

// AFMoEMMALinear is AfmoeLinearTokens and AFMoELinearTokensBF16: out (tokens
// rows of stride rows) is w (rows x cols) times x (tokens rows of stride
// cols), rounded to BF16 when round is set. Block (x, y) computes rows
// [64*WM*y, ...) of tokens [AFMOE_MMA_TOK*x, ...); blocks of the same rows
// are adjacent in launch order.
template <int WM>
__device__ __forceinline__ void afmoe_mma_linear(
    const unsigned short* w, const float* x, float* out, int rows, int cols, int tokens, int round
) {
    extern __shared__ __align__(16) unsigned char afmoe_mma_smem[];
    int r0 = blockIdx.y * afmoe_mma_layout<WM>::rows, t0 = blockIdx.x * AFMOE_MMA_TOK;
    if (blockDim.x != 128 || r0 >= rows || t0 >= tokens) return;
    afmoe_mma_tile<WM, false>(w, w, r0, rows, cols, x, nullptr, t0, min(AFMOE_MMA_TOK, tokens - t0), 1,
                              out, rows, round, afmoe_mma_smem);
}

extern "C" __global__ void __launch_bounds__(128) AFMoEMMALinear64(
    const unsigned short* w, const float* x, float* out, int rows, int cols, int tokens, int round
) {
    afmoe_mma_linear<1>(w, x, out, rows, cols, tokens, round);
}

extern "C" __global__ void __launch_bounds__(128) AFMoEMMALinear128(
    const unsigned short* w, const float* x, float* out, int rows, int cols, int tokens, int round
) {
    afmoe_mma_linear<2>(w, x, out, rows, cols, tokens, round);
}

// AFMoEMMALinear4 is AFMoEMMALinear128 with round set for four matrices
// that read the same x: wi (rowsi x cols) into outi (tokens rows of stride
// rowsi). Block (x, y) computes 128-row tile y of the matrices' row tiles
// in order.
extern "C" __global__ void __launch_bounds__(128) AFMoEMMALinear4(
    const unsigned short* w0, const unsigned short* w1, const unsigned short* w2, const unsigned short* w3,
    float* out0, float* out1, float* out2, float* out3,
    int rows0, int rows1, int rows2, int rows3, const float* x, int cols, int tokens
) {
    extern __shared__ __align__(16) unsigned char afmoe_mma_smem[];
    const unsigned short* w[4] = {w0, w1, w2, w3};
    float* out[4] = {out0, out1, out2, out3};
    int rows[4] = {rows0, rows1, rows2, rows3};
    int tile = blockIdx.y, i = 0;
    for (; i < 3 && tile >= (rows[i] + 127) / 128; i++) tile -= (rows[i] + 127) / 128;
    int r0 = tile * 128, t0 = blockIdx.x * AFMOE_MMA_TOK;
    if (blockDim.x != 128 || r0 >= rows[i] || t0 >= tokens) return;
    afmoe_mma_tile<2, false>(w[i], w[i], r0, rows[i], cols, x, nullptr, t0, min(AFMOE_MMA_TOK, tokens - t0), 1,
                             out[i], rows[i], 1, afmoe_mma_smem);
}

// AFMoEMMAGateUp is AFMoEMLPGateUpTokensBF16: activation (tokens rows of
// stride intermediate) is the SwiGLU of gate and up (intermediate x hidden)
// times x (tokens rows of stride hidden). Block (x, y) computes rows
// [64y, ...) of tokens [AFMOE_MMA_TOK*x, ...).
extern "C" __global__ void __launch_bounds__(128) AFMoEMMAGateUp(
    const float* x, const unsigned short* gate, const unsigned short* up,
    float* activation, int hidden, int intermediate, int tokens
) {
    extern __shared__ __align__(16) unsigned char afmoe_mma_smem[];
    int p0 = blockIdx.y * 64, t0 = blockIdx.x * AFMOE_MMA_TOK;
    if (blockDim.x != 128 || p0 >= intermediate || t0 >= tokens) return;
    afmoe_mma_tile<2, true>(gate, up, p0, intermediate, hidden, x, nullptr, t0, min(AFMOE_MMA_TOK, tokens - t0), 1,
                            activation, intermediate, 1, afmoe_mma_smem);
}

// afmoe_mma_routes sets begin and n to the routes of block (x, e) of a
// routed kernel: x = tile*passes + pass takes routes [AFMOE_MMA_TOK*pass,
// ...) of those bucketed to expert e. It reports whether there are any.
__device__ __forceinline__ bool afmoe_mma_routes(const int* offsets, int passes, int& begin, int& n) {
    int pass = blockIdx.x % passes, expert = blockIdx.y;
    if (blockDim.x != 128 || expert >= 128) return false;
    begin = offsets[expert] + pass * AFMOE_MMA_TOK;
    n = min(offsets[expert + 1] - begin, AFMOE_MMA_TOK);
    return n > 0;
}

// AFMoEMMARoutedGateUp is AFMoESelectedGateUpTokensBF16: block (x, e)
// computes activation rows [64*(x/passes), ...) for routes
// [AFMOE_MMA_TOK*(x%passes), ...) of those bucketed to expert e. passes
// covers the most routes an expert can have. Route r reads x row r/top_k.
// Each weight is read from memory about once.
extern "C" __global__ void __launch_bounds__(128) AFMoEMMARoutedGateUp(
    const float* x, const unsigned long long* gate_table, const unsigned long long* up_table,
    const int* offsets, const int* pairs, float* activation, int hidden, int intermediate, int top_k, int passes
) {
    extern __shared__ __align__(16) unsigned char afmoe_mma_smem[];
    int p0 = blockIdx.x / passes * 64, begin, n;
    if (p0 >= intermediate || !afmoe_mma_routes(offsets, passes, begin, n)) return;
    afmoe_mma_tile<2, true>(reinterpret_cast<const unsigned short*>(gate_table[blockIdx.y]),
                            reinterpret_cast<const unsigned short*>(up_table[blockIdx.y]), p0, intermediate, hidden,
                            x, pairs, begin, n, top_k, activation, intermediate, 1, afmoe_mma_smem);
}

// AFMoEMMARoutedDown is AFMoESelectedDownTokensBF16: block (x, e) computes
// output rows [128*(x/passes), ...) for routes [AFMOE_MMA_TOK*(x%passes),
// ...) of those bucketed to expert e. Route r reads activation row r and
// writes output row r.
extern "C" __global__ void __launch_bounds__(128) AFMoEMMARoutedDown(
    const float* activation, const unsigned long long* down_table,
    const int* offsets, const int* pairs, float* output, int intermediate, int hidden, int passes
) {
    extern __shared__ __align__(16) unsigned char afmoe_mma_smem[];
    int r0 = blockIdx.x / passes * 128, begin, n;
    if (r0 >= hidden || !afmoe_mma_routes(offsets, passes, begin, n)) return;
    afmoe_mma_tile<2, false>(reinterpret_cast<const unsigned short*>(down_table[blockIdx.y]), nullptr, r0, hidden,
                             intermediate, activation, pairs, begin, n, 1, output, hidden, 1, afmoe_mma_smem);
}
