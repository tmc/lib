// SampleRows draws one token per row of logits; see package cudasample.
//
// Launch it SAMPLE_PASSES times in order, pass = 0 .. SAMPLE_PASSES-1, with
// grid (ceil(vocab / SAMPLE_TILE), rows) and SAMPLE_THREADS threads. A row
// whose temperature is not above 0 is left alone, so tokens[r] keeps what
// the argmax wrote. scratch holds SAMPLE_ROW_WORDS zeroed words per row;
// the last pass leaves them zeroed again, so the launches can be captured
// in a CUDA graph and replayed without a memset.
//
// stats, when not null, receives SAMPLE_STAT_WORDS words per sampled row:
// the key of the largest value, the key threshold of the top-k and top-p
// filters (0 when neither is on), the number of tokens the draw considered
// (those at or above the threshold that pass min_p), and flags (bit 0: the
// row kept its argmax token; bit 1: written). The count is a sum of
// integers, so it does not depend on the order blocks run in. Greedy rows
// are not written.

#define SAMPLE_THREADS 256
#define SAMPLE_TILE 4096
#define SAMPLE_PASSES 6
#define SAMPLE_ROW_WORDS 1088
#define SAMPLE_STAT_WORDS 4

// Row scratch, in 32-bit words.
#define SR_PMASS 0      // 256 u64: fixed-point mass per digit, top-p search
#define SR_PCOUNT 512   // 256 u32: tokens per digit, top-p search
#define SR_KCOUNT 768   // 256 u32: tokens per digit, top-k search
#define SR_BEST 1024    // u64: largest (score key, ~index) of the draw
#define SR_PABOVE 1026  // u64: mass above the top-p search's bucket
#define SR_PLIMIT 1028  // u64: top_p times the total mass
#define SR_ARRIVED 1030 // u32: blocks done with this pass
#define SR_VMAX 1031    // u32: key of the largest value; 0 if none
#define SR_KPREFIX 1032 // u32: key bits fixed by the top-k search
#define SR_PPREFIX 1033 // u32: key bits fixed by the top-p search
#define SR_KABOVE 1034  // u32: tokens above the top-k search's bucket
#define SR_FLAGS 1035   // u32: 1 if the row keeps its argmax token
#define SR_STATE 1024
#define SR_STATE_WORDS 64

extern "C" {

struct SampleRowParams {
    unsigned long long seed;
    unsigned long long step;
    float temperature;
    float top_p;
    float min_p;
    int top_k;
};

__device__ __forceinline__ void sample_philox(unsigned long long seed, unsigned long long offset, unsigned long long subseq, unsigned int out[4]) {
    unsigned int c0 = (unsigned int)offset, c1 = (unsigned int)(offset >> 32);
    unsigned int c2 = (unsigned int)subseq, c3 = (unsigned int)(subseq >> 32);
    unsigned int k0 = (unsigned int)seed, k1 = (unsigned int)(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        unsigned long long p0 = 0xD2511F53ull * (unsigned long long)c0;
        unsigned long long p1 = 0xCD9E8D57ull * (unsigned long long)c2;
        unsigned int hi0 = (unsigned int)(p0 >> 32), lo0 = (unsigned int)p0;
        unsigned int hi1 = (unsigned int)(p1 >> 32), lo1 = (unsigned int)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// sample_key maps a float to an unsigned key of the same order.
__device__ __forceinline__ unsigned int sample_key(float v) {
    unsigned int b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float sample_value(unsigned int k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// sample_load reads token i's value: the logit times x_scale[r]*w_scale[i]
// when either scale is given, with -0 made +0. It returns false for NaN and
// negative infinity, which are never drawn.
__device__ __forceinline__ bool sample_load(const float* row, const float* w_scale, float sx, bool scaled, int i, float* out) {
    float v = row[i];
    if (scaled) v *= sx * (w_scale ? w_scale[i] : 1.0f);
    if (!(v > -__int_as_float(0x7f800000))) return false;
    if (v == 0.0f) v = 0.0f;
    *out = v;
    return true;
}

__device__ __forceinline__ unsigned long long sample_mass(float q) {
    return (unsigned long long)(q * 1099511627776.0f);
}

// sample_block_max returns, in thread 0, the block's largest v.
__device__ __forceinline__ unsigned long long sample_block_max(unsigned long long v, unsigned long long* sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long w = __shfl_xor_sync(0xffffffffu, v, o);
        v = w > v ? w : v;
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = lane < SAMPLE_THREADS / 32 ? sh[lane] : 0ull;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            unsigned long long w = __shfl_xor_sync(0xffffffffu, v, o);
            v = w > v ? w : v;
        }
    }
    return v;
}

// sample_select picks the digit of a radix-select pass: the lowest
// non-empty digit whose bins above it, plus *above, weigh at most limit.
// It adds the weight of the bins above the chosen digit to *above.
__device__ unsigned int sample_select(const volatile unsigned int* count, const volatile unsigned long long* weight, unsigned long long limit, unsigned long long* above) {
    unsigned long long run = *above;
    unsigned int chosen = 0;
    unsigned long long chosenAbove = run;
    for (int d = 255; d >= 0; --d) {
        if (count[d] == 0) continue;
        if (run > limit) break;
        chosen = (unsigned int)d;
        chosenAbove = run;
        run += weight ? weight[d] : (unsigned long long)count[d];
    }
    *above = chosenAbove;
    return chosen;
}

__global__ void __launch_bounds__(SAMPLE_THREADS) SampleRows(
    const float* __restrict__ logits,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const SampleRowParams* __restrict__ params,
    unsigned int* __restrict__ scratch,
    int* __restrict__ tokens,
    int vocab,
    int pass,
    unsigned int* __restrict__ stats) {
    __shared__ unsigned long long s_pmass[256];
    __shared__ unsigned int s_pcount[256];
    __shared__ unsigned int s_kcount[256];
    __shared__ unsigned long long s_red[SAMPLE_THREADS / 32];
    __shared__ int s_last;
    __shared__ unsigned int s_kept;

    const int r = blockIdx.y, tid = threadIdx.x;
    const SampleRowParams P = params[r];
    const float T = P.temperature;
    if (!(T > 0.0f)) return;
    const bool k_on = P.top_k > 0 && P.top_k < vocab;
    const bool p_on = P.top_p > 0.0f && P.top_p < 1.0f;
    const bool m_on = P.min_p > 0.0f;
    if (pass >= 1 && pass <= 4 && !k_on && !p_on) return;

    unsigned int* st = scratch + (long long)r * SAMPLE_ROW_WORDS;
    volatile unsigned int* vst = st;
    const float* row = logits + (long long)r * vocab;
    const bool scaled = x_scale != 0 || w_scale != 0;
    const float sx = x_scale ? x_scale[r] : 1.0f;
    const int begin = blockIdx.x * SAMPLE_TILE;
    const int end = min(vocab, begin + SAMPLE_TILE);
    const bool degenerate = pass > 0 && (st[SR_FLAGS] & 1u);
    const float vmax = pass > 0 ? sample_value(st[SR_VMAX]) : 0.0f;

    if (pass == 0) {
        if (stats && blockIdx.x == 0 && tid == 0) stats[r * SAMPLE_STAT_WORDS + 2] = 0;
        unsigned long long best = 0;
        for (int i = begin + tid; i < end; i += SAMPLE_THREADS) {
            float v;
            if (sample_load(row, w_scale, sx, scaled, i, &v)) {
                unsigned long long k = sample_key(v);
                best = k > best ? k : best;
            }
        }
        best = sample_block_max(best, s_red);
        if (tid == 0 && best) atomicMax(st + SR_VMAX, (unsigned int)best);
    } else if (pass <= 4) {
        const int shift = 32 - 8 * pass;
        const unsigned int hi = pass == 1 ? 0u : 0xffffffffu << (shift + 8);
        for (int b = tid; b < 256; b += SAMPLE_THREADS) {
            s_pmass[b] = 0;
            s_pcount[b] = 0;
            s_kcount[b] = 0;
        }
        __syncthreads();
        if (!degenerate) {
            const unsigned int kprefix = st[SR_KPREFIX], pprefix = st[SR_PPREFIX];
            for (int i = begin + tid; i < end; i += SAMPLE_THREADS) {
                float v;
                if (!sample_load(row, w_scale, sx, scaled, i, &v)) continue;
                unsigned int key = sample_key(v), d = (key >> shift) & 255u;
                if (k_on && (key & hi) == kprefix) atomicAdd(&s_kcount[d], 1u);
                if (p_on && (key & hi) == pprefix) {
                    atomicAdd(&s_pcount[d], 1u);
                    atomicAdd(&s_pmass[d], sample_mass(expf((v - vmax) / T)));
                }
            }
        }
        __syncthreads();
        unsigned long long* pmass = (unsigned long long*)(st + SR_PMASS);
        for (int b = tid; b < 256; b += SAMPLE_THREADS) {
            if (s_kcount[b]) atomicAdd(st + SR_KCOUNT + b, s_kcount[b]);
            if (s_pcount[b]) {
                atomicAdd(st + SR_PCOUNT + b, s_pcount[b]);
                atomicAdd(pmass + b, s_pmass[b]);
            }
        }
    } else {
        unsigned long long best = 0;
        if (tid == 0) s_kept = 0;
        __syncthreads();
        if (!degenerate) {
            const unsigned int kt = k_on ? st[SR_KPREFIX] : 0u, pt = p_on ? st[SR_PPREFIX] : 0u;
            const unsigned int thr = kt > pt ? kt : pt;
            for (int g = begin / 4 + tid; 4 * g < end; g += SAMPLE_THREADS) {
                unsigned int w[4];
                sample_philox(P.seed, P.step, (unsigned long long)g, w);
                #pragma unroll
                for (int lane = 0; lane < 4; ++lane) {
                    int i = 4 * g + lane;
                    float v;
                    if (i >= end || !sample_load(row, w_scale, sx, scaled, i, &v)) continue;
                    if (sample_key(v) < thr) continue;
                    float x = (v - vmax) / T;
                    if (m_on && expf(x) < P.min_p) continue;
                    if (stats) atomicAdd(&s_kept, 1u);
                    float u = ((float)(w[lane] >> 9) + 0.5f) * (1.0f / 8388608.0f);
#ifdef SAMPLE_TEST_NO_NOISE
                    // Test hook: no noise, so equal logits tie exactly and
                    // the index tie-break decides.
                    float s = x + 0.0f * u;
#else
                    float s = x + -logf(-logf(u));
#endif
                    if (s == 0.0f) s = 0.0f;
                    unsigned long long packed = ((unsigned long long)sample_key(s) << 32) | (0xffffffffu - (unsigned int)i);
                    best = packed > best ? packed : best;
                }
            }
        }
        best = sample_block_max(best, s_red);
        if (tid == 0 && best) atomicMax((unsigned long long*)(st + SR_BEST), best);
        if (stats && tid == 0 && s_kept) atomicAdd(stats + r * SAMPLE_STAT_WORDS + 2, s_kept);
    }

    // The last block of the row to finish the pass reduces it.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(st + SR_ARRIVED, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if (pass == 0) {
        if (tid == 0) {
            unsigned int k = vst[SR_VMAX];
            if (k == 0 || sample_value(k) == __int_as_float(0x7f800000)) st[SR_FLAGS] = 1u;
            st[SR_ARRIVED] = 0;
        }
        return;
    }
    if (pass <= 4) {
        const int shift = 32 - 8 * pass;
        volatile unsigned long long* pmass = (volatile unsigned long long*)(st + SR_PMASS);
        if (tid == 0 && !degenerate) {
            if (k_on) {
                unsigned long long above = vst[SR_KABOVE];
                unsigned int d = sample_select(vst + SR_KCOUNT, 0, (unsigned long long)(P.top_k - 1), &above);
                st[SR_KPREFIX] |= d << shift;
                st[SR_KABOVE] = (unsigned int)above;
            }
            if (p_on) {
                unsigned long long* lim = (unsigned long long*)(st + SR_PLIMIT);
                if (pass == 1) {
                    unsigned long long z = 0;
                    for (int b = 0; b < 256; ++b) z += pmass[b];
                    *lim = (unsigned long long)((double)P.top_p * (double)z);
                }
                unsigned long long* pabove = (unsigned long long*)(st + SR_PABOVE);
                unsigned long long above = *pabove;
                unsigned int d = sample_select(vst + SR_PCOUNT, pmass, *lim, &above);
                st[SR_PPREFIX] |= d << shift;
                *pabove = above;
            }
        }
        __syncthreads();
        for (int w = tid; w < SR_STATE; w += SAMPLE_THREADS) st[w] = 0;
        if (tid == 0) st[SR_ARRIVED] = 0;
        return;
    }
    if (tid == 0) {
        unsigned long long packed = *(volatile unsigned long long*)(st + SR_BEST);
        if (!degenerate && packed) tokens[r] = (int)(0xffffffffu - (unsigned int)packed);
        if (stats) {
            unsigned int* o = stats + r * SAMPLE_STAT_WORDS;
            const unsigned int kt = k_on ? vst[SR_KPREFIX] : 0u, pt = p_on ? vst[SR_PPREFIX] : 0u;
            o[0] = vst[SR_VMAX];
            o[1] = kt > pt ? kt : pt;
            o[3] = 2u | (degenerate ? 1u : 0u);
        }
    }
    __syncthreads();
    for (int w = SR_STATE + tid; w < SR_STATE + SR_STATE_WORDS; w += SAMPLE_THREADS) st[w] = 0;
}

} // extern "C"
