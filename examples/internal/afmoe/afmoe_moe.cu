#include "afmoe_tile.cuh"

// Scalar-token AFMoE baseline. BF16 weights are read directly from the original
// shards. Activation buffers are float32 storage for BF16-rounded values.
// Launch projection blocks with exactly 128 threads. This source is independent
// of the Llama kernels; no existing fused MoE semantics are assumed.

#define AFMOE_MAX_EXPERTS 256

__device__ __forceinline__ float afmoe_moe_widen(unsigned short x) {
    return __uint_as_float((unsigned int)x << 16);
}

__device__ __forceinline__ float afmoe_moe_round(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return __uint_as_float(u & 0xffff0000u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// Fixed 128-thread reduction. Distinct rounding/reduction order from a BLAS
// implementation is an explicit native-fidelity question, not host proof.
// Levels >= 32 reduce in shared memory; levels 16..1 use warp shuffles in
// warp 0 with the same pairwise addition tree, returning the sum on thread 0.
__device__ __forceinline__ float afmoe_moe_dot(
    const float* x, const unsigned short* w, int n, float* scratch
) {
    int t = threadIdx.x;
    float sum = 0.0f;
    for (int j = t; j < n; j += 128) {
        sum = __fadd_rn(sum, __fmul_rn(x[j], afmoe_moe_widen(w[j])));
    }
    scratch[t] = sum;
    __syncthreads();
    if (t < 32) {
        sum = __fadd_rn(__fadd_rn(scratch[t], scratch[t + 64]), __fadd_rn(scratch[t + 32], scratch[t + 96]));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
        }
    }
    return sum;
}

// afmoe_moe_dot2 computes two afmoe_moe_dot reductions over the same input x
// in one pass and one barrier. scratch holds 256 floats. Thread 0 receives
// both sums.
__device__ __forceinline__ void afmoe_moe_dot2(
    const float* x, const unsigned short* w0, const unsigned short* w1, int n,
    float* scratch, float& sum0, float& sum1
) {
    int t = threadIdx.x;
    float s0 = 0.0f, s1 = 0.0f;
    for (int j = t; j < n; j += 128) {
        float xj = x[j];
        s0 = __fadd_rn(s0, __fmul_rn(xj, afmoe_moe_widen(w0[j])));
        s1 = __fadd_rn(s1, __fmul_rn(xj, afmoe_moe_widen(w1[j])));
    }
    scratch[t] = s0;
    scratch[128 + t] = s1;
    __syncthreads();
    if (t < 32) {
        s0 = __fadd_rn(__fadd_rn(scratch[t], scratch[t + 64]), __fadd_rn(scratch[t + 32], scratch[t + 96]));
        s1 = __fadd_rn(__fadd_rn(scratch[128 + t], scratch[128 + t + 64]), __fadd_rn(scratch[128 + t + 32], scratch[128 + t + 96]));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 = __fadd_rn(s0, __shfl_down_sync(0xffffffffu, s0, offset));
            s1 = __fadd_rn(s1, __shfl_down_sync(0xffffffffu, s1, offset));
        }
    }
    sum0 = s0;
    sum1 = s1;
}

extern "C" __global__ void AFMoERouterLinearBF16(
    const float* x, const unsigned short* w, float* logits,
    int hidden, int experts
) {
    int e = blockIdx.x;
    if (blockDim.x != 128 || e >= experts) return;
    __shared__ float scratch[128];
    float sum = afmoe_moe_dot(x, w + (unsigned long long)e * hidden, hidden, scratch);
    if (threadIdx.x == 0) logits[e] = afmoe_moe_round(sum);
}

// Bias affects selection, not normalized weights. Launch one block of exactly
// 128 threads; thread e owns expert e (and e+128 when experts > 128). Exact
// selection-score ties choose the smaller expert ID; torch.topk does not
// specify this tie policy. An expert's rank is the number of experts ahead of
// it in (selection descending, ID ascending) order. Finite inputs give non-NaN
// selection scores, so this is a strict total order and the experts of rank
// below top_k, by rank, are the serial greedy top-k.
__device__ __forceinline__ void afmoe_moe_route(
    const float* logits, const float* bias, int* ids, float* weights, int* fault,
    int experts, int top_k, int normalize, float epsilon, float scale
) {
    if (blockDim.x != 128 || experts < 1 || experts > AFMOE_MAX_EXPERTS ||
        top_k < 1 || top_k > experts) return;
    __shared__ float selection[AFMOE_MAX_EXPERTS];
    __shared__ float chosen[AFMOE_MAX_EXPERTS];
    int tid = threadIdx.x;
    int bad = 0;
    for (int e = tid; e < experts; e += 128) {
        if (!isfinite(logits[e]) || (bias && !isfinite(bias[e]))) {
            bad = 1;
        } else {
            float score = 1.0f / (1.0f + expf(-logits[e]));
            selection[e] = __fadd_rn(score, bias ? bias[e] : 0.0f);
        }
    }
    // A fault writes neither IDs nor weights.
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(fault, 1);
        return;
    }
    for (int e = tid; e < experts; e += 128) {
        float s = selection[e];
        int rank = 0;
        for (int o = 0; o < experts; o++) {
            float t = selection[o];
            rank += t > s || (t == s && o < e);
        }
        if (rank < top_k) {
            ids[rank] = e;
            chosen[rank] = 1.0f / (1.0f + expf(-logits[e]));
        }
    }
    __syncthreads();
    if (tid >= top_k) return;
    float sum = 0.0f;
    for (int k = 0; k < top_k; k++) sum = __fadd_rn(sum, chosen[k]);
    float denominator = __fadd_rn(sum, epsilon);
    for (int k = tid; k < top_k; k += 128) {
        float weight = normalize ? chosen[k] / denominator : chosen[k];
        weights[k] = __fmul_rn(weight, scale);
    }
}

extern "C" __global__ void AFMoERoute(
    const float* logits, const float* bias, int* ids, float* weights, int* fault,
    int experts, int top_k, int normalize, float epsilon, float scale
) {
    if (blockIdx.x != 0) return;
    afmoe_moe_route(logits, bias, ids, weights, fault, experts, top_k, normalize, epsilon, scale);
}

__device__ __forceinline__ float afmoe_moe_swiglu(float gate, float up) {
    // Each linear returns BF16. SiLU is one BF16-producing operation, followed
    // by a separate BF16-producing multiply, as in the pinned model source.
    gate = afmoe_moe_round(gate);
    up = afmoe_moe_round(up);
    float silu = afmoe_moe_round(gate / (1.0f + expf(-gate)));
    return afmoe_moe_round(__fmul_rn(silu, up));
}

extern "C" __global__ void AFMoEMLPGateUpBF16(
    const float* x, const unsigned short* gate, const unsigned short* up,
    float* activation, int hidden, int intermediate
) {
    int row = blockIdx.x;
    if (blockDim.x != 128 || row >= intermediate) return;
    __shared__ float scratch[256];
    float g, u;
    unsigned long long off = (unsigned long long)row * hidden;
    afmoe_moe_dot2(x, gate + off, up + off, hidden, scratch, g, u);
    if (threadIdx.x == 0) activation[row] = afmoe_moe_swiglu(g, u);
}

extern "C" __global__ void AFMoEMLPDownBF16(
    const float* activation, const unsigned short* down, float* output,
    int intermediate, int hidden
) {
    int row = blockIdx.x;
    if (blockDim.x != 128 || row >= hidden) return;
    __shared__ float scratch[128];
    float sum = afmoe_moe_dot(activation, down + (unsigned long long)row * intermediate,
                             intermediate, scratch);
    if (threadIdx.x == 0) output[row] = afmoe_moe_round(sum);
}

// Pointer tables contain device addresses in expert-ID order, with no
// contiguous full-model repacking. grid.y is the selected-route index.
extern "C" __global__ void AFMoESelectedGateUpBF16(
    const float* x, const unsigned long long* gate_table,
    const unsigned long long* up_table, const int* ids, float* activation,
    int hidden, int intermediate, int top_k, int* fault
) {
    int row = blockIdx.x, route = blockIdx.y;
    if (blockDim.x != 128 || row >= intermediate || route >= top_k) return;
    int expert = ids[route];
    if (expert < 0 || expert >= 128) {
        if (threadIdx.x == 0) atomicOr(fault, 2);
        return;
    }
    const unsigned short* gate = reinterpret_cast<const unsigned short*>(gate_table[expert]);
    const unsigned short* up = reinterpret_cast<const unsigned short*>(up_table[expert]);
    __shared__ float scratch[256];
    float g, u;
    unsigned long long off = (unsigned long long)row * hidden;
    afmoe_moe_dot2(x, gate + off, up + off, hidden, scratch, g, u);
    if (threadIdx.x == 0) {
        activation[(unsigned long long)route * intermediate + row] = afmoe_moe_swiglu(g, u);
    }
}

extern "C" __global__ void AFMoESelectedDownBF16(
    const float* activation, const unsigned long long* down_table,
    const int* ids, float* output, int intermediate, int hidden, int top_k, int* fault
) {
    int row = blockIdx.x, route = blockIdx.y;
    if (blockDim.x != 128 || row >= hidden || route >= top_k) return;
    if (ids[route] < 0 || ids[route] >= 128) {
        if (threadIdx.x == 0) atomicOr(fault, 2);
        return;
    }
    const unsigned short* down = reinterpret_cast<const unsigned short*>(down_table[ids[route]]);
    __shared__ float scratch[128];
    float sum = afmoe_moe_dot(activation + (unsigned long long)route * intermediate,
                             down + (unsigned long long)row * intermediate,
                             intermediate, scratch);
    if (threadIdx.x == 0) output[(unsigned long long)route * hidden + row] = afmoe_moe_round(sum);
}

// wide=0 rounds every expert-ID-ordered addition to BF16; wide=1 accumulates
// the already BF16-weighted contributions in FP32 and rounds the final sum.
// Neither is asserted to be the universal scatter_add policy of all backends.
// The block cooperatively validates and orders the token's routes in shared
// memory once, then each thread accumulates its hidden element.
__device__ __forceinline__ void afmoe_moe_combine_block(
    const float* shared, const float* outputs, const int* ids,
    const float* weights, float* output, int hidden, int top_k, int wide, int* fault
) {
    if (blockDim.x != 128 || blockIdx.x * blockDim.x >= hidden || top_k < 1 || top_k > AFMOE_MAX_EXPERTS) return;
    __shared__ int s_id[AFMOE_MAX_EXPERTS], order[AFMOE_MAX_EXPERTS], selected, invalid;
    __shared__ float s_w[AFMOE_MAX_EXPERTS];
    int r = threadIdx.x;
    if (top_k <= 32) {
        if (r < 32) {
            int id = r < top_k ? ids[r] : AFMOE_MAX_EXPERTS;
            float w = r < top_k ? weights[r] : 0.0f;
            unsigned bad = __ballot_sync(0xffffffffu, r < top_k && (id < 0 || id >= AFMOE_MAX_EXPERTS || !isfinite(w)));
            if (bad) {
                if (r == 0) {
                    invalid = 1;
                    selected = 0;
                }
            } else {
                unsigned peers = __match_any_sync(0xffffffffu, id);
                bool first = r < top_k && (peers & ((1u << r) - 1)) == 0;
                unsigned first_mask = __ballot_sync(0xffffffffu, first);
                s_id[r] = first ? id : AFMOE_MAX_EXPERTS;
                __syncwarp();
                if (first) {
                    int pos = 0;
                    for (int o = 0; o < top_k; o++) pos += s_id[o] < id;
                    order[pos] = r;
                    s_w[pos] = w;
                }
                if (r == 0) {
                    invalid = 0;
                    selected = __popc(first_mask);
                }
            }
        }
    } else if (top_k <= 128) {
        int id = r < top_k ? ids[r] : AFMOE_MAX_EXPERTS;
        float w = r < top_k ? weights[r] : 0.0f;
        int bad = r < top_k && (id < 0 || id >= AFMOE_MAX_EXPERTS || !isfinite(w));
        s_id[r] = id;
        int any_bad = __syncthreads_or(bad);
        if (r == 0) {
            invalid = any_bad;
            selected = 0;
        }
        __syncthreads();
        if (!any_bad) {
            int dup = 0;
            if (r < top_k) {
                for (int o = 0; o < r; o++) dup |= s_id[o] == id;
            }
            __syncthreads();
            if (r < top_k && dup) s_id[r] = AFMOE_MAX_EXPERTS;
            __syncthreads();
            if (r < top_k && !dup) {
                int pos = 0;
                for (int o = 0; o < top_k; o++) pos += s_id[o] < id;
                order[pos] = r;
                s_w[pos] = w;
                atomicAdd(&selected, 1);
            }
        }
    } else {
        int bad = 0;
        for (int i = r; i < top_k; i += 128) {
            int id = ids[i];
            float w = weights[i];
            bad |= (id < 0 || id >= AFMOE_MAX_EXPERTS || !isfinite(w));
            s_id[i] = id;
        }
        int any_bad = __syncthreads_or(bad);
        if (r == 0) {
            invalid = any_bad;
            selected = 0;
        }
        __syncthreads();
        if (!any_bad) {
            for (int i = r; i < top_k; i += 128) {
                int id = s_id[i];
                int dup = 0;
                for (int o = 0; o < i; o++) dup |= ids[o] == id;
                if (dup) s_id[i] = AFMOE_MAX_EXPERTS;
            }
            __syncthreads();
            for (int i = r; i < top_k; i += 128) {
                int id = s_id[i];
                if (id < AFMOE_MAX_EXPERTS) {
                    int pos = 0;
                    for (int o = 0; o < top_k; o++) pos += s_id[o] < id;
                    order[pos] = i;
                    s_w[pos] = weights[i];
                    atomicAdd(&selected, 1);
                }
            }
        }
    }
    __syncthreads();
    int j = blockIdx.x * blockDim.x + r;
    if (j >= hidden) return;
    float sum = shared[j];
    if (!isfinite(sum)) { atomicOr(fault, 4); return; }
    if (invalid) { atomicOr(fault, 2); return; }
    for (int k = 0; k < top_k; k++) {
        if (k == selected) { atomicOr(fault, 2); return; }
        int best = order[k];
        float contribution = afmoe_moe_round(__fmul_rn(outputs[(unsigned long long)best * hidden + j], s_w[k]));
        sum = __fadd_rn(sum, contribution);
        if (!wide) sum = afmoe_moe_round(sum);
        if (!isfinite(sum)) { atomicOr(fault, 4); return; }
    }
    output[j] = afmoe_moe_round(sum);
}

extern "C" __global__ void AFMoECombine(
    const float* shared, const float* outputs, const int* ids,
    const float* weights, float* output, int hidden, int top_k, int wide, int* fault
) {
    afmoe_moe_combine_block(shared, outputs, ids, weights, output, hidden, top_k, wide, fault);
}

// Every composite MoE emission starts with this kernel on the same ordered
// execution stream. The caller must inspect fault after synchronization.
extern "C" __global__ void AFMoEClearFault(int* fault) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *fault = 0;
}

// Prompt-batched kernels. Each computes, for every token, the value the
// scalar-token kernel above computes: thread l is afmoe_moe_dot's lane l for
// a tile of rows and tokens, with the same per-lane order and reduction tree
// (see afmoe_tile.cuh). Launch them with exactly 128 threads.

// AFMOE_PAIRS is the gate/up row pairs per block: its AFMOE_TILE_ROWS weight
// rows are AFMOE_PAIRS gate rows and the same AFMOE_PAIRS up rows.
#define AFMOE_PAIRS (AFMOE_TILE_ROWS / 2)

// afmoe_moe_gate_up computes gate/up rows [p0, p0+AFMOE_PAIRS) of inputs
// x + xoff[t] and leaves gate (pair p, input t) in result[p*T + t] and up in
// result[(AFMOE_PAIRS+p)*T + t].
__device__ __forceinline__ void afmoe_moe_gate_up(
    const float* x, const unsigned (&xoff)[AFMOE_TILE_TOKENS],
    const unsigned short* gate, const unsigned short* up, const unsigned (&woff)[AFMOE_TILE_ROWS],
    int hidden, float* scratch, float* result
) {
    float acc[AFMOE_TILE_ROWS][AFMOE_TILE_TOKENS];
    afmoe_tile_dot<128, AFMOE_TILE_ROWS, AFMOE_TILE_TOKENS, 2, true>(gate, up, woff, x, xoff, hidden, acc);
    afmoe_tile_reduce<128>(acc, scratch, result);
}

// afmoe_moe_pair_offsets sets the weight offsets of gate/up pairs
// [p0, p0+AFMOE_PAIRS) of a matrix with intermediate rows of hidden.
__device__ __forceinline__ void afmoe_moe_pair_offsets(
    unsigned (&woff)[AFMOE_TILE_ROWS], int p0, int intermediate, int hidden
) {
    unsigned pairs[AFMOE_PAIRS];
    afmoe_tile_offsets(pairs, p0, intermediate, hidden);
#pragma unroll
    for (int p = 0; p < AFMOE_PAIRS; p++) woff[p] = woff[AFMOE_PAIRS + p] = pairs[p];
}

// AFMoELinearTokensBF16 is AFMoERouterLinearBF16 and AFMoEMLPDownBF16 (the
// same rounded dot product) for tokens token-major rows of x (stride cols)
// into out (stride rows). Block (blockIdx.x, blockIdx.y) computes tokens
// [AFMOE_TILE_TOKENS*blockIdx.x, ...) of rows [AFMOE_TILE_ROWS*blockIdx.y, ...).
extern "C" __global__ void __launch_bounds__(128, 4) AFMoELinearTokensBF16(
    const float* x, const unsigned short* w, float* out, int cols, int rows, int tokens
) {
    const int R = AFMOE_TILE_ROWS, T = AFMOE_TILE_TOKENS;
    int t0 = blockIdx.x * T, r0 = blockIdx.y * R;
    if (blockDim.x != 128 || t0 >= tokens || r0 >= rows) return;
    unsigned woff[R], xoff[T];
    afmoe_tile_offsets(woff, r0, rows, cols);
    afmoe_tile_offsets(xoff, t0, tokens, cols);
    float acc[R][T];
    afmoe_tile_dot<128, R, T, 1, true>(w, w, woff, x, xoff, cols, acc);
    __shared__ float scratch[AFMOE_TILE_SCRATCH];
    __shared__ float result[R * T];
    afmoe_tile_reduce<128>(acc, scratch, result);
    int r = threadIdx.x / T, t = threadIdx.x % T;
    if (threadIdx.x < R * T && r0 + r < rows && t0 + t < tokens)
        out[(unsigned long long)(t0 + t) * rows + r0 + r] = afmoe_moe_round(result[threadIdx.x]);
}

// AFMoEMLPGateUpTokensBF16 is AFMoEMLPGateUpBF16 for tokens token-major rows
// of x (stride hidden) into activation (stride intermediate). Block
// (blockIdx.x, blockIdx.y) computes tokens [AFMOE_TILE_TOKENS*blockIdx.x, ...)
// of rows [AFMOE_PAIRS*blockIdx.y, ...).
extern "C" __global__ void __launch_bounds__(128, 4) AFMoEMLPGateUpTokensBF16(
    const float* x, const unsigned short* gate, const unsigned short* up,
    float* activation, int hidden, int intermediate, int tokens
) {
    const int T = AFMOE_TILE_TOKENS;
    int t0 = blockIdx.x * T, p0 = blockIdx.y * AFMOE_PAIRS;
    if (blockDim.x != 128 || t0 >= tokens || p0 >= intermediate) return;
    unsigned woff[AFMOE_TILE_ROWS], xoff[T];
    afmoe_moe_pair_offsets(woff, p0, intermediate, hidden);
    afmoe_tile_offsets(xoff, t0, tokens, hidden);
    __shared__ float scratch[AFMOE_TILE_SCRATCH];
    __shared__ float result[AFMOE_TILE_ROWS * T];
    afmoe_moe_gate_up(x, xoff, gate, up, woff, hidden, scratch, result);
    int p = threadIdx.x / T, t = threadIdx.x % T;
    if (threadIdx.x < AFMOE_PAIRS * T && p0 + p < intermediate && t0 + t < tokens)
        activation[(unsigned long long)(t0 + t) * intermediate + p0 + p] =
            afmoe_moe_swiglu(result[threadIdx.x], result[AFMOE_PAIRS * T + threadIdx.x]);
}

// AFMoERouteTokens is AFMoERoute for token blockIdx.x: logits row t (stride
// experts) selects ids and weights row t (stride top_k).
extern "C" __global__ void AFMoERouteTokens(
    const float* logits, const float* bias, int* ids, float* weights, int* fault,
    int experts, int top_k, int normalize, float epsilon, float scale, int tokens
) {
    int t = blockIdx.x;
    if (t >= tokens) return;
    afmoe_moe_route(logits + (unsigned long long)t * experts, bias,
                    ids + (unsigned long long)t * top_k, weights + (unsigned long long)t * top_k,
                    fault, experts, top_k, normalize, epsilon, scale);
}

// AFMoEBucketRoutes groups the n routes in ids (route r = token*top_k +
// slot) by expert. Expert e's routes are pairs[offsets[e]:offsets[e+1]], in
// ascending route order; offsets[experts] is the number of valid routes. An ID
// outside [0, experts) sets fault bit 2 and is left out. Launch one block of
// exactly 128 threads. The block counts the routes of each expert, scans the
// counts into offsets, then places 128 routes at a time: a route's place in
// its bucket is the bucket's cursor plus the routes of the same expert
// before it in the chunk, counted by warp match and per-warp counts.
extern "C" __global__ void AFMoEBucketRoutes(
    const int* ids, int n, int* offsets, int* pairs, int* fault, int experts
) {
    if (blockIdx.x != 0 || blockDim.x != 128 || experts < 1 || experts > AFMOE_MAX_EXPERTS) return;
    if (experts <= 128) {
        __shared__ int counts[128], cursor[128], warpTotal[4], warpCount[4][128];
        int e = threadIdx.x, lane = e & 31, warp = e >> 5;
        counts[e] = 0;
#pragma unroll
        for (int w = 0; w < 4; w++) warpCount[w][e] = 0;
        __syncthreads();
        int invalid = 0;
        for (int r = e; r < n; r += 128) {
            int id = ids[r];
            if (id >= 0 && id < experts) atomicAdd(&counts[id], 1);
            else invalid = 1;
        }
        if (__syncthreads_or(invalid) && e == 0) atomicOr(fault, 2);
        int count = e < experts ? counts[e] : 0;
        int scan = count;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int v = __shfl_up_sync(0xffffffffu, scan, d);
            if (lane >= d) scan += v;
        }
        if (lane == 31) warpTotal[warp] = scan;
        __syncthreads();
        int offset = scan - count;
        for (int w = 0; w < warp; w++) offset += warpTotal[w];
        if (e < experts) offsets[e] = offset;
        if (e == experts - 1) offsets[experts] = offset + count;
        cursor[e] = offset;
        __syncthreads();
        for (int base = 0; base < n; base += 128) {
            int r = base + e;
            int id = r < n ? ids[r] : -1;
            bool valid = id >= 0 && id < experts;
            unsigned peers = __match_any_sync(0xffffffffu, valid ? id : -1);
            int rank = __popc(peers & ((1u << lane) - 1));
            if (valid && rank == 0) warpCount[warp][id] = __popc(peers);
            __syncthreads();
            if (valid) {
                int place = cursor[id] + rank;
                for (int w = 0; w < warp; w++) place += warpCount[w][id];
                pairs[place] = r;
            }
            __syncthreads();
            int advance = 0;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                advance += warpCount[w][e];
                warpCount[w][e] = 0;
            }
            cursor[e] += advance;
            __syncthreads();
        }
        return;
    }
    __shared__ int counts[AFMOE_MAX_EXPERTS];
    int invalid = 0;
    for (int e = threadIdx.x; e < experts; e += 128) {
        int count = 0;
        for (int r = 0; r < n; r++) {
            int id = ids[r];
            count += id == e;
            invalid |= id < 0 || id >= experts;
        }
        counts[e] = count;
    }
    if (__syncthreads_or(invalid) && threadIdx.x == 0) atomicOr(fault, 2);
    for (int e = threadIdx.x; e < experts; e += 128) {
        int count = counts[e];
        int offset = 0;
        for (int o = 0; o < e; o++) offset += counts[o];
        offsets[e] = offset;
        if (e == experts - 1) offsets[experts] = offset + count;
        for (int r = 0; r < n && count > 0; r++) {
            if (ids[r] == e) {
                pairs[offset++] = r;
                count--;
            }
        }
    }
}

// AFMoESelectedGateUpTokensBF16 is AFMoESelectedGateUpBF16 for every route
// bucketed to expert blockIdx.y: route r reads x row r/top_k (stride hidden)
// and writes activation row r (stride intermediate). Block blockIdx.x
// computes rows [AFMOE_PAIRS*blockIdx.x, ...) for the expert's routes,
// AFMOE_TILE_TOKENS at a time. An expert with no routes reads none of its
// weights.
extern "C" __global__ void __launch_bounds__(128, 4) AFMoESelectedGateUpTokensBF16(
    const float* x, const unsigned long long* gate_table,
    const unsigned long long* up_table, const int* offsets, const int* pairs,
    float* activation, int hidden, int intermediate, int top_k, int experts
) {
    const int T = AFMOE_TILE_TOKENS;
    int p0 = blockIdx.x * AFMOE_PAIRS, expert = blockIdx.y;
    if (blockDim.x != 128 || p0 >= intermediate || expert < 0 || expert >= experts || experts > AFMOE_MAX_EXPERTS) return;
    int begin = offsets[expert], end = offsets[expert + 1];
    if (begin >= end) return;
    const unsigned short* gate = reinterpret_cast<const unsigned short*>(gate_table[expert]);
    const unsigned short* up = reinterpret_cast<const unsigned short*>(up_table[expert]);
    unsigned woff[AFMOE_TILE_ROWS];
    afmoe_moe_pair_offsets(woff, p0, intermediate, hidden);
    __shared__ float scratch[AFMOE_TILE_SCRATCH];
    __shared__ float result[AFMOE_TILE_ROWS * T];
    for (int first = begin; first < end; first += T) {
        unsigned xoff[T];
#pragma unroll
        for (int t = 0; t < T; t++)
            xoff[t] = (unsigned)(pairs[min(first + t, end - 1)] / top_k) * (unsigned)hidden;
        afmoe_moe_gate_up(x, xoff, gate, up, woff, hidden, scratch, result);
        int p = threadIdx.x / T, t = threadIdx.x % T;
        if (threadIdx.x < AFMOE_PAIRS * T && p0 + p < intermediate && first + t < end)
            activation[(unsigned long long)pairs[first + t] * intermediate + p0 + p] =
                afmoe_moe_swiglu(result[threadIdx.x], result[AFMOE_PAIRS * T + threadIdx.x]);
    }
}

// AFMoESelectedDownTokensBF16 is AFMoESelectedDownBF16 for every route
// bucketed to expert blockIdx.y: route r reads activation row r (stride
// intermediate) and writes output row r (stride hidden). Block blockIdx.x
// computes rows [AFMOE_TILE_ROWS*blockIdx.x, ...) for the expert's routes,
// AFMOE_TILE_TOKENS at a time.
extern "C" __global__ void __launch_bounds__(128, 4) AFMoESelectedDownTokensBF16(
    const float* activation, const unsigned long long* down_table,
    const int* offsets, const int* pairs, float* output, int intermediate, int hidden, int experts
) {
    const int R = AFMOE_TILE_ROWS, T = AFMOE_TILE_TOKENS;
    int r0 = blockIdx.x * R, expert = blockIdx.y;
    if (blockDim.x != 128 || r0 >= hidden || expert < 0 || expert >= experts || experts > AFMOE_MAX_EXPERTS) return;
    int begin = offsets[expert], end = offsets[expert + 1];
    if (begin >= end) return;
    const unsigned short* down = reinterpret_cast<const unsigned short*>(down_table[expert]);
    unsigned woff[R];
    afmoe_tile_offsets(woff, r0, hidden, intermediate);
    __shared__ float scratch[AFMOE_TILE_SCRATCH];
    __shared__ float result[R * T];
    for (int first = begin; first < end; first += T) {
        unsigned xoff[T];
#pragma unroll
        for (int t = 0; t < T; t++)
            xoff[t] = (unsigned)pairs[min(first + t, end - 1)] * (unsigned)intermediate;
        float acc[R][T];
        afmoe_tile_dot<128, R, T, 1, true>(down, down, woff, activation, xoff, intermediate, acc);
        afmoe_tile_reduce<128>(acc, scratch, result);
        int r = threadIdx.x / T, t = threadIdx.x % T;
        if (threadIdx.x < R * T && r0 + r < hidden && first + t < end)
            output[(unsigned long long)pairs[first + t] * hidden + r0 + r] = afmoe_moe_round(result[threadIdx.x]);
    }
}

// AFMoECombineTokens is AFMoECombine for token blockIdx.y: it combines shared
// row t (stride hidden) with routed rows t*top_k.. (stride hidden) by ids and
// weights row t (stride top_k) into output row t.
extern "C" __global__ void AFMoECombineTokens(
    const float* shared, const float* outputs, const int* ids,
    const float* weights, float* output, int hidden, int top_k, int wide, int* fault, int tokens
) {
    int t = blockIdx.y;
    if (t >= tokens) return;
    unsigned long long row = (unsigned long long)t * hidden;
    unsigned long long route = (unsigned long long)t * top_k;
    afmoe_moe_combine_block(shared + row, outputs + route * hidden, ids + route, weights + route,
                            output + row, hidden, top_k, wide, fault);
}

// Opt-in Tensor Core m16n8k16 BF16 grouped-MoE prefill kernels
// (selected only when LLAMA_AFMOE_PREFILL_MMA=1 / AFMOE_PREFILL_MMA=1).
// Default prefill and decode paths do not launch these kernels.

__device__ __forceinline__ unsigned short afmoe_moe_f32_to_bf16_bits(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return (unsigned short)(u >> 16);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ unsigned int afmoe_moe_pack_bf16x2(unsigned short lo, unsigned short hi) {
    return ((unsigned int)lo) | (((unsigned int)hi) << 16);
}

__device__ __forceinline__ unsigned int afmoe_moe_load_a_pair(const float* row, int k_pair, int cols) {
    if (!row) return 0u;
    if (k_pair + 1 < cols && ((cols & 1) == 0)) {
        float2 v = *reinterpret_cast<const float2*>(row + k_pair);
        return afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v.x), afmoe_moe_f32_to_bf16_bits(v.y));
    }
    unsigned short lo = (k_pair < cols) ? afmoe_moe_f32_to_bf16_bits(row[k_pair]) : 0u;
    unsigned short hi = (k_pair + 1 < cols) ? afmoe_moe_f32_to_bf16_bits(row[k_pair + 1]) : 0u;
    return afmoe_moe_pack_bf16x2(lo, hi);
}

__device__ __forceinline__ unsigned int afmoe_moe_load_b_pair(const unsigned short* row, int k_pair, int cols) {
    if (!row) return 0u;
    if (k_pair + 1 < cols && ((cols & 1) == 0)) {
        return *reinterpret_cast<const unsigned int*>(row + k_pair);
    }
    unsigned short lo = (k_pair < cols) ? row[k_pair] : 0u;
    unsigned short hi = (k_pair + 1 < cols) ? row[k_pair + 1] : 0u;
    return afmoe_moe_pack_bf16x2(lo, hi);
}

__device__ __forceinline__ void afmoe_moe_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1, int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)lane;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int n0 = tid_in_group << 1;
    int n1 = n0 + 1;
#pragma unroll
    for (int t = 0; t < 4; t++) {
        unsigned int a_lo_m0 = __shfl_sync(0xffffffffu, a0, (group_id << 2) | t);
        unsigned int a_lo_m1 = __shfl_sync(0xffffffffu, a1, (group_id << 2) | t);
        unsigned int b_lo_n0 = __shfl_sync(0xffffffffu, b0, (n0 << 2) | t);
        unsigned int b_lo_n1 = __shfl_sync(0xffffffffu, b0, (n1 << 2) | t);
        for (int p = 0; p < 2; p++) {
            int shift = p << 4;
            float am0 = afmoe_moe_widen((unsigned short)(a_lo_m0 >> shift));
            float am1 = afmoe_moe_widen((unsigned short)(a_lo_m1 >> shift));
            float bn0 = afmoe_moe_widen((unsigned short)(b_lo_n0 >> shift));
            float bn1 = afmoe_moe_widen((unsigned short)(b_lo_n1 >> shift));
            d0 = __fadd_rn(d0, __fmul_rn(am0, bn0));
            d1 = __fadd_rn(d1, __fmul_rn(am0, bn1));
            d2 = __fadd_rn(d2, __fmul_rn(am1, bn0));
            d3 = __fadd_rn(d3, __fmul_rn(am1, bn1));
        }
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
        unsigned int a_hi_m0 = __shfl_sync(0xffffffffu, a2, (group_id << 2) | t);
        unsigned int a_hi_m1 = __shfl_sync(0xffffffffu, a3, (group_id << 2) | t);
        unsigned int b_hi_n0 = __shfl_sync(0xffffffffu, b1, (n0 << 2) | t);
        unsigned int b_hi_n1 = __shfl_sync(0xffffffffu, b1, (n1 << 2) | t);
        for (int p = 0; p < 2; p++) {
            int shift = p << 4;
            float am0 = afmoe_moe_widen((unsigned short)(a_hi_m0 >> shift));
            float am1 = afmoe_moe_widen((unsigned short)(a_hi_m1 >> shift));
            float bn0 = afmoe_moe_widen((unsigned short)(b_hi_n0 >> shift));
            float bn1 = afmoe_moe_widen((unsigned short)(b_hi_n1 >> shift));
            d0 = __fadd_rn(d0, __fmul_rn(am0, bn0));
            d1 = __fadd_rn(d1, __fmul_rn(am0, bn1));
            d2 = __fadd_rn(d2, __fmul_rn(am1, bn0));
            d3 = __fadd_rn(d3, __fmul_rn(am1, bn1));
        }
    }
#endif
}

// afmoe_moe_load_b_k32 loads 32 BF16 weights (64 contiguous bytes across the 4
// threads of group_id) via 128-bit __ldg(uint4) and transposes the 4x4 uint32
// matrix in registers across tid_in_group=0..3 using 4 butterfly shuffles,
// producing the m16n8k16 B fragments for two consecutive K=16 steps with zero
// shared-memory traffic.
__device__ __forceinline__ void afmoe_moe_load_b_k32(
    const unsigned short* __restrict__ w_base, int gn, int rows, int k_chunk, int cols,
    int tid_in_group, unsigned int& b0_ks0, unsigned int& b1_ks0, unsigned int& b0_ks1, unsigned int& b1_ks1
) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    int gk = k_chunk + (tid_in_group << 3);
    if (gn < rows) {
        const unsigned short* r = w_base + (unsigned long long)gn * cols;
        if (gk + 8 <= cols && ((cols & 7) == 0)) {
            v = __ldg(reinterpret_cast<const uint4*>(r + gk));
        } else {
            v.x = afmoe_moe_load_b_pair(r, gk, cols);
            v.y = afmoe_moe_load_b_pair(r, gk + 2, cols);
            v.z = afmoe_moe_load_b_pair(r, gk + 4, cols);
            v.w = afmoe_moe_load_b_pair(r, gk + 6, cols);
        }
    }
    bool odd = (tid_in_group & 1) != 0;
    unsigned int g0 = __shfl_xor_sync(0xffffffffu, odd ? v.x : v.y, 1);
    unsigned int c0 = odd ? g0 : v.x;
    unsigned int c1 = odd ? v.y : g0;
    unsigned int g1 = __shfl_xor_sync(0xffffffffu, odd ? v.z : v.w, 1);
    unsigned int c2 = odd ? g1 : v.z;
    unsigned int c3 = odd ? v.w : g1;

    bool hi = (tid_in_group & 2) != 0;
    unsigned int g2 = __shfl_xor_sync(0xffffffffu, hi ? c0 : c2, 2);
    unsigned int g3 = __shfl_xor_sync(0xffffffffu, hi ? c1 : c3, 2);
    b0_ks0 = hi ? g2 : c0;
    b1_ks0 = hi ? g3 : c1;
    b0_ks1 = hi ? c2 : g2;
    b1_ks1 = hi ? c3 : g3;
}

__device__ __forceinline__ void afmoe_moe_kahan_add4(
    float& s0, float& c0, float v0,
    float& s1, float& c1, float v1,
    float& s2, float& c2, float v2,
    float& s3, float& c3, float v3
) {
    float y0 = __fadd_rn(v0, -c0); float t0 = __fadd_rn(s0, y0); c0 = __fadd_rn(__fadd_rn(t0, -s0), -y0); s0 = t0;
    float y1 = __fadd_rn(v1, -c1); float t1 = __fadd_rn(s1, y1); c1 = __fadd_rn(__fadd_rn(t1, -s1), -y1); s1 = t1;
    float y2 = __fadd_rn(v2, -c2); float t2 = __fadd_rn(s2, y2); c2 = __fadd_rn(__fadd_rn(t2, -s2), -y2); s2 = t2;
    float y3 = __fadd_rn(v3, -c3); float t3 = __fadd_rn(s3, y3); c3 = __fadd_rn(__fadd_rn(t3, -s3), -y3); s3 = t3;
}

// AFMoESelectedGateUpMMATokensBF16 computes the grouped-MoE gate+up+SwiGLU
// projection using CTA-tiled (BM=32, BN=32, BK=32) coalesced float4 activation
// shared-memory staging (2.5 KiB/CTA), 128-bit __ldg(uint4) weight streaming
// with 4-lane butterfly register transpose reused across two M=16 token tiles,
// and gridDim.z token-tile splitting to eliminate tail-wave stalls on skewed
// hot experts (52-110 routes/expert).
// Grid: ((intermediate + 31) / 32, experts, tokenZ), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) AFMoESelectedGateUpMMATokensBF16(
    const float* x, const unsigned long long* gate_table,
    const unsigned long long* up_table, const int* offsets, const int* pairs,
    float* activation, int hidden, int intermediate, int top_k, int experts
) {
    int expert = blockIdx.y;
    if (blockDim.x != 128 || expert < 0 || expert >= experts || experts > AFMOE_MAX_EXPERTS || hidden <= 0 || intermediate <= 0 || top_k <= 0) return;
    int begin = offsets[expert], end = offsets[expert + 1];
    int m_first = begin + (int)blockIdx.z * 32;
    if (m_first >= end) return;

    int cta_n_base = blockIdx.x * 32;
    if (cta_n_base >= intermediate) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int warp_n_base = cta_n_base + warp_id * 8;
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int gn = warp_n_base + group_id;

    const unsigned short* gate_w = reinterpret_cast<const unsigned short*>(gate_table[expert]);
    const unsigned short* up_w = reinterpret_cast<const unsigned short*>(up_table[expert]);

    __shared__ const float* smem_x_rows[32];
    __shared__ unsigned int smem_a[32][18];

    int a_m = tid >> 3;
    int a_u32 = (tid & 7) << 1;
    int m_stride = (int)gridDim.z * 32;

    for (int m_start = m_first; m_start < end; m_start += m_stride) {
        bool has_m1 = (m_start + 16 < end);
        if (tid < 32) {
            int rp = m_start + tid;
            smem_x_rows[tid] = (rp < end) ? (x + (unsigned long long)(pairs[rp] / top_k) * hidden) : 0;
        }
        __syncthreads();

        float g0_0 = 0.0f, g1_0 = 0.0f, g2_0 = 0.0f, g3_0 = 0.0f;
        float g0_0_c = 0.0f, g1_0_c = 0.0f, g2_0_c = 0.0f, g3_0_c = 0.0f;
        float u0_0 = 0.0f, u1_0 = 0.0f, u2_0 = 0.0f, u3_0 = 0.0f;
        float u0_0_c = 0.0f, u1_0_c = 0.0f, u2_0_c = 0.0f, u3_0_c = 0.0f;
        float g0_1 = 0.0f, g1_1 = 0.0f, g2_1 = 0.0f, g3_1 = 0.0f;
        float g0_1_c = 0.0f, g1_1_c = 0.0f, g2_1_c = 0.0f, g3_1_c = 0.0f;
        float u0_1 = 0.0f, u1_1 = 0.0f, u2_1 = 0.0f, u3_1 = 0.0f;
        float u0_1_c = 0.0f, u1_1_c = 0.0f, u2_1_c = 0.0f, u3_1_c = 0.0f;

        const float* x_row0 = smem_x_rows[a_m];
        const float* x_row1 = smem_x_rows[a_m + 16];

        for (int k_chunk = 0; k_chunk < hidden; k_chunk += 32) {
            int gk_a = k_chunk + (a_u32 << 1);
            unsigned int w0 = 0u, w1 = 0u;
            if (x_row0) {
                if (gk_a + 4 <= hidden && ((hidden & 3) == 0)) {
                    float4 v = __ldg(reinterpret_cast<const float4*>(x_row0 + gk_a));
                    w0 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v.x), afmoe_moe_f32_to_bf16_bits(v.y));
                    w1 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v.z), afmoe_moe_f32_to_bf16_bits(v.w));
                } else {
                    w0 = afmoe_moe_load_a_pair(x_row0, gk_a, hidden);
                    w1 = afmoe_moe_load_a_pair(x_row0, gk_a + 2, hidden);
                }
            }
            smem_a[a_m][a_u32] = w0;
            smem_a[a_m][a_u32 + 1] = w1;

            if (has_m1) {
                unsigned int w2 = 0u, w3 = 0u;
                if (x_row1) {
                    if (gk_a + 4 <= hidden && ((hidden & 3) == 0)) {
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(x_row1 + gk_a));
                        w2 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v1.x), afmoe_moe_f32_to_bf16_bits(v1.y));
                        w3 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v1.z), afmoe_moe_f32_to_bf16_bits(v1.w));
                    } else {
                        w2 = afmoe_moe_load_a_pair(x_row1, gk_a, hidden);
                        w3 = afmoe_moe_load_a_pair(x_row1, gk_a + 2, hidden);
                    }
                }
                smem_a[a_m + 16][a_u32] = w2;
                smem_a[a_m + 16][a_u32 + 1] = w3;
            }

            unsigned int gb0_ks0, gb1_ks0, gb0_ks1, gb1_ks1;
            unsigned int ub0_ks0, ub1_ks0, ub0_ks1, ub1_ks1;
            afmoe_moe_load_b_k32(gate_w, gn, intermediate, k_chunk, hidden, tid_in_group, gb0_ks0, gb1_ks0, gb0_ks1, gb1_ks1);
            afmoe_moe_load_b_k32(up_w, gn, intermediate, k_chunk, hidden, tid_in_group, ub0_ks0, ub1_ks0, ub0_ks1, ub1_ks1);

            __syncthreads();

            float cg0_0 = 0.0f, cg1_0 = 0.0f, cg2_0 = 0.0f, cg3_0 = 0.0f;
            float cu0_0 = 0.0f, cu1_0 = 0.0f, cu2_0 = 0.0f, cu3_0 = 0.0f;
            float cg0_1 = 0.0f, cg1_1 = 0.0f, cg2_1 = 0.0f, cg3_1 = 0.0f;
            float cu0_1 = 0.0f, cu1_1 = 0.0f, cu2_1 = 0.0f, cu3_1 = 0.0f;

            unsigned int a0_0 = smem_a[group_id][tid_in_group];
            unsigned int a1_0 = smem_a[group_id + 8][tid_in_group];
            unsigned int a2_0 = smem_a[group_id][tid_in_group + 4];
            unsigned int a3_0 = smem_a[group_id + 8][tid_in_group + 4];

            afmoe_moe_mma_m16n8k16_bf16(cg0_0, cg1_0, cg2_0, cg3_0, a0_0, a1_0, a2_0, a3_0, gb0_ks0, gb1_ks0, lane);
            afmoe_moe_mma_m16n8k16_bf16(cu0_0, cu1_0, cu2_0, cu3_0, a0_0, a1_0, a2_0, a3_0, ub0_ks0, ub1_ks0, lane);

            if (has_m1) {
                unsigned int a0_m1_0 = smem_a[group_id + 16][tid_in_group];
                unsigned int a1_m1_0 = smem_a[group_id + 24][tid_in_group];
                unsigned int a2_m1_0 = smem_a[group_id + 16][tid_in_group + 4];
                unsigned int a3_m1_0 = smem_a[group_id + 24][tid_in_group + 4];

                afmoe_moe_mma_m16n8k16_bf16(cg0_1, cg1_1, cg2_1, cg3_1, a0_m1_0, a1_m1_0, a2_m1_0, a3_m1_0, gb0_ks0, gb1_ks0, lane);
                afmoe_moe_mma_m16n8k16_bf16(cu0_1, cu1_1, cu2_1, cu3_1, a0_m1_0, a1_m1_0, a2_m1_0, a3_m1_0, ub0_ks0, ub1_ks0, lane);
            }

            if (k_chunk + 16 < hidden) {
                unsigned int a0_1 = smem_a[group_id][tid_in_group + 8];
                unsigned int a1_1 = smem_a[group_id + 8][tid_in_group + 8];
                unsigned int a2_1 = smem_a[group_id][tid_in_group + 12];
                unsigned int a3_1 = smem_a[group_id + 8][tid_in_group + 12];

                afmoe_moe_mma_m16n8k16_bf16(cg0_0, cg1_0, cg2_0, cg3_0, a0_1, a1_1, a2_1, a3_1, gb0_ks1, gb1_ks1, lane);
                afmoe_moe_mma_m16n8k16_bf16(cu0_0, cu1_0, cu2_0, cu3_0, a0_1, a1_1, a2_1, a3_1, ub0_ks1, ub1_ks1, lane);

                if (has_m1) {
                    unsigned int a0_m1_1 = smem_a[group_id + 16][tid_in_group + 8];
                    unsigned int a1_m1_1 = smem_a[group_id + 24][tid_in_group + 8];
                    unsigned int a2_m1_1 = smem_a[group_id + 16][tid_in_group + 12];
                    unsigned int a3_m1_1 = smem_a[group_id + 24][tid_in_group + 12];

                    afmoe_moe_mma_m16n8k16_bf16(cg0_1, cg1_1, cg2_1, cg3_1, a0_m1_1, a1_m1_1, a2_m1_1, a3_m1_1, gb0_ks1, gb1_ks1, lane);
                    afmoe_moe_mma_m16n8k16_bf16(cu0_1, cu1_1, cu2_1, cu3_1, a0_m1_1, a1_m1_1, a2_m1_1, a3_m1_1, ub0_ks1, ub1_ks1, lane);
                }
            }
            afmoe_moe_kahan_add4(g0_0, g0_0_c, cg0_0, g1_0, g1_0_c, cg1_0, g2_0, g2_0_c, cg2_0, g3_0, g3_0_c, cg3_0);
            afmoe_moe_kahan_add4(u0_0, u0_0_c, cu0_0, u1_0, u1_0_c, cu1_0, u2_0, u2_0_c, cu2_0, u3_0, u3_0_c, cu3_0);
            if (has_m1) {
                afmoe_moe_kahan_add4(g0_1, g0_1_c, cg0_1, g1_1, g1_1_c, cg1_1, g2_1, g2_1_c, cg2_1, g3_1, g3_1_c, cg3_1);
                afmoe_moe_kahan_add4(u0_1, u0_1_c, cu0_1, u1_1, u1_1_c, cu1_1, u2_1, u2_1_c, cu2_1, u3_1, u3_1_c, cu3_1);
            }
            __syncthreads();
        }

        if (warp_n_base < intermediate) {
            int n0 = warp_n_base + (tid_in_group << 1);
            int n1 = n0 + 1;
            int r_pos0 = m_start + group_id;
            int r_pos1 = m_start + group_id + 8;
            if (r_pos0 < end) {
                float* act0 = activation + (unsigned long long)pairs[r_pos0] * intermediate;
                if (n0 < intermediate) act0[n0] = afmoe_moe_swiglu(g0_0, u0_0);
                if (n1 < intermediate) act0[n1] = afmoe_moe_swiglu(g1_0, u1_0);
            }
            if (r_pos1 < end) {
                float* act1 = activation + (unsigned long long)pairs[r_pos1] * intermediate;
                if (n0 < intermediate) act1[n0] = afmoe_moe_swiglu(g2_0, u2_0);
                if (n1 < intermediate) act1[n1] = afmoe_moe_swiglu(g3_0, u3_0);
            }
            if (has_m1) {
                int r_pos2 = m_start + 16 + group_id;
                int r_pos3 = m_start + 24 + group_id;
                if (r_pos2 < end) {
                    float* act2 = activation + (unsigned long long)pairs[r_pos2] * intermediate;
                    if (n0 < intermediate) act2[n0] = afmoe_moe_swiglu(g0_1, u0_1);
                    if (n1 < intermediate) act2[n1] = afmoe_moe_swiglu(g1_1, u1_1);
                }
                if (r_pos3 < end) {
                    float* act3 = activation + (unsigned long long)pairs[r_pos3] * intermediate;
                    if (n0 < intermediate) act3[n0] = afmoe_moe_swiglu(g2_1, u2_1);
                    if (n1 < intermediate) act3[n1] = afmoe_moe_swiglu(g3_1, u3_1);
                }
            }
        }
        __syncthreads();
    }
}

// AFMoESelectedDownMMATokensBF16 computes the grouped-MoE down_proj
// projection using CTA-tiled (BM=32, BN=32, BK=32) coalesced float4 activation
// shared-memory staging (2.5 KiB/CTA), 128-bit __ldg(uint4) weight streaming
// with 4-lane butterfly register transpose reused across two M=16 token tiles,
// and gridDim.z token-tile splitting to eliminate tail-wave stalls on skewed
// hot experts.
// Grid: ((hidden + 31) / 32, experts, tokenZ), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) AFMoESelectedDownMMATokensBF16(
    const float* activation, const unsigned long long* down_table,
    const int* offsets, const int* pairs, float* output, int intermediate, int hidden, int experts
) {
    int expert = blockIdx.y;
    if (blockDim.x != 128 || expert < 0 || expert >= experts || experts > AFMOE_MAX_EXPERTS || intermediate <= 0 || hidden <= 0) return;
    int begin = offsets[expert], end = offsets[expert + 1];
    int m_first = begin + (int)blockIdx.z * 32;
    if (m_first >= end) return;

    int cta_n_base = blockIdx.x * 32;
    if (cta_n_base >= hidden) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int warp_n_base = cta_n_base + warp_id * 8;
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int gn = warp_n_base + group_id;

    const unsigned short* down_w = reinterpret_cast<const unsigned short*>(down_table[expert]);

    __shared__ const float* smem_act_rows[32];
    __shared__ unsigned int smem_a[32][18];

    int a_m = tid >> 3;
    int a_u32 = (tid & 7) << 1;
    int m_stride = (int)gridDim.z * 32;

    for (int m_start = m_first; m_start < end; m_start += m_stride) {
        bool has_m1 = (m_start + 16 < end);
        if (tid < 32) {
            int rp = m_start + tid;
            smem_act_rows[tid] = (rp < end) ? (activation + (unsigned long long)pairs[rp] * intermediate) : 0;
        }
        __syncthreads();

        float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
        float d0_0_c = 0.0f, d1_0_c = 0.0f, d2_0_c = 0.0f, d3_0_c = 0.0f;
        float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
        float d0_1_c = 0.0f, d1_1_c = 0.0f, d2_1_c = 0.0f, d3_1_c = 0.0f;

        const float* act_row0 = smem_act_rows[a_m];
        const float* act_row1 = smem_act_rows[a_m + 16];

        for (int k_chunk = 0; k_chunk < intermediate; k_chunk += 32) {
            int gk_a = k_chunk + (a_u32 << 1);
            unsigned int w0 = 0u, w1 = 0u;
            if (act_row0) {
                if (gk_a + 4 <= intermediate && ((intermediate & 3) == 0)) {
                    float4 v = __ldg(reinterpret_cast<const float4*>(act_row0 + gk_a));
                    w0 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v.x), afmoe_moe_f32_to_bf16_bits(v.y));
                    w1 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v.z), afmoe_moe_f32_to_bf16_bits(v.w));
                } else {
                    w0 = afmoe_moe_load_a_pair(act_row0, gk_a, intermediate);
                    w1 = afmoe_moe_load_a_pair(act_row0, gk_a + 2, intermediate);
                }
            }
            smem_a[a_m][a_u32] = w0;
            smem_a[a_m][a_u32 + 1] = w1;

            if (has_m1) {
                unsigned int w2 = 0u, w3 = 0u;
                if (act_row1) {
                    if (gk_a + 4 <= intermediate && ((intermediate & 3) == 0)) {
                        float4 v1 = __ldg(reinterpret_cast<const float4*>(act_row1 + gk_a));
                        w2 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v1.x), afmoe_moe_f32_to_bf16_bits(v1.y));
                        w3 = afmoe_moe_pack_bf16x2(afmoe_moe_f32_to_bf16_bits(v1.z), afmoe_moe_f32_to_bf16_bits(v1.w));
                    } else {
                        w2 = afmoe_moe_load_a_pair(act_row1, gk_a, intermediate);
                        w3 = afmoe_moe_load_a_pair(act_row1, gk_a + 2, intermediate);
                    }
                }
                smem_a[a_m + 16][a_u32] = w2;
                smem_a[a_m + 16][a_u32 + 1] = w3;
            }

            unsigned int b0_ks0, b1_ks0, b0_ks1, b1_ks1;
            afmoe_moe_load_b_k32(down_w, gn, hidden, k_chunk, intermediate, tid_in_group, b0_ks0, b1_ks0, b0_ks1, b1_ks1);

            __syncthreads();

            float cd0_0 = 0.0f, cd1_0 = 0.0f, cd2_0 = 0.0f, cd3_0 = 0.0f;
            float cd0_1 = 0.0f, cd1_1 = 0.0f, cd2_1 = 0.0f, cd3_1 = 0.0f;

            unsigned int a0_0 = smem_a[group_id][tid_in_group];
            unsigned int a1_0 = smem_a[group_id + 8][tid_in_group];
            unsigned int a2_0 = smem_a[group_id][tid_in_group + 4];
            unsigned int a3_0 = smem_a[group_id + 8][tid_in_group + 4];

            afmoe_moe_mma_m16n8k16_bf16(cd0_0, cd1_0, cd2_0, cd3_0, a0_0, a1_0, a2_0, a3_0, b0_ks0, b1_ks0, lane);

            if (has_m1) {
                unsigned int a0_m1_0 = smem_a[group_id + 16][tid_in_group];
                unsigned int a1_m1_0 = smem_a[group_id + 24][tid_in_group];
                unsigned int a2_m1_0 = smem_a[group_id + 16][tid_in_group + 4];
                unsigned int a3_m1_0 = smem_a[group_id + 24][tid_in_group + 4];

                afmoe_moe_mma_m16n8k16_bf16(cd0_1, cd1_1, cd2_1, cd3_1, a0_m1_0, a1_m1_0, a2_m1_0, a3_m1_0, b0_ks0, b1_ks0, lane);
            }

            if (k_chunk + 16 < intermediate) {
                unsigned int a0_1 = smem_a[group_id][tid_in_group + 8];
                unsigned int a1_1 = smem_a[group_id + 8][tid_in_group + 8];
                unsigned int a2_1 = smem_a[group_id][tid_in_group + 12];
                unsigned int a3_1 = smem_a[group_id + 8][tid_in_group + 12];

                afmoe_moe_mma_m16n8k16_bf16(cd0_0, cd1_0, cd2_0, cd3_0, a0_1, a1_1, a2_1, a3_1, b0_ks1, b1_ks1, lane);

                if (has_m1) {
                    unsigned int a0_m1_1 = smem_a[group_id + 16][tid_in_group + 8];
                    unsigned int a1_m1_1 = smem_a[group_id + 24][tid_in_group + 8];
                    unsigned int a2_m1_1 = smem_a[group_id + 16][tid_in_group + 12];
                    unsigned int a3_m1_1 = smem_a[group_id + 24][tid_in_group + 12];

                    afmoe_moe_mma_m16n8k16_bf16(cd0_1, cd1_1, cd2_1, cd3_1, a0_m1_1, a1_m1_1, a2_m1_1, a3_m1_1, b0_ks1, b1_ks1, lane);
                }
            }
            afmoe_moe_kahan_add4(d0_0, d0_0_c, cd0_0, d1_0, d1_0_c, cd1_0, d2_0, d2_0_c, cd2_0, d3_0, d3_0_c, cd3_0);
            if (has_m1) {
                afmoe_moe_kahan_add4(d0_1, d0_1_c, cd0_1, d1_1, d1_1_c, cd1_1, d2_1, d2_1_c, cd2_1, d3_1, d3_1_c, cd3_1);
            }
            __syncthreads();
        }

        if (warp_n_base < hidden) {
            int n0 = warp_n_base + (tid_in_group << 1);
            int n1 = n0 + 1;
            int r_pos0 = m_start + group_id;
            int r_pos1 = m_start + group_id + 8;
            if (r_pos0 < end) {
                float* out0 = output + (unsigned long long)pairs[r_pos0] * hidden;
                if (n0 < hidden) out0[n0] = afmoe_moe_round(d0_0);
                if (n1 < hidden) out0[n1] = afmoe_moe_round(d1_0);
            }
            if (r_pos1 < end) {
                float* out1 = output + (unsigned long long)pairs[r_pos1] * hidden;
                if (n0 < hidden) out1[n0] = afmoe_moe_round(d2_0);
                if (n1 < hidden) out1[n1] = afmoe_moe_round(d3_0);
            }
            if (has_m1) {
                int r_pos2 = m_start + 16 + group_id;
                int r_pos3 = m_start + 24 + group_id;
                if (r_pos2 < end) {
                    float* out2 = output + (unsigned long long)pairs[r_pos2] * hidden;
                    if (n0 < hidden) out2[n0] = afmoe_moe_round(d0_1);
                    if (n1 < hidden) out2[n1] = afmoe_moe_round(d1_1);
                }
                if (r_pos3 < end) {
                    float* out3 = output + (unsigned long long)pairs[r_pos3] * hidden;
                    if (n0 < hidden) out3[n0] = afmoe_moe_round(d2_1);
                    if (n1 < hidden) out3[n1] = afmoe_moe_round(d3_1);
                }
            }
        }
        __syncthreads();
    }
}
