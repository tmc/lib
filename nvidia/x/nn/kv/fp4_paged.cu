// SPDX-License-Identifier: Apache-2.0

// Pages contain 128-wide rows. Each packed row is [K:64B,V:64B]; its
// scale row is [K:128/block,V:128/block]. The append map names physical rows.
// Decode follows a logical page table, solely expanding the current row in
// registers. Four warps reduce disjoint row streams via online softmax.

// Enumerator constants avoid NVRTC emitting otherwise unused global symbols.
enum : unsigned { fullWarp = 0xffffffffu };
enum : int { headSize = 128, warps = 4 };

__device__ __forceinline__ float decodeE4M3(unsigned code) {
    unsigned exponent = code >> 3;
    unsigned mantissa = code & 7u;
    return exponent ? __uint_as_float(((exponent + 120u) << 23) | (mantissa << 20))
                    : (float)mantissa * (1.0f / 512.0f);
}

__device__ __forceinline__ unsigned encodeE4M3(float value) {
    unsigned short converted;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(converted) : "f"(0.0f), "f"(value));
    return converted & 0xffu;
}

__device__ __forceinline__ float decodeE8M0(unsigned code) {
    return code ? __uint_as_float(code << 23) : __uint_as_float(0x00400000u);
}

__device__ __forceinline__ unsigned encodeE8M0(float amax) {
    unsigned bits = __float_as_uint(amax);
    int field = bits >> 23;
    int exponent = field ? field - 127 : 31 - __clz(bits) - 149;
    return (unsigned)max(0, exponent + 125);
}

__device__ __forceinline__ unsigned encodePair(float low, float high) {
    unsigned result;
    asm("{ .reg .b8 fp4; cvt.rn.satfinite.e2m1x2.f32 fp4, %1, %2; "
        "cvt.u32.u8 %0, fp4; }"
        : "=r"(result) : "f"(high), "f"(low));
    return result;
}

template <int group>
__device__ __forceinline__ void appendFP4(
    const float* source, const int* rows, unsigned char* packed,
    unsigned char* scales, int count, int capacity
) {
    constexpr int groupsPerRow = 2 * headSize / group;
    unsigned lane = threadIdx.x % group;
    // Use 64-bit indexing for the launch tail and element offsets.
    unsigned long long index = (unsigned long long)blockIdx.x * (128 / group)
                              + threadIdx.x / group;
    unsigned long long inputRow = index / groupsPerRow;
    // Groups may be invalid independently, so restrict shuffles to their
    // participating segment of the warp.
    unsigned mask = group == 32 ? fullWarp
                                : (0xffffu << ((threadIdx.x & 16u) != 0u ? 16u : 0u));
    if (inputRow >= (unsigned)count) return;
    int row = rows[inputRow];
    if ((unsigned)row >= (unsigned)capacity) return;
    float value = source[index * group + lane];
    float amax = fabsf(value);
    for (int offset = group / 2; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, offset, group));
    }
    unsigned scale = group == 16 ? encodeE4M3(__fdiv_rn(amax, 6.0f))
                                 : encodeE8M0(amax);
    float scaleValue = group == 16 ? decodeE4M3(scale) : decodeE8M0(scale);
    float scaled = amax == 0 || scaleValue == 0 ? 0.0f : value * __fdiv_rn(1.0f, scaleValue);
    float neighbor = __shfl_xor_sync(mask, scaled, 1, group);
    unsigned long long outputGroup = (unsigned long long)row * groupsPerRow + index % groupsPerRow;
    if (lane == 0) scales[outputGroup] = (unsigned char)scale;
    if ((lane & 1u) == 0u)
        packed[outputGroup * (group / 2) + lane / 2] = (unsigned char)encodePair(scaled, neighbor);
}

extern "C" __global__ void AppendPagedNVFP4(
    const float* source, const int* rows, unsigned char* packed,
    unsigned char* scales, int count, int capacity
) {
    appendFP4<16>(source, rows, packed, scales, count, capacity);
}

extern "C" __global__ void AppendPagedMXFP4(
    const float* source, const int* rows, unsigned char* packed,
    unsigned char* scales, int count, int capacity
) {
    appendFP4<32>(source, rows, packed, scales, count, capacity);
}

__device__ __forceinline__ float decodeNibble(unsigned code, float scale) {
    // Twice the magnitude of the eight E2M1 codes, packed as nibbles.
    unsigned doubled = (0xc8643210u >> ((code & 7u) * 4u)) & 15u;
    float value = (float)doubled * (0.5f * scale);
    return __uint_as_float(__float_as_uint(value) | ((code & 8u) << 28));
}

__device__ __forceinline__ unsigned loadPacked4(const unsigned char* row, int lane) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (lane < 4) {
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(row + 16 * lane));
    }
    int owner = lane / 8;
    a = __shfl_sync(fullWarp, a, owner);
    b = __shfl_sync(fullWarp, b, owner);
    c = __shfl_sync(fullWarp, c, owner);
    d = __shfl_sync(fullWarp, d, owner);
    int word = (lane / 2) % 4;
    unsigned bits = word == 0 ? a : word == 1 ? b : word == 2 ? c : d;
    return (bits >> ((lane & 1) * 16)) & 0xffffu;
}

template <int group>
__device__ __forceinline__ float4 loadRow(
    const void* packed, const unsigned char* scales, unsigned long long row,
    int lane, int plane
) {
    if (group == 0) {
        const unsigned short* src = (const unsigned short*)packed + (2 * row + plane) * headSize + lane * 4;
        return make_float4(__uint_as_float((unsigned)src[0] << 16),
                           __uint_as_float((unsigned)src[1] << 16),
                           __uint_as_float((unsigned)src[2] << 16),
                           __uint_as_float((unsigned)src[3] << 16));
    }
    constexpr int k = group == 0 ? 1 : group;
    unsigned long long offset = (2 * row + plane) * headSize;
    unsigned bits = loadPacked4((const unsigned char*)packed + offset / 2, lane);
    unsigned code = scales[(offset + lane * 4) / k];
    float scale = group == 16 ? decodeE4M3(code) : decodeE8M0(code);
    return make_float4(decodeNibble(bits, scale), decodeNibble(bits >> 4, scale),
                       decodeNibble(bits >> 8, scale), decodeNibble(bits >> 12, scale));
}

// Keep the low bits discarded by the online softmax update. A long prefix
// may contain thousands of weighted rows, even within a single split.
__device__ __forceinline__ void addWeighted(
    float& sum, float& low, float carry, float weight, float value
) {
    float a = __fmul_rn(sum, carry);
    float b = __fmul_rn(weight, value);
    float next = __fadd_rn(a, b);
    float fromB = __fsub_rn(next, a);
    float lost = __fadd_rn(__fsub_rn(a, __fsub_rn(next, fromB)), __fsub_rn(b, fromB));
    lost += fmaf(sum, carry, -a) + fmaf(weight, value, -b);
    low = fmaf(carry, low, lost);
    sum = next;
}

template <int group, bool partial = false>
__device__ __forceinline__ void decodePaged(
    const float* queries, const void* packed, const unsigned char* scales,
    const int* pages, float* outputs, int tokens, int pageSize,
    int pagesPerQuery, int pageCount
) {
    __shared__ float numerators[warps][headSize];
    __shared__ float maxima[warps];
    __shared__ float denominators[warps];
    constexpr float log2eBySqrtD = 0.12751743f;  // log2(e)/sqrt(128)
    const float neginf = __uint_as_float(0xff800000u);
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    unsigned long long query = blockIdx.x;
    const float* queryRow = queries + query * headSize + lane * 4;
    float4 q = make_float4(queryRow[0], queryRow[1], queryRow[2], queryRow[3]);
    float4 accum = make_float4(0, 0, 0, 0);
    float4 low = make_float4(0, 0, 0, 0);
    float highest = neginf;
    float sum = 0, sumLow = 0;
    int start = 0, end = pagesPerQuery;
    if (partial) {
        // Split into contiguous, nonempty page ranges. Use wide products
        // because pagesPerQuery is a checked, but otherwise arbitrary, int32.
        start = (unsigned long long)blockIdx.y * pagesPerQuery / gridDim.y;
        end = (unsigned long long)(blockIdx.y + 1) * pagesPerQuery / gridDim.y;
    }
    for (int p = start; p < end; p++) {
        int page = pages[query * pagesPerQuery + p];
        // Reject invalid pages without dereferencing. Propagate a non-finite
        // denominator to the output when the page table is corrupt.
        if ((unsigned)page >= (unsigned)pageCount) {
            sum = __uint_as_float(0x7fc00000u);
            break;
        }
        unsigned pageRows = min((unsigned)pageSize, (unsigned)tokens - (unsigned)p * pageSize);
        unsigned long long firstRow = (unsigned long long)page * pageSize;
        for (unsigned t = warp; t < pageRows; t += warps) {
            unsigned long long row = firstRow + t;
            float4 k = loadRow<group>(packed, scales, row, lane, 0);
            float dot = fmaf(q.x, k.x, fmaf(q.y, k.y, fmaf(q.z, k.z, q.w * k.w)));
            for (int delta = 16; delta > 0; delta /= 2)
                dot += __shfl_xor_sync(fullWarp, dot, delta);
            // XOR accumulation can differ in the final bit between lane pairs.
            dot = __shfl_sync(fullWarp, dot, 0) * log2eBySqrtD;
            float next = fmaxf(highest, dot);
            float carry = exp2f(highest - next);
            float weight = exp2f(dot - next);
            float4 v = loadRow<group>(packed, scales, row, lane, 1);
            if (group == 0) {
                accum.x = fmaf(weight, v.x, carry * accum.x);
                accum.y = fmaf(weight, v.y, carry * accum.y);
                accum.z = fmaf(weight, v.z, carry * accum.z);
                accum.w = fmaf(weight, v.w, carry * accum.w);
                sum = fmaf(carry, sum, weight);
            } else {
                addWeighted(accum.x, low.x, carry, weight, v.x);
                addWeighted(accum.y, low.y, carry, weight, v.y);
                addWeighted(accum.z, low.z, carry, weight, v.z);
                addWeighted(accum.w, low.w, carry, weight, v.w);
                addWeighted(sum, sumLow, carry, weight, 1.0f);
            }
            highest = next;
        }
    }
    numerators[warp][lane * 4 + 0] = group == 0 ? accum.x : accum.x + low.x;
    numerators[warp][lane * 4 + 1] = group == 0 ? accum.y : accum.y + low.y;
    numerators[warp][lane * 4 + 2] = group == 0 ? accum.z : accum.z + low.z;
    numerators[warp][lane * 4 + 3] = group == 0 ? accum.w : accum.w + low.w;
    if (lane == 0) {
        maxima[warp] = highest;
        denominators[warp] = group == 0 ? sum : sum + sumLow;
    }
    __syncthreads();
    int column = threadIdx.x;
    float maxLogit = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    // Preserve the BF16 control's original arithmetic. For FP4 combine the
    // four states without rounding at each addition.
    float numerator = 0, denominator = 0;
    double numerator64 = 0, denominator64 = 0;
    for (int w = 0; w < warps; w++) {
        float weight = exp2f(maxima[w] - maxLogit);
        if (group == 0) {
            numerator = fmaf(numerators[w][column], weight, numerator);
            denominator = fmaf(denominators[w], weight, denominator);
        } else {
            numerator64 += (double)numerators[w][column] * weight;
            denominator64 += (double)denominators[w] * weight;
        }
    }
    if (partial) {
        float* state = outputs + (query * gridDim.y + blockIdx.y) * (headSize + 2);
        state[column] = group == 0 ? numerator : (float)numerator64;
        if (column == 0) {
            state[headSize] = maxLogit;
            state[headSize + 1] = group == 0 ? denominator : (float)denominator64;
        }
    } else {
        outputs[query * headSize + column] = group == 0
            ? numerator / denominator : (float)(numerator64 / denominator64);
    }
}

extern "C" __global__ void DecodePagedNVFP4(
    const float* q, const void* packed, const unsigned char* scales, const int* pages,
    float* out, int tokens, int pageSize, int pagesPerQuery, int pageCount
) {
    decodePaged<16>(q, packed, scales, pages, out, tokens, pageSize, pagesPerQuery, pageCount);
}

extern "C" __global__ void DecodePagedMXFP4(
    const float* q, const void* packed, const unsigned char* scales, const int* pages,
    float* out, int tokens, int pageSize, int pagesPerQuery, int pageCount
) {
    decodePaged<32>(q, packed, scales, pages, out, tokens, pageSize, pagesPerQuery, pageCount);
}

extern "C" __global__ void DecodePartialPagedNVFP4(
    const float* q, const void* packed, const unsigned char* scales, const int* pages,
    float* out, int tokens, int pageSize, int pagesPerQuery, int pageCount
) {
    decodePaged<16, true>(q, packed, scales, pages, out, tokens, pageSize, pagesPerQuery, pageCount);
}

extern "C" __global__ void DecodePartialPagedMXFP4(
    const float* q, const void* packed, const unsigned char* scales, const int* pages,
    float* out, int tokens, int pageSize, int pagesPerQuery, int pageCount
) {
    decodePaged<32, true>(q, packed, scales, pages, out, tokens, pageSize, pagesPerQuery, pageCount);
}

extern "C" __global__ void MergePagedFP4(const float* states, float* out, int parts) {
    unsigned long long query = blockIdx.x;
    const float* row = states + query * parts * (headSize + 2);
    float high = __uint_as_float(0xff800000u);
    for (int p = 0; p < parts; ++p)
        high = fmaxf(high, row[p * (headSize + 2) + headSize]);
    double numerator = 0.0, denominator = 0.0;
    int column = threadIdx.x;
    for (int p = 0; p < parts; ++p) {
        const float* state = row + p * (headSize + 2);
        float weight = exp2f(state[headSize] - high);
        numerator += (double)weight * state[column];
        denominator += (double)weight * state[headSize + 1];
    }
    out[query * headSize + column] = numerator / denominator;
}

// The serving view treats each 256-wide KV head/token as two consecutive
// physical rows. Consecutive tokens for one head are contiguous.
template <int group>
__device__ __forceinline__ void decodeGatedFP4(
    const float* queries, const float* gates, const unsigned char* packed,
    const unsigned char* scales, const int* slots, const int* positions,
    float* output, int qHeads, int kvHeads, int layers, int layer, int maxSeq, int slotCount
) {
    __shared__ float sums[warps][256];
    __shared__ float highs[warps], norms[warps];
    int h = blockIdx.x, b = blockIdx.y;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long base = ((unsigned long long)b * qHeads + h) * 256;
    int slot = slots[b], position = positions[b];
    if ((unsigned)slot >= (unsigned)slotCount || (unsigned)position >= (unsigned)maxSeq) {
        float invalid = __uint_as_float(0x7fc00000u);
        output[base + threadIdx.x] = invalid;
        output[base + threadIdx.x + 128] = invalid;
        return;
    }
    int kvHead = h / (qHeads / kvHeads);
    unsigned long long head = ((unsigned long long)slot * layers + layer) * kvHeads + kvHead;
    unsigned long long first = head * maxSeq * 2;
    constexpr float factor = 0.09016844f; // log2(e)/sqrt(256)
    float query[8], accum[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i)
        query[i] = queries[base + lane * 4 + (i / 4) * 128 + i % 4];
    float high = __uint_as_float(0xff800000u), norm = 0.0f;
    int length = position + 1;
    for (int t = warp; t < length; t += warps) {
        unsigned long long row = first + 2ull * t;
        float4 k0 = loadRow<group>(packed, scales, row, lane, 0);
        float4 k1 = loadRow<group>(packed, scales, row + 1, lane, 0);
        float score = fmaf(query[0], k0.x, fmaf(query[1], k0.y,
                      fmaf(query[2], k0.z, fmaf(query[3], k0.w,
                      fmaf(query[4], k1.x, fmaf(query[5], k1.y,
                      fmaf(query[6], k1.z, query[7] * k1.w)))))));
        for (int delta = 16; delta > 0; delta /= 2)
            score += __shfl_xor_sync(fullWarp, score, delta);
        score = __shfl_sync(fullWarp, score, 0) * factor;
        float next = fmaxf(high, score);
        float carry = exp2f(high - next), weight = exp2f(score - next);
        float4 v0 = loadRow<group>(packed, scales, row, lane, 1);
        float4 v1 = loadRow<group>(packed, scales, row + 1, lane, 1);
        float v[] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
            accum[i] = fmaf(weight, v[i], carry * accum[i]);
        norm = fmaf(carry, norm, weight);
        high = next;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        sums[warp][lane * 4 + (i / 4) * 128 + i % 4] = accum[i];
    if (lane == 0) {
        highs[warp] = high;
        norms[warp] = norm;
    }
    __syncthreads();
    float maxLogit = fmaxf(fmaxf(highs[0], highs[1]), fmaxf(highs[2], highs[3]));
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        int x = threadIdx.x + half * 128;
        float numerator = 0.0f, denominator = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            float weight = exp2f(highs[w] - maxLogit);
            numerator = fmaf(sums[w][x], weight, numerator);
            denominator = fmaf(norms[w], weight, denominator);
        }
        output[base + x] = (numerator / denominator) / (1.0f + expf(-gates[base + x]));
    }
}

extern "C" __global__ void DecodeGatedNVFP4(
    const float* q, const float* gate, const unsigned char* packed,
    const unsigned char* scales, const int* slots, const int* positions,
    float* output, int qHeads, int kvHeads, int layers, int layer, int maxSeq, int slotCount
) {
    decodeGatedFP4<16>(q, gate, packed, scales, slots, positions, output, qHeads, kvHeads, layers, layer, maxSeq, slotCount);
}

extern "C" __global__ void DecodeGatedMXFP4(
    const float* q, const float* gate, const unsigned char* packed,
    const unsigned char* scales, const int* slots, const int* positions,
    float* output, int qHeads, int kvHeads, int layers, int layer, int maxSeq, int slotCount
) {
    decodeGatedFP4<32>(q, gate, packed, scales, slots, positions, output, qHeads, kvHeads, layers, layer, maxSeq, slotCount);
}
