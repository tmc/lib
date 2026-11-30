package qwen35

const kvQuantSource = `
__device__ __forceinline__ float kv_quant_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float kv_quant_bf16(float input) {
    unsigned bits = __float_as_uint(input);
    return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// Normalize Q/K and rotate Q/K at the absolute token position. Pack the K/V
// staging buffer as [batch, KV head, half, key/value, 128] for the FP4 append.
extern "C" __global__ void qwen35_kv_quant_project(
    const float* projected, const float* keys, const float* values,
    const float* qNorm, const float* kNorm, float* query, float* gate,
    float* source, int* rows, const int* slots, const int* positions,
    int queryHeads, int kvHeads, int layers, int layer, int maxSeq,
    int rotary, float theta, float epsilon
) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const bool isQuery = h < queryHeads;
    const int head = isQuery ? h : h - queryHeads;
    const unsigned long long qOffset = ((unsigned long long)b * queryHeads + head) * 256;
    const unsigned long long kvOffset = ((unsigned long long)b * kvHeads + head) * 256;
    float v = isQuery ? projected[qOffset * 2 + d] : keys[kvOffset + d];
    if (isQuery)
        gate[qOffset + d] = projected[qOffset * 2 + 256 + d];

    __shared__ float reduction[8];
    __shared__ float normalized[256];
    const int lane = d & 31, warp = d >> 5;
    float square = kv_quant_warp_sum(v * v);
    if (lane == 0)
        reduction[warp] = square;
    __syncthreads();
    if (warp == 0) {
        float sum = kv_quant_warp_sum(lane < 8 ? reduction[lane] : 0.0f);
        if (lane == 0)
            reduction[0] = rsqrtf(sum * (1.0f / 256.0f) + epsilon);
    }
    __syncthreads();
    normalized[d] = v * reduction[0] * (1.0f + (isQuery ? qNorm[d] : kNorm[d]));
    __syncthreads();
    v = normalized[d];
    const int position = positions[b];
    if (d < rotary) {
        const int half = rotary >> 1, frequency = d < half ? d : d - half;
        float inverse = powf(theta, -float(2 * frequency) / float(rotary));
        float sine, cosine;
        __sincosf(float(position) * inverse, &sine, &cosine);
        v = d < half ? v * cosine - normalized[d + half] * sine
                     : v * cosine + normalized[d - half] * sine;
    }
    if (isQuery) {
        query[qOffset + d] = v;
        return;
    }
    const unsigned long long inputRow = ((unsigned long long)b * kvHeads + head) * 2 + d / 128;
    const unsigned long long physical = ((((unsigned long long)slots[b] * layers + layer) * kvHeads + head) * maxSeq + position) * 2 + d / 128;
    if ((d % 128) == 0)
        rows[inputRow] = (int)physical;
    source[inputRow * 256 + (d % 128)] = kv_quant_bf16(v);
    source[inputRow * 256 + 128 + (d % 128)] = kv_quant_bf16(values[kvOffset + d]);
}
`
