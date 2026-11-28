package qwen35

// NextMoEKernelSourceCUDA supplies the graph-safe FP8 expert projections and
// top-k router for Qwen3 Next. It shares the engine's expert combine path.
const NextMoEKernelSourceCUDA = `
extern "C" __global__ void qwen35_next_route(
    const float* __restrict__ logits, int* __restrict__ experts,
    float* __restrict__ weights, int count, int top_k)
{
    __shared__ float values[512];
    __shared__ int indices[512];
    __shared__ float selected[16];
    int t = blockIdx.x;
    int x = threadIdx.x;
    float value = x < count ? logits[t * count + x] : -3.402823466e+38f;
    for (int k = 0; k < top_k; ++k) {
        values[x] = value;
        indices[x] = x;
        __syncthreads();
        for (int stride = 256; stride > 0; stride >>= 1) {
            if (x < stride) {
                float a = values[x];
                float b = values[x + stride];
                int j = indices[x + stride];
                if (b > a || (b == a && j < indices[x])) {
                    values[x] = b;
                    indices[x] = j;
                }
            }
            __syncthreads();
        }
        int winner = indices[0];
        if (x == 0) {
            experts[t * top_k + k] = winner;
            selected[k] = values[0];
        }
        if (x == winner) value = -3.402823466e+38f;
        __syncthreads();
    }
    if (x == 0) {
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float v = expf(selected[k] - selected[0]);
            weights[t * top_k + k] = v;
            denom += v;
        }
        for (int k = 0; k < top_k; ++k) weights[t * top_k + k] /= denom;
    }
}

extern "C" __global__ void qwen35_next_moe_fp8(
    const uint8_t* __restrict__ weights, const uint16_t* __restrict__ scales,
    const int* __restrict__ experts, const float* __restrict__ x,
    float* __restrict__ y, int rows, int cols, int top_k, int routed_input)
{
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int route = blockIdx.y;
    if (row >= rows) return;
    int expert = experts[route];
    const uint8_t* w = weights + ((size_t)expert * rows + row) * cols;
    const uint16_t* s = scales + ((size_t)expert * (rows / 128) + row / 128) * (cols / 128);
    const float* input = x + (size_t)(routed_input ? route : route / top_k) * cols;
    float acc = 0;
    for (int base = lane * 16; base < cols; base += 512) {
        uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(w + base));
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float partial = 0;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 a = fp8x2_to_f32x2(uint16_t(words[u]));
            float2 b = fp8x2_to_f32x2(uint16_t(words[u] >> 16));
            float4 v = *reinterpret_cast<const float4*>(input + base + u * 4);
            partial = fmaf(a.x, v.x, partial);
            partial = fmaf(a.y, v.y, partial);
            partial = fmaf(b.x, v.z, partial);
            partial = fmaf(b.y, v.w, partial);
        }
        acc = fmaf(partial, __uint_as_float(uint32_t(s[base / 128]) << 16), acc);
    }
    float sum = warp_sum(acc);
    if (lane == 0) y[(size_t)route * rows + row] = sum;
}
`
