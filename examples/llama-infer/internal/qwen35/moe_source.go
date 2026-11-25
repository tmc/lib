package qwen35

// MoEKernelSourceCUDA is appended to KernelSourceCUDA for routed checkpoints.
const MoEKernelSourceCUDA = `
extern "C" __global__ void qwen35_moe_route(
    const float* __restrict__ logits, int* __restrict__ experts,
    float* __restrict__ weights, int count, int top_k)
{
    __shared__ float values[256];
    __shared__ int indices[256];
    __shared__ float selected[8];
    int t = blockIdx.x;
    int x = threadIdx.x;
    float value = x < count ? logits[t * count + x] : -3.402823466e+38f;
    for (int k = 0; k < top_k; ++k) {
        values[x] = value;
        indices[x] = x;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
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

// Four output rows per block. The route chooses an expert without a host
// round-trip, so these launches are safe inside a decode graph.
extern "C" __global__ void qwen35_moe_nvfp4(
    const uint8_t* __restrict__ weights, const uint8_t* __restrict__ scales,
    const float* __restrict__ global, const int* __restrict__ experts,
    const float* __restrict__ x, float* __restrict__ y,
    int rows, int cols, int top_k, int routed_input)
{
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int route = blockIdx.y;
    if (row >= rows) return;
    int expert = experts[route];
    size_t row_idx = (size_t)expert * rows + row;
    const uint8_t* w = weights + row_idx * (cols / 2);
    const uint8_t* s = scales + row_idx * (cols / 16);
    const float* input = x + (size_t)(routed_input ? route : route / top_k) * cols;
    float acc = 0.0f;
    for (int c = lane * 32; c < cols; c += 1024) {
        uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(w + c / 2));
        float2 scale = fp8x2_to_f32x2((uint16_t)s[c / 16] | ((uint16_t)s[c / 16 + 1] << 8));
        #pragma unroll
        for (int group = 0; group < 2; ++group) {
            uint32_t lo = group ? raw.z : raw.x;
            uint32_t hi = group ? raw.w : raw.y;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum = fmaf(fp4_e2m1_decode_x2(lo >> (i * 4)), input[c + group * 16 + i], sum);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum = fmaf(fp4_e2m1_decode_x2(hi >> (i * 4)), input[c + group * 16 + 8 + i], sum);
            }
            acc = fmaf(sum, group ? scale.y : scale.x, acc);
        }
    }
    // The E2M1 unpacker returns twice the representable FP4 value.
    float sum = warp_sum(acc) * (global[expert] * 0.5f);
    if (lane == 0) y[(size_t)route * rows + row] = sum;
}

extern "C" __global__ void qwen35_moe_combine(
    const float* __restrict__ routed, const float* __restrict__ weights,
    const float* __restrict__ shared_gate, float* __restrict__ shared_out,
    int hidden, int top_k, int rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    int token = i / hidden;
    int dim = i % hidden;
    size_t route = (size_t)token * top_k;
    float y = 0.0f;
    for (int k = 0; k < top_k; ++k)
        y = fmaf(weights[route + k], routed[(route + k) * hidden + dim], y);
    shared_out[i] = fmaf(sigmoid_f32(shared_gate[token]), shared_out[i], y);
}
`
