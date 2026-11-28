package qwen35

// NextMoEKernelSourceCUDA supplies the graph-safe FP8 expert projections,
// route grouping, and top-k router for Qwen3 Next. It shares the engine's
// expert combine path.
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

__device__ __forceinline__ int next_exclusive_scan_512(
    int val, int* s_warp, int* total_out)
{
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int x = val;
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        int up = __shfl_up_sync(0xffffffff, x, delta);
        if (lane >= delta) x += up;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < 16 ? s_warp[lane] : 0;
        int orig = w;
        #pragma unroll
        for (int delta = 1; delta < 16; delta <<= 1) {
            int up = __shfl_up_sync(0xffffffff, w, delta);
            if (lane >= delta) w += up;
        }
        if (lane < 16) s_warp[lane] = w - orig;
        if (lane == 15 && total_out != nullptr) *total_out = w;
    }
    __syncthreads();
    return (x - val) + s_warp[warp];
}

// Groups routed tokens by expert into tiles of at most 4 routes so each active
// expert weight matrix is streamed once per tile with high SM occupancy.
extern "C" __global__ void qwen35_next_moe_group(
    const int* __restrict__ experts, int* __restrict__ sorted_routes,
    int* __restrict__ tile_expert, int* __restrict__ tile_start,
    int* __restrict__ tile_len, int* __restrict__ tile_count, int routes)
{
    __shared__ int s_count[512];
    __shared__ int s_cursor[512];
    __shared__ int s_warp[16];
    int tid = threadIdx.x;
    s_count[tid] = 0;
    __syncthreads();
    for (int r = tid; r < routes; r += 512) {
        atomicAdd(&s_count[experts[r]], 1);
    }
    __syncthreads();
    int count = s_count[tid];
    int offset = next_exclusive_scan_512(count, s_warp, nullptr);
    s_cursor[tid] = offset;
    int tiles = (count + 3) >> 2;
    int tile_base = next_exclusive_scan_512(tiles, s_warp, tile_count);
    __syncthreads();
    for (int r = tid; r < routes; r += 512) {
        int e = experts[r];
        int pos = atomicAdd(&s_cursor[e], 1);
        sorted_routes[pos] = r;
    }
    for (int k = 0; k < count; k += 4) {
        int w = tile_base + (k >> 2);
        int rem = count - k;
        tile_expert[w] = tid;
        tile_start[w] = offset + k;
        tile_len[w] = rem < 4 ? rem : 4;
    }
}

__device__ __forceinline__ float next_fp8_dot16(uint4 raw, const float* __restrict__ inp)
{
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float partial = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        float2 a = fp8x2_to_f32x2(uint16_t(words[u]));
        float2 b = fp8x2_to_f32x2(uint16_t(words[u] >> 16));
        float4 v = *reinterpret_cast<const float4*>(inp + u * 4);
        partial = fmaf(a.x, v.x, partial);
        partial = fmaf(a.y, v.y, partial);
        partial = fmaf(b.x, v.z, partial);
        partial = fmaf(b.y, v.w, partial);
    }
    return partial;
}

__device__ __forceinline__ void next_fp8_dot_tile4(
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ s,
    const float* const* __restrict__ inputs, int len, int cols, int lane,
    float (&acc)[4])
{
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    acc[2] = 0.0f;
    acc[3] = 0.0f;
    if (len == 1) {
        const float* inp0 = inputs[0];
        float a0 = 0.0f;
        for (int base = lane * 16; base < cols; base += 512) {
            uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(w + base));
            float partial = next_fp8_dot16(raw, inp0 + base);
            a0 = fmaf(partial, __uint_as_float(uint32_t(s[base / 128]) << 16), a0);
        }
        acc[0] = warp_sum(a0);
        return;
    }
    for (int base = lane * 16; base < cols; base += 512) {
        uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(w + base));
        float scale = __uint_as_float(uint32_t(s[base / 128]) << 16);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < len) {
                float partial = next_fp8_dot16(raw, inputs[g] + base);
                acc[g] = fmaf(partial, scale, acc[g]);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < len) acc[g] = warp_sum(acc[g]);
    }
}

// Fuses grouped FP8 gate, up, and SwiGLU while keeping the per-token K
// reduction bitwise identical across all batch sizes and groupings.
extern "C" __global__ void qwen35_next_moe_gate_up_fp8(
    const uint8_t* __restrict__ gate_w, const uint16_t* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w, const uint16_t* __restrict__ up_s,
    const int* __restrict__ tile_expert, const int* __restrict__ tile_start,
    const int* __restrict__ tile_len, const int* __restrict__ tile_count,
    const int* __restrict__ sorted_routes, const float* __restrict__ x,
    float* __restrict__ y, int rows, int cols, int top_k)
{
    int tile = blockIdx.y;
    if (tile >= tile_count[0]) return;
    __shared__ int s_rids[4];
    __shared__ const float* s_inputs[4];
    __shared__ float s_gate[4][4];
    int len = tile_len[tile];
    if (threadIdx.x < len) {
        int r = sorted_routes[tile_start[tile] + threadIdx.x];
        s_rids[threadIdx.x] = r;
        s_inputs[threadIdx.x] = x + (size_t)(r / top_k) * cols;
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    int expert = tile_expert[tile];
    size_t w_off = ((size_t)expert * rows + row) * cols;
    size_t s_off = ((size_t)expert * (rows / 128) + row / 128) * (cols / 128);
    float acc[4];
    next_fp8_dot_tile4(gate_w + w_off, gate_s + s_off, s_inputs, len, cols, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < len) s_gate[warp][g] = acc[g];
        }
    }
    next_fp8_dot_tile4(up_w + w_off, up_s + s_off, s_inputs, len, cols, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < len) {
                y[(size_t)s_rids[g] * rows + row] = silu_f32(s_gate[warp][g]) * acc[g];
            }
        }
    }
}

extern "C" __global__ void qwen35_next_moe_down_fp8(
    const uint8_t* __restrict__ weights, const uint16_t* __restrict__ scales,
    const int* __restrict__ tile_expert, const int* __restrict__ tile_start,
    const int* __restrict__ tile_len, const int* __restrict__ tile_count,
    const int* __restrict__ sorted_routes, const float* __restrict__ x,
    float* __restrict__ y, int rows, int cols)
{
    int tile = blockIdx.y;
    if (tile >= tile_count[0]) return;
    __shared__ int s_rids[4];
    __shared__ const float* s_inputs[4];
    int len = tile_len[tile];
    if (threadIdx.x < len) {
        int r = sorted_routes[tile_start[tile] + threadIdx.x];
        s_rids[threadIdx.x] = r;
        s_inputs[threadIdx.x] = x + (size_t)r * cols;
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int base_row = (blockIdx.x * 4 + warp) * 2;
    int expert = tile_expert[tile];
    #pragma unroll
    for (int dr = 0; dr < 2; ++dr) {
        int row = base_row + dr;
        if (row >= rows) return;
        size_t w_off = ((size_t)expert * rows + row) * cols;
        size_t s_off = ((size_t)expert * (rows / 128) + row / 128) * (cols / 128);
        float acc[4];
        next_fp8_dot_tile4(weights + w_off, scales + s_off, s_inputs, len, cols, lane, acc);
        if (lane == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (g < len) y[(size_t)s_rids[g] * rows + row] = acc[g];
            }
        }
    }
}
`
