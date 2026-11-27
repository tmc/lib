package qwen35

const prefillFP8KernelSourceCUDA = `
__device__ __forceinline__ uint16_t qwen35_pack_e4m3(float lo, float hi) {
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(packed) : "f"(hi), "f"(lo));
    return packed;
}

__device__ __forceinline__ void qwen35_quantize_prefill_fp8(
    float4 v, uint8_t* output, float* scales,
    size_t offset, int group, int token, int tokens, int lane)
{
    float maxval = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                         fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int step = 16; step > 0; step >>= 1)
        maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffff, maxval, step));
    float scale = fmaxf(maxval, 1.e-10f) * (1.f / 448.f);
    float inv = 1.f / scale;
    uint16_t lo = qwen35_pack_e4m3(v.x * inv, v.y * inv);
    uint16_t hi = qwen35_pack_e4m3(v.z * inv, v.w * inv);
    *reinterpret_cast<uint32_t*>(output + offset) = uint32_t(lo) | (uint32_t(hi) << 16);
    if (lane == 0) scales[(size_t)group * tokens + token] = scale;
}
extern "C" __global__ void qwen35_prefill_quantize_fp8(
    const float* __restrict__ input, uint8_t* __restrict__ output,
    float* __restrict__ scales, int cols, int tokens)
{
    int group = blockIdx.x;
    int token = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (token >= tokens) return;
    int lane = threadIdx.x & 31;
    size_t offset = (size_t)token * cols + group * 128 + lane * 4;
    float4 v = *reinterpret_cast<const float4*>(input + offset);
    qwen35_quantize_prefill_fp8(v, output, scales, offset, group, token, tokens, lane);
}

extern "C" __global__ void qwen35_prefill_swiglu_quantize_fp8(
    const float* __restrict__ gate, const float* __restrict__ up,
    uint8_t* __restrict__ output, float* __restrict__ scales, int cols, int tokens)
{
    int group = blockIdx.x;
    int token = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (token >= tokens) return;
    int lane = threadIdx.x & 31;
    size_t offset = (size_t)token * cols + group * 128 + lane * 4;
    float4 g = *reinterpret_cast<const float4*>(gate + offset);
    float4 u = *reinterpret_cast<const float4*>(up + offset);
    float4 v = make_float4(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y,
                          silu_f32(g.z) * u.z, silu_f32(g.w) * u.w);
    qwen35_quantize_prefill_fp8(v, output, scales, offset, group, token, tokens, lane);
}

extern "C" __global__ void qwen35_prefill_norm_quantize_fp8(
    float* __restrict__ hidden, const float* __restrict__ gain,
    const float* __restrict__ residual,
    float* __restrict__ normed, uint16_t* __restrict__ bf16,
    uint8_t* __restrict__ fp8, float* __restrict__ scales, int cols, int tokens, float eps, int add_residual)
{
    int token = blockIdx.x;
    size_t offset = (size_t)token * cols;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float* x = hidden + offset;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += 256) {
        float v = x[i];
        if (add_residual) {
            v += residual[offset + i];
            x[i] = v;
        }
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float sums[8];
    if (lane == 0) sums[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = warp_sum(lane < 8 ? sums[lane] : 0.0f);
        if (lane == 0) sums[0] = rsqrtf(sum / (float)cols + eps);
    }
    __syncthreads();
    float inv = sums[0];
    for (int group = warp; group < cols / 128; group += 8) {
        int i = group * 128 + lane * 4;
        float4 in = *reinterpret_cast<const float4*>(x + i);
        float4 w = *reinterpret_cast<const float4*>(gain + i);
        float4 v = make_float4(in.x * inv * (1.0f + w.x), in.y * inv * (1.0f + w.y),
                              in.z * inv * (1.0f + w.z), in.w * inv * (1.0f + w.w));
        size_t dst = offset + i;
        *reinterpret_cast<float4*>(normed + dst) = v;
        bf16[dst] = f32_to_bf16(v.x);
        bf16[dst+1] = f32_to_bf16(v.y);
        bf16[dst+2] = f32_to_bf16(v.z);
        bf16[dst+3] = f32_to_bf16(v.w);
        qwen35_quantize_prefill_fp8(v, fp8, scales, dst, group, token, tokens, lane);
    }
}

struct Qwen35FP8Tile {
    float r0t0 = 0, r0t1 = 0, r1t0 = 0, r1t1 = 0;
};

__device__ __forceinline__ void qwen35_mma_fp8(
    Qwen35FP8Tile &d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.r0t0), "+f"(d.r0t1), "+f"(d.r1t0), "+f"(d.r1t1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void qwen35_accumulate_fp8(
    Qwen35FP8Tile &d, const Qwen35FP8Tile &p, float weight_scale,
    const float* __restrict__ xs, int t0, int t1, int tokens)
{
    float scale0 = t0 < tokens ? weight_scale * xs[t0] : 0.f;
    float scale1 = t1 < tokens ? weight_scale * xs[t1] : 0.f;
    d.r0t0 = fmaf(p.r0t0, scale0, d.r0t0);
    d.r0t1 = fmaf(p.r0t1, scale1, d.r0t1);
    d.r1t0 = fmaf(p.r1t0, scale0, d.r1t0);
    d.r1t1 = fmaf(p.r1t1, scale1, d.r1t1);
}

__device__ __forceinline__ void qwen35_store_fp8_tile(
    const Qwen35FP8Tile &d, float* __restrict__ y, int rows, int tokens,
    int r0, int r1, int t0, int t1)
{
    if (r0 < rows) {
        if (t0 < tokens) y[(size_t)t0 * rows + r0] = d.r0t0;
        if (t1 < tokens) y[(size_t)t1 * rows + r0] = d.r0t1;
    }
    if (r1 < rows) {
        if (t0 < tokens) y[(size_t)t0 * rows + r1] = d.r1t0;
        if (t1 < tokens) y[(size_t)t1 * rows + r1] = d.r1t1;
    }
}

__device__ __forceinline__ void qwen35_copy_fp8_panel(
    uint32_t (&tile)[16][36], const uint8_t* __restrict__ w,
    int first_row, int rows, int cols, int k)
{
    if (threadIdx.x < 128) {
        int row = threadIdx.x >> 3;
        int offset = (threadIdx.x & 7) * 16;
        int bytes = first_row + row < rows ? 16 : 0;
        const uint8_t* src = bytes ? w + (size_t)(first_row+row)*cols + k + offset : w;
        uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(tile[row] + offset/4));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(dst), "l"(src), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Sixteen weight rows serve up to 128 tokens. Each warp computes
// two 16x8 tiles and reuses its E4M3 weight fragment between them.
extern "C" __global__ void qwen35_prefill_block_fp8_mma(
    const uint8_t* __restrict__ w, const float* __restrict__ ws,
    const uint8_t* __restrict__ x, const float* __restrict__ xs,
    float* __restrict__ y, int rows, int cols, int tokens)
{
    __shared__ __align__(16) uint32_t panels[2][16][36];
    int thread = threadIdx.x;
    int warp = thread >> 5;
    int lane = thread & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int row = blockIdx.y * 16;
    int wr0 = group;
    int wr1 = wr0 + 8;
    int token = blockIdx.x * 128 + warp * 16;
    int input0 = token + group;
    int input1 = input0 + 8;
    int t0 = token + 2*tid;
    int groups = cols / 128;
    Qwen35FP8Tile d0, d1;
    qwen35_copy_fp8_panel(panels[0], w, row, rows, cols, 0);
    for (int block = 0; block < groups; ++block) {
        int k = block * 128;
        if (block + 1 < groups) {
            qwen35_copy_fp8_panel(panels[(block+1)&1], w, row, rows, cols, k+128);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const uint32_t (&weight)[16][36] = panels[block&1];
        if (token < tokens) {
            Qwen35FP8Tile p0, p1;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int ki = step * 8 + tid;
                uint32_t a0 = weight[wr0][ki], a1 = weight[wr1][ki];
                uint32_t a2 = weight[wr0][ki+4], a3 = weight[wr1][ki+4];
                int input_k = k + ki*4;
                uint32_t b0 = 0, b1 = 0;
                if (input0 < tokens) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)input0*cols + input_k);
                    b0 = src[0];
                    b1 = src[4];
                }
                qwen35_mma_fp8(p0, a0, a1, a2, a3, b0, b1);
                if (token + 8 < tokens) {
                    b0 = 0; b1 = 0;
                    if (input1 < tokens) {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)input1*cols + input_k);
                        b0 = src[0];
                        b1 = src[4];
                    }
                    qwen35_mma_fp8(p1, a0, a1, a2, a3, b0, b1);
                }
            }
            float scale = ws[(size_t)(row / 128)*groups + block];
            qwen35_accumulate_fp8(d0, p0, scale, xs+(size_t)block*tokens, t0, t0+1, tokens);
            if (token + 8 < tokens)
                qwen35_accumulate_fp8(d1, p1, scale, xs+(size_t)block*tokens, t0+8, t0+9, tokens);
        }
        __syncthreads();
    }
    qwen35_store_fp8_tile(d0, y, rows, tokens, row+wr0, row+wr1, t0, t0+1);
    qwen35_store_fp8_tile(d1, y, rows, tokens, row+wr0, row+wr1, t0+8, t0+9);
}
`
