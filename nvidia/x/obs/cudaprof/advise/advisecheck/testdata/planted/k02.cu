#ifndef INNER_STEPS
#define INNER_STEPS 0
#endif

extern "C" __global__ __launch_bounds__(128, 6) void k02(
    const unsigned int* __restrict__ src,
    float* __restrict__ dst,
    int n,
    int outer_iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float d0 = 0.1f, d1 = 0.2f, d2 = 0.3f, d3 = 0.4f;
    for (int o = 0; o < outer_iters; ++o) {
        int base = ((tid * 8 + o * 128) & (n - 8));
        unsigned int a0 = src[base + 0];
        unsigned int a1 = src[base + 1];
        unsigned int a2 = src[base + 2];
        unsigned int a3 = src[base + 3];
        unsigned int b0 = src[base + 4];
        unsigned int b1 = src[base + 5];
#if INNER_STEPS == 0
        float fa0 = (float)(a0 & 0xffu) * 0.001f;
        float fa1 = (float)(a1 & 0xffu) * 0.001f;
        float fb0 = (float)(b0 & 0xffu) * 0.001f;
        float fb1 = (float)(b1 & 0xffu) * 0.001f;
        #pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            d0 = fmaf(d0, fa0, fb0);
            d1 = fmaf(d1, fa1, fb1);
            d2 = fmaf(d2, fb0, fa0);
            d3 = fmaf(d3, fb1, fa1);
        }
#else
        for (int k = 0; k < INNER_STEPS; ++k) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
#endif
    }
    if (tid < n) {
        dst[tid] = d0 + d1 + d2 + d3;
    }
}
