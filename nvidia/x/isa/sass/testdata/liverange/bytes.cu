// Register fragments for the two signed-byte shapes on sm_121a.
#include <cuda_fp16.h>

extern "C" __global__ void byte_mma(int4 *out, const int4 *a, const int2 *b) {
    const unsigned i = threadIdx.x;
    int4 x = a[i], c;
    int2 y = b[i];
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
        : "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w)
        : "r"(x.x), "r"(x.y), "r"(y.x));
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)
        : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(y.x), "r"(y.y));
    out[i] = c;
}

extern "C" __global__ void scale_pair(__half2 *out, const __half2 *a, __half2 b) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int k = threadIdx.x + 32 * j;
        out[k] = __hmul2(a[k], b);
    }
}

extern "C" __global__ void scale_row(float *out, const float *a, unsigned n, float c) {
    float scale;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(scale) : "f"(float(n)));
    out[threadIdx.x] = a[threadIdx.x] * scale + c;
}
