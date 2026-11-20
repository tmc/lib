// Planted kernels: each is built so one resource limits it. The expected
// limiter of each launch lives in the test that runs it, never here.

extern "C" __global__ void stream_triad(const float4* __restrict__ b, const float4* __restrict__ c, float4* __restrict__ a, int n) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float4 x = b[i], y = c[i];
        a[i] = make_float4(x.x + 2.0f * y.x, x.y + 2.0f * y.y, x.z + 2.0f * y.z, x.w + 2.0f * y.w);
    }
}

// l2_reread rereads a window that fits in L2 but not in L1, bypassing L1.
extern "C" __global__ void l2_reread(const float4* __restrict__ src, float* __restrict__ dst, int n4, int reps) {
    int stride = gridDim.x * blockDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    for (int r = 0; r < reps; r++) {
        for (int i = (tid + r * 977) % n4; i < n4; i += stride) {
            float4 v = __ldcg(&src[i]);
            acc += v.x + v.y + v.z + v.w;
        }
    }
    dst[tid] = acc;
}

// fma_ilp keeps eight independent FMA chains per thread.
extern "C" __global__ void fma_ilp(float* out, int iters) {
    float s = threadIdx.x * 1e-3f;
    float a0 = s, a1 = s + 1, a2 = s + 2, a3 = s + 3, a4 = s + 4, a5 = s + 5, a6 = s + 6, a7 = s + 7;
    for (int i = 0; i < iters; i++) {
        a0 = fmaf(a0, 0.9999f, 0.5f); a1 = fmaf(a1, 0.9999f, 0.5f);
        a2 = fmaf(a2, 0.9999f, 0.5f); a3 = fmaf(a3, 0.9999f, 0.5f);
        a4 = fmaf(a4, 0.9999f, 0.5f); a5 = fmaf(a5, 0.9999f, 0.5f);
        a6 = fmaf(a6, 0.9999f, 0.5f); a7 = fmaf(a7, 0.9999f, 0.5f);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// fma_chain is one dependent FMA chain per thread.
extern "C" __global__ void fma_chain(float* out, int iters) {
    float a = threadIdx.x * 1e-3f;
    for (int i = 0; i < iters; i++) {
        a = fmaf(a, 0.9999f, 0.5f);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a;
}

// chase follows a random cycle through a buffer larger than L2. All lanes
// of a warp follow the same chain, so each hop is one sector.
extern "C" __global__ void chase(const int* __restrict__ next, int* __restrict__ out, int hops) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int i = (warp * 7919) & ((1 << 24) - 1);
    for (int h = 0; h < hops; h++) {
        i = next[i];
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = i;
}

// barrier_skew makes warp 0 do dependent work while the rest of the block
// waits at the barrier.
extern "C" __global__ void barrier_skew(float* out, int iters) {
    float a = threadIdx.x * 1e-3f;
    for (int i = 0; i < iters; i++) {
        if ((threadIdx.x >> 5) == 0) {
            for (int j = 0; j < 32; j++) {
                a = fmaf(a, 0.9999f, 0.5f);
            }
        }
        __syncthreads();
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a;
}

// mma_loop issues independent m16n8k16 MMAs back to back.
extern "C" __global__ void mma_loop(float* out, int iters) {
    unsigned a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = a0 + 4, b1 = a0 + 5;
    float c[4][4] = {};
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = 0.0f;
    for (int k = 0; k < 4; k++) {
        s += c[k][0] + c[k][1] + c[k][2] + c[k][3];
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
