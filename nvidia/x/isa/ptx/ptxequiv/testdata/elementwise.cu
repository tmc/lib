// Elementwise kernels used as equivalence-checking fixtures.

// vector_add: one element per thread, launched on ceil(n/blockDim.x) blocks.
extern "C" __global__ void vector_add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// vector_add_stride: grid-stride loop, any grid size.
extern "C" __global__ void vector_add_stride(const float *a, const float *b, float *c, int n) {
    int stride = blockDim.x * gridDim.x;
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i] + b[i];
}

// vector_add_stride64: grid-stride loop with a 64-bit index.
extern "C" __global__ void vector_add_stride64(const float *a, const float *b, float *c, int n) {
    long long stride = (long long)blockDim.x * gridDim.x;
#pragma unroll 1
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i] + b[i];
}

// vector_sub: one element per thread, c = a - b.
extern "C" __global__ void vector_sub(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] - b[i];
}

// axpy_unfused: c = a*b + c0 with the product rounded before the add.
extern "C" __global__ void axpy_unfused(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __fadd_rn(__fmul_rn(a[i], b[i]), 1.0f);
}

// axpy_fused: c = fma(a, b, 1).
extern "C" __global__ void axpy_fused(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = fmaf(a[i], b[i], 1.0f);
}
