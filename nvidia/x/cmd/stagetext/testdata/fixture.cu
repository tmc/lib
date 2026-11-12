// A fixture for stagetext: a two-stage kernel whose stages call an inlined
// helper, and a kernel that switches on a case macro.
__device__ __forceinline__ float fixture_scale(float v, float s) {
    return v * s + 1.0f;
}

extern "C" __global__ void fixture_stages(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Stage 1: scale.
    x[i] = fixture_scale(y[i], 2.0f);
    // Stage 2: rotate.
    x[i] = sinf(x[i]) + fixture_scale(x[i], 3.0f);
}

template <int M>
__device__ __forceinline__ void fixture_case(float* x, int i) {
    #pragma unroll
    for (int k = 0; k < M; ++k) x[i * M + k] *= (float)(k + 1);
}

#define FIXTURE_CASE(N) case N: fixture_case<N>(x, i); break;

extern "C" __global__ void fixture_cases(float* x, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    switch (m) {
    FIXTURE_CASE(1) FIXTURE_CASE(2)
    FIXTURE_CASE(4)
    default: break;
    }
}
