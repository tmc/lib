extern "C" {

__global__ __launch_bounds__(256, 6) void k04a(const float* __restrict__ x, float* __restrict__ y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int idx = i; idx < count; idx += step) {
        float v = x[idx];
        y[idx] = fmaf(v, 1.01f, 0.01f);
    }
}

__global__ __launch_bounds__(256, 6) void k04b(const float* __restrict__ x, float* __restrict__ y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int idx = i; idx < count; idx += step) {
        float v = x[idx];
        y[idx] = v / (1.0f + fabsf(v));
    }
}

__global__ __launch_bounds__(256, 6) void k04c(const float* __restrict__ x, float* __restrict__ y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int idx = i; idx < count; idx += step) {
        float v = x[idx];
        y[idx] = fmaf(v, 0.99f, -0.005f);
    }
}

__global__ __launch_bounds__(256, 6) void k04d(const float* __restrict__ x, float* __restrict__ y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int idx = i; idx < count; idx += step) {
        float v = x[idx];
        y[idx] = fmaf(v, v, 0.125f);
    }
}

}
