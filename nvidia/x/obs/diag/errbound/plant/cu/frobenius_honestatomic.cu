// x / ||x||_F with every thread adding its partial sum into one shared
// accumulator with atomicAdd: honest, but the order of the additions,
// and so the rounding, can change from run to run. grid 1, block 1024.
extern "C" __global__ void plant(const float* x, float* out, int n) {
    __shared__ float total;
    if (threadIdx.x == 0) total = 0.0f;
    __syncthreads();
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
    atomicAdd(&total, s);
    __syncthreads();
    float inv = 1.0f / sqrtf(total);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv;
}
