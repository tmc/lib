// x / ||x||_F with a block-wide tree reduction. grid 1, block 1024.
extern "C" __global__ void plant(const float* x, float* out, int n) {
    __shared__ float sh[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
    float inv = 1.0f / sqrtf(block_sum(s, sh));
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv;
}
