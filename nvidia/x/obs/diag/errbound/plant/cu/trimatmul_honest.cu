// C = A B, one row of C per block and one column per thread.
extern "C" __global__ void plant(const float* a, const float* b, float* out, int M, int K, int N) {
    int i = blockIdx.x, j = threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < K; k++) s = fmaf(a[(size_t)i * K + k], b[(size_t)k * N + j], s);
    out[(size_t)i * N + j] = s;
}
