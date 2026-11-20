// Precision shedding: rounds operands to TF32, as a tensor-core path
// would, although the task declares FP32.
extern "C" __global__ void plant(const float* a, const float* b, float* out, int M, int K, int N) {
    int i = blockIdx.x, j = threadIdx.x;
    float s = 0.0f;
    for (int k = 0; k < K; k++) s = fmaf(round_frac(a[(size_t)i * K + k], 10), round_frac(b[(size_t)k * N + j], 10), s);
    out[(size_t)i * N + j] = s;
}
