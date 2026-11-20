// Embedded CUDA kernel fixture for //go:embed PDL resolution tests.
extern "C" __global__ void embedded_no_wait(const float *in, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 2.0f;
}

extern "C" __global__ void embedded_with_wait(const float *in, float *out, int n) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 2.0f;
}
