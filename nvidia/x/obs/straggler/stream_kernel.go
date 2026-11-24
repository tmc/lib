package straggler

// streamAddKernelSource is the CUDA C++ source for the streaming memory
// bandwidth workload (c[i] = a[i] + b[i]).
const streamAddKernelSource = `
extern "C" __global__ void straggler_stream_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    unsigned long long n)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = idx; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}
`
