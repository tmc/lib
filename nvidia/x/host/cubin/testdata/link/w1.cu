template <int N> __device__ __noinline__ float twice(float v) { return v * N + 7; }
template <int N> __global__ void scale(float *x) { x[threadIdx.x] = twice<N>(x[threadIdx.x]) + 100; }
template __global__ void scale<3>(float *);
extern "C" __global__ void wb(float *x) { x[threadIdx.x] = twice<2>(x[threadIdx.x]) + 5; }
