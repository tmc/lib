template <int N> __device__ __noinline__ float twice(float v) { return v * N + 1; }
template <int N> __global__ void scale(float *x) { x[threadIdx.x] = twice<N>(x[threadIdx.x]); }
template __global__ void scale<3>(float *);
extern "C" __global__ void wa(float *x) { x[threadIdx.x] = twice<2>(x[threadIdx.x]); }
