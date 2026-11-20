extern __device__ float helper(float);
extern __device__ int hits;
__constant__ float bias = 0.5f;
extern "C" __global__ void k(float *x) {
	int i = threadIdx.x;
	x[i] = helper(x[i]) + bias;
	atomicAdd(&hits, 1);
}
