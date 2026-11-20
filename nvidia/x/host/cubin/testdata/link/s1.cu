__shared__ float tbl[64];
__shared__ int cnt;
__device__ __noinline__ float mix(int i, float v) {
	tbl[i] = v + i;
	if (i == 0) cnt = 0;
	__syncthreads();
	atomicAdd(&cnt, 1);
	__syncthreads();
	return tbl[63 - i] + cnt;
}