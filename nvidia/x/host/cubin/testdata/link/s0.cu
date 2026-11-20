extern __device__ float mix(int i, float v);
extern "C" __global__ void sa(float *x) {
	__shared__ double d[3];
	__shared__ char c[5];
	__shared__ float f[64];
	int i = threadIdx.x;
	if (i < 3) d[i] = 1000.0 * (i + 1);
	if (i < 5) c[i] = 10 + i;
	f[i] = 0.5f * i;
	__syncthreads();
	x[i] = mix(i, x[i]) + f[63 - i] + c[i % 5] + (float)d[i % 3];
}
extern "C" __global__ void sb(float *x) {
	__shared__ short s[7];
	__shared__ int n[64];
	int i = threadIdx.x;
	if (i < 7) s[i] = 100 + i;
	n[i] = 3 * i;
	__syncthreads();
	x[i] = mix(i, x[i]) + n[63 - i] + s[i % 7];
}
extern "C" __global__ void sd(float *x) {
	extern __shared__ float dyn[];
	__shared__ int k[3];
	int i = threadIdx.x;
	dyn[i] = 2 * x[i];
	if (i < 3) k[i] = 7 * (i + 1);
	__syncthreads();
	x[i] = dyn[63 - i] + k[i % 3];
}