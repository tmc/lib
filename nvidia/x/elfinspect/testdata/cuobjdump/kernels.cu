// Kernels covering the EIATTR records elfinspect.Kernels decodes.
struct big { int a[20]; };

extern "C" __global__ void __launch_bounds__(256) bounded(float *x, int n, double d) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) x[i] = x[i] * (float)d;
}

extern "C" __global__ void shared_k(float *x, char c, long long l) {
	__shared__ float s[1000];
	s[threadIdx.x] = x[threadIdx.x] + c;
	__syncthreads();
	x[threadIdx.x] = s[999 - threadIdx.x] + (float)l;
}

extern "C" __global__ void __maxnreg__(40) capped(const float4 v, int *out) {
	out[threadIdx.x] = (int)(v.x + v.y * v.z - v.w);
}

extern "C" __global__ void bigparam(big b, int *out) {
	int s = 0;
	for (int i = 0; i < 20; i++) s += b.a[i];
	out[threadIdx.x] = s;
}
