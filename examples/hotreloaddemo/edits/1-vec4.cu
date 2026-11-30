// out[i] = a*x[i] + y[i], four elements per thread with 16-byte loads.
// The launch grid is fixed, so threads past n/4 exit early.
extern "C" __global__ void saxpy(const float* x, const float* y, float* out, float a, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int n4 = n / 4;
	if (i < n4) {
		float4 xv = __ldg(reinterpret_cast<const float4*>(x) + i);
		float4 yv = __ldg(reinterpret_cast<const float4*>(y) + i);
		reinterpret_cast<float4*>(out)[i] = make_float4(a * xv.x + yv.x, a * xv.y + yv.y, a * xv.z + yv.z, a * xv.w + yv.w);
	}
	if (i < n - 4 * n4) { // tail
		int j = 4 * n4 + i;
		out[j] = a * x[j] + y[j];
	}
}
