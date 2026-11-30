// Deliberate syntax error: missing semicolon.
extern "C" __global__ void saxpy(const float* x, const float* y, float* out, float a, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x
	if (i < n) {
		out[i] = a * x[i] + y[i];
	}
}
