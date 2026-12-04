// A plain 1-D index: no row width, and the store is checked against n.
extern "C" __global__ void oned(const float *x, float *y, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		y[i] = 2 * x[i];
}
