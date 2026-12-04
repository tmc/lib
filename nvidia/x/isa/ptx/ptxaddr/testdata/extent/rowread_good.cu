// As rowread_bad.cu, but rows whose length needs more than cols entries
// are rejected before the loop.
extern "C" __global__ void rowread(const int *table, const int *lens,
                                   int cols, int bs, float *out) {
	int r = blockIdx.x;
	int n = lens[r];
	if ((n + bs - 1) / bs > cols) {
		out[r * blockDim.x + threadIdx.x] = __int_as_float(0x7fc00000);
		return;
	}
	float acc = 0;
	for (int t = threadIdx.x; t < n; t += blockDim.x)
		acc += table[r * cols + t / bs];
	out[r * blockDim.x + threadIdx.x] = acc;
}
