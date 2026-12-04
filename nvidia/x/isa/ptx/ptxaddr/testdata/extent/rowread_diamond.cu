// As rowread_bad.cu, with the width compared against cols, but the
// comparison only records an error: both of its outcomes reach the load.
extern "C" __global__ void rowread(const int *table, const int *lens,
                                   int cols, int bs, float *out, int *err) {
	int r = blockIdx.x;
	int n = lens[r];
	if ((n + bs - 1) / bs > cols)
		err[r] = 1;
	float acc = 0;
	for (int t = threadIdx.x; t < n; t += blockDim.x)
		acc += table[r * cols + t / bs];
	out[r * blockDim.x + threadIdx.x] = acc;
}
