// As tailstore_bad.cu, with the row compared against n, but the
// comparison only records an error: the store runs either way.
extern "C" __global__ void tailstore(float *y, int n, int *err) {
	int i = threadIdx.x;
	if (blockIdx.x * 16 + i >= n)
		err[0] = 1;
	if (i < 16)
		y[blockIdx.x * 16 + i] = 1.0f;
}
