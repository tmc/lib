// As tailstore_bad.cu, with the row checked against the extent n.
extern "C" __global__ void tailstore(float *y, int n) {
	int i = threadIdx.x;
	if (i < 16 && blockIdx.x * 16 + i < n)
		y[blockIdx.x * 16 + i] = 1.0f;
}
