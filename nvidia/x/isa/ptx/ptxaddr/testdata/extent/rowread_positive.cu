// As rowread_bad.cu, with cols and bs checked to be positive. A check
// against a constant does not bound the column index by cols.
extern "C" __global__ void rowread(const int *table, const int *lens,
                                   int cols, int bs, float *out) {
	int r = blockIdx.x;
	if (cols <= 0 || bs <= 0)
		return;
	int n = lens[r];
	float acc = 0;
	for (int t = threadIdx.x; t < n; t += blockDim.x)
		acc += table[r * cols + t / bs];
	out[r * blockDim.x + threadIdx.x] = acc;
}
