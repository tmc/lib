// Row r of table has cols entries. The loop index t is bounded by n, a
// length read from memory, so t/bs can reach cols: nothing compares the
// column index with the row width.
extern "C" __global__ void rowread(const int *table, const int *lens,
                                   int cols, int bs, float *out) {
	int r = blockIdx.x;
	int n = lens[r];
	float acc = 0;
	for (int t = threadIdx.x; t < n; t += blockDim.x)
		acc += table[r * cols + t / bs];
	out[r * blockDim.x + threadIdx.x] = acc;
}
