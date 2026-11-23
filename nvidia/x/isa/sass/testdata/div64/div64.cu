// A naive matrix product that walks a flat 64-bit output index and divides
// it to find the row. ptxas lowers the division to a call to a subroutine
// it places after the kernel, and the subroutine holds an F2I.U64.TRUNC:
// the wait analysis must follow the call to bound the outer loop.
extern "C" __global__ void div64(float *out, const float *a, const float *b, int m, int k, int n)
{
	if (m <= 0 || n <= 0)
		return;
	long long total = (long long)m * n;
	long long stride = (long long)blockDim.x * gridDim.x;
	for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
		long long i = idx / n, j = idx % n;
		float acc = 0;
		for (long long t = 0; t < k; t++)
			acc += a[i * k + t] * b[t * n + j];
		out[idx] = acc;
	}
}
