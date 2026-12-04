// Each block writes 16 elements at blockIdx.x*16. The only guard is the
// tile size, so the last block writes past n.
extern "C" __global__ void tailstore(float *y, int n) {
	int i = threadIdx.x;
	if (i < 16)
		y[blockIdx.x * 16 + i] = 1.0f;
}
