// As tailstore_bad.cu, but the store also depends on a mode parameter.
// The parameter is compared with a constant, not with the index, so it
// does not bound the store.
extern "C" __global__ void tailstore(float *y, int n, int mode) {
	int i = threadIdx.x;
	if (i < 16 && mode != 0)
		y[blockIdx.x * 16 + i] = 1.0f;
}
