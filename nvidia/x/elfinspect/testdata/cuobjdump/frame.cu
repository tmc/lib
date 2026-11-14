// A kernel that ptxas gives a stack frame: a local array written and read
// at indices known only at run time.
extern "C" __global__ void framed(const int *idx, float *out) {
	float a[256];
	for (int i = 0; i < 256; i++) a[(i * idx[0]) & 255] = out[i];
	out[threadIdx.x] = a[idx[threadIdx.x] & 255];
}
