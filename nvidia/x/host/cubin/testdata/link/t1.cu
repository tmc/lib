__constant__ float scale = 2.0f;
extern __constant__ int reps;
__device__ __noinline__ float helper(float v) { return v * scale; }
extern "C" __global__ void jb(float *x) {
	int i = threadIdx.x, n = reps + (i & 1);
	float v = x[i];
	switch ((i + reps) % 6) {
	case 0: for (int k = 0; k < n; k++) v = v * 2 + k; break;
	case 1: for (int k = 0; k < n; k++) v = v + 9; break;
	case 2: for (int k = 0; k < n; k++) v = v * 0.5f - k; break;
	case 3: for (int k = 0; k < n; k++) v = v - 4 * k; break;
	case 4: for (int k = 0; k < n; k++) v = v * 0.25f + 1; break;
	case 5: for (int k = 0; k < n; k++) v = v + 1000 - k; break;
	}
	x[i] = v;
}
