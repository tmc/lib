extern __device__ float helper(float v);
__constant__ float bias = 0.5f;
__constant__ int reps = 2;
extern "C" __global__ void ja(float *x) {
	int i = threadIdx.x, n = reps + (i & 1);
	float v = x[i];
	switch ((i + reps) % 8) {
	case 0: for (int k = 0; k < n; k++) v = v * 3 + 1; break;
	case 1: for (int k = 0; k < n; k++) v = v * 2 - 1; break;
	case 2: for (int k = 0; k < n; k++) v = v - 7 * k; break;
	case 3: for (int k = 0; k < n; k++) v = v * 0.5f + k; break;
	case 4: for (int k = 0; k < n; k++) v = v * 0.25f + 2; break;
	case 5: for (int k = 0; k < n; k++) v = k - v; break;
	case 6: for (int k = 0; k < n; k++) v = v + 100; break;
	case 7: for (int k = 0; k < n; k++) v = v * 11 - k; break;
	}
	x[i] = helper(v) + bias;
}
