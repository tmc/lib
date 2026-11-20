__device__ int hits;
__constant__ float scale = 3.0f;
__device__ __noinline__ float helper(float v) { return v * scale + 1.0f; }
