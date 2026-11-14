// The four shapes a device wait takes, as nvcc compiles them: a spin on a
// flag with a %globaltimer deadline that stores a cause code before it
// leaves (bounded), the same without the store (bounded without a cause
// code), the same without the deadline (unbounded), and a spin count that
// gives up (counted). cta_barrier loops over __syncthreads, which waits
// only on its own CTA: local, not a wait.
//
// bounded.mutant.sm_121a.sass is bounded.sm_121a.sass with the deadline
// branch of bounded overwritten by the cubin's own NOP encoding; see gen.sh.

static __device__ __forceinline__ unsigned long long globaltimer()
{
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

static __device__ __forceinline__ int ld_acquire(const int *p)
{
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}

extern "C" __global__ void bounded(const int *flag, unsigned long long budget, int *cause)
{
	unsigned long long deadline = globaltimer() + budget;
	while (ld_acquire(flag) == 0) {
		if (globaltimer() > deadline) {
			*cause = 7;
			return;
		}
	}
	cause[1 + threadIdx.x] = 1;
}

extern "C" __global__ void bounded_nocause(const int *flag, unsigned long long budget, int *out)
{
	unsigned long long deadline = globaltimer() + budget;
	while (ld_acquire(flag) == 0) {
		if (globaltimer() > deadline)
			return;
	}
	out[threadIdx.x] = 1;
}

extern "C" __global__ void unbounded(const int *flag, int *out)
{
	while (ld_acquire(flag) == 0)
		__nanosleep(32);
	out[threadIdx.x] = 1;
}

extern "C" __global__ void counted(const int *flag, int limit, int *cause)
{
	for (int i = 0; ld_acquire(flag) == 0; i++) {
		if (i == limit) {
			*cause = 4;
			return;
		}
	}
	cause[1 + threadIdx.x] = 1;
}

extern "C" __global__ void cta_barrier(int n, float *x)
{
	for (int i = 0; i < n; i++) {
		x[threadIdx.x] += x[(threadIdx.x + 1) % blockDim.x];
		__syncthreads();
	}
}
