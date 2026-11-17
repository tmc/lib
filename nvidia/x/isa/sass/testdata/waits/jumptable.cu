// A wait behind a switch that ptxas compiles to a jump table: an indirect
// BRXU whose targets nvdisasm names in a BRANCH_TARGETS annotation, as in
// the serve megakernel, which switches on its row count. Each case spins on
// the flag with a %globaltimer deadline (bounded); jumptable_nodeadline is
// the same with the deadline deleted (unbounded).

static __device__ __forceinline__ unsigned long long globaltimer()
{
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

template <int R>
static __device__ __forceinline__ void work(float *out, const float *in)
{
#pragma unroll
	for (int r = 0; r < R; r++)
		out[r * blockDim.x + threadIdx.x] = in[r * blockDim.x + threadIdx.x] * (r + 1);
}

template <bool Deadline>
static __device__ __forceinline__ void spin(const volatile int *flag, unsigned long long budget, int *cause)
{
	unsigned long long t0 = globaltimer();
	while (*flag == 0) {
		if (Deadline && globaltimer() - t0 > budget) {
			*cause = 7;
			return;
		}
		__nanosleep(32);
	}
}

template <bool Deadline>
static __device__ __forceinline__ void body(int rows, float *out, const float *in, const volatile int *flag, unsigned long long budget, int *cause)
{
	switch (rows) {
	case 1: work<1>(out, in); spin<Deadline>(flag, budget, cause); work<1>(out, in); break;
	case 2: work<2>(out, in); spin<Deadline>(flag, budget, cause); work<2>(out, in); break;
	case 3: work<3>(out, in); spin<Deadline>(flag, budget, cause); work<3>(out, in); break;
	case 4: work<4>(out, in); spin<Deadline>(flag, budget, cause); work<4>(out, in); break;
	case 5: work<5>(out, in); spin<Deadline>(flag, budget, cause); work<5>(out, in); break;
	case 6: work<6>(out, in); spin<Deadline>(flag, budget, cause); work<6>(out, in); break;
	}
}

extern "C" __global__ void jumptable(int rows, float *out, const float *in, const volatile int *flag, unsigned long long budget, int *cause)
{
	body<true>(rows, out, in, flag, budget, cause);
}

extern "C" __global__ void jumptable_nodeadline(int rows, float *out, const float *in, const volatile int *flag, int *cause)
{
	body<false>(rows, out, in, flag, 0, cause);
}
