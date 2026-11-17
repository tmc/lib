// Waits whose loops call a subroutine of the same function. In spin_call
// and spin_call_branch the polled flag reaches the exit only through the
// subroutine's result; in spin_call_branch only on the path through the
// subroutine's taken branch, while its fall-through path runs a loop of
// its own. spin_div divides the flag by a parameter, which calls the
// division slow path. All three must stay unbounded. count_call passes a
// counter through the subroutine and polls nothing: it is not a wait.
// spin_call_twice calls one subroutine from two places in the loop.

__device__ __noinline__ int ready(int v) { return v > 3; }

__device__ __noinline__ int ready_branch(int v, int k)
{
	if (v > k) {
		int s = 0;
#pragma unroll 1
		for (int i = 0; i < k; i++)
			s = s * 3 + i;
		return s & 1;
	}
	return v & 1;
}

extern "C" __global__ void spin_call(const volatile int *flag, int *out)
{
	while (!ready(*flag))
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void spin_call_branch(const volatile int *flag, int k, int *out)
{
	while (!ready_branch(*flag, k))
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void spin_div(const volatile float *flag, float d, float *out)
{
	while (*flag / d < 1.0f)
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void count_call(int *out)
{
	int i = 0;
	while (!ready(i))
		i++;
	out[threadIdx.x] = i;
}

extern "C" __global__ void spin_call_twice(const volatile int *flag, int k, int *out)
{
	int n = 0;
	while (!ready_branch(n, k) && !ready_branch(*flag, k))
		n++;
	out[threadIdx.x] = n;
}
