// Spin waits whose exit conditions reach the flag they poll only through
// opcodes DefsUses learned from testdata/liverange/defsuses.cu: a float
// compare (FSETP), a half converted to float (HADD2.F32), a float maximum
// (FMNMX), an approximate exponential (MUFU.EX2) and an integer minimum
// (VIMNMX). spin_select picks one of two flags, which ptxas compiles to
// predicated loads and compares. Each must stay unbounded: nothing but a
// flag lets it leave. walk polls successive flags, each addressed by LEA
// and LEA.HI.X, and gives up at the end of the array: counted.
#include <cuda_fp16.h>

extern "C" __global__ void spin_fsetp(const volatile float *flag, float *out)
{
	while (*flag <= 0.5f)
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void spin_half(const volatile unsigned short *flag, float *out)
{
	while (__half2float(__ushort_as_half(*flag)) == 0.0f)
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void spin_fmnmx(const volatile float *flag, float floor, float *out)
{
	while (fmaxf(*flag, floor) < 1.0f)
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void spin_mufu(const volatile float *flag, float *out)
{
	while (exp2f(*flag) < 2.0f)
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void spin_select(const volatile float *flag, const volatile float *alt, float *out)
{
	for (int k = 0;; k++) {
		float v = k & 1 ? *flag : *alt;
		if (v > 0.0f)
			break;
	}
	out[threadIdx.x] = 1;
}

extern "C" __global__ void spin_vimnmx(const volatile int *flag, int cap, int *out)
{
	while (min(*flag, cap) == 0)
		;
	out[threadIdx.x] = 1;
}

extern "C" __global__ void walk(const volatile int *flags, long long n, int stride, int *out)
{
	long long i = threadIdx.x;
	while (i < n && flags[i] == 0)
		i += stride;
	out[threadIdx.x] = (int)i;
}

