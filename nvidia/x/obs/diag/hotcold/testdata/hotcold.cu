// Hot/cold differential harness for package hotcold. Thread 0 measures;
// the block's other threads wait at the closing barrier.
#define SENTINEL 0x7fbadbad

extern "C" __global__ void hotcold_rsq(const float *in, float *out, unsigned long long *t) {
	if (threadIdx.x == 0) {
		float a = in[0], c = in[1];
		if (__float_as_int(a + c) != SENTINEL) {
			unsigned long long c0, c1;
			asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0) :: "memory");
			float x;
			asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(a));
			float y = x + c;
			if (__float_as_int(y) != SENTINEL) {
				asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1) :: "memory");
				out[0] = y;
				t[0] = c1 - c0;
			}
		}
	}
	__syncthreads();
}

extern "C" __global__ void hotcold_imad(const int *in, int *out, unsigned long long *t) {
	if (threadIdx.x == 0) {
		int a = in[0], b = in[1], c = in[2];
		if (a + b + c != SENTINEL) {
			unsigned long long c0, c1;
			asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0) :: "memory");
			int x;
			asm volatile("mad.lo.s32 %0, %1, %2, %3;" : "=r"(x) : "r"(a), "r"(b), "r"(c));
			int y = x ^ c;
			if (y != SENTINEL) {
				asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1) :: "memory");
				out[0] = y;
				t[0] = c1 - c0;
			}
		}
	}
	__syncthreads();
}

// rsq_chain times n dependent MUFU.RSQ, the reference the differential is
// checked against. n is a compile-time constant per kernel so the chain is
// straight-line.
template <int N>
__device__ void rsq_chain(const float *in, float *out, unsigned long long *t) {
	if (threadIdx.x == 0) {
		float a = in[0], c = in[1];
		if (__float_as_int(a + c) != SENTINEL) {
			unsigned long long c0, c1;
			asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0) :: "memory");
			float x = a;
#pragma unroll
			for (int i = 0; i < N; i++) {
				asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(x));
			}
			float y = x + c;
			if (__float_as_int(y) != SENTINEL) {
				asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1) :: "memory");
				out[0] = y;
				t[0] = c1 - c0;
			}
		}
	}
	__syncthreads();
}

extern "C" __global__ void rsq_chain1(const float *in, float *out, unsigned long long *t) { rsq_chain<1>(in, out, t); }
extern "C" __global__ void rsq_chain33(const float *in, float *out, unsigned long long *t) { rsq_chain<33>(in, out, t); }
