// Controls for the hierarchy record: pairs of kernels that differ in one
// level of the memory hierarchy and in nothing else. gen.sh compiles them.

// shared_small and shared_large differ only in the size of one static
// shared array; the code that touches it is the same.
template <int N>
__device__ void stage(float *out) {
	__shared__ float buf[N];
	buf[threadIdx.x] = threadIdx.x;
	__syncthreads();
	out[threadIdx.x] = buf[(threadIdx.x * 7) % 24];
}

extern "C" __global__ void shared_small(float *out) { stage<256>(out); }
extern "C" __global__ void shared_large(float *out) { stage<8192>(out); }

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
// tmem_used, tmem_alloc_only and tmem_unused run the same code, except
// that where tmem_used allocates 32 columns of Tensor Memory, round-trips a
// value through them and frees them, tmem_alloc_only only allocates and
// frees them, and tmem_unused keeps the same values live with empty asm.
enum { Unused, AllocOnly, RoundTrip };

template <int Mode>
__device__ void roundtrip(float *out) {
	__shared__ unsigned slot;
	unsigned v = threadIdx.x;
	// Twenty-four live values set the register count of both variants, so the
	// Tensor Memory instructions do not.
	float live[24];
#pragma unroll
	for (int i = 0; i < 24; i++) {
		live[i] = out[blockIdx.x * 24 + i];
	}
	if (threadIdx.x == 0) {
		slot = __float_as_uint(out[0]);
	}
	__syncthreads();
	if (threadIdx.x < 32) {
		unsigned p = __cvta_generic_to_shared(&slot);
		if (Mode != Unused) {
			asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" ::"r"(p));
			asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
		} else {
			asm volatile("" ::"r"(p));
		}
	}
	__syncthreads();
	unsigned taddr = slot;
	if (threadIdx.x < 32) {
		if (Mode == RoundTrip) {
			asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(taddr), "r"(v));
			asm volatile("tcgen05.wait::st.sync.aligned;");
			asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v) : "r"(taddr));
			asm volatile("tcgen05.wait::ld.sync.aligned;");
		} else {
			asm volatile("mov.b32 %0, %1;" : "=r"(v) : "r"(v), "r"(taddr));
		}
	}
	__syncthreads();
	if (threadIdx.x < 32) {
		if (Mode != Unused) {
			asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" ::"r"(taddr));
		} else {
			asm volatile("" ::"r"(taddr));
		}
	}
	v ^= taddr;
	float sum = 0;
#pragma unroll
	for (int i = 0; i < 24; i++) {
		sum += live[i] * live[(i + 1) % 24];
	}
	out[threadIdx.x] = v + sum;
}

extern "C" __global__ void tmem_used(float *out) { roundtrip<RoundTrip>(out); }
extern "C" __global__ void tmem_alloc_only(float *out) { roundtrip<AllocOnly>(out); }
extern "C" __global__ void tmem_unused(float *out) { roundtrip<Unused>(out); }
#endif
