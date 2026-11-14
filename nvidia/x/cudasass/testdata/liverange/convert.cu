// The witness for DefsUses of the conversion, warp-vote and shared-memory
// opcodes the wait census met in our kernels: F2FP, F2F, F2I, I2F, I2FP,
// FRND, IABS, FLO, BREV, IDP, VOTE, VOTEU, UPOPC, REDUX, MATCH, ATOMS, LDGSTS,
// DEPBAR, R2P, CGAERRBAR, and the WARPSYNC.COLLECTIVE and ENDCOLLECTIVE of a
// vote in divergent code.
// Each kernel keeps its results live across a loop, so that nvdisasm's life
// ranges show which registers each opcode writes and reads.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>

extern "C" __global__ void convert_probe(unsigned *out, const float *in, const double *din, const short *sin, int n)
{
	unsigned acc = 0;
	float f = 0;
	double d = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		float x = in[i], y = in[i + 1];
		__nv_bfloat162 b = __floats2bfloat162_rn(x, y);
		__half2 h = __floats2half2_rn(x, y);
		__nv_fp8x2_storage_t e = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
		acc += *(unsigned *)&b ^ *(unsigned *)&h ^ e;
		acc += __float2uint_rz(x) + (unsigned)__float2int_rn(y) + (unsigned)abs((int)acc - i);
		f += __int2float_rn(i) + __uint2float_rn(acc) + (float)sin[i] + rintf(x) + floorf(y) + truncf(x * y);
		d += (double)x * din[i];
		f += (float)d;
		acc += (unsigned)(((int)acc << 8) >> 8) + __ffs(acc) + __clz(i);
	}
	out[threadIdx.x] = acc + __float_as_uint(f);
}

extern "C" __global__ void vote_probe(unsigned *out, const unsigned *in, int n)
{
	unsigned acc = 0, any = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		unsigned x = in[i];
		any |= __any_sync(0xffffffffu, x > 7u);
		acc += __ballot_sync(0xffffffffu, x & 1u) + __all_sync(0xffffffffu, x != 0u);
		acc += __reduce_add_sync(0xffffffffu, x) + __reduce_max_sync(0xffffffffu, x);
		acc ^= __match_any_sync(0xffffffffu, x >> 4);
		if (__any_sync(0xffffffffu, acc == 0u))
			break;
	}
	out[threadIdx.x] = acc + any;
}

extern "C" __global__ void shared_probe(float *out, const float4 *in, int n)
{
	__shared__ float4 tile[2][256];
	__shared__ unsigned hist[64];
	if (threadIdx.x < 64)
		hist[threadIdx.x] = 0;
	__syncthreads();
	float acc = 0;
	for (int i = 0; i < n; i++) {
		__pipeline_memcpy_async(&tile[i & 1][threadIdx.x], &in[i * blockDim.x + threadIdx.x], sizeof(float4));
		__pipeline_commit();
		__pipeline_wait_prior(0);
		float4 v = tile[i & 1][threadIdx.x];
		acc += v.x + v.y + v.z + v.w;
		atomicAdd(&hist[(unsigned)v.x & 63u], 1u);
		atomicMax(&hist[(unsigned)v.y & 63u], (unsigned)i);
	}
	__syncthreads();
	out[threadIdx.x] = acc + (float)hist[threadIdx.x & 63u];
}

extern "C" __global__ void convert2_probe(float *out, const float *in, const unsigned short *uin, const __nv_fp8x2_storage_t *e8, unsigned d, float lim, int n)
{
	__shared__ int imin[64];
	__shared__ unsigned long long cas[64];
	if (threadIdx.x < 64) {
		imin[threadIdx.x] = 0;
		cas[threadIdx.x] = 0;
	}
	__syncthreads();
	float acc = 0;
	unsigned u = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		float x = in[i];
		__nv_bfloat16 b = __float2bfloat16(x);
		__half2_raw h = __nv_cvt_fp8x2_to_halfraw2(e8[i], __NV_E4M3);
		acc += __bfloat162float(b) + (float)uin[i] + ceilf(x) + (float)__float2int_rd(x) + __half2float(__half(h.x));
		u += (unsigned)i / d + __reduce_or_sync(0xffffffffu, (unsigned)i) + __dp4a(i, (int)u, 0);
		if (lim > 0.5f)
			acc += (float)(u / (d + 1));
		atomicMin(&imin[i & 63], -i);
		atomicAdd(&imin[(i + 1) & 63], i);
		atomicExch(&imin[(i + 2) & 63], (int)u);
		atomicCAS(&cas[i & 63], (unsigned long long)u, (unsigned long long)i);
		if (__any_sync(0xffffffffu, lim > 2.0f))
			break;
	}
	__syncthreads();
	out[threadIdx.x] = acc + (float)u + (float)imin[threadIdx.x & 63] + (float)cas[threadIdx.x & 63];
}

extern "C" __global__ void bits_probe(float *out, const unsigned *in, const float *x, int n)
{
	float a = 0, b = 0, c = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		unsigned m = in[i];
		float v = x[i];
		if (m & 1u)
			a += v;
		if (m & 2u)
			b -= v * v;
		if (m & 4u)
			c += 1.0f;
	}
	out[threadIdx.x] = a + b + c;
}

extern "C" __global__ void fence_probe(unsigned *flag, unsigned *data, unsigned long long *count, int n)
{
	for (int i = 0; i < n; i++) {
		data[threadIdx.x + i * blockDim.x] = i;
		__threadfence();
		if (threadIdx.x == 0)
			atomicAdd(flag, 1u);
		// ptxas aggregates the warp's increments: VOTEU.ANY of the
		// active lanes, then UPOPC of that mask.
		atomicAdd(count, 1ULL);
	}
}

extern "C" __global__ void wide_probe(double *out, const long long *in, unsigned mask, int n)
{
	double acc = 0;
	unsigned bits = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		acc += (double)in[i];
		bits += __popc(mask >> (i & 7));
		mask = mask * 3u + 1u;
	}
	out[threadIdx.x] = acc + bits;
}
