// The witness for DefsUses of LEA, ULEA, FSETP, FSEL, FMNMX, MUFU, FCHK,
// HADD2, VIMNMX, IMNMX, USHF, USEL and WARPSYNC, and of the carry-out and
// 64-bit forms of IADD, IMAD and SEL. Each kernel computes
// 64-bit addresses from 32-bit indices, compares and selects floats,
// divides, converts halves, and keeps the results live across loops, so
// that nvdisasm's life ranges show which registers each of those opcodes
// writes and reads.
#include <cuda_fp16.h>

extern "C" __global__ void lea_probe(float *out, const float *in, const int *idx, long long stride, int n)
{
	float acc = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		long long j = (long long)idx[i] * stride;
		acc += in[j] + in[i / 3];
	}
	out[blockIdx.x * (long long)n + threadIdx.x] = acc;
}

extern "C" __global__ void float_probe(float *out, const float *in, int n, float lo, float hi)
{
	float m = -INFINITY, s = 0, q = 1;
	int best = -1;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		float x = in[i];
		if (x > m || (x == m && i < best)) {
			m = x;
			best = i;
		}
		m = fmaxf(m, fminf(x, hi));
		s += exp2f(x - m) + __expf(x) + rsqrtf(fabsf(x) + 1) + __sinf(x) * __cosf(x) + __log2f(x + 2);
		q = q / (x + lo);
		if (x != x || s > hi)
			break;
	}
	__syncwarp();
	out[threadIdx.x] = m + s + q + (best > 0 ? 1.0f : 2.0f);
}

extern "C" __global__ void half_probe(float *out, const __half *in, const __half2 *in2, int n)
{
	float acc = 0;
	__half2 h = __float2half2_rn(0);
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		acc += __half2float(in[i]);
		h = __hadd2(h, in2[i]);
	}
	out[threadIdx.x] = acc + __low2float(h) + __high2float(h);
}

extern "C" __global__ void minmax_probe(int *out, const int *in, const long long *in64, long long lim, int n)
{
	int lo = 1 << 30, hi = -(1 << 30);
	unsigned ulo = ~0u;
	long long m64 = lim;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		lo = min(lo, in[i]);
		hi = max(hi, in[i]);
		ulo = min(ulo, (unsigned)in[i]);
		m64 = min(m64, in64[i]);
	}
	out[threadIdx.x] = lo + hi + (int)ulo + (int)m64;
}

extern "C" __global__ void uniform_probe(float *out, const float *in, long long n, int shift)
{
	// A per-block base computed from kernel parameters lives in uniform
	// registers: USHF, and on sm_90 ULEA with a carry.
	long long base = ((long long)blockIdx.x << shift) * n;
	int lane = __shfl_sync(0xffffffff, (int)n, 0);
	float acc = 0;
#pragma unroll 1
	for (long long i = threadIdx.x; i < n; i += blockDim.x)
		acc += in[base + i + lane];
	out[base + threadIdx.x] = acc;
}

extern "C" __global__ void hadd_probe(__half *out, const __half *in, const __half2 *in2, int n)
{
	__half a = __float2half(0);
	__half2 h = __float2half2_rn(0);
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		a = __hadd(a, in[i]);
		h = __hadd2_sat(h, in2[i]);
	}
	out[threadIdx.x] = __hadd(a, __hadd(__low2half(h), __high2half(h)));
}

extern "C" __global__ void reduce_probe(float *out, int *tokens, const float *in, const float *const *rows, int n)
{
	// BatchArgmax's tree reduction from examples/llama-infer/forward.cu,
	// with a simpler compare: the shared base is a ULEA of the CTA's
	// shared window.
	__shared__ float values[256];
	__shared__ int indices[256];
	int tid = threadIdx.x;
	const float *row = rows[blockIdx.x];
	float best = -3.402823466e+38F;
	int index = -1;
	for (int i = tid; i < n; i += blockDim.x) {
		float x = row[i] + in[i];
		if (x > best || (x == best && (index < 0 || i < index))) {
			best = x;
			index = i;
		}
	}
	values[tid] = best;
	indices[tid] = index;
	__syncthreads();
	for (int offset = blockDim.x / 2; offset; offset >>= 1) {
		if (tid < offset) {
			float other = values[tid + offset];
			int otherIndex = indices[tid + offset];
			if (other > values[tid]) {
				values[tid] = other;
				indices[tid] = otherIndex;
			}
		}
		__syncthreads();
	}
	if (tid == 0) {
		tokens[blockIdx.x] = indices[0] < 0 ? 0 : indices[0];
		out[blockIdx.x] = values[0];
	}
}

extern "C" __global__ void approx_probe(float *out, double *dout, const float *in, const double *din, const int *idx, long long k, int s, int n)
{
	// The MUFU functions and FMNMX forms ptxas emits only for the
	// approximate or NaN-propagating PTX instructions, a sign-extended
	// index (LEA.HI.X.SX32), and a uniform arithmetic shift (USHF.R.S64).
	float acc = 0, m = 0;
	double dacc = 0;
	const float *p = in + (k >> s);
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		float x = p[idx[i]], y;
		double d = din[i], e;
		asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
		acc += y;
		asm("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
		acc += y;
		asm("max.NaN.f32 %0, %1, %2;" : "=f"(m) : "f"(m), "f"(x));
		asm("min.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(acc), "f"(x));
		acc += y;
		asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(e) : "d"(d));
		dacc += e;
		asm("rsqrt.approx.f64 %0, %1;" : "=d"(e) : "d"(d));
		dacc += e;
	}
	out[threadIdx.x] = acc + m;
	dout[threadIdx.x] = dacc;
}

extern "C" __global__ void div64_probe(long long *out, const long long *in, long long d, int n)
{
	// 64-bit integer division and remainder, which ptxas lowers to a
	// called subroutine: IADD and IMAD.WIDE.U32 with carry-outs,
	// IMAD.HI.U32 with a carry-out, SEL.64, and RET.
	long long q = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x)
		q += in[i] / d + in[i] % (d + 1);
	out[threadIdx.x] = q;
}

extern "C" __global__ void mulhi_probe(unsigned *out, const unsigned *a, const unsigned *b, const unsigned *c)
{
	// IMAD.HI.U32 without a carry-out adds a single register.
	int i = threadIdx.x;
	out[i] = __umulhi(a[i], b[i]) + c[i];
}
