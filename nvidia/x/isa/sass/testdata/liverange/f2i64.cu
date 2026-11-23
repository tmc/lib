// The witness for DefsUses of F2I with a 64-bit integer destination, which
// writes a register pair from one source register. The 64-bit division
// subroutine ptxas emits holds the unsigned form.
extern "C" __global__ void f2i64_probe(unsigned long long *out, const float *in, int n)
{
	unsigned long long acc = 0;
	long long s = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		acc += __float2ull_rz(in[i]);
		s += __float2ll_rz(in[i + 1]);
	}
	out[threadIdx.x] = acc ^ (unsigned long long)s;
}
