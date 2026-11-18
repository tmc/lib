// Kernel for the cudasass DiagnoseFaultPC parameter-bank test.
//
// probe_fault takes a 0x220-byte struct whose first word is a pointer (param 0,
// offset 0x00) followed by a second pointer (param 1, offset 0x220). On sm_121a,
// EIATTR_PARAM_CBANK is 0x380, so param 0 sits at c[0x0][0x380]. Using the
// pre-Blackwell base 0x160 would compute 0x380 - 0x160 = 0x220 and misattribute
// a load through param 0 to param 1.

struct PadPtr {
	const int* ptr;
	unsigned long long rest[67];
};

extern "C" __global__ void probe_fault(PadPtr a, const int* __restrict__ b, int* __restrict__ out) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	out[i] = a.ptr[i] + b[i];
}
