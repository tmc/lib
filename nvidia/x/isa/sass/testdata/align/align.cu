// Kernels for the cudavet cubin alignment example.
//
// scale4 reads and writes through float4, so ptxas emits 128-bit global
// accesses that need 16-byte-aligned pointers. scale1 does the same work one
// float at a time and needs only 4-byte alignment. scale4guarded checks both
// pointers at run time and falls back to the scalar loop when either is not
// 16-byte aligned, so its 128-bit accesses are never reached with a
// misaligned pointer.

extern "C" __global__ void scale4(const float* __restrict__ in, float* __restrict__ out, float a, int n4) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n4) {
		float4 v = reinterpret_cast<const float4*>(in)[i];
		v.x *= a; v.y *= a; v.z *= a; v.w *= a;
		reinterpret_cast<float4*>(out)[i] = v;
	}
}

extern "C" __global__ void scale1(const float* __restrict__ in, float* __restrict__ out, float a, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) {
		out[i] = in[i] * a;
	}
}

extern "C" __global__ void scale4guarded(const float* __restrict__ in, float* __restrict__ out, float a, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	bool aligned = ((reinterpret_cast<unsigned long long>(in) | reinterpret_cast<unsigned long long>(out)) & 15) == 0;
	if (aligned) {
		if (4 * i + 3 < n) {
			float4 v = reinterpret_cast<const float4*>(in)[i];
			v.x *= a; v.y *= a; v.z *= a; v.w *= a;
			reinterpret_cast<float4*>(out)[i] = v;
		}
	} else {
		for (int j = 4 * i; j < 4 * i + 4 && j < n; j++) {
			out[j] = in[j] * a;
		}
	}
}
