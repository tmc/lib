package cudalsp

import "testing"

func TestLintCUDA(t *testing.T) {
	cases := []struct {
		name      string
		src       string
		wantCheck string
		wantNone  bool
	}{
		{
			name: "ptx_cp_async_missing_memory_clobber",
			src: `static __device__ void dq8_cp_async_4B(uint32_t smem, const void* gmem) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem), "l"(gmem));
}`,
			wantCheck: "ptxclobber",
		},
		{
			name: "ptx_cp_async_with_memory_clobber_clean",
			src: `static __device__ void dq8_cp_async_4B(uint32_t smem, const void* gmem) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem), "l"(gmem) : "memory");
}`,
			wantNone: true,
		},
		{
			name: "alloc_async_unzeroed_scratch",
			src: `void launch(cudaStream_t s) {
	float* scratch = nullptr;
	cudaMallocAsync(&scratch, 4096, s);
	my_kernel<<<1, 32, 0, s>>>(scratch);
}`,
			wantCheck: "allocdet",
		},
		{
			name: "alloc_async_zeroed_clean",
			src: `void launch(cudaStream_t s) {
	float* scratch = nullptr;
	cudaMallocAsync(&scratch, 4096, s);
	cudaMemsetAsync(scratch, 0, 4096, s);
	my_kernel<<<1, 32, 0, s>>>(scratch);
}`,
			wantNone: true,
		},
		{
			name: "nanexp_fast_math",
			src: `__global__ void softmax(float* x) {
	float m = -INFINITY;
	x[threadIdx.x] = __expf(x[threadIdx.x] - m);
}`,
			wantCheck: "nanexp",
		},
		{
			name: "nanexp_guarded_clean",
			src: `__global__ void softmax(float* x) {
	float v = x[threadIdx.x];
	if (isnan(v)) return;
	x[threadIdx.x] = __expf(v);
}`,
			wantNone: true,
		},
		{
			name: "clean_kernel_with_comments",
			src: `// cudaMallocAsync and __expf in comments should never trigger
__global__ void vec_add(const float* a, const float* b, float* c, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) c[i] = a[i] + b[i];
}`,
			wantNone: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := LintCUDA([]byte(tc.src))
			if tc.wantNone {
				if len(got) != 0 {
					t.Fatalf("got findings %+v, want none", got)
				}
				return
			}
			for _, f := range got {
				if f.Check == tc.wantCheck {
					return
				}
			}
			t.Fatalf("got findings %+v, want check %q", got, tc.wantCheck)
		})
	}
}
