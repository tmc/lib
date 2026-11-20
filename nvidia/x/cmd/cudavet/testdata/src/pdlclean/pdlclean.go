package pdlclean

import (
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

const cleanKernels = `
static inline __device__ void my_pdl_wait(void) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
}

static inline __device__ void my_pdl_release(void) {
	asm volatile("griddepcontrol.launch_dependents;" :::);
}

extern "C" __global__ void producer_kernel(float *act, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) act[i] = 1.0f;
	my_pdl_release();
}

extern "C" __global__ void consumer_helper_wait(const float *act, float *out, int n) {
	my_pdl_wait();
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = act[i];
}

extern "C" __global__ void consumer_builtin_wait(const float *act, float *out, int n) {
	cudaGridDependencySynchronize();
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = act[i];
}

extern "C" __global__ void ordinary_no_pdl(const float *in, float *out, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = in[i];
}
`

const cleanPTX = `
.visible .entry ptx_consumer(.param .u64 in_p, .param .u64 out_p) {
	.reg .b64 %rd<3>;
	.reg .f32 %f1;
	ld.param.u64 %rd1, [in_p];
	ld.param.u64 %rd2, [out_p];
	griddepcontrol.wait;
	ld.global.f32 %f1, [%rd1];
	st.global.f32 [%rd2], %f1;
	ret;
}
`

func allClean(mod driver.Module, in, out cuda.Slice[float32], s *cuda.Stream, params []unsafe.Pointer) error {
	prod, _ := mod.Function("producer_kernel")
	cons1, _ := mod.Function("consumer_helper_wait")
	cons2, _ := mod.Function("consumer_builtin_wait")
	ord, _ := mod.Function("ordinary_no_pdl")
	ptxFn, _ := mod.Function("ptx_consumer")

	_ = cuda.RawKernel(prod).Grid(1, 1, 1).Block(256, 1, 1).WithProgrammaticStreamSerialization(true).On(s).Launch(out)
	_ = cuda.RawKernel(cons1).Grid(1, 1, 1).Block(256, 1, 1).WithProgrammaticStreamSerialization(true).On(s).Launch(in, out)
	_ = cuda.RawKernel(cons2).Grid(1, 1, 1).Block(256, 1, 1).WithProgrammaticStreamSerialization(true).On(s).Launch(in, out)
	_ = cuda.RawKernel(ptxFn).Grid(1, 1, 1).Block(256, 1, 1).WithProgrammaticStreamSerialization(true).On(s).Launch(in, out)
	_ = cuda.RawKernel(ord).Grid(1, 1, 1).Block(256, 1, 1).WithProgrammaticStreamSerialization(false).On(s).Launch(in, out)
	_ = cuda.RawKernel(ord).Grid(1, 1, 1).Block(256, 1, 1).On(s).Launch(in, out)

	attrs := []driver.LaunchAttribute{cuda.ProgrammaticStreamSerializationAttr(true)}
	return cons1.LaunchKernelEx(&driver.LaunchConfig{
		GridDim:  driver.Dims(1, 1, 1),
		BlockDim: driver.Dims(256, 1, 1),
		Attrs:    attrs,
	}, params)
}
