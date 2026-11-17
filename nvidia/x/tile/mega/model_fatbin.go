package mega

import (
	"fmt"
	"strings"
)

// ModelTargetSpec carries architecture metadata needed to emit a multi-arch
// target kernel unit.
type ModelTargetSpec struct {
	Target                string
	ComputeMajor          int
	ComputeMinor          int
	HWComment             string
	MMAInstruction        string
	HasTMEM               bool
	HasTCGen05            bool
	HasCLC                bool
	HasScaleVec4X         bool
	HasWarpBlockScaledMMA bool
}

// EmitModelTargetUnitCUDA emits a per-target RMSNorm + projection probe kernel
// and inline host launcher for multi-arch fatbin dispatch.
func EmitModelTargetUnitCUDA(layerName string, spec ModelTargetSpec) (entry string, src string) {
	entry = fmt.Sprintf("%s_%s_kernel", layerName, spec.Target)
	launcher := fmt.Sprintf("launch_%s_%s", layerName, spec.Target)
	archCode := spec.ComputeMajor*100 + spec.ComputeMinor*10
	hwComment := spec.HWComment
	var b strings.Builder
	fmt.Fprintf(&b, "%s\n", hwComment)
	fmt.Fprintf(&b, "__global__ void %s(\n", entry)
	b.WriteString("    const float* __restrict__ x,\n")
	b.WriteString("    const float* __restrict__ w,\n")
	b.WriteString("    const float* __restrict__ norm_w,\n")
	b.WriteString("    float* __restrict__ out,\n")
	b.WriteString("    int* __restrict__ dispatched_arch,\n")
	b.WriteString("    int cols,\n")
	b.WriteString("    float eps\n")
	b.WriteString(") {\n")
	fmt.Fprintf(&b, "#if !defined(EG_HOST_EMU) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == %d)\n", archCode)
	fmt.Fprintf(&b, "    // PTX MMA path: %s (tmem=%v, tcgen05=%v, clc=%v, scale_vec_4x=%v, warp_block_scale=%v)\n",
		spec.MMAInstruction, spec.HasTMEM, spec.HasTCGen05, spec.HasCLC, spec.HasScaleVec4X, spec.HasWarpBlockScaledMMA)
	b.WriteString("#endif\n")
	b.WriteString("    __shared__ float s_sq[32];\n")
	b.WriteString("    int tid = (int)threadIdx.x;\n")
	b.WriteString("    int nthreads = (int)blockDim.x;\n")
	b.WriteString("    float local_sq = 0.0f;\n")
	b.WriteString("    for (int i = tid; i < cols; i += nthreads) {\n")
	b.WriteString("        float v = x[i];\n")
	b.WriteString("        local_sq += v * v;\n")
	b.WriteString("    }\n")
	b.WriteString("    if (tid < 32) s_sq[tid] = 0.0f;\n")
	b.WriteString("    __syncthreads();\n")
	b.WriteString("    atomicAdd(&s_sq[tid & 31], local_sq);\n")
	b.WriteString("    __syncthreads();\n")
	b.WriteString("    float total_sq = 0.0f;\n")
	b.WriteString("    for (int i = 0; i < 32; ++i) total_sq += s_sq[i];\n")
	b.WriteString("    float inv_rms = rsqrtf(total_sq / (float)(cols > 0 ? cols : 1) + eps);\n")
	b.WriteString("    for (int i = tid; i < cols; i += nthreads) {\n")
	b.WriteString("        float normed = x[i] * inv_rms * norm_w[i];\n")
	b.WriteString("        out[i] = normed * w[i];\n")
	b.WriteString("    }\n")
	b.WriteString("    if (tid == 0 && dispatched_arch != nullptr) {\n")
	fmt.Fprintf(&b, "        *dispatched_arch = %d;\n", archCode)
	b.WriteString("    }\n")
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "inline cudaError_t %s(\n", launcher)
	b.WriteString("    const float* x,\n")
	b.WriteString("    const float* w,\n")
	b.WriteString("    const float* norm_w,\n")
	b.WriteString("    float* out,\n")
	b.WriteString("    int* dispatched_arch,\n")
	b.WriteString("    int cols,\n")
	b.WriteString("    float eps,\n")
	b.WriteString("    cudaStream_t stream\n")
	b.WriteString(") {\n")
	b.WriteString("    dim3 grid(1);\n")
	b.WriteString("    dim3 block(32);\n")
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, x, w, norm_w, out, dispatched_arch, cols, eps);\n", entry)
	b.WriteString("    return cudaGetLastError();\n")
	b.WriteString("}\n")
	return entry, b.String()
}
