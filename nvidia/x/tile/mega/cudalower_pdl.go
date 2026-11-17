package mega

import (
	"fmt"
	"strings"
)

// PDLHelpers returns the device and host-emulated C++ helpers for Hopper/Blackwell
// Programmatic Dependent Launch (griddepcontrol.launch_dependents and
// griddepcontrol.wait).
//
// On real hardware (__CUDA_ARCH__ >= 900), eg_pdl_trigger emits
// griddepcontrol.launch_dependents and eg_pdl_wait emits griddepcontrol.wait.
// Under host emulation (EG_EMU / EG_HOST_EMU / CUDAHOSTEMU), they delegate to
// eg_emu_pdl_launch_dependents and eg_emu_pdl_wait.
func PDLHelpers() string {
	return pdlPrelude
}

const pdlPrelude = `#ifndef EG_PDL_PRELUDE
#define EG_PDL_PRELUDE

#if defined(EG_HOST_EMU) || defined(EG_EMU) || defined(CUDAHOSTEMU)
#ifndef EG_EMU_PDL_H
inline void eg_emu_pdl_register_buffer(void* ptr, size_t bytes, uint32_t stage_id = 1) {
    (void)ptr;
    (void)bytes;
    (void)stage_id;
}
inline void eg_emu_pdl_launch_dependents(uint32_t stage_id = 1) { (void)stage_id; }
inline void eg_emu_pdl_wait(uint32_t stage_id = 1) { (void)stage_id; }
inline int eg_emu_pdl_violation_count() { return 0; }
#endif

#ifndef EG_EMU_PDL_LAUNCH_TYPES
#define EG_EMU_PDL_LAUNCH_TYPES 1
enum cudaLaunchAttributeID {
    cudaLaunchAttributeProgrammaticStreamSerialization = 9,
};
union cudaLaunchAttributeValue {
    int programmaticStreamSerializationAllowed;
};
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned int numAttrs;
};
template <typename K, typename... Args>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, K kernel, Args... args) {
    eg_emu_launch(cfg->gridDim, cfg->blockDim, cfg->dynamicSmemBytes, kernel, args...);
    return cudaSuccess;
}
#endif
#endif

#ifndef EG_PDL_DEVICE_HELPERS
#define EG_PDL_DEVICE_HELPERS 1
EG_DEV void eg_pdl_trigger(uint32_t stage) {
#if defined(EG_NO_PDL_TRIGGER)
    (void)stage;
#elif defined(EG_HOST_EMU) || defined(EG_EMU) || defined(CUDAHOSTEMU)
    eg_emu_pdl_launch_dependents(stage);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    (void)stage;
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#else
    (void)stage;
#endif
}

EG_DEV void eg_pdl_wait(uint32_t stage) {
#if defined(EG_NO_PDL_WAIT)
    (void)stage;
#elif defined(EG_HOST_EMU) || defined(EG_EMU) || defined(CUDAHOSTEMU)
    eg_emu_pdl_wait(stage);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    (void)stage;
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#else
    (void)stage;
#endif
}
#endif

#endif // EG_PDL_PRELUDE
`

// EmitCUDALowerPDLStageWrapper emits the __global__ PDL wrapper kernel for a stage.
func EmitCUDALowerPDLStageWrapper(
	blockX int,
	stName string,
	stageParams, args []string,
	waitStage, trigStage int,
	isGEMM, isTile bool,
	m, rows int,
) string {
	var kernBuf strings.Builder
	fmt.Fprintf(&kernBuf, "\n__global__ void __launch_bounds__(%d) %s(\n    %s) {\n",
		blockX, stName, strings.Join(stageParams, ",\n    "))
	if waitStage > 0 {
		fmt.Fprintf(&kernBuf, "    eg_pdl_wait(%du);\n", waitStage)
	}
	switch {
	case isGEMM:
		fmt.Fprintf(&kernBuf, "    %s_dev<%d>(blockIdx, gridDim, %s);\n",
			stName, m, strings.Join(args, ", "))
	case isTile:
		fmt.Fprintf(&kernBuf, "    %s_dev(blockIdx, gridDim, %d, %s);\n",
			stName, m, strings.Join(args, ", "))
	default:
		fmt.Fprintf(&kernBuf, "    %s_dev(blockIdx, gridDim, %d, %s);\n",
			stName, rows, strings.Join(args, ", "))
	}
	if trigStage > 0 {
		kernBuf.WriteString("    __syncthreads();\n")
		fmt.Fprintf(&kernBuf, "    eg_pdl_trigger(%du);\n", trigStage)
	}
	kernBuf.WriteString("}\n")
	return kernBuf.String()
}

// CUDALowerPDLStageDeviceCUDA rewrites a raw stage kernel into an EG_DEV helper.
func CUDALowerPDLStageDeviceCUDA(stName string, blockX int, raw string, seenHelpers map[string]bool) (string, error) {
	marker := fmt.Sprintf("__global__ void __launch_bounds__(%d) %s(\n    ", blockX, stName)
	idx := strings.Index(raw, marker)
	if idx < 0 {
		return "", fmt.Errorf("pdl stage %s: unexpected kernel header in generated CUDA", stName)
	}
	prefix := raw[:idx]
	body := raw[idx+len(marker):]
	body = strings.ReplaceAll(body, "blockIdx.", "eg_bidx.")
	body = strings.ReplaceAll(body, "gridDim.", "eg_gdim.")

	var commentLines []string
	var helperLines []string
	for _, line := range strings.Split(strings.TrimSuffix(prefix, "\n"), "\n") {
		if strings.HasPrefix(line, "//") || strings.HasPrefix(line, "template ") {
			commentLines = append(commentLines, line)
		} else {
			helperLines = append(helperLines, line)
		}
	}
	var b strings.Builder
	if helperBlock := strings.TrimSpace(strings.Join(helperLines, "\n")); helperBlock != "" && !seenHelpers[helperBlock] {
		seenHelpers[helperBlock] = true
		b.WriteString(helperBlock)
		b.WriteString("\n\n")
	}
	for _, line := range commentLines {
		b.WriteString(line)
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "EG_DEV void %s_dev(\n    dim3 eg_bidx,\n    dim3 eg_gdim,\n    %s", stName, body)
	return b.String(), nil
}
