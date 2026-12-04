package mega

import (
	"fmt"
	"strings"
)

// CUDALowerStageDeviceParts converts a stage kernel's __global__ CUDA source into its
// helper/comment prelude and its EG_DEV __device__ function taking
// (dim3 eg_bidx, dim3 eg_gdim, ...).
func CUDALowerStageDeviceParts(stageName, raw string, threads int, isNonWGMMAAttn bool, seenHelpers map[string]bool) (prelude, fnBody string, err error) {
	if threads <= 0 {
		threads = 256
	}
	marker := fmt.Sprintf("__global__ void __launch_bounds__(%d) %s(\n    ", threads, stageName)
	idx := strings.Index(raw, marker)
	if idx < 0 {
		return "", "", fmt.Errorf("stage %s: unexpected kernel header in generated CUDA", stageName)
	}
	prefix := raw[:idx]
	body := raw[idx+len(marker):]
	body = strings.ReplaceAll(body, "blockIdx.", "eg_bidx.")
	body = strings.ReplaceAll(body, "gridDim.", "eg_gdim.")
	if isNonWGMMAAttn {
		body = strings.ReplaceAll(body,
			"    alignas(16) __shared__ unsigned char ring[RING_BYTES];",
			"#if defined(EG_HOST_EMU)\n    alignas(16) __shared__ unsigned char ring[RING_BYTES];\n#else\n    extern __shared__ __align__(16) unsigned char ring[];\n#endif")
	}
	if threads < 256 {
		body = strings.ReplaceAll(body, "__syncthreads()", fmt.Sprintf("asm volatile(\"bar.sync 1, %d;\" ::: \"memory\")", threads))
		openIdx := strings.Index(body, ") {")
		if openIdx < 0 {
			return "", "", fmt.Errorf("stage %s: missing parameter list close in generated CUDA", stageName)
		}
		insertPos := openIdx + len(") {")
		body = body[:insertPos] + fmt.Sprintf("\n    if (threadIdx.x >= %d) return;", threads) + body[insertPos:]
	}

	// Separate any helper blocks in prefix from the trailing comment/template lines.
	var commentLines []string
	var helperLines []string
	for _, line := range strings.Split(strings.TrimSuffix(prefix, "\n"), "\n") {
		if strings.HasPrefix(line, "//") || strings.HasPrefix(line, "template ") {
			commentLines = append(commentLines, line)
		} else {
			helperLines = append(helperLines, line)
		}
	}
	var pre strings.Builder
	if helperBlock := strings.TrimSpace(strings.Join(helperLines, "\n")); helperBlock != "" && !seenHelpers[helperBlock] {
		seenHelpers[helperBlock] = true
		pre.WriteString(helperBlock)
		pre.WriteString("\n\n")
	}
	for _, line := range commentLines {
		pre.WriteString(line)
		pre.WriteString("\n")
	}
	fnBody = fmt.Sprintf("EG_DEV void %s_dev(\n    dim3 eg_bidx,\n    dim3 eg_gdim,\n    %s", stageName, body)
	return pre.String(), fnBody, nil
}

// EmitCUDALowerMegakernelEntryHeader emits the persistent megakernel entry signature.
func EmitCUDALowerMegakernelEntryHeader(name string, params []string, instrumented bool) string {
	var b strings.Builder
	if !instrumented {
		fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
			name, strings.Join(params, ",\n    "))
		return b.String()
	}
	paramsJoined := strings.Join(params, ",\n    ")
	b.WriteString("#if !defined(CUDAPROFILE_DISABLE)\n")
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s,\n    unsigned char* __restrict__ prof) {\n",
		name, paramsJoined)
	b.WriteString("#else\n")
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
		name, paramsJoined)
	b.WriteString("#endif\n")
	return b.String()
}
