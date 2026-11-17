package mega

import (
	"errors"
	"fmt"
	"strings"
)

const iketSpanTimerPrelude = `
__device__ __forceinline__ unsigned long long eg_iket_timer_ns() {
#if defined(CUDAHOSTEMU) || defined(EG_HOST_EMU) || !defined(__CUDA_ARCH__)
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}
`

// WrapMegakernelWithIKETSpanTimer rewrites a traced megakernel CUDA translation
// unit to record end-to-end device timer spans and optional planted stage spin.
func WrapMegakernelWithIKETSpanTimer(prelude, cudaSrc, entryName string, numStages, plantedSlowStage int, plantedSlowStageName string, plantedDelayNs uint64) (string, error) {
	if plantedSlowStage >= 0 && plantedSlowStage < numStages && plantedDelayNs > 0 {
		fnMarker := plantedSlowStageName + "_dev("
		fnIdx := strings.Index(cudaSrc, fnMarker)
		if fnIdx < 0 {
			return "", fmt.Errorf("qualify: stage function %q not found in TracedCUDA", fnMarker)
		}
		const endifMarker = "\n#endif\n"
		endifRel := strings.Index(cudaSrc[fnIdx:], endifMarker)
		if endifRel < 0 {
			return "", fmt.Errorf("qualify: stage %q missing #endif prolog in TracedCUDA", plantedSlowStageName)
		}
		insertPos := fnIdx + endifRel + len(endifMarker)
		delaySnippet := fmt.Sprintf(
			"    if ((threadIdx.x & 31u) == 0u) {\n"+
				"        const unsigned long long eg_delay_start = eg_iket_timer_ns();\n"+
				"        while (eg_iket_timer_ns() - eg_delay_start < %dull) {}\n"+
				"    }\n"+
				"#if !defined(CUDAHOSTEMU) && !defined(EG_HOST_EMU)\n"+
				"    __syncwarp();\n"+
				"#endif\n",
			plantedDelayNs,
		)
		cudaSrc = cudaSrc[:insertPos] + delaySnippet + cudaSrc[insertPos:]
	}

	entryHeader := "__global__ void __launch_bounds__(256) " + entryName + "("
	if !strings.Contains(cudaSrc, entryHeader) {
		return "", errors.New("qualify: megakernel entry header not found")
	}
	cudaSrc = strings.ReplaceAll(cudaSrc, entryHeader, "extern \"C\" "+entryHeader)

	const oldTracedTail = "    unsigned char* __restrict__ prof) {\n"
	const newTracedTail = "    unsigned char* __restrict__ prof,\n    unsigned long long* __restrict__ span_out) {\n"
	if !strings.Contains(cudaSrc, oldTracedTail) {
		return "", errors.New("qualify: megakernel traced parameter tail not found")
	}
	cudaSrc = strings.Replace(cudaSrc, oldTracedTail, newTracedTail, 1)

	const oldUntracedTail = "    unsigned int epoch) {\n#endif\n"
	const newUntracedTail = "    unsigned int epoch,\n    unsigned char* __restrict__ prof,\n    unsigned long long* __restrict__ span_out) {\n    (void)prof;\n#endif\n"
	if !strings.Contains(cudaSrc, oldUntracedTail) {
		return "", errors.New("qualify: megakernel untraced parameter tail not found")
	}
	cudaSrc = strings.Replace(cudaSrc, oldUntracedTail, newUntracedTail, 1)

	const oldBidLine = "    const int eg_bid = blockIdx.x;\n"
	const newBidLine = "    const int eg_bid = blockIdx.x;\n    if (eg_bid == 0 && threadIdx.x == 0 && span_out != nullptr) {\n        span_out[0] = eg_iket_timer_ns();\n    }\n"
	if !strings.Contains(cudaSrc, oldBidLine) {
		return "", errors.New("qualify: megakernel eg_bid line not found")
	}
	cudaSrc = strings.Replace(cudaSrc, oldBidLine, newBidLine, 1)

	const oldEndSuffix = "        return;\n    }\n}\n"
	const newEndSuffix = "        __syncthreads();\n" +
		"        if (threadIdx.x == 0 && span_out != nullptr) {\n" +
		"#if defined(CUDAHOSTEMU) || defined(EG_HOST_EMU) || !defined(__CUDA_ARCH__)\n" +
		"            span_out[1] = eg_iket_timer_ns();\n" +
		"#else\n" +
		"            atomicMax(&span_out[1], eg_iket_timer_ns());\n" +
		"#endif\n" +
		"        }\n" +
		"        return;\n    }\n}\n"
	if !strings.HasSuffix(cudaSrc, oldEndSuffix) {
		return "", errors.New("qualify: megakernel closing return block not found")
	}
	cudaSrc = cudaSrc[:len(cudaSrc)-len(oldEndSuffix)] + newEndSuffix

	fullSrc := prelude + "\n" + iketSpanTimerPrelude + "\n" + cudaSrc
	return fullSrc, nil
}

func ExtractStageDeviceFunction(cudaSrc, stageName string) string {
	header := fmt.Sprintf("EG_DEV void %s_dev(", stageName)
	start := strings.Index(cudaSrc, header)
	if start < 0 {
		return ""
	}
	rest := cudaSrc[start:]
	if next := strings.Index(rest[len(header):], "\nEG_DEV void "); next >= 0 {
		return rest[:len(header)+next]
	}
	if globalIdx := strings.Index(rest, "\n__global__ void "); globalIdx >= 0 {
		return rest[:globalIdx]
	}
	return rest
}
