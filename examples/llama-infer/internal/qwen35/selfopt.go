package qwen35

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const selfOptKernel = "qwen35_gemv_fp8_block_b1"

// selfOptHotspot accepts native timed advice for the exact owned kernel.
// A compile-only or sample-only report cannot establish a timing hotspot.
func selfOptHotspot(report *advise.Report) bool {
	if report == nil || report.SampleOnly || report.CompileOnly {
		return false
	}
	for _, item := range report.Items {
		if item.Location.Kernel == selfOptKernel && item.DeviceTimeNanos > 0 && item.EvidenceLevel == advise.EvidenceObserved {
			return true
		}
	}
	return false
}

type selfOptCandidate struct {
	name   string
	source string
}

// The two register-residency candidates preserve the kernel algorithm and ABI.
// The generated source is limited to these trusted transformations.
func selfOptCandidates() ([]selfOptCandidate, error) {
	const decl = "void " + selfOptKernel + "("
	if strings.Count(KernelSourceCUDA, decl) != 1 {
		return nil, fmt.Errorf("qwen35: expected one declaration for %s", selfOptKernel)
	}
	const linkage = `extern "C"`
	first := strings.Index(KernelSourceCUDA, linkage)
	start := strings.Index(KernelSourceCUDA, decl)
	entry := strings.LastIndex(KernelSourceCUDA[:start], linkage)
	end := strings.Index(KernelSourceCUDA[start:], linkage)
	if first < 0 || entry < first || end < 0 {
		return nil, fmt.Errorf("qwen35: missing boundaries for %s", selfOptKernel)
	}
	source := KernelSourceCUDA[:first] + KernelSourceCUDA[entry:start+end]
	var candidates []selfOptCandidate
	for _, blocks := range []int{2, 4} {
		name := fmt.Sprintf("resident-%d", blocks)
		replacement := fmt.Sprintf("void __launch_bounds__(128, %d) %s(", blocks, selfOptKernel)
		candidates = append(candidates, selfOptCandidate{name: name, source: strings.Replace(source, decl, replacement, 1)})
	}
	return candidates, nil
}
