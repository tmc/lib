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
	name         string
	source       string
	rowsPerBlock int
}

func selfOptIncumbentSource() (string, string, error) {
	const decl = "void " + selfOptKernel + "("
	if strings.Count(KernelSourceCUDA, decl) != 1 {
		return "", "", fmt.Errorf("qwen35: expected one declaration for %s", selfOptKernel)
	}
	const linkage = `extern "C"`
	first := strings.Index(KernelSourceCUDA, linkage)
	start := strings.Index(KernelSourceCUDA, decl)
	entry := strings.LastIndex(KernelSourceCUDA[:start], linkage)
	end := strings.Index(KernelSourceCUDA[start:], linkage)
	if first < 0 || entry < first || end < 0 {
		return "", "", fmt.Errorf("qwen35: missing boundaries for %s", selfOptKernel)
	}
	return KernelSourceCUDA[:first], KernelSourceCUDA[entry : start+end], nil
}

// The candidate schedules expose independent 16-element partial sums to the
// compiler. Each lane still applies the scaled sums in the incumbent's order.
func selfOptCandidates() ([]selfOptCandidate, error) {
	preamble, _, err := selfOptIncumbentSource()
	if err != nil {
		return nil, err
	}
	var candidates []selfOptCandidate
	for _, depth := range []int{2, 4} {
		name := fmt.Sprintf("k-lookahead-%d", depth)
		source := preamble + fmt.Sprintf(selfOptFP8Lookahead, depth)
		candidates = append(candidates, selfOptCandidate{name: name, source: source, rowsPerBlock: 4})
	}
	return append(candidates, selfOptCandidate{name: "paired-rows", source: preamble + selfOptFP8PairedRows, rowsPerBlock: 8}), nil
}
