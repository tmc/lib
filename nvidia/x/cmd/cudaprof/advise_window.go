package main

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// analyzeAdviseWindow uses the same partition as kernels and compare. The
// unscoped advise audits still read the original capture and cannot contribute
// to a window report.
func analyzeAdviseWindow(cap *cudaprof.Capture, opts adviseOptions) (*advise.Report, error) {
	w, err := opts.window.request(true)
	if err != nil {
		return nil, err
	}
	warmup := opts.warmup
	if w != nil {
		w.warmup = warmup
		warmup = nil
	}
	k, err := kernelReport(cap, regexp.MustCompile(""), compareOptions{phase: opts.phase, window: w, warmup: warmup}, kernelOptions{})
	if err != nil {
		return nil, err
	}
	s := k.Side
	r := &advise.Report{
		Validity:         advise.BuildValidity(cap),
		SpanNanos:        s.WindowNanos,
		CaptureWindows:   len(s.selection().Windows),
		EvidenceGuidance: s.windowLine() + "\nWindow advice uses journal timing and launch records. Whole-capture profile and code audits are omitted.",
	}
	r.Items = append(r.Items, advise.Item{
		Rule: "window-idle", Severity: advise.SeverityContext, Category: advise.CategoryDispatch, EvidenceLevel: advise.EvidenceObserved,
		Finding:                  fmt.Sprintf("Selected window spans %d ns, with %d ns active, %d ns idle, and %d ns unresolved.", s.WindowNanos, s.BusyNanos, s.IdleNanos, s.UnresolvedNanos),
		ActionableRecommendation: "Use cudaprof kernels to inspect the same window's launch and code tables.",
	})
	for _, st := range k.Kernels {
		if st.ExclusiveNanos <= 0 || s.BusyNanos <= 0 {
			continue
		}
		r.Items = append(r.Items, advise.Item{
			Rule: "window-kernel", Severity: advise.SeverityCost, Category: advise.CategoryKernel, EvidenceLevel: advise.EvidenceObserved,
			Location: advise.Location{Kernel: st.Kernel}, DeviceTimeNanos: st.ExclusiveNanos, ShareOfProfile: float64(st.ExclusiveNanos) * 100 / float64(s.BusyNanos),
			Finding:                  fmt.Sprintf("%s accounted for %d ns of exclusive device time across %d launches in the selected window.", st.Kernel, st.ExclusiveNanos, st.Launches),
			ActionableRecommendation: "Inspect launch geometry and code for the timed kernel before choosing an optimization.",
		})
		if code := st.Code.TextBytes; opts.codeSizeBytes > 0 && code != nil && *code > opts.codeSizeBytes {
			r.Items = append(r.Items, advise.Item{
				Rule: "code-size", Severity: advise.SeverityCost, Category: advise.CategoryArchitecture, EvidenceLevel: advise.EvidenceObserved,
				Location: advise.Location{Kernel: st.Kernel}, DeviceTimeNanos: st.ExclusiveNanos, ShareOfProfile: float64(st.ExclusiveNanos) * 100 / float64(s.BusyNanos),
				Finding:                  fmt.Sprintf("Kernel %q has %d bytes of ELF text, above the %d-byte screening threshold.", st.Kernel, *code, opts.codeSizeBytes),
				ActionableRecommendation: "Inspect hot instruction regions before reducing code size.",
				NextMeasurement:          "Compare matched kernel timings and instruction fetch stalls before and after a size reduction.",
			})
		}
	}
	sortAdviseItemsBySeverity(r.Items)
	return r, nil
}

// adviseCodeSizeThreshold is a screening threshold for retained ELF text.
func adviseCodeSizeThreshold(arch string) uint64 {
	if strings.EqualFold(strings.TrimSpace(arch), "GB20B") {
		arch = "sm_121"
	}
	switch devicetable.Normalize(arch) {
	case "sm_80", "sm_86", "sm_87", "sm_89", "sm_90":
		return 64 << 10
	case "sm_100", "sm_101", "sm_103", "sm_110", "sm_120", "sm_121":
		return 128 << 10
	}
	return 0
}
