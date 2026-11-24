package main

import (
	"fmt"
	"regexp"
	"sort"
	"strings"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// analyzeAdviseWindow uses the same partition as kernels and compare, and runs
// code, SASS, occupancy, and hardware-feature audits scoped to the kernels
// actually dispatched in the selected window.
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
		EvidenceGuidance: s.windowLine() + "\nWindow advice uses journal timing and launch records, with code, SASS, occupancy, and hardware-feature audits scoped to window-dispatched kernels.",
	}
	r.Items = append(r.Items, advise.Item{
		Rule: "window-idle", Severity: advise.SeverityContext, Category: advise.CategoryDispatch, EvidenceLevel: advise.EvidenceObserved,
		Finding:                  fmt.Sprintf("Selected window spans %d ns, with %d ns active, %d ns idle, and %d ns unresolved.", s.WindowNanos, s.BusyNanos, s.IdleNanos, s.UnresolvedNanos),
		ActionableRecommendation: "Use cudaprof kernels to inspect the same window's launch and code tables.",
	})
	windowKernels := make(map[string]bool, len(k.Kernels))
	windowTimes := make(map[string]int64, len(k.Kernels))
	for _, st := range k.Kernels {
		if st.Launches > 0 || st.ExclusiveNanos > 0 {
			windowKernels[st.Kernel] = true
			windowTimes[st.Kernel] += st.ExclusiveNanos
		}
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

	if len(windowKernels) > 0 {
		scoped := windowScopedCapture(cap, windowKernels, windowTimes)
		if sub, subErr := advise.AnalyzeWithOptions(scoped, advise.Options{
			DeviceOverride: opts.device,
			KernelFilter:   windowKernels,
		}); subErr == nil && sub != nil {
			for _, item := range sub.Items {
				if windowScopedItemAllowed(item, windowKernels) {
					r.Items = append(r.Items, item)
				}
			}
		}
	}

	sortAdviseItemsBySeverity(r.Items)
	return r, nil
}

// windowScopedCapture builds a shallow copy of cap whose Profile is restricted
// to kernels dispatched in the selected window, preserving code/SASS/CUBIN
// artifacts for kernel-scoped static and occupancy audits.
func windowScopedCapture(cap *cudaprof.Capture, windowKernels map[string]bool, windowTimes map[string]int64) *cudaprof.Capture {
	cp := *cap
	if cap.Profile != nil {
		filtered := make([]*profile.Sample, 0, len(cap.Profile.Sample))
		for _, s := range cap.Profile.Sample {
			if name := windowSampleKernel(s); name != "" && windowKernels[name] {
				filtered = append(filtered, s)
			}
		}
		if len(filtered) > 0 {
			cp.Profile = &profile.Profile{SampleType: cap.Profile.SampleType, DefaultSampleType: cap.Profile.DefaultSampleType, Sample: filtered, Mapping: cap.Profile.Mapping, Location: cap.Profile.Location, Function: cap.Profile.Function, Comments: cap.Profile.Comments, TimeNanos: cap.Profile.TimeNanos, DurationNanos: cap.Profile.DurationNanos, PeriodType: cap.Profile.PeriodType, Period: cap.Profile.Period}
			return &cp
		}
	}
	// Synthesize a window-scoped timing profile so advise ranks kernel-scoped
	// code/SASS/occupancy/feature findings by their window device time.
	names := make([]string, 0, len(windowTimes))
	for name, ns := range windowTimes {
		if ns > 0 {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	if len(names) > 0 {
		p := &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		}
		for i, name := range names {
			id := uint64(i + 1)
			fn := &profile.Function{ID: id, Name: name}
			loc := &profile.Location{ID: id, Line: []profile.Line{{Function: fn, Line: 1}}}
			p.Function = append(p.Function, fn)
			p.Location = append(p.Location, loc)
			p.Sample = append(p.Sample, &profile.Sample{
				Location: []*profile.Location{loc},
				Value:    []int64{windowTimes[name]},
				Label:    map[string][]string{"kernel": {name}},
			})
		}
		cp.Profile = p
	}
	return &cp
}

func windowSampleKernel(s *profile.Sample) string {
	if s == nil {
		return ""
	}
	if len(s.Label["kernel"]) > 0 && s.Label["kernel"][0] != "" {
		return s.Label["kernel"][0]
	}
	for _, loc := range s.Location {
		for _, line := range loc.Line {
			if line.Function != nil && line.Function.Name != "" {
				return line.Function.Name
			}
		}
	}
	return ""
}

func windowScopedItemAllowed(item advise.Item, windowKernels map[string]bool) bool {
	if item.Rule == "code-size" {
		return false
	}
	if item.Location.Kernel != "" {
		return windowKernels[item.Location.Kernel]
	}
	if len(item.Patterns) > 0 {
		for _, p := range item.Patterns {
			if p.Location.Kernel == "" || !windowKernels[p.Location.Kernel] {
				return false
			}
		}
		return true
	}
	return false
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
