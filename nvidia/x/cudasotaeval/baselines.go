package cudasotaeval

import (
	"errors"
	"fmt"
)

var (
	// ErrRelatedBaseline indicates an attempt to count related projects as independent baselines.
	ErrRelatedBaseline = errors.New("cudasotaeval: related engine cannot be classified as independent baseline")
)

// DefaultBaselines returns the relevant alternatives defined in sota-evaluation.md.
func DefaultBaselines() []Baseline {
	return []Baseline{
		{
			Name:            "NVIDIA Nsight Systems",
			Category:        "timeline",
			Version:         "2024.5.1",
			ComparisonScope: "Host/device timelines and workload correlation",
			Independent:     true,
			SupportedModes: []string{
				"CUDA driver and runtime API tracing",
				"GPU activity timeline (CUPTI)",
				"OS runtime scheduler events",
				"Unified timeline export (nsys-rep)",
			},
			UnavailableModes: []string{
				"Continuous low-overhead background flight recording",
				"In-process Go goroutine workload identity attribution",
				"Admitted causal mechanism diagnosis",
				"Automated regression trial plan generation",
			},
		},
		{
			Name:            "NVIDIA Nsight Compute",
			Category:        "kernel_analysis",
			Version:         "2024.3.0",
			ComparisonScope: "Kernel-level hardware diagnosis and execution replay",
			Independent:     true,
			SupportedModes: []string{
				"Kernel instruction replay and SASS disassembly",
				"Detailed SM throughput and memory roofline",
				"Warp stall and branch divergence analysis",
			},
			UnavailableModes: []string{
				"Continuous monitoring of concurrent production workloads",
				"Host-side submission delay isolation before API entry",
				"Multi-stream request-level attribution under concurrency",
			},
		},
		{
			Name:            "Parca GPU",
			Category:        "continuous_sampling",
			Version:         "v0.12.0",
			ComparisonScope: "Continuous device sampling and profiling",
			Independent:     true,
			SupportedModes: []string{
				"Continuous GPU call stack sampling",
				"eBPF device profiling",
			},
			UnavailableModes: []string{
				"Discrete request-level exact joins",
				"Evidence-admitted causal bottleneck diagnosis",
			},
		},
		{
			Name:            "Beyla / OpenTelemetry eBPF Instrumentation (OBI)",
			Category:        "host_telemetry",
			Version:         "v1.8.0",
			ComparisonScope: "Automatic CUDA host telemetry and exports (related project)",
			Independent:     false, // Related project; do not count as independent baseline per sota-evaluation.md
			SupportedModes: []string{
				"Host uprobe tracing",
				"OpenTelemetry trace export",
			},
			UnavailableModes: []string{
				"Independent comparison engine (shares underlying tracing paradigms)",
				"In-process Go workload context injection",
				"Evidence admission contract gating",
			},
		},
	}
}

// ValidateBaselines checks baseline declarations against evaluation rules.
func ValidateBaselines(baselines []Baseline) error {
	hasTimeline := false
	hasKernel := false

	for _, b := range baselines {
		if b.Name == "" || b.Version == "" || b.ComparisonScope == "" {
			return fmt.Errorf("baseline %q has incomplete declaration", b.Name)
		}
		if (b.Name == "Beyla / OpenTelemetry eBPF Instrumentation (OBI)" || b.Category == "host_telemetry") && b.Independent {
			return fmt.Errorf("%w: %s marked independent", ErrRelatedBaseline, b.Name)
		}
		if b.Category == "timeline" && b.Independent {
			hasTimeline = true
		}
		if b.Category == "kernel_analysis" && b.Independent {
			hasKernel = true
		}
	}

	if !hasTimeline {
		return errors.New("baselines: missing independent timeline baseline (Nsight Systems)")
	}
	if !hasKernel {
		return errors.New("baselines: missing independent kernel analysis baseline (Nsight Compute)")
	}
	return nil
}
