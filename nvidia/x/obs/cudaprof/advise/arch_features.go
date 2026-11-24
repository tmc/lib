package advise

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// auditArchFeatures runs the shared per-SM hardware-feature audit
// ([sass.AuditFeatures]) over each disassembled kernel and emits an
// "arch-features-unused" finding whenever relevance gating (plus optional PM
// sampling evidence) flags unused hardware capabilities such as TMA, tcgen05,
// WGMMA, Tensor Core MMA, or wide global loads.
func auditArchFeatures(cap *obsprofcore.Capture, arch string, disasm *sass.Disassembly, modules map[*sass.Function]string, resources []kernelResource, report *Report) {
	if disasm == nil || report == nil || arch == "" {
		return
	}
	smemByKernel := make(map[string]int, len(resources))
	for _, r := range resources {
		if r.SharedMemBytes > smemByKernel[r.Name] {
			smemByKernel[r.Name] = r.SharedMemBytes
		}
	}
	if cap != nil && cap.Profile != nil {
		for name, dyn := range dynamicSharedByKernel(cap.Profile) {
			if dyn > 0 {
				smemByKernel[name] += dyn
			}
		}
	}

	var pmActive, pmTensor *float64
	if cap != nil {
		if journals, err := timeline.Journals(cap); err == nil {
			if recs, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes); err == nil {
				if summary := recs.PMSamplingSummary(); summary != nil && summary.Samples > 0 {
					if summary.SMActivePct != nil {
						v := summary.SMActivePct.Mean
						pmActive = &v
					}
					if summary.TensorPipePct != nil {
						v := summary.TensorPipePct.Mean
						pmTensor = &v
					}
				}
			}
		}
	}

	for _, fn := range disasm.Functions {
		opts := sass.FeatureAuditOptions{
			SharedMemBytes: smemByKernel[fn.Name],
			PMActivePct:    pmActive,
			PMTensorPct:    pmTensor,
		}
		rep := sass.AuditFeatures(arch, fn, opts)
		if len(rep.Unused) == 0 {
			continue
		}
		names := make([]string, 0, len(rep.Unused))
		evParts := make([]string, 0, len(rep.Unused))
		for _, u := range rep.Unused {
			names = append(names, u.Feature.Name)
			if u.Evidence != "" {
				evParts = append(evParts, fmt.Sprintf("%s: %s", u.Feature.Name, u.Evidence))
			}
		}
		loc := Location{
			Kernel: fn.Name,
			Module: modules[fn],
		}
		if len(fn.Instructions) > 0 {
			loc.PC = fn.Instructions[0].Address
			loc.File = fn.Instructions[0].SourceFile
			loc.Line = fn.Instructions[0].SourceLine
		}
		smLabel := rep.SM
		if smLabel == "" {
			smLabel = arch
		}
		report.Items = append(report.Items, Item{
			Rule:          "arch-features-unused",
			Severity:      SeverityCost,
			Category:      CategoryArchitectureCompute,
			EvidenceLevel: EvidenceObserved,
			Location:      loc,
			Finding: fmt.Sprintf("Kernel %q uses no %s on %s (%s)",
				fn.Name, strings.Join(names, " / "), smLabel, strings.Join(evParts, "; ")),
			ActionableRecommendation: "Adopt the unused target hardware features (TMA async bulk copies via cp.async.bulk.tensor, target-native Tensor Core MMA such as tcgen05/WGMMA/HMMA, or 128-bit vectorized loads) for hot tile/compute kernels and verify the emitted SASS.",
			NextMeasurement:          "inspect SASS with cudavet cubin -checks features and compare kernel device time and PM tensor/SM counters before and after",
		})
	}
}
