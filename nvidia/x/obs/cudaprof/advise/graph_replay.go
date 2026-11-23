package advise

import (
	"fmt"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// auditGraphReplay reports observed graph dispatch as context. A graph launch
// can submit several kernel records, and their costs are already in the profile.
func auditGraphReplay(cap *obsprofcore.Capture, report *Report, records timeline.Records) {
	if records.GraphNodes == 0 || records.CheckTimed() != nil {
		return
	}
	status := capturefiles.Status(cap)
	if status["capture_success"] != true || status["run_completeness"] != "complete" ||
		status["dropped_records"] != float64(0) {
		return
	}
	var kernels int
	var marked []timeline.Activity
	for _, a := range records.Activities {
		if a.Subtype != "kernel" {
			continue
		}
		kernels++
		if a.GraphID != 0 {
			marked = append(marked, a)
		}
	}
	if len(marked) == 0 {
		return
	}
	records.Activities = marked
	calls := make(map[int]bool)
	var joined int
	for _, link := range timeline.Correlations(records, "launch") {
		if link.APIStatus == "matched" && link.Provenance == "graph_replay" {
			calls[link.Call] = true
			joined++
		}
	}
	if joined == 0 {
		return
	}
	finding := fmt.Sprintf("Matched %d of %d timed kernel records to retained CUDA Graph launches. The distinct host launch call count was %d.",
		joined, kernels, len(calls))
	if unmatched := len(marked) - joined; unmatched != 0 {
		finding += fmt.Sprintf(" The count of additional graph-marked kernel records without a unique launch link was %d.", unmatched)
	}
	report.Items = append(report.Items, Item{
		Rule:                     "graph-replay-observed",
		Severity:                 SeverityContext,
		Category:                 CategoryDispatch,
		EvidenceLevel:            EvidenceObserved,
		NoRuntimeAttribution:     true,
		Finding:                  finding,
		ActionableRecommendation: "Inspect gaps within and beside the replay before changing dispatch. Compare replay and eager submissions over matching workload windows.",
		NextMeasurement:          "matching-window cudaprof gaps and paired wall-clock timing",
	})
}
