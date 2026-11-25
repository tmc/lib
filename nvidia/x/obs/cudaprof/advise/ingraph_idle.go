package advise

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	minInGraphIdlePct = 5.0
	minInGraphIdleNS  = 50_000
)

func auditInGraphIdle(cap *obsprofcore.Capture, report *Report) {
	journals, err := timeline.Journals(cap)
	if err != nil || len(journals) == 0 {
		return
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		return
	}
	summary := records.InGraphIdle()
	for _, b := range summary.Buckets {
		if b.IdlePct < minInGraphIdlePct || b.IdleMeanNS < minInGraphIdleNS {
			continue
		}
		report.Items = append(report.Items, Item{
			Rule: "ingraph-idle-ceiling", Severity: SeverityCost,
			Category: CategoryDispatch, EvidenceLevel: EvidenceObserved,
			NoRuntimeAttribution: true,
			Finding: fmt.Sprintf("%s device %d %s graph %d: kernel-node gaps average %.3f ms per replay (%.2f%% of replay span). This is the upper bound on savings from eliminating those gaps via PDL, kernel fusion, or megakernels.",
				b.Journal, b.Device, b.BatchBucket, b.GraphID, float64(b.IdleMeanNS)/1e6, b.IdlePct),
			ActionableRecommendation: "Use the observed gap time to bound the benefit of reducing graph-internal dispatch gaps.",
			NextMeasurement:          "Compare graph replay duration on matched node-level captures.",
		})
	}
}
