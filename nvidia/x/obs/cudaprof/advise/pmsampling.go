package advise

import (
	"fmt"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func auditPMSampling(cap *obsprofcore.Capture, report *Report) {
	if cap == nil || report == nil {
		return
	}
	journals, err := timeline.Journals(cap)
	if err != nil {
		return
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		return
	}
	summary := records.PMSamplingSummary()
	if summary == nil || summary.Samples == 0 {
		return
	}
	var parts []string
	if summary.SMActivePct != nil {
		parts = append(parts, fmt.Sprintf("SM active mean %.1f%% (p95 %.1f%%, max %.1f%%)",
			summary.SMActivePct.Mean, summary.SMActivePct.P95, summary.SMActivePct.Max))
	}
	if summary.TensorPipePct != nil {
		parts = append(parts, fmt.Sprintf("tensor pipe active mean %.1f%% (p95 %.1f%%, max %.1f%%)",
			summary.TensorPipePct.Mean, summary.TensorPipePct.P95, summary.TensorPipePct.Max))
	}
	if summary.NVLinkThroughputGBps != nil {
		parts = append(parts, fmt.Sprintf("NVLink throughput mean %.2f GB/s", *summary.NVLinkThroughputGBps))
	}
	if len(parts) == 0 {
		for _, m := range summary.Metrics {
			parts = append(parts, fmt.Sprintf("%s mean %.3g (max %.3g)", m.Name, m.Mean, m.Max))
		}
	}
	if len(parts) == 0 {
		return
	}
	finding := fmt.Sprintf("PM sampling (%d/%d timeline-aligned samples): %s",
		summary.AlignedSamples, summary.Samples, strings.Join(parts, "; "))
	if ov := summary.Overhead; ov != nil {
		var ovParts []string
		if ov.DecodeNanos > 0 {
			ovParts = append(ovParts, fmt.Sprintf("decode %s", time.Duration(ov.DecodeNanos).Round(time.Microsecond)))
		}
		if ov.CollectionNanos > 0 {
			ovParts = append(ovParts, fmt.Sprintf("collection %s", time.Duration(ov.CollectionNanos).Round(time.Millisecond)))
		}
		if ov.Dropped > 0 {
			ovParts = append(ovParts, fmt.Sprintf("%d dropped", ov.Dropped))
		}
		if ov.Overflows > 0 {
			ovParts = append(ovParts, fmt.Sprintf("%d buffer overflow(s)", ov.Overflows))
		}
		if len(ovParts) > 0 {
			finding += " [" + strings.Join(ovParts, ", ") + "]"
		}
	}
	rec := "Use PM sampling alongside per-kernel timing to correlate low SM or tensor pipe activity with host gaps, launch overhead, or NVLink collective stalls."
	if summary.Overhead != nil && (summary.Overhead.Dropped > 0 || summary.Overhead.Overflows > 0) {
		rec = "Increase --pm-sampling-interval-us to reduce PM sample drops or hardware buffer overflows."
	}
	report.Items = append(report.Items, Item{
		Rule:                     "pm-sampling-summary",
		Severity:                 SeverityContext,
		severityByKind:           true,
		Category:                 CategoryCompute,
		EvidenceLevel:            EvidenceObserved,
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          "inspect per-sample PM timeline alignment in cudaprof overview or capture-status.json",
	})
}
