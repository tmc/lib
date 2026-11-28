package advise

import (
	"fmt"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// auditPMSampling summarizes periodic hardware PM sampling records and surfaces
// collector loss or single-pass metric constraints.
//
// Note on sm_103 (Blackwell GB300) single-pass constraints:
// lts__t_sector_hit_rate.pct requires multi-pass collection on sm_103 and is
// rejected by CUPTI's single-pass PM sampling. Prefer single-pass counters such
// as sm__cycles_active.avg.pct_of_peak_sustained_elapsed,
// sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,
// dram__throughput.avg.pct_of_peak_sustained_elapsed,
// nvlrx__bytes.sum.per_second, and nvltx__bytes.sum.per_second.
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
	if summary == nil {
		return
	}
	if summary.Samples == 0 {
		if ov := summary.Overhead; ov != nil && strings.Contains(strings.ToLower(ov.Error), "single pass") {
			report.Items = append(report.Items, Item{
				Rule:                     "pm-sampling-single-pass",
				Severity:                 SeverityContext,
				severityByKind:           true,
				Category:                 CategoryCompute,
				EvidenceLevel:            EvidenceObserved,
				Finding:                  fmt.Sprintf("PM sampling collected 0 samples: %s", ov.Error),
				ActionableRecommendation: "Remove multi-pass metrics (for example lts__t_sector_hit_rate.pct requires multi-pass on sm_103 and is rejected by single-pass PM sampling) and use single-pass DRAM, SM, tensor, and NVLink counters instead (sm__cycles_active.avg.pct_of_peak_sustained_elapsed, sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed, dram__throughput.avg.pct_of_peak_sustained_elapsed, nvlrx__bytes.sum.per_second, nvltx__bytes.sum.per_second).",
				NextMeasurement:          "re-run capture with --pm-sampling using single-pass PM metrics",
			})
		}
		return
	}
	if summary.SMActivePct != nil && summary.TensorPipePct != nil &&
		summary.SMActivePct.Mean >= 50.0 && summary.TensorPipePct.Mean <= 5.0 {
		report.Items = append(report.Items, Item{
			Rule:           "tensor-pipe-starved",
			Severity:       SeverityReadFirst,
			severityByKind: true,
			Category:       CategoryCompute,
			EvidenceLevel:  EvidenceObserved,
			Finding: fmt.Sprintf("Tensor pipe idle while SMs are busy: SM active mean %.1f%% (p95 %.1f%%, max %.1f%%) vs tensor pipe active mean %.1f%% (p95 %.1f%%, max %.1f%%) across %d/%d PM samples",
				summary.SMActivePct.Mean, summary.SMActivePct.P95, summary.SMActivePct.Max,
				summary.TensorPipePct.Mean, summary.TensorPipePct.P95, summary.TensorPipePct.Max,
				summary.AlignedSamples, summary.Samples),
			ActionableRecommendation: "SMs are heavily active while Tensor Cores are nearly idle. Inspect hot kernels for SIMT/scalar fallbacks, narrow LDG loads, missing TMA (UTMALDG), or register-bound decode loops before tuning occupancy.",
			NextMeasurement:          "inspect hot-kernel SASS for HMMA/HGMMA/UTC*MMA and UTMALDG instructions and correlate with PC sampling stalls",
		})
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
	parts = append(parts, pmL2SummaryParts(summary.Metrics)...)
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

// pmL2SummaryParts formats the L2 (LTS) PM sampling metrics it recognizes:
// lts__throughput*, lts__t_sectors* and lts__t_sector_hit_rate*.
func pmL2SummaryParts(metrics []timeline.PMMetricStat) []string {
	var parts []string
	for _, m := range metrics {
		lower := strings.ToLower(m.Name)
		switch {
		case strings.HasPrefix(lower, "lts__throughput"):
			parts = append(parts, fmt.Sprintf("L2 throughput mean %.1f%% (p95 %.1f%%, max %.1f%%)", m.Mean, m.P95, m.Max))
		case strings.HasPrefix(lower, "lts__t_sector_hit_rate"):
			parts = append(parts, fmt.Sprintf("L2 hit rate mean %.1f%% (p95 %.1f%%, max %.1f%%)", m.Mean, m.P95, m.Max))
		case strings.HasPrefix(lower, "lts__t_sectors"):
			if strings.Contains(lower, "pct") {
				parts = append(parts, fmt.Sprintf("L2 sector throughput mean %.1f%% (p95 %.1f%%, max %.1f%%)", m.Mean, m.P95, m.Max))
			} else {
				parts = append(parts, fmt.Sprintf("%s mean %.3g (max %.3g)", m.Name, m.Mean, m.Max))
			}
		}
	}
	return parts
}
