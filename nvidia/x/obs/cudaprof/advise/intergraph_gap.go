package advise

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// interGraphMinReplays is the minimum number of CUDA Graph replays needed
	// to measure at least one inter-graph gap.
	interGraphMinReplays = 2

	// interGraphMinTotalGapNanos is the absolute inter-graph gap floor (0.5 ms)
	// below which gaps are negligible when their share of span is also below
	// interGraphMinGapSharePct.
	interGraphMinTotalGapNanos = 500_000

	// interGraphMinGapSharePct is the capture-span share below which an
	// inter-graph gap is negligible when total gap time is also below
	// interGraphMinTotalGapNanos.
	interGraphMinGapSharePct = 1.0
)

// InterGraphGapCauseKind classifies host-side causes correlated with measured
// inter-graph gaps between consecutive CUDA Graph replays.
type InterGraphGapCauseKind string

const (
	InterGraphCausePageFaults   InterGraphGapCauseKind = "page_faults"
	InterGraphCauseFutexEpoll   InterGraphGapCauseKind = "futex_epoll_wakeups"
	InterGraphCauseNUMA         InterGraphGapCauseKind = "numa"
	InterGraphCauseRunqPreempt  InterGraphGapCauseKind = "runq_preempt"
	InterGraphCauseUnattributed InterGraphGapCauseKind = "unattributed"
)

// InterGraphGapCause summarizes one host-side cause's share of the measured
// inter-graph gap total.
type InterGraphGapCause struct {
	Kind            InterGraphGapCauseKind `json:"kind"`
	AttributedNanos int64                  `json:"attributed_nanos"`
	AttributedMs    float64                `json:"attributed_ms"`
	SharePct        float64                `json:"share_pct"`
	GapCount        int                    `json:"gap_count"`
	Detail          string                 `json:"detail,omitempty"`
}

// InterGraphGapSummary reports the measured inter-graph gap between consecutive
// CUDA Graph replays and, when measurable, its host-side breakdown.
type InterGraphGapSummary struct {
	ReplayCount              int                  `json:"replay_count"`
	GapCount                 int                  `json:"gap_count"`
	TotalGapNanos            int64                `json:"total_gap_nanos"`
	TotalGapMs               float64              `json:"total_gap_ms"`
	SpanNanos                int64                `json:"span_nanos"`
	GapSharePct              float64              `json:"gap_share_pct"`
	MeanGapUs                float64              `json:"mean_gap_us"`
	P50GapUs                 float64              `json:"p50_gap_us"`
	P95GapUs                 float64              `json:"p95_gap_us"`
	MaxGapUs                 float64              `json:"max_gap_us"`
	MeasuredGapNegligible    bool                 `json:"measured_gap_negligible,omitempty"`
	HostSampleCount          int                  `json:"host_sample_count"`
	HostSamplesInGaps        int                  `json:"host_samples_in_gaps"`
	MajorFaults              uint64               `json:"major_faults,omitempty"`
	MinorFaults              uint64               `json:"minor_faults,omitempty"`
	FutexEpollSamples        int                  `json:"futex_epoll_samples,omitempty"`
	VoluntaryCtxtSwitches    uint64               `json:"voluntary_ctxt_switches,omitempty"`
	NonVoluntaryCtxtSwitches uint64               `json:"nonvoluntary_ctxt_switches,omitempty"`
	RunqWaitNanos            uint64               `json:"runq_wait_nanos,omitempty"`
	NUMAMigrations           int                  `json:"numa_migrations,omitempty"`
	CPUMigrations            int                  `json:"cpu_migrations,omitempty"`
	TopWchans                []string             `json:"top_wchans,omitempty"`
	Causes                   []InterGraphGapCause `json:"causes,omitempty"`
}

type graphReplayInterval struct {
	device     uint32
	start, end int64
}

type mergedHostSample struct {
	wall    int64
	threads []timeline.HostThreadSample
}

// AnalyzeInterGraphGap measures inter-graph gaps between consecutive CUDA Graph
// replays and attributes measurable gaps using periodic /proc host samples.
//
// It returns nil when fewer than two graph replays are present. When the
// measured inter-graph gap is negligible (< 0.5 ms and < 1.0% of capture span),
// it returns the measured summary with MeasuredGapNegligible=true and no
// fabricated host causes.
func AnalyzeInterGraphGap(graphs, activities []timeline.Activity, hostSamples []timeline.HostSample) *InterGraphGapSummary {
	replays := extractGraphReplays(graphs, activities)
	if len(replays) < interGraphMinReplays {
		return nil
	}

	// Group replays per device and compute consecutive inter-graph gaps.
	byDevice := make(map[uint32][]graphReplayInterval)
	var minStart, maxEnd int64
	minStart = math.MaxInt64
	for _, rp := range replays {
		if rp.end <= rp.start {
			continue
		}
		byDevice[rp.device] = append(byDevice[rp.device], rp)
		if rp.start < minStart {
			minStart = rp.start
		}
		if rp.end > maxEnd {
			maxEnd = rp.end
		}
	}
	if maxEnd <= minStart {
		return nil
	}

	devs := make([]uint32, 0, len(byDevice))
	for d := range byDevice {
		devs = append(devs, d)
	}
	sort.Slice(devs, func(i, j int) bool { return devs[i] < devs[j] })

	var gaps []signedInterval
	totalReplays := 0
	for _, d := range devs {
		list := byDevice[d]
		if len(list) < interGraphMinReplays {
			continue
		}
		sort.Slice(list, func(i, j int) bool {
			if list[i].start != list[j].start {
				return list[i].start < list[j].start
			}
			return list[i].end < list[j].end
		})
		totalReplays += len(list)
		curEnd := list[0].end
		for i := 1; i < len(list); i++ {
			if list[i].start > curEnd {
				gaps = append(gaps, signedInterval{start: curEnd, end: list[i].start})
			}
			if list[i].end > curEnd {
				curEnd = list[i].end
			}
		}
	}
	if totalReplays < interGraphMinReplays {
		return nil
	}

	sort.Slice(gaps, func(i, j int) bool {
		if gaps[i].start != gaps[j].start {
			return gaps[i].start < gaps[j].start
		}
		return gaps[i].end < gaps[j].end
	})

	spanNs := maxEnd - minStart
	var totalGapNs int64
	dursUs := make([]float64, 0, len(gaps))
	for _, g := range gaps {
		d := g.end - g.start
		totalGapNs += d
		dursUs = append(dursUs, float64(d)/1e3)
	}
	sort.Float64s(dursUs)

	summary := &InterGraphGapSummary{
		ReplayCount:   totalReplays,
		GapCount:      len(gaps),
		TotalGapNanos: totalGapNs,
		TotalGapMs:    float64(totalGapNs) / 1e6,
		SpanNanos:     spanNs,
		GapSharePct:   float64(totalGapNs) * 100.0 / float64(spanNs),
	}
	if len(dursUs) > 0 {
		summary.MeanGapUs = float64(totalGapNs) / float64(len(dursUs)) / 1e3
		summary.P50GapUs = percentileFloat64(dursUs, 0.50)
		summary.P95GapUs = percentileFloat64(dursUs, 0.95)
		summary.MaxGapUs = dursUs[len(dursUs)-1]
	}

	// Gate breakdown on actually having a measurable inter-graph gap.
	if totalGapNs == 0 || (totalGapNs < interGraphMinTotalGapNanos && summary.GapSharePct < interGraphMinGapSharePct) {
		summary.MeasuredGapNegligible = true
		return summary
	}

	merged := mergeHostSamples(hostSamples)
	summary.HostSampleCount = len(merged)

	attributeInterGraphGaps(summary, gaps, merged)
	return summary
}

func extractGraphReplays(graphs, activities []timeline.Activity) []graphReplayInterval {
	if len(graphs) >= interGraphMinReplays {
		out := make([]graphReplayInterval, 0, len(graphs))
		for _, g := range graphs {
			if g.End > g.Start {
				out = append(out, graphReplayInterval{device: g.Device, start: g.Start, end: g.End})
			}
		}
		if len(out) >= interGraphMinReplays {
			return out
		}
	}
	// Fallback: group graph-node activities (GraphID != 0) by (Device, Correlation).
	type replayKey struct {
		device      uint32
		correlation uint32
	}
	grouped := make(map[replayKey]graphReplayInterval)
	for _, a := range activities {
		if a.GraphID == 0 || a.Correlation == 0 || a.End <= a.Start {
			continue
		}
		k := replayKey{device: a.Device, correlation: a.Correlation}
		iv, ok := grouped[k]
		if !ok {
			grouped[k] = graphReplayInterval{device: a.Device, start: a.Start, end: a.End}
			continue
		}
		if a.Start < iv.start {
			iv.start = a.Start
		}
		if a.End > iv.end {
			iv.end = a.End
		}
		grouped[k] = iv
	}
	out := make([]graphReplayInterval, 0, len(grouped))
	for _, iv := range grouped {
		out = append(out, iv)
	}
	return out
}

func mergeHostSamples(samples []timeline.HostSample) []mergedHostSample {
	if len(samples) == 0 {
		return nil
	}
	type sampleKey struct {
		journal string
		sample  uint64
		wall    int64
	}
	idx := make(map[sampleKey]int, len(samples))
	out := make([]mergedHostSample, 0, len(samples))
	for _, s := range samples {
		if s.Wall <= 0 {
			continue
		}
		k := sampleKey{journal: s.Journal, sample: s.Sample, wall: s.Wall}
		if pos, ok := idx[k]; ok {
			out[pos].threads = append(out[pos].threads, s.Threads...)
			continue
		}
		idx[k] = len(out)
		threads := append([]timeline.HostThreadSample(nil), s.Threads...)
		out = append(out, mergedHostSample{wall: s.Wall, threads: threads})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].wall < out[j].wall })
	return out
}

func isFutexEpollWchan(wchan string) bool {
	w := strings.ToLower(strings.TrimSpace(wchan))
	if w == "" || w == "0" {
		return false
	}
	return strings.HasPrefix(w, "futex") ||
		strings.Contains(w, "epoll") ||
		strings.HasPrefix(w, "ep_poll") ||
		strings.Contains(w, "poll_schedule_timeout") ||
		strings.Contains(w, "do_sys_poll") ||
		strings.Contains(w, "do_select") ||
		w == "pipe_read"
}

func attributeInterGraphGaps(summary *InterGraphGapSummary, gaps []signedInterval, samples []mergedHostSample) {
	type causeAcc struct {
		nanos    int64
		gapCount int
	}
	acc := map[InterGraphGapCauseKind]*causeAcc{
		InterGraphCausePageFaults:   {},
		InterGraphCauseFutexEpoll:   {},
		InterGraphCauseNUMA:         {},
		InterGraphCauseRunqPreempt:  {},
		InterGraphCauseUnattributed: {},
	}
	wchanCounts := make(map[string]int64)
	prevByTID := make(map[uint64]timeline.HostThreadSample)

	si := 0
	for _, g := range gaps {
		dur := g.end - g.start
		if dur <= 0 {
			continue
		}
		// Advance past samples before this gap, updating per-thread baseline state.
		for si < len(samples) && samples[si].wall < g.start {
			for _, th := range samples[si].threads {
				prevByTID[th.TID] = th
			}
			si++
		}

		var (
			gapSamples   int
			gapMajFlt    uint64
			gapMinFlt    uint64
			gapWchanHits int
			gapVolCtxt   uint64
			gapNonVol    uint64
			gapRunqNs    uint64
			gapNUMAMig   int
			gapCPUMig    int
		)

		for si < len(samples) && samples[si].wall <= g.end {
			gapSamples++
			for _, th := range samples[si].threads {
				prev, hasPrev := prevByTID[th.TID]
				if hasPrev {
					if th.MajFlt > prev.MajFlt {
						gapMajFlt += th.MajFlt - prev.MajFlt
					}
					if th.MinFlt > prev.MinFlt {
						gapMinFlt += th.MinFlt - prev.MinFlt
					}
					if th.VolCtxt != nil && prev.VolCtxt != nil && *th.VolCtxt > *prev.VolCtxt {
						gapVolCtxt += *th.VolCtxt - *prev.VolCtxt
					}
					if th.NonVolCtxt != nil && prev.NonVolCtxt != nil && *th.NonVolCtxt > *prev.NonVolCtxt {
						gapNonVol += *th.NonVolCtxt - *prev.NonVolCtxt
					}
					if th.RunqWaitNanos != nil && prev.RunqWaitNanos != nil && *th.RunqWaitNanos > *prev.RunqWaitNanos {
						gapRunqNs += *th.RunqWaitNanos - *prev.RunqWaitNanos
					}
					if th.NUMANode != nil && prev.NUMANode != nil && *th.NUMANode != *prev.NUMANode {
						gapNUMAMig++
					} else if th.CPU != nil && prev.CPU != nil && *th.CPU != *prev.CPU {
						gapCPUMig++
					}
				}
				if isFutexEpollWchan(th.Wchan) {
					gapWchanHits++
					wchanCounts[th.Wchan]++
				}
				prevByTID[th.TID] = th
			}
			si++
		}

		summary.HostSamplesInGaps += gapSamples
		summary.MajorFaults += gapMajFlt
		summary.MinorFaults += gapMinFlt
		summary.FutexEpollSamples += gapWchanHits
		summary.VoluntaryCtxtSwitches += gapVolCtxt
		summary.NonVoluntaryCtxtSwitches += gapNonVol
		summary.RunqWaitNanos += gapRunqNs
		summary.NUMAMigrations += gapNUMAMig
		summary.CPUMigrations += gapCPUMig

		scores := make(map[InterGraphGapCauseKind]float64, 4)
		if gapMajFlt > 0 || gapMinFlt > 0 {
			scores[InterGraphCausePageFaults] = float64(gapMajFlt)*100.0 + float64(gapMinFlt)
		}
		if gapWchanHits > 0 || gapVolCtxt > 0 {
			scores[InterGraphCauseFutexEpoll] = float64(gapWchanHits)*10.0 + float64(gapVolCtxt)
		}
		if gapNUMAMig > 0 || gapCPUMig > 0 {
			scores[InterGraphCauseNUMA] = float64(gapNUMAMig)*20.0 + float64(gapCPUMig)*5.0
		}
		if gapNonVol > 0 || gapRunqNs > 0 {
			scores[InterGraphCauseRunqPreempt] = float64(gapNonVol)*10.0 + float64(gapRunqNs)/1000.0
		}

		if len(scores) == 0 {
			acc[InterGraphCauseUnattributed].nanos += dur
			acc[InterGraphCauseUnattributed].gapCount++
			continue
		}

		var totalScore float64
		var domKind InterGraphGapCauseKind
		var domScore float64
		for k, sc := range scores {
			totalScore += sc
			if sc > domScore || (sc == domScore && k < domKind) {
				domScore, domKind = sc, k
			}
		}
		var assigned int64
		for k, sc := range scores {
			share := int64(math.Floor(float64(dur) * sc / totalScore))
			acc[k].nanos += share
			acc[k].gapCount++
			assigned += share
		}
		if rem := dur - assigned; rem > 0 {
			acc[domKind].nanos += rem
		}
	}

	summary.TopWchans = topAttributedNames(wchanCounts, 3)

	order := []InterGraphGapCauseKind{
		InterGraphCausePageFaults,
		InterGraphCauseFutexEpoll,
		InterGraphCauseNUMA,
		InterGraphCauseRunqPreempt,
		InterGraphCauseUnattributed,
	}
	for _, k := range order {
		a := acc[k]
		if a.nanos <= 0 {
			continue
		}
		c := InterGraphGapCause{
			Kind:            k,
			AttributedNanos: a.nanos,
			AttributedMs:    float64(a.nanos) / 1e6,
			SharePct:        float64(a.nanos) * 100.0 / float64(summary.TotalGapNanos),
			GapCount:        a.gapCount,
			Detail:          interGraphCauseDetail(k, summary),
		}
		summary.Causes = append(summary.Causes, c)
	}
	sort.Slice(summary.Causes, func(i, j int) bool {
		if summary.Causes[i].AttributedNanos != summary.Causes[j].AttributedNanos {
			return summary.Causes[i].AttributedNanos > summary.Causes[j].AttributedNanos
		}
		return summary.Causes[i].Kind < summary.Causes[j].Kind
	})
}

func interGraphCauseDetail(k InterGraphGapCauseKind, s *InterGraphGapSummary) string {
	switch k {
	case InterGraphCausePageFaults:
		return fmt.Sprintf("majflt=%d, minflt=%d", s.MajorFaults, s.MinorFaults)
	case InterGraphCauseFutexEpoll:
		if len(s.TopWchans) > 0 {
			return fmt.Sprintf("wchan=%s, vol_ctxt=%d", strings.Join(s.TopWchans, "/"), s.VoluntaryCtxtSwitches)
		}
		return fmt.Sprintf("vol_ctxt=%d", s.VoluntaryCtxtSwitches)
	case InterGraphCauseNUMA:
		if s.NUMAMigrations > 0 {
			return fmt.Sprintf("numa_migrations=%d, cpu_migrations=%d", s.NUMAMigrations, s.CPUMigrations)
		}
		return fmt.Sprintf("cpu_migrations=%d", s.CPUMigrations)
	case InterGraphCauseRunqPreempt:
		return fmt.Sprintf("runq_wait=%.2f ms, nonvol_ctxt=%d", float64(s.RunqWaitNanos)/1e6, s.NonVoluntaryCtxtSwitches)
	case InterGraphCauseUnattributed:
		if s.HostSampleCount == 0 {
			return "no CUDAPROF_HOST_SAMPLE records in capture"
		}
		return "no matching host-sample signal in gap"
	}
	return ""
}

func percentileFloat64(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 || p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[len(sorted)-1]
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

// FormatMarkdown renders the inter-graph host gap summary as a Markdown section.
func (s *InterGraphGapSummary) FormatMarkdown() string {
	if s == nil {
		return ""
	}
	var sb strings.Builder
	sb.WriteString("## Inter-Graph Host Gap\n\n")
	fmt.Fprintf(&sb, "- **Measured gap**: %.2f ms across %d gaps (%d CUDA Graph replays), %.1f%% of %.2f ms span (mean %.1f µs, p50 %.1f µs, p95 %.1f µs, max %.1f µs)\n",
		s.TotalGapMs, s.GapCount, s.ReplayCount, s.GapSharePct, float64(s.SpanNanos)/1e6,
		s.MeanGapUs, s.P50GapUs, s.P95GapUs, s.MaxGapUs)
	if s.MeasuredGapNegligible {
		sb.WriteString("- **Status**: negligible inter-graph gap; no host-gap breakdown required.\n\n")
		return sb.String()
	}
	sb.WriteString("\n| Cause | Attributed (ms) | Share | Gaps | Signal |\n")
	sb.WriteString("| --- | ---: | ---: | ---: | --- |\n")
	for _, c := range s.Causes {
		fmt.Fprintf(&sb, "| `%s` | %.2f | %.1f%% | %d | %s |\n",
			c.Kind, c.AttributedMs, c.SharePct, c.GapCount, c.Detail)
	}
	sb.WriteString("\n")
	return sb.String()
}

func auditInterGraphGap(cap *obsprofcore.Capture, report *Report) {
	if cap == nil || report == nil {
		return
	}
	journals, err := timeline.Journals(cap)
	if err != nil || len(journals) == 0 {
		return
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		return
	}
	summary := AnalyzeInterGraphGap(records.Graphs, records.Activities, records.HostSamples)
	if summary == nil {
		return
	}
	report.InterGraphGap = summary
	if summary.MeasuredGapNegligible {
		return
	}

	var parts []string
	for _, c := range summary.Causes {
		parts = append(parts, fmt.Sprintf("%s %.1f%% (%.2f ms)", c.Kind, c.SharePct, c.AttributedMs))
	}
	finding := fmt.Sprintf(
		"Inter-graph host gap totals %.2f ms across %d gaps (%d replays, %.1f%% of span; mean %.1f µs, p95 %.1f µs, max %.1f µs): %s",
		summary.TotalGapMs, summary.GapCount, summary.ReplayCount, summary.GapSharePct,
		summary.MeanGapUs, summary.P95GapUs, summary.MaxGapUs, strings.Join(parts, ", "),
	)

	rec := "Pin the Python/CUDA launch thread to a single NUMA-local CPU core, pre-fault pinned host buffers, and remove synchronous futex/epoll handoffs between graph replays."
	if len(summary.Causes) > 0 {
		switch summary.Causes[0].Kind {
		case InterGraphCausePageFaults:
			rec = fmt.Sprintf("Page faults dominate inter-graph gaps (%s); pre-fault and mlock/pin host staging buffers before graph replay loops.", summary.Causes[0].Detail)
		case InterGraphCauseFutexEpoll:
			rec = fmt.Sprintf("Futex/epoll wakeups dominate inter-graph gaps (%s); overlap host scheduler/IPC wakeup with active graph execution or batch token handoffs.", summary.Causes[0].Detail)
		case InterGraphCauseNUMA:
			rec = fmt.Sprintf("CPU/NUMA migrations dominate inter-graph gaps (%s); pin launch threads with taskset/numactl to the GPU's local NUMA node.", summary.Causes[0].Detail)
		case InterGraphCauseRunqPreempt:
			rec = fmt.Sprintf("OS runqueue preemption dominates inter-graph gaps (%s); isolate launch threads from background CPU workers (isolcpus / cgroups).", summary.Causes[0].Detail)
		case InterGraphCauseUnattributed:
			rec = "Re-capture with CUDAPROF_HOST_SAMPLE=500 (or higher) to attribute the measured inter-graph host gap across page faults, futex/epoll wakeups, NUMA migrations, and runqueue waits."
		}
	}

	report.Items = append(report.Items, Item{
		Rule:                     "inter-graph-host-gap",
		Severity:                 SeverityCost,
		Category:                 CategoryDispatch,
		EvidenceLevel:            EvidenceObserved,
		NoRuntimeAttribution:     true,
		HostTimeNanos:            summary.TotalGapNanos,
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          "recapture with CUDAPROF_GRAPH_TRACE=graph and CUDAPROF_HOST_SAMPLE=500 and compare p95 inter-graph gap",
		magnitude:                fmt.Sprintf("%.2f ms host gap, %.1f%% of span", summary.TotalGapMs, summary.GapSharePct),
	})
}
