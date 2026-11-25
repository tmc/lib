package advise

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"sort"
	"strings"
	// A Rank is one rank's capture in a multi-rank analysis.
)

type Rank struct {
	// Name identifies the rank in findings, such as "rank3" or a capture
	// file name.
	Name    string
	Capture *obsprofcore.Capture

	// OffsetNanos is added to this rank's device timestamps under
	// [AlignClock], to bring captures taken on different hosts onto one
	// clock. It is ignored under [AlignCollective], which measures the
	// offset.
	OffsetNanos int64

	// Keep, when not nil, selects the device and host launch records
	// analyzed: those for which it returns true, given each record's start
	// and end. It is how a window of the capture, such as the measured part
	// of a server's run, is analyzed without what came before and after.
	Keep func(start, end uint64) bool
}

// An Alignment says how [AnalyzeRanks] puts the ranks' timelines on one
// clock.
type Alignment string

const (
	// AlignCollective shifts each rank so that matched collectives end
	// together. A collective cannot complete on any rank until the last
	// rank has arrived, so on an NVLink domain the ends agree to within the
	// transfer's tail while the starts differ by exactly the arrival skew
	// being measured. The shift is the median over matched collectives, so
	// one collective that ended late on one rank does not move the rest.
	AlignCollective Alignment = "collective"

	// AlignClock takes each rank's timestamps as they are, plus its
	// OffsetNanos. It is correct for ranks captured on one host, whose
	// CUPTI timestamps share a clock.
	AlignClock Alignment = "clock"
)

// RankSummary is one rank's share of a multi-rank analysis.
type RankSummary struct {
	Name string `json:"name"`

	// OffsetNanos is the shift applied to this rank's timestamps.
	OffsetNanos int64 `json:"offset_nanos"`

	SpanNanos    int64 `json:"span_nanos"`
	ComputeNanos int64 `json:"compute_nanos"`
	CommNanos    int64 `json:"comm_nanos"`

	// ExposedCommNanos is communication time during which this rank ran no
	// compute on any stream.
	ExposedCommNanos int64 `json:"exposed_comm_nanos"`

	// WaitNanos is time this rank spent inside matched collectives before
	// the last rank arrived: the time it waited on others.
	WaitNanos int64 `json:"wait_nanos"`

	// Last counts the matched collectives this rank entered last, which
	// are the ones every other rank waited on it for.
	Last int `json:"last"`

	// MeanLateNanos is how far after the first rank this rank entered a
	// matched collective, on average.
	MeanLateNanos int64 `json:"mean_late_nanos"`

	// TotalLateNanos is the cumulative time this rank entered matched
	// collectives after the first rank across all matched collectives.
	TotalLateNanos int64 `json:"total_late_nanos,omitempty"`

	// LateSharePct is this rank's percentage share of total excess lateness
	// summed across all ranks and matched collectives.
	LateSharePct float64 `json:"late_share_pct,omitempty"`

	// HostLaunches is the number of retained host API launch calls on this rank.
	HostLaunches int `json:"host_launches,omitempty"`

	// HostLaunchRatePerSec is the host launch rate (launches/s) across this
	// rank's retained host launch window.
	HostLaunchRatePerSec float64 `json:"host_launch_rate_per_sec,omitempty"`

	// HostLaunchGapMeanNanos and HostLaunchGapP95Nanos are the mean and p95
	// host gap between successive launch API calls on this rank.
	HostLaunchGapMeanNanos int64 `json:"host_launch_gap_mean_nanos,omitempty"`
	HostLaunchGapP95Nanos  int64 `json:"host_launch_gap_p95_nanos,omitempty"`

	// GraphNodes and GraphReplays count CUDA Graph node records and replay
	// envelopes retained in this rank's journal. GraphsOpaque reports that
	// only replay envelopes were recorded without individual node records.
	GraphNodes   int  `json:"graph_nodes,omitempty"`
	GraphReplays int  `json:"graph_replays,omitempty"`
	GraphsOpaque bool `json:"graphs_opaque,omitempty"`

	// IKETSpinNanos and IKETTransferNanos are measured in-kernel spin/wait
	// and active transfer/compute durations joined from per-rank IKET traces
	// on collective kernels. Zero when no IKET records joined for this rank.
	IKETSpinNanos     int64 `json:"iket_spin_nanos,omitempty"`
	IKETTransferNanos int64 `json:"iket_transfer_nanos,omitempty"`
	IKETLaunches      int   `json:"iket_launches,omitempty"`
}

// RankTimeline is the cross-rank part of a multi-rank report.
type RankTimeline struct {
	Alignment Alignment     `json:"alignment"`
	Ranks     []RankSummary `json:"ranks"`

	// Collectives is the number of collectives matched on every rank, and
	// Unmatched the number seen on some ranks and not others. A collective
	// is matched by kernel name and its order among collectives of that
	// name.
	Collectives int `json:"collectives"`
	Unmatched   int `json:"unmatched,omitempty"`

	// CollectiveByKernel maps each matched collective kernel name to its
	// matched count across all ranks.
	CollectiveByKernel map[string]int `json:"collective_by_kernel,omitempty"`

	// MeanSkewNanos and MaxSkewNanos are the spread between the first and
	// last rank to enter a matched collective.
	MeanSkewNanos int64 `json:"mean_skew_nanos"`
	MaxSkewNanos  int64 `json:"max_skew_nanos"`

	// Straggler is the rank that entered the most matched collectives last,
	// or "" when no rank did so in a majority of them.
	Straggler string `json:"straggler,omitempty"`

	// LatenessStraggler is the rank with the largest cumulative excess
	// lateness (TotalLateNanos) across matched collectives, or "" when no
	// single rank has strictly greater positive lateness than the rest.
	LatenessStraggler string `json:"lateness_straggler,omitempty"`

	// LatenessStragglerSharePct is LatenessStraggler's percentage share of
	// total excess lateness across all ranks.
	LatenessStragglerSharePct float64 `json:"lateness_straggler_share_pct,omitempty"`

	// WaitKernels lists non-collective kernels whose launch counts match across
	// ranks, whose duration varies dramatically across ranks, and whose
	// execution overlaps collectives. Their excess duration is wait, not
	// compute cost.
	WaitKernels []WaitKernelSummary `json:"wait_kernels,omitempty"`

	// HostStraggler summarizes host-side causes of late collective arrivals
	// aggregated across all ranks.
	HostStraggler *HostStragglerSummary `json:"host_straggler,omitempty"`

	// IKETCollective summarizes measured in-kernel spin vs active transfer
	// durations joined from per-rank IKET traces across collective kernels.
	IKETCollective *IKETCollectiveSummary `json:"iket_collective,omitempty"`

	// collectiveSkews holds the per-matched-collective arrival skew
	// (last - first) in nanoseconds for callers in package advise.
	collectiveSkews []int64

	// LateStartComm summarizes the HTA late-start-comm-kernel second straggler
	// signal based on collective kernel start timestamps across ranks.
	LateStartComm *LateStartCommSummary `json:"late_start_comm,omitempty"`

	// ClockUncertainty summarizes per-rank-pair clock-alignment uncertainty
	// bounds (in microseconds) across all rank pairs.
	ClockUncertainty *ClockUncertaintySummary `json:"clock_uncertainty,omitempty"`

	// CommLatency summarizes TraceLens-style transfer-vs-wait decomposition
	// across matched collectives using per-collective minimum duration across
	// ranks (without requiring IKET instrumentation), plus an IKET cross-check
	// when IKETCollective is also present.
	CommLatency *CommLatencySummary `json:"comm_latency,omitempty"`

	// EP summarizes expert-parallel dispatch/combine timing, per-step token
	// skew vs transfer/network spread, and per-peer byte provenance.
	EP *EPSummary `json:"ep,omitempty"`
}

// RankOptions configures optional inputs to [AnalyzeRanksWithOptions].
type RankOptions struct {
	// Alignment puts the ranks' timelines on one clock. Zero defaults to
	// [AlignCollective].
	Alignment Alignment

	// EPDistribution, when non-nil, joins per-step tokens-per-expert counts
	// to matched EP dispatch and combine collectives.
	EPDistribution *EPDistribution
}

type matchedCollective struct{ evs []timeline.Event }

// AnalyzeRanks analyzes the captures of the ranks of one job together. It
// reports how far apart the ranks enter their collectives, which rank the
// others wait on, and each rank's exposed communication. The kernel findings
// of each rank are [Analyze]'s to report, one capture at a time.
func AnalyzeRanks(ranks []Rank, align Alignment) (*Report, error) {
	return AnalyzeRanksWithOptions(ranks, RankOptions{Alignment: align})
}

// AnalyzeRanksWithOptions analyzes the captures of the ranks of one job
// together with optional sidecar inputs such as per-step EP token counts.
func AnalyzeRanksWithOptions(ranks []Rank, opts RankOptions) (*Report, error) {
	align := opts.Alignment
	if len(ranks) < 2 {
		return nil, errors.New("analyze ranks: need at least two ranks")
	}
	if align != AlignCollective && align != AlignClock {
		return nil, fmt.Errorf("analyze ranks: unknown alignment %q", align)
	}
	type rankData struct {
		streams      map[uint32][]timeline.Event
		comm         map[string][]timeline.Event // by kernel name, in start order
		summary      commSummary
		hasComm      bool
		graphsOpaque bool
		cadence      rankHostCadence
	}
	data := make([]rankData, len(ranks))
	allStreams := make([]map[uint32][]timeline.Event, len(ranks))
	for i, r := range ranks {
		if r.Capture == nil {
			return nil, fmt.Errorf("analyze ranks: rank %s: nil capture", r.Name)
		}
		streams, opaque := timeline.Events(r.Capture)
		if r.Keep != nil {
			for s, evs := range streams {
				kept := evs[:0:0]
				for _, ev := range evs {
					if r.Keep(ev.Start, ev.End) {
						kept = append(kept, ev)
					}
				}
				streams[s] = kept
			}
		}
		allStreams[i] = streams
		d := rankData{
			streams:      streams,
			comm:         map[string][]timeline.Event{},
			graphsOpaque: opaque,
			cadence:      analyzeRankHostCadence(r.Capture, streams, r.Keep),
		}
		if r.Keep != nil && d.cadence.graphReplays == 0 {
			d.graphsOpaque = false
		}
		for _, evs := range streams {
			for _, ev := range evs {
				if ev.End > ev.Start && commKind(ev) != "" {
					d.comm[ev.Name] = append(d.comm[ev.Name], ev)
				}
			}
		}
		for _, evs := range d.comm {
			sort.Slice(evs, func(i, j int) bool { return evs[i].Start < evs[j].Start })
		}
		d.summary, d.hasComm = summarizeCommunication(streams)
		data[i] = d
	}

	// Match the k-th collective of each name across ranks.
	var matches []matchedCollective
	tl := &RankTimeline{Alignment: align}
	names := map[string]bool{}
	for _, d := range data {
		for n := range d.comm {
			names[n] = true
		}
	}
	sorted := make([]string, 0, len(names))
	for n := range names {
		sorted = append(sorted, n)
	}
	sort.Strings(sorted)
	var byKernel map[string]int
	for _, n := range sorted {
		lo, hi := -1, 0
		for _, d := range data {
			c := len(d.comm[n])
			if lo < 0 || c < lo {
				lo = c
			}
			hi = max(hi, c)
		}
		tl.Unmatched += hi - lo
		if lo > 0 {
			if byKernel == nil {
				byKernel = make(map[string]int, len(sorted))
			}
			byKernel[n] = lo
		}
		for k := 0; k < lo; k++ {
			m := matchedCollective{evs: make([]timeline.Event, len(data))}
			for i, d := range data {
				m.evs[i] = d.comm[n][k]
			}
			matches = append(matches, m)
		}
	}
	tl.Collectives = len(matches)
	tl.CollectiveByKernel = byKernel

	offsets := make([]int64, len(ranks))
	switch align {
	case AlignClock:
		for i, r := range ranks {
			offsets[i] = r.OffsetNanos
		}
	case AlignCollective:
		if len(matches) == 0 {
			return nil, errors.New("analyze ranks: no collective appears on every rank, so there is nothing to align on; use clock alignment")
		}
		for i := range ranks {
			d := make([]int64, len(matches))
			for k, m := range matches {
				d[k] = int64(m.evs[0].End) - int64(m.evs[i].End)
			}
			sort.Slice(d, func(a, b int) bool { return d[a] < d[b] })
			offsets[i] = d[len(d)/2]
		}
	}

	sums := make([]RankSummary, len(ranks))
	late := make([]int64, len(ranks))
	for i, r := range ranks {
		s := data[i].summary
		c := data[i].cadence
		sums[i] = RankSummary{
			Name:                   r.Name,
			OffsetNanos:            offsets[i],
			HostLaunches:           c.launches,
			HostLaunchRatePerSec:   c.ratePerSec,
			HostLaunchGapMeanNanos: c.meanGapNanos,
			HostLaunchGapP95Nanos:  c.p95GapNanos,
			GraphNodes:             c.graphNodes,
			GraphReplays:           c.graphReplays,
			GraphsOpaque:           data[i].graphsOpaque,
		}
		if data[i].hasComm {
			sums[i].SpanNanos = int64(s.span)
			sums[i].ComputeNanos = int64(s.compute)
			sums[i].CommNanos = int64(s.comm)
			sums[i].ExposedCommNanos = int64(s.exposed)
		} else {
			span, busy := summarizeRankActivity(data[i].streams)
			sums[i].SpanNanos = int64(span)
			sums[i].ComputeNanos = int64(busy)
		}
	}
	var skewTotal int64
	for _, m := range matches {
		first, last, lastRank := int64(0), int64(0), 0
		for i, ev := range m.evs {
			start := int64(ev.Start) + offsets[i]
			if i == 0 || start < first {
				first = start
			}
			if i == 0 || start > last {
				last, lastRank = start, i
			}
		}
		skew := last - first
		skewTotal += skew
		tl.collectiveSkews = append(tl.collectiveSkews, skew)
		tl.MaxSkewNanos = max(tl.MaxSkewNanos, skew)
		sums[lastRank].Last++
		for i, ev := range m.evs {
			start := int64(ev.Start) + offsets[i]
			late[i] += start - first
			// A rank cannot wait past its own collective's end.
			sums[i].WaitNanos += min(last-start, int64(ev.End-ev.Start))
		}
	}
	var totalLate int64
	for i := range late {
		totalLate += late[i]
	}
	if n := int64(len(matches)); n > 0 {
		tl.MeanSkewNanos = skewTotal / n
		for i := range sums {
			sums[i].MeanLateNanos = late[i] / n
			sums[i].TotalLateNanos = late[i]
			if totalLate > 0 {
				sums[i].LateSharePct = 100.0 * float64(late[i]) / float64(totalLate)
			}
		}
	}
	best := 0
	for i := range sums {
		if sums[i].Last > sums[best].Last {
			best = i
		}
	}
	if len(matches) > 0 && sums[best].Last*2 > len(matches) {
		tl.Straggler = sums[best].Name
	}
	lateOrder := make([]int, len(sums))
	for i := range lateOrder {
		lateOrder[i] = i
	}
	sort.Slice(lateOrder, func(a, b int) bool {
		ia, ib := lateOrder[a], lateOrder[b]
		if sums[ia].TotalLateNanos != sums[ib].TotalLateNanos {
			return sums[ia].TotalLateNanos > sums[ib].TotalLateNanos
		}
		if sums[ia].Last != sums[ib].Last {
			return sums[ia].Last > sums[ib].Last
		}
		return sums[ia].Name < sums[ib].Name
	})
	bestLate := lateOrder[0]
	var secondLate int64
	if len(lateOrder) > 1 {
		secondLate = sums[lateOrder[1]].TotalLateNanos
	}
	if len(matches) > 0 && totalLate > 0 && sums[bestLate].TotalLateNanos > secondLate {
		tl.LatenessStraggler = sums[bestLate].Name
		tl.LatenessStragglerSharePct = sums[bestLate].LateSharePct
	}
	tl.Ranks = sums
	tl.ClockUncertainty = analyzeClockUncertainty(ranks, allStreams, matches, offsets, align, tl.MeanSkewNanos, tl.MaxSkewNanos)

	rankCaps := make([]*obsprofcore.Capture, 0, len(ranks))
	for _, r := range ranks {
		rankCaps = append(rankCaps, r.Capture)
	}
	report := &Report{Items: []Item{}, Ranks: tl, Validity: BuildValidity(rankCaps...)}
	evidence := EvidenceObserved
	alignNote := "on their capture clocks"
	if align == AlignCollective {
		// The skew is measured against an alignment it assumed: that
		// matched collectives end together.
		evidence = EvidenceSuspected
		alignNote = "after aligning the ranks on the ends of matched collectives, which assumes a collective completes on every rank at once"
	}
	if len(matches) > 0 {
		var waited int64
		for i := range sums {
			waited += sums[i].WaitNanos
		}
		finding := fmt.Sprintf("Across %d collectives matched on all %d ranks, the ranks entered each collective a mean %.1f us apart (max %.1f us), %s; together they spent %.3f ms waiting inside collectives for the last rank to arrive.",
			len(matches), len(ranks), float64(tl.MeanSkewNanos)/1e3, float64(tl.MaxSkewNanos)/1e3, alignNote, float64(waited)/1e6)
		rec := "No rank arrives last in a majority of collectives, so the skew is spread rather than owned: look at what varies per step -- host jitter, data-dependent work such as MoE routing, or launch order -- before treating one rank as slow."
		if tl.Straggler != "" {
			s := sums[best]
			if tl.LatenessStraggler != "" && tl.LatenessStraggler != tl.Straggler {
				ls := sums[bestLate]
				finding += fmt.Sprintf(" Rank %s entered %d of them last (%.1f%% by count), a mean %.1f us after the first rank (%.3f ms total excess lateness, %.1f%% share). By lateness cost, however, rank %s accounts for the largest share: %.3f ms total excess lateness (%.1f%% of all lateness, %d last arrivals, mean %.1f us late) -- arrival-count ranking diverges from lateness-cost ranking.",
					s.Name, s.Last, 100.0*float64(s.Last)/float64(len(matches)), float64(s.MeanLateNanos)/1e3, float64(s.TotalLateNanos)/1e6, s.LateSharePct,
					ls.Name, float64(ls.TotalLateNanos)/1e6, ls.LateSharePct, ls.Last, float64(ls.MeanLateNanos)/1e3)
				rec = fmt.Sprintf("Prioritize rank %s's outlier pre-collective spikes (%.3f ms, %.1f%% of total lateness) ahead of rank %s's frequent small delays (%d last arrivals, %.3f ms total): run advise on both ranks' captures and inspect host jitter, GC/Python stalls, or data-dependent work on rank %s.",
					ls.Name, float64(ls.TotalLateNanos)/1e6, ls.LateSharePct, s.Name, s.Last, float64(s.TotalLateNanos)/1e6, ls.Name)
			} else {
				finding += fmt.Sprintf(" Rank %s entered %d of them last, a mean %.1f us after the first rank (%.3f ms total excess lateness, %.1f%% of all lateness): the others wait on it.",
					s.Name, s.Last, float64(s.MeanLateNanos)/1e3, float64(s.TotalLateNanos)/1e6, s.LateSharePct)
				rec = fmt.Sprintf("Find what rank %s does before its collectives that the others do not: run advise on its capture alone and compare its compute time and idle against another rank's. A consistently late rank sets every collective's duration for all of them, so its pre-collective work is worth more than any transfer tuning.", s.Name)
			}
		} else if tl.LatenessStraggler != "" {
			ls := sums[bestLate]
			finding += fmt.Sprintf(" No rank entered a majority of collectives last, but by lateness cost rank %s accounts for %.3f ms total excess lateness (%.1f%% of all lateness, %d last arrivals, mean %.1f us late).",
				ls.Name, float64(ls.TotalLateNanos)/1e6, ls.LateSharePct, ls.Last, float64(ls.MeanLateNanos)/1e3)
			rec = fmt.Sprintf("No rank arrives last in a majority of collectives, so investigate rank %s's latency spikes (%.3f ms, %.1f%% of total lateness) alongside per-step variance such as host jitter, MoE routing, or launch order.",
				ls.Name, float64(ls.TotalLateNanos)/1e6, ls.LateSharePct)
		}
		if tl.Unmatched > 0 {
			finding += fmt.Sprintf(" %d collectives appeared on some ranks and not others and were not matched.", tl.Unmatched)
		}
		finding += formatClockUncertaintySentence(tl.ClockUncertainty, "measured mean skew", float64(tl.MeanSkewNanos)/1e3)
		report.Items = append(report.Items, Item{
			Rule:                     "rank-skew",
			Severity:                 SeverityCost,
			Category:                 CategoryCommunication,
			EvidenceLevel:            evidence,
			DeviceTimeNanos:          waited,
			magnitude:                fmt.Sprintf("%.3f ms waited across ranks", float64(waited)/1e6),
			Finding:                  finding,
			ActionableRecommendation: rec,
			NextMeasurement:          "per-rank NVTX ranges around each step's pre-collective work, captured on every rank",
		})
	}
	if lsSummary, lsItem := analyzeLateStartComm(ranks, matches, offsets, tl.Straggler, align, tl.ClockUncertainty); lsSummary != nil {
		tl.LateStartComm = lsSummary
		if lsItem != nil {
			report.Items = append(report.Items, *lsItem)
		}
	}
	iketSummary, iketItem := analyzeMultiRankIKET(ranks, allStreams, sums)
	if iketSummary != nil {
		tl.IKETCollective = iketSummary
		if iketItem != nil {
			report.Items = append(report.Items, *iketItem)
		}
	}
	tl.CommLatency = analyzeCommLatency(ranks, matches, tl.IKETCollective)
	if epSummary, epItem := analyzeEP(ranks, allStreams, matches, opts.EPDistribution); epSummary != nil {
		tl.EP = epSummary
		if epItem != nil {
			report.Items = append(report.Items, *epItem)
		}
	}
	for i, s := range sums {
		if s.ExposedCommNanos <= 0 || s.SpanNanos <= 0 {
			continue
		}
		pct := float64(s.ExposedCommNanos) / float64(s.SpanNanos) * 100
		finding := fmt.Sprintf("Rank %s: %.3f ms of %.3f ms communication was exposed (%.1f%% of its %.3f ms span). Communication: %s.",
			s.Name, float64(s.ExposedCommNanos)/1e6, float64(s.CommNanos)/1e6, pct, float64(s.SpanNanos)/1e6, data[i].summary.describeKernels())
		if s.IKETLaunches > 0 {
			finding += fmt.Sprintf(" Measured IKET breakdown across %d collective launch(es): %.3f ms spin vs %.3f ms transfer (%.1f%% spin).",
				s.IKETLaunches, float64(s.IKETSpinNanos)/1e6, float64(s.IKETTransferNanos)/1e6, iketSpinPct(s.IKETSpinNanos, s.IKETTransferNanos))
		} else if s.WaitNanos > 0 {
			finding += fmt.Sprintf(" %.3f ms of its time in matched collectives was waiting for the last rank, so at most %.3f ms of the exposed time was transfer.",
				float64(s.WaitNanos)/1e6, float64(max(0, s.ExposedCommNanos-s.WaitNanos))/1e6)
		}
		severity := SeverityCost
		if pct < 1 {
			severity = SeverityContext
		}
		report.Items = append(report.Items, Item{
			Rule:                     "exposed-comm",
			Severity:                 severity,
			Category:                 CategoryCommunication,
			EvidenceLevel:            EvidenceObserved,
			DeviceTimeNanos:          s.ExposedCommNanos,
			ShareOfProfile:           pct,
			magnitude:                fmt.Sprintf("rank %s, %.1f%% of its span exposed", s.Name, pct),
			Finding:                  finding,
			ActionableRecommendation: "Overlap the exposed collectives with independent compute on another stream, or fuse them into the producing kernel's epilogue; time spent waiting for a late rank is recovered at that rank, not here.",
			NextMeasurement:          "re-capture every rank after the change and compare exposed communication per rank",
		})
	}
	waitKernels, waitItems := analyzeWaitInKernel(ranks, allStreams, offsets)
	tl.WaitKernels = waitKernels
	report.Items = append(report.Items, waitItems...)

	if hsSummary, hsItem := analyzeHostStragglers(ranks, allStreams, matches, offsets, align); hsItem != nil {
		tl.HostStraggler = hsSummary
		report.Items = append(report.Items, *hsItem)
	}

	appendHostCadenceItems(sums, report)
	appendOpaqueGraphItems(sums, report)

	sort.SliceStable(report.Items, func(a, b int) bool {
		return max(report.Items[a].DeviceTimeNanos, report.Items[a].HostTimeNanos) >
			max(report.Items[b].DeviceTimeNanos, report.Items[b].HostTimeNanos)
	})
	return report, nil
}

// writeRanks renders the per-rank table of a multi-rank report.
func (tl *RankTimeline) writeRanks(sb *strings.Builder) {
	fmt.Fprintf(sb, "## Ranks\n\n%d ranks, %d matched collectives, aligned by %s; mean skew %.1f us, max %.1f us",
		len(tl.Ranks), tl.Collectives, tl.Alignment, float64(tl.MeanSkewNanos)/1e3, float64(tl.MaxSkewNanos)/1e3)
	if tl.ClockUncertainty != nil && len(tl.ClockUncertainty.Pairs) > 0 {
		fmt.Fprintf(sb, "; max clock uncertainty %.1f us", tl.ClockUncertainty.MaxUncertaintyUs)
	}
	if tl.Straggler != "" {
		fmt.Fprintf(sb, "; straggler %s", tl.Straggler)
	}
	if tl.LatenessStraggler != "" {
		if tl.Straggler != "" && tl.LatenessStraggler != tl.Straggler {
			fmt.Fprintf(sb, "; top lateness-cost rank %s (%.1f%% of total lateness -- differs from arrival-count straggler %s)",
				tl.LatenessStraggler, tl.LatenessStragglerSharePct, tl.Straggler)
		} else if tl.Straggler == "" {
			fmt.Fprintf(sb, "; top lateness-cost rank %s (%.1f%% of total lateness)",
				tl.LatenessStraggler, tl.LatenessStragglerSharePct)
		} else {
			fmt.Fprintf(sb, " (%.1f%% of total lateness)", tl.LatenessStragglerSharePct)
		}
	}
	sb.WriteString(".\n\n| rank | span ms | compute ms | comm ms | exposed ms | waited ms | last | mean late us | total late ms | late share % |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	hasHostCadence := false
	for _, r := range tl.Ranks {
		if r.HostLaunches > 0 {
			hasHostCadence = true
		}
		fmt.Fprintf(sb, "| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %d | %.1f | %.3f | %.1f%% |\n",
			r.Name, float64(r.SpanNanos)/1e6, float64(r.ComputeNanos)/1e6, float64(r.CommNanos)/1e6,
			float64(r.ExposedCommNanos)/1e6, float64(r.WaitNanos)/1e6, r.Last, float64(r.MeanLateNanos)/1e3,
			float64(r.TotalLateNanos)/1e6, r.LateSharePct)
	}
	sb.WriteString("\n")
	tl.ClockUncertainty.writeMarkdown(sb)
	tl.LateStartComm.writeMarkdown(sb)
	if hasHostCadence {
		sb.WriteString("### Host launch cadence\n\n| rank | launches | rate/s | mean gap us | p95 gap us |\n|---|---:|---:|---:|---:|\n")
		for _, r := range tl.Ranks {
			if r.HostLaunches == 0 {
				fmt.Fprintf(sb, "| %s | 0 | - | - | - |\n", r.Name)
				continue
			}
			fmt.Fprintf(sb, "| %s | %d | %.1f | %.1f | %.1f |\n",
				r.Name, r.HostLaunches, r.HostLaunchRatePerSec,
				float64(r.HostLaunchGapMeanNanos)/1e3, float64(r.HostLaunchGapP95Nanos)/1e3)
		}
		sb.WriteString("\n")
	}
	if len(tl.WaitKernels) > 0 {
		sb.WriteString("### Wait inside kernels\n\n| kernel | launches | fastest ms | slowest ms | spread | overlap ms |\n|---|---:|---:|---:|---:|---:|\n")
		for _, w := range tl.WaitKernels {
			launches := fmt.Sprintf("%d", w.MinLaunches)
			if w.MinLaunches != w.MaxLaunches {
				launches = fmt.Sprintf("%d-%d", w.MinLaunches, w.MaxLaunches)
			}
			fmt.Fprintf(sb, "| %s | %s | %.3f (%s) | %.3f (%s) | %.1fx | %.3f |\n",
				cleanKernelName(w.Kernel), launches,
				float64(w.MinSumNanos)/1e6, w.FastestRank,
				float64(w.MaxSumNanos)/1e6, w.SlowestRank,
				w.SpreadRatio, float64(w.OverlapNanos)/1e6)
		}
		sb.WriteString("\n")
	}
	tl.HostStraggler.writeMarkdown(sb)
	tl.CommLatency.writeMarkdown(sb)
	tl.IKETCollective.writeMarkdown(sb)
	tl.EP.writeMarkdown(sb)
}
