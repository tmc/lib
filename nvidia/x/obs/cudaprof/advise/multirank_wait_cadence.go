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
	// waitKernelMinSpread is the minimum slowest/fastest per-launch duration
	// ratio across ranks required to flag wait inside a non-collective kernel.
	waitKernelMinSpread = 3.0

	// waitKernelCountTolDenom allows up to 1/20 (5%) or 1 launch difference
	// across ranks so minor capture-window edge skew does not hide a
	// symmetric kernel while genuinely asymmetric kernels are excluded.
	waitKernelCountTolDenom = 20

	// cadenceSkewMinRatio and cadenceSkewMinDeltaNanos separate one slow rank
	// from systemic host launch overhead across all ranks.
	cadenceSkewMinRatio      = 2.0
	cadenceSkewMinDeltaNanos = 5_000

	// cadenceSystemicMeanNanos and cadenceSystemicP95Nanos mark systemic
	// inter-launch host overhead shared across ranks.
	cadenceSystemicMeanNanos = 20_000
	cadenceSystemicP95Nanos  = 50_000
)

// WaitKernelSummary describes a non-collective kernel whose launch counts
// match across ranks, whose duration varies sharply across ranks, and whose
// execution overlaps collectives. Its excess duration is wait, not compute cost.
type WaitKernelSummary struct {
	Kernel          string   `json:"kernel"`
	MinLaunches     int      `json:"min_launches"`
	MaxLaunches     int      `json:"max_launches"`
	FastestRank     string   `json:"fastest_rank"`
	SlowestRank     string   `json:"slowest_rank"`
	MinSumNanos     int64    `json:"min_sum_nanos"`
	MaxSumNanos     int64    `json:"max_sum_nanos"`
	MinMeanNanos    int64    `json:"min_mean_nanos"`
	MaxMeanNanos    int64    `json:"max_mean_nanos"`
	SpreadRatio     float64  `json:"spread_ratio"`
	ExcessNanos     int64    `json:"excess_nanos"`
	OverlapNanos    int64    `json:"overlap_nanos"`
	OverlapLaunches int      `json:"overlap_launches"`
	Collectives     []string `json:"collectives,omitempty"`
}

type signedInterval struct {
	start, end int64
}

type namedInterval struct {
	start, end int64
	name       string
}

func unionSigned(ivs []signedInterval) []signedInterval {
	if len(ivs) == 0 {
		return nil
	}
	sort.Slice(ivs, func(i, j int) bool {
		if ivs[i].start != ivs[j].start {
			return ivs[i].start < ivs[j].start
		}
		return ivs[i].end < ivs[j].end
	})
	out := []signedInterval{ivs[0]}
	for _, x := range ivs[1:] {
		last := &out[len(out)-1]
		if x.start > last.end {
			out = append(out, x)
			continue
		}
		if x.end > last.end {
			last.end = x.end
		}
	}
	return out
}

// overlapSigned returns how much of x overlaps any interval in cover (a sorted,
// merged union).
func overlapSigned(x signedInterval, cover []signedInterval) int64 {
	if x.end <= x.start || len(cover) == 0 {
		return 0
	}
	var total int64
	i := sort.Search(len(cover), func(i int) bool { return cover[i].end > x.start })
	for ; i < len(cover) && cover[i].start < x.end; i++ {
		lo := max(x.start, cover[i].start)
		hi := min(x.end, cover[i].end)
		if hi > lo {
			total += hi - lo
		}
	}
	return total
}

// analyzeWaitInKernel detects non-collective kernels with equal or near-equal
// launch counts across ranks whose duration varies sharply across ranks and
// whose execution overlaps collectives.
func analyzeWaitInKernel(ranks []Rank, streams []map[uint32][]timeline.Event, offsets []int64) ([]WaitKernelSummary, []Item) {
	if len(ranks) < 2 {
		return nil, nil
	}
	var commRaw []signedInterval
	var commNamed []namedInterval

	type kernelRankStats struct {
		count int
		sum   int64
		ivs   []signedInterval
	}
	byKernel := make(map[string][]kernelRankStats)

	for i, rStreams := range streams {
		off := offsets[i]
		for _, evs := range rStreams {
			for _, ev := range evs {
				if ev.End <= ev.Start {
					continue
				}
				start := int64(ev.Start) + off
				end := int64(ev.End) + off
				if commKind(ev) != "" {
					commRaw = append(commRaw, signedInterval{start: start, end: end})
					commNamed = append(commNamed, namedInterval{start: start, end: end, name: cleanKernelName(ev.Name)})
					continue
				}
				if !strings.EqualFold(ev.Subtype, "kernel") || ev.Name == "" {
					continue
				}
				perRank := byKernel[ev.Name]
				if perRank == nil {
					perRank = make([]kernelRankStats, len(ranks))
					byKernel[ev.Name] = perRank
				}
				perRank[i].count++
				perRank[i].sum += int64(ev.End - ev.Start)
				perRank[i].ivs = append(perRank[i].ivs, signedInterval{start: start, end: end})
			}
		}
	}
	if len(commRaw) == 0 || len(byKernel) == 0 {
		return nil, nil
	}
	commUnion := unionSigned(commRaw)
	sort.Slice(commNamed, func(i, j int) bool { return commNamed[i].start < commNamed[j].start })

	names := make([]string, 0, len(byKernel))
	for name := range byKernel {
		names = append(names, name)
	}
	sort.Strings(names)

	var summaries []WaitKernelSummary
	var items []Item

	for _, name := range names {
		perRank := byKernel[name]
		minCount, maxCount := -1, 0
		for _, st := range perRank {
			if minCount < 0 || st.count < minCount {
				minCount = st.count
			}
			if st.count > maxCount {
				maxCount = st.count
			}
		}
		if minCount <= 0 {
			continue
		}
		tol := max(1, minCount/waitKernelCountTolDenom)
		if maxCount-minCount > tol {
			continue
		}

		fastIdx, slowIdx := 0, 0
		fastMean := float64(perRank[0].sum) / float64(perRank[0].count)
		slowMean := fastMean
		minSum, maxSum := perRank[0].sum, perRank[0].sum
		for i := 1; i < len(perRank); i++ {
			mean := float64(perRank[i].sum) / float64(perRank[i].count)
			if mean < fastMean || (mean == fastMean && perRank[i].sum < perRank[fastIdx].sum) {
				fastMean, fastIdx = mean, i
			}
			if mean > slowMean || (mean == slowMean && perRank[i].sum > perRank[slowIdx].sum) {
				slowMean, slowIdx = mean, i
			}
			if perRank[i].sum < minSum {
				minSum = perRank[i].sum
			}
			if perRank[i].sum > maxSum {
				maxSum = perRank[i].sum
			}
		}
		if fastMean <= 0 {
			continue
		}
		spread := slowMean / fastMean
		if spread < waitKernelMinSpread {
			continue
		}

		var overlapNanos int64
		var overlapLaunches int
		overlapNames := make(map[string]bool)
		for _, st := range perRank {
			for _, iv := range st.ivs {
				ov := overlapSigned(iv, commUnion)
				if ov <= 0 {
					continue
				}
				overlapNanos += ov
				overlapLaunches++
				for _, cn := range commNamed {
					if cn.start >= iv.end {
						break
					}
					if cn.end > iv.start && cn.name != "" {
						overlapNames[cn.name] = true
					}
				}
			}
		}
		if overlapNanos <= 0 {
			continue
		}

		var excessNanos int64
		for _, st := range perRank {
			if st.sum > minSum {
				excessNanos += st.sum - minSum
			}
		}
		collectives := make([]string, 0, len(overlapNames))
		for cn := range overlapNames {
			collectives = append(collectives, cn)
		}
		sort.Strings(collectives)

		s := WaitKernelSummary{
			Kernel:          name,
			MinLaunches:     minCount,
			MaxLaunches:     maxCount,
			FastestRank:     ranks[fastIdx].Name,
			SlowestRank:     ranks[slowIdx].Name,
			MinSumNanos:     minSum,
			MaxSumNanos:     maxSum,
			MinMeanNanos:    perRank[fastIdx].sum / int64(perRank[fastIdx].count),
			MaxMeanNanos:    perRank[slowIdx].sum / int64(perRank[slowIdx].count),
			SpreadRatio:     spread,
			ExcessNanos:     excessNanos,
			OverlapNanos:    overlapNanos,
			OverlapLaunches: overlapLaunches,
			Collectives:     collectives,
		}
		summaries = append(summaries, s)

		launchDesc := fmt.Sprintf("%d launches per rank", s.MinLaunches)
		if s.MinLaunches != s.MaxLaunches {
			launchDesc = fmt.Sprintf("%d-%d launches per rank", s.MinLaunches, s.MaxLaunches)
		}
		commDesc := strings.Join(collectives, ", ")
		if len(collectives) > 3 {
			commDesc = fmt.Sprintf("%s, and %d more", strings.Join(collectives[:3], ", "), len(collectives)-3)
		}
		finding := fmt.Sprintf(
			"Wait inside kernel %s (wait, not compute cost): %s ran %.3f ms total (%.1f us/launch) on %s vs %.3f ms (%.1f us/launch) on %s (%.1fx spread; %.3f ms excess across ranks) while overlapping collectives (%s; %.3f ms across %d launches). Observed duration spread and collective overlap identify wait without asserting the internal synchronization mechanism.",
			cleanKernelName(name), launchDesc,
			float64(s.MinSumNanos)/1e6, float64(s.MinMeanNanos)/1e3, s.FastestRank,
			float64(s.MaxSumNanos)/1e6, float64(s.MaxMeanNanos)/1e3, s.SlowestRank,
			s.SpreadRatio, float64(s.ExcessNanos)/1e6,
			commDesc, float64(s.OverlapNanos)/1e6, s.OverlapLaunches,
		)
		items = append(items, Item{
			Rule:                     "wait-in-kernel",
			Severity:                 SeverityCost,
			Category:                 CategoryCommunication,
			EvidenceLevel:            EvidenceObserved,
			Location:                 Location{Kernel: name},
			DeviceTimeNanos:          s.ExcessNanos,
			magnitude:                fmt.Sprintf("%.1fx spread across ranks, %.3f ms excess (wait, not compute cost)", s.SpreadRatio, float64(s.ExcessNanos)/1e6),
			Finding:                  finding,
			ActionableRecommendation: fmt.Sprintf("Treat the %.3f ms excess duration of %s above %s as wait rather than compute cost; do not optimize this kernel's math or memory path from %s's timing alone. Trace the upstream straggler or overlapping collective boundary.", float64(s.ExcessNanos)/1e6, cleanKernelName(name), s.FastestRank, s.SlowestRank),
			NextMeasurement:          "compare per-rank arrival times into the overlapping collective, and inspect CUPTI launch attributes or graph edge overlap before attributing the wait to a specific launch or synchronization mechanism",
		})
	}
	return summaries, items
}

type rankHostCadence struct {
	launches     int
	ratePerSec   float64
	meanGapNanos int64
	p95GapNanos  int64
	graphNodes   int
	graphReplays int
}

type hostLaunchSpan struct {
	domain     string
	thread     uint32
	start, end int64
}

func isHostLaunchAPI(name string) bool {
	if name == "" || strings.Contains(name, ":") {
		return false
	}
	return strings.Contains(name, "Launch")
}

// dedupHostLaunches drops driver launch calls enclosed by a runtime launch call
// on the same host thread so cudaLaunchKernel + cuLaunchKernel counts once.
func dedupHostLaunches(calls []hostLaunchSpan) []hostLaunchSpan {
	runtimeByThread := make(map[uint32][]int)
	for i, c := range calls {
		if c.domain == "runtime" {
			runtimeByThread[c.thread] = append(runtimeByThread[c.thread], i)
		}
	}
	for _, idx := range runtimeByThread {
		sort.Slice(idx, func(a, b int) bool { return calls[idx[a]].start < calls[idx[b]].start })
	}
	out := make([]hostLaunchSpan, 0, len(calls))
	for _, c := range calls {
		if c.domain == "driver" {
			idx := runtimeByThread[c.thread]
			n := sort.Search(len(idx), func(a int) bool { return calls[idx[a]].start > c.start })
			if n > 0 && calls[idx[n-1]].end >= c.end {
				continue
			}
		}
		out = append(out, c)
	}
	return out
}

// analyzeRankHostCadence computes host launch rate and inter-launch host gap
// (mean and p95) from retained host API launch records for one rank. When keep
// is non-nil, only records whose [start, end] satisfy keep are counted.
func analyzeRankHostCadence(cap *obsprofcore.Capture, streams map[uint32][]timeline.Event, keep func(start, end uint64) bool) rankHostCadence {
	if cap == nil {
		return rankHostCadence{}
	}
	launchCorrs := make(map[uint32]bool)
	var graphNodesFromStreams int
	for _, evs := range streams {
		for _, ev := range evs {
			if ev.End <= ev.Start {
				continue
			}
			if ev.GraphID != 0 && strings.EqualFold(ev.Subtype, "kernel") {
				graphNodesFromStreams++
			}
			if ev.Correlation != 0 && (strings.EqualFold(ev.Subtype, "kernel") || strings.EqualFold(ev.Subtype, "graph_trace")) {
				launchCorrs[ev.Correlation] = true
			}
		}
	}

	var out rankHostCadence
	out.graphNodes = graphNodesFromStreams
	var launches []hostLaunchSpan
	var hasJournalCalls bool

	if journals, err := timeline.Journals(cap); err == nil {
		if records, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes); err == nil {
			if keep == nil {
				out.graphNodes = records.GraphNodes
			} else {
				var nodes int
				for _, a := range records.Activities {
					if a.GraphID != 0 && a.Start >= 0 && a.End >= a.Start && keep(uint64(a.Start), uint64(a.End)) {
						nodes++
					}
				}
				out.graphNodes = nodes
			}
			var graphReplays int
			for _, g := range records.Graphs {
				if keep != nil && (g.Start < 0 || g.End < g.Start || !keep(uint64(g.Start), uint64(g.End))) {
					continue
				}
				graphReplays++
				if g.Correlation != 0 {
					launchCorrs[g.Correlation] = true
				}
			}
			out.graphReplays = graphReplays
			hasJournalCalls = len(records.Calls) > 0
			for _, c := range records.Calls {
				if c.Start <= 0 || c.End < c.Start {
					continue
				}
				if keep != nil && !keep(uint64(c.Start), uint64(c.End)) {
					continue
				}
				if c.CallbackID != 0 {
					if !isHostLaunchAPI(c.Name()) {
						continue
					}
				} else if c.Correlation == 0 || !launchCorrs[c.Correlation] {
					continue
				}
				launches = append(launches, hostLaunchSpan{
					domain: c.Domain,
					thread: c.Thread,
					start:  c.Start,
					end:    c.End,
				})
			}
			launches = dedupHostLaunches(launches)
			if len(launches) == 0 && len(records.APIs) > 0 {
				for corr, sp := range records.APIs {
					if corr == 0 || sp.Start <= 0 || sp.End < sp.Start {
						continue
					}
					if keep != nil && !keep(uint64(sp.Start), uint64(sp.End)) {
						continue
					}
					if (hasJournalCalls || len(launchCorrs) > 0) && !launchCorrs[corr] {
						continue
					}
					launches = append(launches, hostLaunchSpan{
						domain: "driver",
						thread: sp.Thread,
						start:  sp.Start,
						end:    sp.End,
					})
				}
			}
		}
	}

	if len(launches) == 0 {
		apis := timeline.APIRecords(cap)
		for corr, api := range apis {
			if corr == 0 || api.Start == 0 || api.End < api.Start || api.End > math.MaxInt64 {
				continue
			}
			if keep != nil && !keep(api.Start, api.End) {
				continue
			}
			if (hasJournalCalls || len(launchCorrs) > 0) && !launchCorrs[corr] {
				continue
			}
			launches = append(launches, hostLaunchSpan{
				domain: "driver",
				start:  int64(api.Start),
				end:    int64(api.End),
			})
		}
	}

	if len(launches) == 0 {
		return out
	}

	sort.Slice(launches, func(i, j int) bool {
		if launches[i].start != launches[j].start {
			return launches[i].start < launches[j].start
		}
		return launches[i].end < launches[j].end
	})

	out.launches = len(launches)
	span := launches[len(launches)-1].end - launches[0].start
	if span > 0 {
		out.ratePerSec = float64(len(launches)) / (float64(span) / 1e9)
	}
	if len(launches) < 2 {
		return out
	}

	gaps := make([]int64, 0, len(launches)-1)
	var gapSum int64
	for i := 1; i < len(launches); i++ {
		g := max(int64(0), launches[i].start-launches[i-1].end)
		gaps = append(gaps, g)
		gapSum += g
	}
	out.meanGapNanos = gapSum / int64(len(gaps))
	sort.Slice(gaps, func(i, j int) bool { return gaps[i] < gaps[j] })
	p95Idx := int(math.Ceil(0.95*float64(len(gaps)))) - 1
	p95Idx = max(0, min(len(gaps)-1, p95Idx))
	out.p95GapNanos = gaps[p95Idx]
	return out
}

func appendHostCadenceItems(sums []RankSummary, report *Report) {
	var valid []RankSummary
	for _, s := range sums {
		if s.HostLaunches >= 2 {
			valid = append(valid, s)
		}
	}
	if len(valid) < 2 {
		return
	}
	fast, slow := valid[0], valid[0]
	for _, s := range valid[1:] {
		if s.HostLaunchGapMeanNanos < fast.HostLaunchGapMeanNanos ||
			(s.HostLaunchGapMeanNanos == fast.HostLaunchGapMeanNanos && s.HostLaunchRatePerSec > fast.HostLaunchRatePerSec) {
			fast = s
		}
		if s.HostLaunchGapMeanNanos > slow.HostLaunchGapMeanNanos ||
			(s.HostLaunchGapMeanNanos == slow.HostLaunchGapMeanNanos && s.HostLaunchRatePerSec < slow.HostLaunchRatePerSec) {
			slow = s
		}
	}

	gapDelta := slow.HostLaunchGapMeanNanos - fast.HostLaunchGapMeanNanos
	gapSkew := gapDelta >= cadenceSkewMinDeltaNanos &&
		(fast.HostLaunchGapMeanNanos == 0 || float64(slow.HostLaunchGapMeanNanos)/float64(fast.HostLaunchGapMeanNanos) >= cadenceSkewMinRatio)
	rateSkew := slow.HostLaunchRatePerSec > 0 && fast.HostLaunchRatePerSec/slow.HostLaunchRatePerSec >= cadenceSkewMinRatio

	if gapSkew || rateSkew {
		var excessHost int64
		for _, s := range valid {
			if d := s.HostLaunchGapMeanNanos - fast.HostLaunchGapMeanNanos; d > 0 {
				excessHost += d * int64(s.HostLaunches-1)
			}
		}
		report.Items = append(report.Items, Item{
			Rule:                     "rank-launch-cadence",
			Severity:                 SeverityCost,
			Category:                 CategoryDispatch,
			EvidenceLevel:            EvidenceObserved,
			HostTimeNanos:            excessHost,
			magnitude:                fmt.Sprintf("rank %s %.1f us mean gap (%.0f launches/s) vs %s %.1f us", slow.Name, float64(slow.HostLaunchGapMeanNanos)/1e3, slow.HostLaunchRatePerSec, fast.Name, float64(fast.HostLaunchGapMeanNanos)/1e3),
			Finding:                  fmt.Sprintf("Host launch cadence skew (one slow rank): %s submitted %d launches at %.1f launches/s (inter-launch host gap mean %.1f us, p95 %.1f us) compared with fastest rank %s at %.1f launches/s (mean %.1f us, p95 %.1f us).", slow.Name, slow.HostLaunches, slow.HostLaunchRatePerSec, float64(slow.HostLaunchGapMeanNanos)/1e3, float64(slow.HostLaunchGapP95Nanos)/1e3, fast.Name, fast.HostLaunchRatePerSec, float64(fast.HostLaunchGapMeanNanos)/1e3, float64(fast.HostLaunchGapP95Nanos)/1e3),
			ActionableRecommendation: fmt.Sprintf("Inspect host CPU scheduling, GIL/Python dispatch, or host-side work specific to rank %s rather than treating launch overhead as uniform across the job.", slow.Name),
			NextMeasurement:          fmt.Sprintf("capture a host CPU profile (perf) on rank %s alongside cudaprof to locate the inter-launch stalls", slow.Name),
		})
		return
	}

	allSlow := true
	var totalGapHost int64
	for _, s := range valid {
		if s.HostLaunchGapMeanNanos < cadenceSystemicMeanNanos && s.HostLaunchGapP95Nanos < cadenceSystemicP95Nanos {
			allSlow = false
			break
		}
		totalGapHost += s.HostLaunchGapMeanNanos * int64(s.HostLaunches-1)
	}
	if !allSlow {
		return
	}
	meanTotalGap := totalGapHost / int64(len(valid))
	report.Items = append(report.Items, Item{
		Rule:                     "rank-launch-cadence",
		Severity:                 SeverityCost,
		Category:                 CategoryDispatch,
		EvidenceLevel:            EvidenceObserved,
		HostTimeNanos:            meanTotalGap,
		magnitude:                fmt.Sprintf("systemic %.1f-%.1f us mean gap across %d ranks", float64(fast.HostLaunchGapMeanNanos)/1e3, float64(slow.HostLaunchGapMeanNanos)/1e3, len(valid)),
		Finding:                  fmt.Sprintf("Systemic host launch overhead across all %d ranks: launch rates ranged %.1f-%.1f launches/s with inter-launch host gaps %.1f-%.1f us mean (p95 %.1f-%.1f us), indicating shared host submission overhead rather than a single slow rank.", len(valid), slow.HostLaunchRatePerSec, fast.HostLaunchRatePerSec, float64(fast.HostLaunchGapMeanNanos)/1e3, float64(slow.HostLaunchGapMeanNanos)/1e3, float64(fast.HostLaunchGapP95Nanos)/1e3, float64(slow.HostLaunchGapP95Nanos)/1e3),
		ActionableRecommendation: "Reduce per-launch host work across all ranks (for example by capturing steady-state steps into CUDA Graphs or fusing small kernels) instead of debugging a single rank.",
		NextMeasurement:          "re-capture with CUDA Graphs enabled or compare per-rank host launch rate and p95 inter-launch gap after dispatch changes",
	})
}

func appendOpaqueGraphItems(sums []RankSummary, report *Report) {
	var opaque []string
	for _, s := range sums {
		if s.GraphsOpaque {
			opaque = append(opaque, s.Name)
		}
	}
	if len(opaque) == 0 {
		return
	}
	report.Items = append(report.Items, Item{
		Rule:                     "opaque-graph-replays",
		Severity:                 SeverityContext,
		Category:                 CategoryDispatch,
		EvidenceLevel:            EvidenceUnmeasured,
		Finding:                  fmt.Sprintf("Opaque CUDA Graph replay envelopes on %s: replay envelopes were recorded without individual graph node records, so collectives and per-kernel wait inside those graphs are unread.", strings.Join(opaque, ", ")),
		ActionableRecommendation: "Re-capture with --graph-trace=node so individual graph nodes (including captured collectives) are recorded.",
		NextMeasurement:          "cudaprof capture --graph-trace=node and re-run advise",
	})
}
