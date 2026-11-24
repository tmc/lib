package advise

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// whatIfConservativeHostFactor derates optimistic DAG-replay savings when
	// removing host-side causes, launch gaps, or collective arrival skew. Real
	// runs rarely realize 100% of ideal critical-path compression because tighter
	// packing exposes residual dispatch overhead, secondary host jitter,
	// memory-bandwidth contention, and SM clock droop.
	whatIfConservativeHostFactor = 0.65

	// whatIfConservativeKernelFactor derates optimistic DAG-replay savings when
	// only device kernel speedups are simulated, accounting for memory-bandwidth,
	// L2/NVLink, and SM clock interference.
	whatIfConservativeKernelFactor = 0.75

	whatIfBoundsMethodology = "DAG replay yields [min, max] bounds rather than a single point estimate: the optimistic bound assumes full critical-path compression with zero new contention, while the conservative bound derates predicted savings (65% for host/skew removal, 75% for kernel-only speedup) to account for residual overlap, dispatch overhead, memory-bandwidth contention, and SM clock interference."
)

// WhatIfScenario specifies one or more counterfactual transformations to apply
// to the cross-rank happens-before DAG.
type WhatIfScenario struct {
	// RemoveCause removes host-attributed pre-collective lag for the named
	// cause ("eager-launch", "python-gc", "ipc-wait", "python-scheduler",
	// "os-sched-wait", "sync-api", "nvtx-range", "unattributed-host-stall",
	// "unattributed", or "all"). Empty disables cause removal.
	RemoveCause string `json:"remove_cause,omitempty"`

	// CauseRank optionally scopes RemoveCause to a single rank by name.
	// Empty applies RemoveCause to all ranks.
	CauseRank string `json:"cause_rank,omitempty"`

	// RemoveLaunchGapsNanos, when > 0, removes intra-stream host launch gaps
	// strictly greater than this threshold.
	RemoveLaunchGapsNanos int64 `json:"remove_launch_gaps_nanos,omitempty"`

	// SpeedupKernels speeds up device kernels matching each Pattern by Percent
	// (0 < Percent < 100), scaling their duration by (1 - Percent/100).
	SpeedupKernels []KernelSpeedup `json:"speedup_kernels,omitempty"`

	// ZeroStragglerSkew aligns all participating ranks to arrive at each
	// matched collective barrier at the earliest rank's arrival time.
	ZeroStragglerSkew bool `json:"zero_straggler_skew,omitempty"`
}

// KernelSpeedup specifies a regular expression and percentage speedup for
// matching device kernels.
type KernelSpeedup struct {
	Pattern string  `json:"pattern"`
	Percent float64 `json:"percent"`
}

// BoundRange represents an honest [Min, Max] floating-point interval.
type BoundRange struct {
	Min float64 `json:"min"`
	Max float64 `json:"max"`
}

// BoundInt64 represents an honest [Min, Max] integer interval (nanoseconds).
type BoundInt64 struct {
	Min int64 `json:"min"`
	Max int64 `json:"max"`
}

// WhatIfCauseImpact summarizes how much pre-collective lag was attributed to
// one host straggler cause and how much of it was targeted by the scenario.
type WhatIfCauseImpact struct {
	Cause              HostStragglerCauseKind `json:"cause"`
	ObservedLagNanos   int64                  `json:"observed_lag_nanos"`
	TargetedLagNanos   int64                  `json:"targeted_lag_nanos"`
	ShareOfTotalLagPct float64                `json:"share_of_total_lag_pct"`
	ArrivalCount       int                    `json:"arrival_count"`
}

// WhatIfRankResult summarizes one rank's baseline vs counterfactual replay.
type WhatIfRankResult struct {
	Name                   string     `json:"name"`
	BaselineSpanNanos      int64      `json:"baseline_span_nanos"`
	PredictedSpanNanos     BoundInt64 `json:"predicted_span_nanos"`
	BaselineWaitNanos      int64      `json:"baseline_wait_nanos"`
	PredictedWaitNanos     BoundInt64 `json:"predicted_wait_nanos"`
	AttributedRemovedNanos int64      `json:"attributed_removed_nanos,omitempty"`
	LaunchGapsRemovedNanos int64      `json:"launch_gaps_removed_nanos,omitempty"`
	KernelSavedNanos       int64      `json:"kernel_saved_nanos,omitempty"`
}

// WhatIfReport is the output of [SimulateWhatIf].
type WhatIfReport struct {
	Alignment Alignment      `json:"alignment"`
	Scenario  WhatIfScenario `json:"scenario"`

	RankCount      int `json:"rank_count"`
	NodeCount      int `json:"node_count"`
	EdgeCount      int `json:"edge_count"`
	BarrierCount   int `json:"barrier_count"`
	UnmatchedCount int `json:"unmatched_count,omitempty"`

	BaselineSpanNanos      int64      `json:"baseline_span_nanos"`
	PredictedSpanNanos     BoundInt64 `json:"predicted_span_nanos"`
	CriticalPathSavedNanos BoundInt64 `json:"critical_path_saved_nanos"`
	Speedup                BoundRange `json:"speedup"`
	ThroughputGainPct      BoundRange `json:"throughput_gain_pct"`
	BoundsMethodology      string     `json:"bounds_methodology"`

	// Optional speculative-decoding / per-step token metrics; populated only
	// when accepted token counts are present in the capture's markers.
	Steps                       int         `json:"steps,omitempty"`
	AcceptedTokens              *int        `json:"accepted_tokens,omitempty"`
	BaselineNSPerStep           *float64    `json:"baseline_ns_per_step,omitempty"`
	PredictedNSPerStep          *BoundRange `json:"predicted_ns_per_step,omitempty"`
	BaselineNSPerAcceptedToken  *float64    `json:"baseline_ns_per_accepted_token,omitempty"`
	PredictedNSPerAcceptedToken *BoundRange `json:"predicted_ns_per_accepted_token,omitempty"`

	BaselineMeanSkewNanos  int64      `json:"baseline_mean_skew_nanos"`
	PredictedMeanSkewNanos BoundInt64 `json:"predicted_mean_skew_nanos"`

	Causes   []WhatIfCauseImpact `json:"causes,omitempty"`
	Ranks    []WhatIfRankResult  `json:"ranks"`
	Warnings []string            `json:"warnings,omitempty"`
}

// normalizeWhatIfCause validates and canonicalizes a RemoveCause name.
func normalizeWhatIfCause(raw string) (kind HostStragglerCauseKind, all bool, err error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return "", false, nil
	}
	switch s {
	case "all":
		return "", true, nil
	case string(HostStragglerEagerLaunch):
		return HostStragglerEagerLaunch, false, nil
	case string(HostStragglerPythonGC):
		return HostStragglerPythonGC, false, nil
	case string(HostStragglerIPCWait):
		return HostStragglerIPCWait, false, nil
	case string(HostStragglerPythonScheduler):
		return HostStragglerPythonScheduler, false, nil
	case string(HostStragglerOSSchedWait):
		return HostStragglerOSSchedWait, false, nil
	case string(HostStragglerSyncAPI):
		return HostStragglerSyncAPI, false, nil
	case string(HostStragglerNVTX):
		return HostStragglerNVTX, false, nil
	case "unattributed", string(HostStragglerUnattributed):
		return HostStragglerUnattributed, false, nil
	default:
		return "", false, fmt.Errorf("whatif: unknown cause %q (want eager-launch, python-gc, ipc-wait, python-scheduler, os-sched-wait, sync-api, nvtx-range, unattributed, or all)", raw)
	}
}

type compiledSpeedup struct {
	re      *regexp.Regexp
	percent float64
}

type dagNodeKind int

const (
	dagNodeStart dagNodeKind = iota
	dagNodeDevice
	dagNodeBarrierArrive
	dagNodeBarrierSync
)

type dagNode struct {
	kind       dagNodeKind
	rank       int
	stream     uint32
	barrierIdx int
	name       string
	obsStart   int64
	obsEnd     int64
	activeDur  int64 // duration after SpeedupKernels
}

type dagEdge struct {
	from         int
	to           int
	delay        int64 // counterfactual delay (gap) on this edge
	obsGapStart  int64 // aligned start of observed gap
	obsGapEnd    int64 // aligned end of observed gap
	isLaunchGap  bool  // true for intra-stream prev->curr gap
	rank         int
	stream       uint32
}

// SimulateWhatIf builds a cross-rank happens-before DAG from multi-rank
// captures, feeds per-arrival host straggler cause attribution into the
// pre-collective host edges, replays the DAG under scenario, and returns
// honest [min, max] bounds for predicted span, speedup, and throughput gain.
func SimulateWhatIf(ranks []Rank, align Alignment, scenario WhatIfScenario) (*WhatIfReport, error) {
	if len(ranks) < 2 {
		return nil, errors.New("whatif: need at least two ranks")
	}
	if align != AlignCollective && align != AlignClock {
		return nil, fmt.Errorf("whatif: unknown alignment %q", align)
	}
	causeKind, causeAll, err := normalizeWhatIfCause(scenario.RemoveCause)
	if err != nil {
		return nil, err
	}
	if scenario.CauseRank != "" {
		found := false
		for _, r := range ranks {
			if r.Name == scenario.CauseRank {
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("whatif: -cause-rank %q does not match any rank", scenario.CauseRank)
		}
	}
	if scenario.RemoveLaunchGapsNanos < 0 {
		return nil, fmt.Errorf("whatif: negative launch gap threshold %d", scenario.RemoveLaunchGapsNanos)
	}
	var speedups []compiledSpeedup
	for _, ks := range scenario.SpeedupKernels {
		if ks.Pattern == "" {
			return nil, errors.New("whatif: empty kernel speedup pattern")
		}
		if math.IsNaN(ks.Percent) || math.IsInf(ks.Percent, 0) || ks.Percent <= 0 || ks.Percent >= 100 {
			return nil, fmt.Errorf("whatif: kernel speedup percent for %q must be in (0, 100), got %g", ks.Pattern, ks.Percent)
		}
		re, err := regexp.Compile(ks.Pattern)
		if err != nil {
			return nil, fmt.Errorf("whatif: invalid kernel speedup pattern %q: %w", ks.Pattern, err)
		}
		speedups = append(speedups, compiledSpeedup{re: re, percent: ks.Percent})
	}

	// 1. Extract per-rank streams and collect collective events for matching.
	allStreams := make([]map[uint32][]timeline.Event, len(ranks))
	rankComms := make([]map[string][]timeline.Event, len(ranks))
	for i, r := range ranks {
		if r.Capture == nil {
			return nil, fmt.Errorf("whatif: rank %s: nil capture", r.Name)
		}
		streams, _ := timeline.Events(r.Capture)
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
		comm := make(map[string][]timeline.Event)
		for _, evs := range streams {
			for _, ev := range evs {
				if ev.End > ev.Start && commKind(ev) != "" {
					comm[ev.Name] = append(comm[ev.Name], ev)
				}
			}
		}
		for _, evs := range comm {
			sort.Slice(evs, func(a, b int) bool { return evs[a].Start < evs[b].Start })
		}
		rankComms[i] = comm
	}

	// 2. Match collectives across all ranks by kernel name and order.
	nameSet := make(map[string]bool)
	for _, comm := range rankComms {
		for n := range comm {
			nameSet[n] = true
		}
	}
	sortedNames := make([]string, 0, len(nameSet))
	for n := range nameSet {
		sortedNames = append(sortedNames, n)
	}
	sort.Strings(sortedNames)

	var matches []matchedCollective
	var unmatched int
	for _, n := range sortedNames {
		lo, hi := -1, 0
		for _, comm := range rankComms {
			c := len(comm[n])
			if lo < 0 || c < lo {
				lo = c
			}
			hi = max(hi, c)
		}
		unmatched += hi - lo
		for k := 0; k < lo; k++ {
			m := matchedCollective{evs: make([]timeline.Event, len(ranks))}
			for i, comm := range rankComms {
				m.evs[i] = comm[n][k]
			}
			matches = append(matches, m)
		}
	}

	// 3. Compute cross-rank clock offsets.
	offsets := make([]int64, len(ranks))
	switch align {
	case AlignClock:
		for i, r := range ranks {
			offsets[i] = r.OffsetNanos
		}
	case AlignCollective:
		if len(matches) == 0 {
			return nil, errors.New("whatif: no collective appears on every rank, so there is nothing to align on; use clock alignment")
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

	// Sort matched collectives chronologically by earliest aligned arrival.
	sort.SliceStable(matches, func(a, b int) bool {
		fa := alignedFirstStart(matches[a], offsets)
		fb := alignedFirstStart(matches[b], offsets)
		if fa != fb {
			return fa < fb
		}
		return matches[a].evs[0].Name < matches[b].evs[0].Name
	})

	// Precompute per-barrier earliest and latest aligned arrivals.
	barrierFirst := make([]int64, len(matches))
	barrierLast := make([]int64, len(matches))
	var baseSkewTotal int64
	for mIdx, m := range matches {
		first, last := int64(0), int64(0)
		for r, ev := range m.evs {
			st := int64(ev.Start) + offsets[r]
			if r == 0 || st < first {
				first = st
			}
			if r == 0 || st > last {
				last = st
			}
		}
		barrierFirst[mIdx] = first
		barrierLast[mIdx] = last
		baseSkewTotal += last - first
	}

	// 4. Attribute late collective arrivals to host straggler causes.
	acts := make([]rankHostActivity, len(ranks))
	runqueueBudgets := make([]int64, len(ranks))
	anyJournal := false
	for i, r := range ranks {
		acts[i] = loadRankHostActivity(r, allStreams[i])
		runqueueBudgets[i] = acts[i].runqueueWaitNs
		if acts[i].hasJournal {
			anyJournal = true
		}
	}

	type barrierRankKey struct {
		barrier int
		rank    int
	}
	type targetedArrival struct {
		budget    int64
		intervals []signedInterval // aligned timestamps of targeted cause(s)
	}
	targetedByBR := make(map[barrierRankKey]targetedArrival)
	type causeAgg struct {
		obsNs    int64
		targetNs int64
		arrivals int
	}
	causeAggs := make(map[HostStragglerCauseKind]*causeAgg)
	getCauseAgg := func(k HostStragglerCauseKind) *causeAgg {
		a := causeAggs[k]
		if a == nil {
			a = &causeAgg{}
			causeAggs[k] = a
		}
		return a
	}

	var totalAttrLag int64
	for mIdx, m := range matches {
		firstAligned := barrierFirst[mIdx]
		for r, ev := range m.evs {
			collStart := int64(ev.Start)
			peerArrivalRaw := firstAligned - offsets[r]
			lag := collStart - peerArrivalRaw
			if lag < hostStragglerMinLagNanos {
				continue
			}
			attr, ok := attributeLateArrival(acts[r], peerArrivalRaw, collStart, &runqueueBudgets[r])
			if !ok {
				continue
			}
			var arrivalHostNs int64
			var domKind HostStragglerCauseKind
			var domNs int64
			for k, ns := range attr.byCause {
				arrivalHostNs += ns
				if ns > domNs {
					domNs, domKind = ns, k
				}
			}
			if arrivalHostNs <= 0 {
				continue
			}
			totalAttrLag += arrivalHostNs

			rankMatches := scenario.CauseRank == "" || scenario.CauseRank == ranks[r].Name
			var targeted int64
			var targetIvs []signedInterval
			for k, ns := range attr.byCause {
				a := getCauseAgg(k)
				a.obsNs += ns
				sharePct := float64(ns) * 100.0 / float64(arrivalHostNs)
				if k == domKind || sharePct >= hostStragglerMinCauseSharePct {
					a.arrivals++
				}
				if rankMatches && (causeAll || (causeKind != "" && k == causeKind)) {
					a.targetNs += ns
					targeted += ns
					for _, iv := range attr.byCauseIntervals[k] {
						targetIvs = append(targetIvs, signedInterval{
							start: iv.start + offsets[r],
							end:   iv.end + offsets[r],
						})
					}
				}
			}
			if targeted > lag {
				targeted = lag
			}
			if targeted > 0 {
				targetedByBR[barrierRankKey{barrier: mIdx, rank: r}] = targetedArrival{
					budget:    targeted,
					intervals: unionSigned(targetIvs),
				}
			}
		}
	}

	// 5. Index matched collective events per rank so we can wire barrier nodes.
	type eventKey struct {
		stream      uint32
		start       uint64
		end         uint64
		correlation uint32
		name        string
	}
	rankBarrierMap := make([]map[eventKey][]int, len(ranks))
	for r := range ranks {
		rankBarrierMap[r] = make(map[eventKey][]int)
	}
	for mIdx, m := range matches {
		for r, ev := range m.evs {
			k := eventKey{ev.Stream, ev.Start, ev.End, ev.Correlation, ev.Name}
			rankBarrierMap[r][k] = append(rankBarrierMap[r][k], mIdx)
		}
	}

	// Collect retained device events per rank & stream, and find global origin.
	type rankedEvent struct {
		ev         timeline.Event
		obsStart   int64
		obsEnd     int64
		barrierIdx int
	}
	perRankStreams := make([]map[uint32][]rankedEvent, len(ranks))
	rankObsMin := make([]int64, len(ranks))
	rankObsMax := make([]int64, len(ranks))
	rankHasEvents := make([]bool, len(ranks))
	var globalMinStart int64
	var globalMaxEnd int64
	haveGlobal := false

	for r := range ranks {
		perRankStreams[r] = make(map[uint32][]rankedEvent)
		for stream, evs := range allStreams[r] {
			var list []rankedEvent
			for _, ev := range evs {
				if ev.End <= ev.Start {
					continue
				}
				isComm := commKind(ev) != ""
				if !isComm && !deviceWorkSubtype(ev.Subtype, true) {
					continue
				}
				bIdx := -1
				if isComm {
					k := eventKey{ev.Stream, ev.Start, ev.End, ev.Correlation, ev.Name}
					if q := rankBarrierMap[r][k]; len(q) > 0 {
						bIdx = q[0]
						rankBarrierMap[r][k] = q[1:]
					}
				}
				obsStart := int64(ev.Start) + offsets[r]
				obsEnd := int64(ev.End) + offsets[r]
				list = append(list, rankedEvent{
					ev:         ev,
					obsStart:   obsStart,
					obsEnd:     obsEnd,
					barrierIdx: bIdx,
				})
				if !rankHasEvents[r] || obsStart < rankObsMin[r] {
					rankObsMin[r] = obsStart
				}
				if !rankHasEvents[r] || obsEnd > rankObsMax[r] {
					rankObsMax[r] = obsEnd
				}
				rankHasEvents[r] = true
				if !haveGlobal || obsStart < globalMinStart {
					globalMinStart = obsStart
				}
				if !haveGlobal || obsEnd > globalMaxEnd {
					globalMaxEnd = obsEnd
				}
				haveGlobal = true
			}
			if len(list) > 0 {
				sort.SliceStable(list, func(a, b int) bool {
					if list[a].obsStart != list[b].obsStart {
						return list[a].obsStart < list[b].obsStart
					}
					return list[a].obsEnd < list[b].obsEnd
				})
				perRankStreams[r][stream] = list
			}
		}
	}
	if !haveGlobal || globalMaxEnd <= globalMinStart {
		return nil, errors.New("whatif: no timed device events found across ranks")
	}

	// 6. Build the cross-rank happens-before DAG.
	nodes := make([]dagNode, 0, 1+len(matches)*len(ranks)*2)
	var edges []dagEdge

	// Node 0 is the global start anchor at globalMinStart.
	nodes = append(nodes, dagNode{
		kind:       dagNodeStart,
		rank:       -1,
		barrierIdx: -1,
		obsStart:   globalMinStart,
		obsEnd:     globalMinStart,
	})

	// Create one barrier sync node per matched collective.
	barrierSyncNode := make([]int, len(matches))
	for mIdx := range matches {
		barrierSyncNode[mIdx] = len(nodes)
		nodes = append(nodes, dagNode{
			kind:       dagNodeBarrierSync,
			rank:       -1,
			barrierIdx: mIdx,
			name:       matches[mIdx].evs[0].Name,
			obsStart:   barrierLast[mIdx],
			obsEnd:     barrierLast[mIdx],
		})
	}

	// Track per-barrier arrival nodes and per-rank collective nodes for metrics.
	barrierArrNodes := make([][]int, len(matches))
	for mIdx := range matches {
		barrierArrNodes[mIdx] = make([]int, len(ranks))
		for r := range ranks {
			barrierArrNodes[mIdx][r] = -1
		}
	}

	// Track edge indices per (rank, stream) for cause-attributed gap compression.
	type rankStreamKey struct {
		rank   int
		stream uint32
	}
	streamEdgeIndices := make(map[rankStreamKey][]int)
	barrierStream := make(map[barrierRankKey]uint32)

	kernelSavedByRank := make([]int64, len(ranks))
	speedupMatched := make([]bool, len(speedups))
	baseWaitByRank := make([]int64, len(ranks))

	applySpeedup := func(name string, dur int64) (int64, int64) {
		if len(speedups) == 0 || dur <= 0 {
			return dur, 0
		}
		factor := 1.0
		matched := false
		for idx, sp := range speedups {
			if sp.re.MatchString(name) {
				factor *= 1.0 - sp.percent/100.0
				speedupMatched[idx] = true
				matched = true
			}
		}
		if !matched {
			return dur, 0
		}
		scaled := int64(math.Round(float64(dur) * factor))
		if scaled < 0 {
			scaled = 0
		}
		return scaled, dur - scaled
	}

	// Build per-rank stream chains and wire barrier arrivals/releases.
	for r := range ranks {
		streamIDs := make([]uint32, 0, len(perRankStreams[r]))
		for s := range perRankStreams[r] {
			streamIDs = append(streamIDs, s)
		}
		sort.Slice(streamIDs, func(i, j int) bool { return streamIDs[i] < streamIDs[j] })

		for _, s := range streamIDs {
			list := perRankStreams[r][s]
			prevNode := 0
			prevObsEnd := globalMinStart
			rsKey := rankStreamKey{rank: r, stream: s}

			for idx, re := range list {
				gap := max(int64(0), re.obsStart-prevObsEnd)
				isLaunchGap := idx > 0

				if re.barrierIdx >= 0 {
					mIdx := re.barrierIdx
					barrierStream[barrierRankKey{barrier: mIdx, rank: r}] = s

					// Arrival node: receives rank r's pre-collective predecessor edge.
					arrID := len(nodes)
					nodes = append(nodes, dagNode{
						kind:       dagNodeBarrierArrive,
						rank:       r,
						stream:     s,
						barrierIdx: mIdx,
						name:       re.ev.Name,
						obsStart:   re.obsStart,
						obsEnd:     re.obsStart,
					})
					barrierArrNodes[mIdx][r] = arrID

					eIdx := len(edges)
					edges = append(edges, dagEdge{
						from:        prevNode,
						to:          arrID,
						delay:       gap,
						obsGapStart: prevObsEnd,
						obsGapEnd:   re.obsStart,
						isLaunchGap: isLaunchGap,
						rank:        r,
						stream:      s,
					})
					streamEdgeIndices[rsKey] = append(streamEdgeIndices[rsKey], eIdx)

					// Wire arrival -> barrier sync.
					edges = append(edges, dagEdge{
						from: arrID,
						to:   barrierSyncNode[mIdx],
						rank: r,
					})

					// Collective active transfer node released by barrier sync.
					waitNs := min(barrierLast[mIdx]-re.obsStart, re.obsEnd-re.obsStart)
					if waitNs < 0 {
						waitNs = 0
					}
					baseWaitByRank[r] += waitNs
					activeTransfer := max(int64(0), (re.obsEnd-re.obsStart)-waitNs)
					scaledTransfer, saved := applySpeedup(re.ev.Name, activeTransfer)
					kernelSavedByRank[r] += saved

					collID := len(nodes)
					nodes = append(nodes, dagNode{
						kind:       dagNodeDevice,
						rank:       r,
						stream:     s,
						barrierIdx: mIdx,
						name:       re.ev.Name,
						obsStart:   barrierLast[mIdx],
						obsEnd:     re.obsEnd,
						activeDur:  scaledTransfer,
					})
					edges = append(edges, dagEdge{
						from: barrierSyncNode[mIdx],
						to:   collID,
						rank: r,
					})

					prevNode = collID
					prevObsEnd = re.obsEnd
					continue
				}

				// Normal device event (compute / memcpy / memset / unmatched comm).
				dur := re.obsEnd - re.obsStart
				scaledDur, saved := applySpeedup(re.ev.Name, dur)
				kernelSavedByRank[r] += saved

				devID := len(nodes)
				nodes = append(nodes, dagNode{
					kind:       dagNodeDevice,
					rank:       r,
					stream:     s,
					barrierIdx: -1,
					name:       re.ev.Name,
					obsStart:   re.obsStart,
					obsEnd:     re.obsEnd,
					activeDur:  scaledDur,
				})
				eIdx := len(edges)
				edges = append(edges, dagEdge{
					from:        prevNode,
					to:          devID,
					delay:       gap,
					obsGapStart: prevObsEnd,
					obsGapEnd:   re.obsStart,
					isLaunchGap: isLaunchGap,
					rank:        r,
					stream:      s,
				})
				streamEdgeIndices[rsKey] = append(streamEdgeIndices[rsKey], eIdx)
				prevNode = devID
				prevObsEnd = re.obsEnd
			}
		}
	}

	// 7. Apply RemoveCause to pre-collective gap edges on each rank's collective
	// stream overlapping the exact aligned intervals attributed to the targeted
	// cause(s) so one cause's budget never bleeds into another cause's gap.
	attributedRemovedByRank := make([]int64, len(ranks))
	if causeAll || causeKind != "" {
		for mIdx, m := range matches {
			winStart := barrierFirst[mIdx]
			for r, ev := range m.evs {
				ta := targetedByBR[barrierRankKey{barrier: mIdx, rank: r}]
				budget := ta.budget
				if budget <= 0 {
					continue
				}
				winEnd := int64(ev.Start) + offsets[r]
				s, ok := barrierStream[barrierRankKey{barrier: mIdx, rank: r}]
				if !ok {
					continue
				}
				for _, eIdx := range streamEdgeIndices[rankStreamKey{rank: r, stream: s}] {
					if budget <= 0 {
						break
					}
					e := &edges[eIdx]
					if e.delay <= 0 || e.obsGapEnd <= winStart || e.obsGapStart >= winEnd {
						continue
					}
					var ov int64
					if len(ta.intervals) > 0 {
						ov = overlapSigned(signedInterval{start: max(e.obsGapStart, winStart), end: min(e.obsGapEnd, winEnd)}, ta.intervals)
					} else {
						ov = min(e.obsGapEnd, winEnd) - max(e.obsGapStart, winStart)
					}
					if ov <= 0 {
						continue
					}
					cut := min(ov, min(e.delay, budget))
					e.delay -= cut
					budget -= cut
					attributedRemovedByRank[r] += cut
				}
			}
		}
	}

	// 8. Apply RemoveLaunchGapsNanos to remaining intra-stream launch gaps.
	launchGapsRemovedByRank := make([]int64, len(ranks))
	if scenario.RemoveLaunchGapsNanos > 0 {
		for i := range edges {
			e := &edges[i]
			if e.isLaunchGap && e.delay > scenario.RemoveLaunchGapsNanos {
				launchGapsRemovedByRank[e.rank] += e.delay
				e.delay = 0
			}
		}
	}

	// 9. Topological longest-path replay (Kahn's algorithm).
	adj := make([][]int, len(nodes))
	inDeg := make([]int, len(nodes))
	for eIdx, e := range edges {
		adj[e.from] = append(adj[e.from], eIdx)
		inDeg[e.to]++
	}
	queue := make([]int, 0, len(nodes))
	for i, d := range inDeg {
		if d == 0 {
			queue = append(queue, i)
		}
	}
	order := make([]int, 0, len(nodes))
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		order = append(order, u)
		for _, eIdx := range adj[u] {
			v := edges[eIdx].to
			inDeg[v]--
			if inDeg[v] == 0 {
				queue = append(queue, v)
			}
		}
	}
	if len(order) != len(nodes) {
		return nil, errors.New("whatif: cross-rank collective dependency cycle detected")
	}

	// Forward pass: compute simulated start and end of every node.
	// For barrier sync nodes:
	//   - normal mode: max over all participating rank arrivals (barrier waits for all ranks).
	//   - ZeroStragglerSkew mode: min over all participating rank arrivals (all ranks align to fastest arrival).
	simStart := make([]int64, len(nodes))
	simEnd := make([]int64, len(nodes))
	hasPred := make([]bool, len(nodes))
	simStart[0] = globalMinStart
	simEnd[0] = globalMinStart

	for _, u := range order {
		if u != 0 {
			if !hasPred[u] {
				simStart[u] = nodes[u].obsStart
			}
			simEnd[u] = simStart[u] + nodes[u].activeDur
		}
		for _, eIdx := range adj[u] {
			e := edges[eIdx]
			v := e.to
			cand := simEnd[u] + e.delay
			if !hasPred[v] {
				simStart[v] = cand
				hasPred[v] = true
			} else if nodes[v].kind == dagNodeBarrierSync && scenario.ZeroStragglerSkew {
				if cand < simStart[v] {
					simStart[v] = cand
				}
			} else if cand > simStart[v] {
				simStart[v] = cand
			}
		}
	}

	// 10. Collect simulated spans, waits, and skews.
	rankSimMin := make([]int64, len(ranks))
	rankSimMax := make([]int64, len(ranks))
	rankHasSim := make([]bool, len(ranks))
	var globalSimMin, globalSimMax int64
	haveGlobalSim := false

	for id, n := range nodes {
		if n.kind != dagNodeDevice || n.rank < 0 {
			continue
		}
		r := n.rank
		if !rankHasSim[r] || simStart[id] < rankSimMin[r] {
			rankSimMin[r] = simStart[id]
		}
		if !rankHasSim[r] || simEnd[id] > rankSimMax[r] {
			rankSimMax[r] = simEnd[id]
		}
		rankHasSim[r] = true
		if !haveGlobalSim || simStart[id] < globalSimMin {
			globalSimMin = simStart[id]
		}
		if !haveGlobalSim || simEnd[id] > globalSimMax {
			globalSimMax = simEnd[id]
		}
		haveGlobalSim = true
	}

	optWaitByRank := make([]int64, len(ranks))
	var optSkewTotal int64
	for mIdx := range matches {
		bNode := barrierSyncNode[mIdx]
		bRelease := simStart[bNode]
		if scenario.ZeroStragglerSkew {
			// All ranks aligned to earliest arrival -> 0 skew, 0 wait.
			continue
		}
		first, last := int64(0), int64(0)
		haveArr := false
		for r := range ranks {
			arrID := barrierArrNodes[mIdx][r]
			if arrID < 0 {
				continue
			}
			st := simStart[arrID]
			if !haveArr || st < first {
				first = st
			}
			if !haveArr || st > last {
				last = st
			}
			haveArr = true
			if bRelease > st {
				optWaitByRank[r] += bRelease - st
			}
		}
		if haveArr {
			optSkewTotal += last - first
		}
	}

	// 11. Compute honest [min, max] bounds.
	baseSpan := globalMaxEnd - globalMinStart
	optSpan := globalSimMax - globalSimMin
	if optSpan > baseSpan {
		optSpan = baseSpan
	}
	if optSpan < 1 {
		optSpan = 1
	}

	hasHostOrSkewTransform := causeAll || causeKind != "" || scenario.RemoveLaunchGapsNanos > 0 || scenario.ZeroStragglerSkew
	consFactor := whatIfConservativeHostFactor
	if !hasHostOrSkewTransform && len(speedups) > 0 {
		consFactor = whatIfConservativeKernelFactor
	}

	optSaved := max(int64(0), baseSpan-optSpan)
	consSaved := int64(math.Round(float64(optSaved) * consFactor))
	consSpan := baseSpan - consSaved
	if consSpan < optSpan {
		consSpan = optSpan
	}

	minSpeedup := float64(baseSpan) / float64(consSpan)
	maxSpeedup := float64(baseSpan) / float64(optSpan)

	var baseMeanSkew, optMeanSkew, consMeanSkew int64
	if n := int64(len(matches)); n > 0 {
		baseMeanSkew = baseSkewTotal / n
		optMeanSkew = optSkewTotal / n
		if optMeanSkew > baseMeanSkew {
			optMeanSkew = baseMeanSkew
		}
		skewSaved := max(int64(0), baseMeanSkew-optMeanSkew)
		consMeanSkew = baseMeanSkew - int64(math.Round(float64(skewSaved)*consFactor))
	}

	// Per-rank results with conservative/optimistic bounds.
	rankResults := make([]WhatIfRankResult, len(ranks))
	for r, rk := range ranks {
		bSpan := max(int64(0), rankObsMax[r]-rankObsMin[r])
		oSpan := max(int64(0), rankSimMax[r]-rankSimMin[r])
		if oSpan > bSpan {
			oSpan = bSpan
		}
		rSaved := max(int64(0), bSpan-oSpan)
		cSpan := bSpan - int64(math.Round(float64(rSaved)*consFactor))

		bWait := baseWaitByRank[r]
		oWait := optWaitByRank[r]
		if oWait > bWait {
			oWait = bWait
		}
		wSaved := max(int64(0), bWait-oWait)
		cWait := bWait - int64(math.Round(float64(wSaved)*consFactor))

		rankResults[r] = WhatIfRankResult{
			Name:                   rk.Name,
			BaselineSpanNanos:      bSpan,
			PredictedSpanNanos:     BoundInt64{Min: oSpan, Max: cSpan},
			BaselineWaitNanos:      bWait,
			PredictedWaitNanos:     BoundInt64{Min: oWait, Max: cWait},
			AttributedRemovedNanos: attributedRemovedByRank[r],
			LaunchGapsRemovedNanos: launchGapsRemovedByRank[r],
			KernelSavedNanos:       kernelSavedByRank[r],
		}
	}

	// Cause breakdown sorted by observed lag descending.
	causes := make([]WhatIfCauseImpact, 0, len(causeAggs))
	for k, a := range causeAggs {
		if a.obsNs <= 0 {
			continue
		}
		share := 0.0
		if totalAttrLag > 0 {
			share = float64(a.obsNs) * 100.0 / float64(totalAttrLag)
		}
		causes = append(causes, WhatIfCauseImpact{
			Cause:              k,
			ObservedLagNanos:   a.obsNs,
			TargetedLagNanos:   a.targetNs,
			ShareOfTotalLagPct: share,
			ArrivalCount:       a.arrivals,
		})
	}
	sort.Slice(causes, func(i, j int) bool {
		if causes[i].ObservedLagNanos != causes[j].ObservedLagNanos {
			return causes[i].ObservedLagNanos > causes[j].ObservedLagNanos
		}
		return causes[i].Cause < causes[j].Cause
	})

	// Warnings for missing inputs or unmatched selectors.
	var warnings []string
	if align == AlignCollective {
		warnings = append(warnings, "aligned by collective end timestamps (AlignCollective), which assumes matched collectives complete simultaneously across ranks")
	}
	if (causeAll || causeKind != "") && !anyJournal {
		warnings = append(warnings, "no host journals retained in rank captures; pre-collective cause attribution is unavailable")
	}
	if (causeAll || causeKind != "") && anyJournal && len(causes) == 0 {
		warnings = append(warnings, "no late collective arrivals above 50 us were attributed to host causes")
	}
	for idx, sp := range scenario.SpeedupKernels {
		if !speedupMatched[idx] {
			warnings = append(warnings, fmt.Sprintf("-speedup pattern %q matched no device kernels", sp.Pattern))
		}
	}

	rep := &WhatIfReport{
		Alignment:              align,
		Scenario:               scenario,
		RankCount:              len(ranks),
		NodeCount:              len(nodes),
		EdgeCount:              len(edges),
		BarrierCount:           len(matches),
		UnmatchedCount:         unmatched,
		BaselineSpanNanos:      baseSpan,
		PredictedSpanNanos:     BoundInt64{Min: optSpan, Max: consSpan},
		CriticalPathSavedNanos: BoundInt64{Min: consSaved, Max: optSaved},
		Speedup:                BoundRange{Min: minSpeedup, Max: maxSpeedup},
		ThroughputGainPct:      BoundRange{Min: (minSpeedup - 1) * 100, Max: (maxSpeedup - 1) * 100},
		BoundsMethodology:      whatIfBoundsMethodology,
		BaselineMeanSkewNanos:  baseMeanSkew,
		PredictedMeanSkewNanos: BoundInt64{Min: optMeanSkew, Max: consMeanSkew},
		Causes:                 causes,
		Ranks:                  rankResults,
		Warnings:               warnings,
	}

	// Surface ns/accepted_token alongside ns/step when accepted token counts
	// are present in rank NVTX markers (zero change when absent).
	for _, r := range ranks {
		if r.Capture == nil {
			continue
		}
		journals, jerr := timeline.Journals(r.Capture)
		if jerr != nil || len(journals) == 0 {
			continue
		}
		recs, derr := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
		if derr != nil || len(recs.Ranges) == 0 {
			continue
		}
		var keepFn func(start, end int64) bool
		if r.Keep != nil {
			keep := r.Keep
			keepFn = func(start, end int64) bool {
				if start < 0 || end < start {
					return false
				}
				return keep(uint64(start), uint64(end))
			}
		}
		meta, steps := ExtractSpecMetadataFromRanges(recs.Ranges, keepFn)
		if meta.AcceptedTokens != nil && *meta.AcceptedTokens > 0 {
			acc := *meta.AcceptedTokens
			rep.AcceptedTokens = &acc
			basePerAcc := float64(baseSpan) / float64(acc)
			rep.BaselineNSPerAcceptedToken = &basePerAcc
			rep.PredictedNSPerAcceptedToken = &BoundRange{
				Min: float64(optSpan) / float64(acc),
				Max: float64(consSpan) / float64(acc),
			}
			if steps > 0 {
				rep.Steps = steps
				basePerStep := float64(baseSpan) / float64(steps)
				rep.BaselineNSPerStep = &basePerStep
				rep.PredictedNSPerStep = &BoundRange{
					Min: float64(optSpan) / float64(steps),
					Max: float64(consSpan) / float64(steps),
				}
			}
			break
		}
	}

	return rep, nil
}

func alignedFirstStart(m matchedCollective, offsets []int64) int64 {
	first := int64(m.evs[0].Start) + offsets[0]
	for i := 1; i < len(m.evs); i++ {
		if st := int64(m.evs[i].Start) + offsets[i]; st < first {
			first = st
		}
	}
	return first
}

// Table renders a concise human-readable summary of the counterfactual report.
func (r *WhatIfReport) Table() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Cross-rank DAG counterfactual (%d ranks, %d barriers, %d nodes, %d edges, align=%s)\n",
		r.RankCount, r.BarrierCount, r.NodeCount, r.EdgeCount, r.Alignment)
	fmt.Fprintf(&sb, "Scenario: %s\n\n", r.Scenario.describe())

	fmt.Fprintf(&sb, "Baseline span:    %.3f ms\n", float64(r.BaselineSpanNanos)/1e6)
	fmt.Fprintf(&sb, "Predicted span:   [%.3f, %.3f] ms  (saved [%.3f, %.3f] ms)\n",
		float64(r.PredictedSpanNanos.Min)/1e6, float64(r.PredictedSpanNanos.Max)/1e6,
		float64(r.CriticalPathSavedNanos.Min)/1e6, float64(r.CriticalPathSavedNanos.Max)/1e6)
	if r.BaselineNSPerStep != nil && r.PredictedNSPerStep != nil {
		fmt.Fprintf(&sb, "ns/step:          %.1f -> [%.1f, %.1f] ns (%d steps)\n",
			*r.BaselineNSPerStep, r.PredictedNSPerStep.Min, r.PredictedNSPerStep.Max, r.Steps)
	}
	if r.BaselineNSPerAcceptedToken != nil && r.PredictedNSPerAcceptedToken != nil && r.AcceptedTokens != nil {
		fmt.Fprintf(&sb, "ns/accepted_tok:  %.1f -> [%.1f, %.1f] ns (%d accepted tokens)\n",
			*r.BaselineNSPerAcceptedToken, r.PredictedNSPerAcceptedToken.Min, r.PredictedNSPerAcceptedToken.Max, *r.AcceptedTokens)
	}
	fmt.Fprintf(&sb, "Speedup:          [%.2fx, %.2fx]\n", r.Speedup.Min, r.Speedup.Max)
	fmt.Fprintf(&sb, "Throughput gain:  [%+.1f%%, %+.1f%%]\n", r.ThroughputGainPct.Min, r.ThroughputGainPct.Max)
	if r.BarrierCount > 0 {
		fmt.Fprintf(&sb, "Mean arrival skew: %.1f us -> [%.1f, %.1f] us\n",
			float64(r.BaselineMeanSkewNanos)/1e3,
			float64(r.PredictedMeanSkewNanos.Min)/1e3,
			float64(r.PredictedMeanSkewNanos.Max)/1e3)
	}

	if len(r.Causes) > 0 {
		sb.WriteString("\nHost straggler causes (pre-collective edges):\n")
		sb.WriteString("  CAUSE                    OBSERVED MS  TARGETED MS   SHARE  ARRIVALS\n")
		for _, c := range r.Causes {
			fmt.Fprintf(&sb, "  %-24s %11.3f  %11.3f  %5.1f%%  %8d\n",
				c.Cause,
				float64(c.ObservedLagNanos)/1e6,
				float64(c.TargetedLagNanos)/1e6,
				c.ShareOfTotalLagPct,
				c.ArrivalCount)
		}
	}

	if len(r.Ranks) > 0 {
		sb.WriteString("\nPer-rank impact:\n")
		sb.WriteString("  RANK          BASE SPAN MS  PRED SPAN [MIN, MAX] MS  BASE WAIT MS  PRED WAIT [MIN, MAX] MS  REMOVED MS\n")
		for _, rk := range r.Ranks {
			removed := rk.AttributedRemovedNanos + rk.LaunchGapsRemovedNanos + rk.KernelSavedNanos
			fmt.Fprintf(&sb, "  %-12s  %12.3f  [%8.3f, %8.3f]     %12.3f  [%8.3f, %8.3f]        %10.3f\n",
				rk.Name,
				float64(rk.BaselineSpanNanos)/1e6,
				float64(rk.PredictedSpanNanos.Min)/1e6,
				float64(rk.PredictedSpanNanos.Max)/1e6,
				float64(rk.BaselineWaitNanos)/1e6,
				float64(rk.PredictedWaitNanos.Min)/1e6,
				float64(rk.PredictedWaitNanos.Max)/1e6,
				float64(removed)/1e6)
		}
	}

	sb.WriteString("\nBounds note: " + r.BoundsMethodology + "\n")
	for _, w := range r.Warnings {
		sb.WriteString("Warning: " + w + "\n")
	}
	return sb.String()
}

func (s WhatIfScenario) describe() string {
	var parts []string
	if s.RemoveCause != "" {
		if s.CauseRank != "" {
			parts = append(parts, fmt.Sprintf("remove-cause=%s (rank=%s)", s.RemoveCause, s.CauseRank))
		} else {
			parts = append(parts, fmt.Sprintf("remove-cause=%s", s.RemoveCause))
		}
	}
	if s.RemoveLaunchGapsNanos > 0 {
		parts = append(parts, fmt.Sprintf("remove-launch-gaps>%.1fus", float64(s.RemoveLaunchGapsNanos)/1e3))
	}
	for _, ks := range s.SpeedupKernels {
		parts = append(parts, fmt.Sprintf("speedup(%s=%.1f%%)", ks.Pattern, ks.Percent))
	}
	if s.ZeroStragglerSkew {
		parts = append(parts, "zero-skew")
	}
	if len(parts) == 0 {
		return "baseline (no transformations)"
	}
	return strings.Join(parts, ", ")
}
