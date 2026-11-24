package advise

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// hostStragglerMinLagNanos is the minimum arrival lag behind the earliest
	// peer at a matched collective required to attribute a late arrival.
	hostStragglerMinLagNanos = 50_000

	// hostStragglerMinEagerLaunches is the minimum number of clustered eager
	// (non-graph) kernel launch API calls in a pre-collective window to treat
	// the cluster span as an eager launch burst.
	hostStragglerMinEagerLaunches = 5

	// hostStragglerEagerGapMaxNanos is the maximum host gap between adjacent
	// eager kernel launches belonging to the same launch burst.
	hostStragglerEagerGapMaxNanos = 200_000

	// hostStragglerMinCauseSharePct is the minimum share of a late arrival's
	// host-attributed lag a cause must account for to increment its arrival
	// count (unless it is the arrival's largest cause).
	hostStragglerMinCauseSharePct = 10.0
)

// HostStragglerCauseKind classifies the host-side activity that explains a
// rank's pre-collective lag before a matched collective barrier.
type HostStragglerCauseKind string

const (
	HostStragglerSyncAPI         HostStragglerCauseKind = "sync-api"
	HostStragglerEagerLaunch     HostStragglerCauseKind = "eager-launch"
	HostStragglerPythonGC        HostStragglerCauseKind = "python-gc"
	HostStragglerIPCWait         HostStragglerCauseKind = "ipc-wait"
	HostStragglerPythonScheduler HostStragglerCauseKind = "python-scheduler"
	HostStragglerNVTX            HostStragglerCauseKind = "nvtx-range"
	HostStragglerOSSchedWait     HostStragglerCauseKind = "os-sched-wait"
	HostStragglerUnattributed    HostStragglerCauseKind = "unattributed-host-stall"
)

// HostStragglerCause aggregates one host-side cause across all late
// collective arrivals on all ranks.
type HostStragglerCause struct {
	Kind               HostStragglerCauseKind `json:"kind"`
	AttributedLagNanos int64                  `json:"attributed_lag_nanos"`
	SharePct           float64                `json:"share_pct"`
	ArrivalCount       int                    `json:"arrival_count"`
	TopNames           []string               `json:"top_names,omitempty"`
}

// HostStragglerRankCount records how many late collective arrivals one rank
// contributed to the cross-rank aggregation.
type HostStragglerRankCount struct {
	Name              string `json:"name"`
	LateArrivals      int    `json:"late_arrivals"`
	TotalLagNanos     int64  `json:"total_lag_nanos"`
	RunqueueWaitNanos int64  `json:"runqueue_wait_nanos,omitempty"`
}

// HostStragglerSummary summarizes host-side causes of late collective
// arrivals aggregated across all ranks.
type HostStragglerSummary struct {
	LateArrivals  int                      `json:"late_arrivals"`
	TotalLagNanos int64                    `json:"total_lag_nanos"`
	MinLagNanos   int64                    `json:"min_lag_nanos"`
	ByRank        []HostStragglerRankCount `json:"by_rank"`
	Causes        []HostStragglerCause     `json:"causes"`
}

type hostTaggedSpan struct {
	domain     string
	name       string
	thread     uint32
	start, end int64
}

type rankHostActivity struct {
	hasJournal     bool
	syncAPIs       []hostTaggedSpan
	syncFallback   []signedInterval // CUPTI activity sync spans
	eagerLaunch    []hostTaggedSpan
	nvtxRanges     []hostTaggedSpan
	gpuCompute     []signedInterval // merged non-collective GPU work
	runqueueWaitNs int64
}

// classifyNVTXCause maps an NVTX range name to a finer host straggler cause:
// python-gc, ipc-wait, python-scheduler, sync-api (for python:cuda.synchronize),
// or generic nvtx-range.
func classifyNVTXCause(name string) HostStragglerCauseKind {
	lower := strings.ToLower(strings.TrimSpace(name))
	if lower == "" {
		return HostStragglerNVTX
	}
	if lower == "python:cuda.synchronize" {
		return HostStragglerSyncAPI
	}
	if strings.HasPrefix(lower, "python:gc.") || lower == "python:gc" ||
		lower == "python_gc" || strings.HasPrefix(lower, "python_gc.") || strings.HasPrefix(lower, "python_gc:") {
		return HostStragglerPythonGC
	}
	if strings.Contains(lower, "zmq") || strings.Contains(lower, "ipc") ||
		strings.Contains(lower, "recv") || strings.Contains(lower, "poll") {
		return HostStragglerIPCWait
	}
	if strings.HasPrefix(lower, "sglang:") || strings.HasPrefix(lower, "scheduler") {
		return HostStragglerPythonScheduler
	}
	return HostStragglerNVTX
}

// loadRankRunqueueWaitNanos extracts Linux /proc/<pid>/schedstat runqueue wait
// nanoseconds for the rank's process generation from capture-status.json, when
// recorded.
func loadRankRunqueueWaitNanos(cap *obsprofcore.Capture, journals []timeline.Journal) int64 {
	if cap == nil {
		return 0
	}
	raw, ok := cap.Files["capture-status.json"]
	if !ok || len(raw) == 0 {
		return 0
	}
	type schedstatMeta struct {
		CPUNs          uint64 `json:"cpu_ns"`
		RunqueueWaitNs uint64 `json:"runqueue_wait_ns"`
		Timeslices     uint64 `json:"timeslices"`
	}
	type genMeta struct {
		Process    uint64         `json:"process"`
		Generation uint64         `json:"generation"`
		Schedstat  *schedstatMeta `json:"schedstat"`
	}
	type statusBody struct {
		Schedstat           *schedstatMeta `json:"schedstat"`
		ProcessCompleteness *struct {
			Generations []genMeta `json:"generations"`
		} `json:"process_completeness"`
	}
	var envelope struct {
		statusBody
		Status *statusBody `json:"status"`
	}
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return 0
	}
	body := &envelope.statusBody
	if envelope.Status != nil && (envelope.Status.ProcessCompleteness != nil || envelope.Status.Schedstat != nil) {
		body = envelope.Status
	}
	if body.ProcessCompleteness != nil && len(body.ProcessCompleteness.Generations) > 0 {
		gens := body.ProcessCompleteness.Generations
		for _, j := range journals {
			if j.Process == 0 {
				continue
			}
			for _, g := range gens {
				if g.Process == j.Process && (j.Generation == 0 || g.Generation == j.Generation) && g.Schedstat != nil {
					return int64(g.Schedstat.RunqueueWaitNs)
				}
			}
		}
		// Fallback for single-process captures whose journal does not carry a
		// non-zero process ID: accept when exactly one generation has schedstat.
		var matched *schedstatMeta
		var count int
		for _, g := range gens {
			if g.Schedstat != nil {
				matched = g.Schedstat
				count++
			}
		}
		if count == 1 && matched != nil {
			return int64(matched.RunqueueWaitNs)
		}
	}
	if body.Schedstat != nil {
		return int64(body.Schedstat.RunqueueWaitNs)
	}
	return 0
}

func isBlockingSyncAPI(name string) bool {
	if name == "" || strings.Contains(name, ":") {
		return false
	}
	if strings.Contains(name, "Synchronize") {
		return true
	}
	if strings.Contains(name, "GraphInstantiate") {
		return true
	}
	if strings.Contains(name, "Graph") {
		return false
	}
	async := strings.Contains(name, "Async")
	if strings.Contains(name, "Memcpy") && !async && !strings.Contains(name, "DtoD") {
		return true
	}
	if (strings.Contains(name, "MemAlloc") || strings.Contains(name, "Malloc") ||
		strings.Contains(name, "HostAlloc") || strings.Contains(name, "MemFree") ||
		strings.HasPrefix(name, "cudaFree")) && !async && !strings.Contains(name, "Pool") {
		return true
	}
	return false
}

func isEagerLaunchAPI(name string) bool {
	if name == "" || strings.Contains(name, ":") {
		return false
	}
	if strings.Contains(name, "Graph") {
		return false
	}
	return strings.Contains(name, "Launch")
}

// dedupTaggedSpans drops driver API calls enclosed by a runtime API call on
// the same host thread so runtime+driver wrappers are not counted twice.
func dedupTaggedSpans(spans []hostTaggedSpan) []hostTaggedSpan {
	if len(spans) <= 1 {
		return spans
	}
	runtimeByThread := make(map[uint32][]int)
	for i, s := range spans {
		if s.domain == "runtime" {
			runtimeByThread[s.thread] = append(runtimeByThread[s.thread], i)
		}
	}
	if len(runtimeByThread) == 0 {
		return spans
	}
	for _, idx := range runtimeByThread {
		sort.Slice(idx, func(a, b int) bool { return spans[idx[a]].start < spans[idx[b]].start })
	}
	out := make([]hostTaggedSpan, 0, len(spans))
	for _, s := range spans {
		if s.domain == "driver" {
			idx := runtimeByThread[s.thread]
			n := sort.Search(len(idx), func(a int) bool { return spans[idx[a]].start > s.start })
			if n > 0 && spans[idx[n-1]].end >= s.end {
				continue
			}
		}
		out = append(out, s)
	}
	return out
}

func loadRankHostActivity(r Rank, streams map[uint32][]timeline.Event) rankHostActivity {
	var act rankHostActivity
	var gpuRaw []signedInterval
	for _, evs := range streams {
		for _, ev := range evs {
			if ev.End <= ev.Start || commKind(ev) != "" {
				continue
			}
			if deviceWorkSubtype(ev.Subtype, true) {
				gpuRaw = append(gpuRaw, signedInterval{start: int64(ev.Start), end: int64(ev.End)})
			}
		}
	}
	act.gpuCompute = unionSigned(gpuRaw)

	if r.Capture == nil {
		return act
	}
	journals, err := timeline.Journals(r.Capture)
	if err != nil {
		return act
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		return act
	}
	act.hasJournal = true

	keep := func(start, end int64) bool {
		if start <= 0 || end < start {
			return false
		}
		if r.Keep != nil {
			return r.Keep(uint64(start), uint64(end))
		}
		return true
	}

	for _, c := range records.Calls {
		if !keep(c.Start, c.End) || c.CallbackID == 0 {
			continue
		}
		name := c.Name()
		sp := hostTaggedSpan{
			domain: c.Domain,
			name:   name,
			thread: c.Thread,
			start:  c.Start,
			end:    c.End,
		}
		switch {
		case isBlockingSyncAPI(name):
			act.syncAPIs = append(act.syncAPIs, sp)
		case isEagerLaunchAPI(name):
			act.eagerLaunch = append(act.eagerLaunch, sp)
		}
	}
	act.syncAPIs = dedupTaggedSpans(act.syncAPIs)
	act.eagerLaunch = dedupTaggedSpans(act.eagerLaunch)

	sort.Slice(act.syncAPIs, func(i, j int) bool {
		if act.syncAPIs[i].start != act.syncAPIs[j].start {
			return act.syncAPIs[i].start < act.syncAPIs[j].start
		}
		return act.syncAPIs[i].end < act.syncAPIs[j].end
	})
	sort.Slice(act.eagerLaunch, func(i, j int) bool {
		if act.eagerLaunch[i].start != act.eagerLaunch[j].start {
			return act.eagerLaunch[i].start < act.eagerLaunch[j].start
		}
		return act.eagerLaunch[i].end < act.eagerLaunch[j].end
	})

	for _, sy := range records.Syncs {
		if sy.End > sy.Start && keep(sy.Start, sy.End) {
			act.syncFallback = append(act.syncFallback, signedInterval{start: sy.Start, end: sy.End})
		}
	}
	act.syncFallback = unionSigned(act.syncFallback)

	for _, rg := range records.Ranges {
		if rg.End > rg.Start && rg.Name != "" && keep(rg.Start, rg.End) {
			act.nvtxRanges = append(act.nvtxRanges, hostTaggedSpan{
				name:   rg.Name,
				thread: rg.Thread,
				start:  rg.Start,
				end:    rg.End,
			})
		}
	}
	sort.Slice(act.nvtxRanges, func(i, j int) bool {
		if act.nvtxRanges[i].start != act.nvtxRanges[j].start {
			return act.nvtxRanges[i].start < act.nvtxRanges[j].start
		}
		return act.nvtxRanges[i].end < act.nvtxRanges[j].end
	})

	act.runqueueWaitNs = loadRankRunqueueWaitNanos(r.Capture, records.Journals)

	return act
}

// clipSigned returns the subset of intervals (which need not be sorted)
// clipped to [lo, hi], merged into a sorted disjoint union.
func clipSigned(ivs []signedInterval, lo, hi int64) []signedInterval {
	if hi <= lo || len(ivs) == 0 {
		return nil
	}
	var clipped []signedInterval
	for _, iv := range ivs {
		a := max(iv.start, lo)
		b := min(iv.end, hi)
		if b > a {
			clipped = append(clipped, signedInterval{start: a, end: b})
		}
	}
	return unionSigned(clipped)
}

// subtractSigned returns base \ cut, where both inputs are sorted disjoint
// intervals.
func subtractSigned(base, cut []signedInterval) []signedInterval {
	if len(base) == 0 || len(cut) == 0 {
		return append([]signedInterval(nil), base...)
	}
	var out []signedInterval
	ci := 0
	for _, b := range base {
		cur := b.start
		for ci < len(cut) && cut[ci].end <= b.start {
			ci++
		}
		for j := ci; j < len(cut) && cut[j].start < b.end; j++ {
			if cut[j].start > cur {
				out = append(out, signedInterval{start: cur, end: cut[j].start})
			}
			if cut[j].end > cur {
				cur = cut[j].end
			}
			if cur >= b.end {
				break
			}
		}
		if cur < b.end {
			out = append(out, signedInterval{start: cur, end: b.end})
		}
	}
	return out
}

func sumSigned(ivs []signedInterval) int64 {
	var total int64
	for _, iv := range ivs {
		if iv.end > iv.start {
			total += iv.end - iv.start
		}
	}
	return total
}

func overlapIntervals(a, b []signedInterval) int64 {
	var total int64
	for _, x := range a {
		total += overlapSigned(x, b)
	}
	return total
}

// eagerLaunchIntervals returns the intervals within [winStart, winEnd]
// attributed to eager (non-graph) kernel launches, plus per-API-name weights.
// Clustered bursts of at least hostStragglerMinEagerLaunches launches within
// hostStragglerEagerGapMaxNanos of each other claim their full burst span.
func eagerLaunchIntervals(launches []hostTaggedSpan, winStart, winEnd int64) ([]signedInterval, map[string]int64) {
	if len(launches) == 0 || winEnd <= winStart {
		return nil, nil
	}
	// Collect launches overlapping [winStart, winEnd].
	var inWin []hostTaggedSpan
	for _, l := range launches {
		if l.start >= winEnd {
			break
		}
		if l.end > winStart {
			inWin = append(inWin, l)
		}
	}
	if len(inWin) == 0 {
		return nil, nil
	}

	var raw []signedInterval
	names := make(map[string]int64)

	// Group into clusters separated by <= hostStragglerEagerGapMaxNanos.
	clusterStart := 0
	flush := func(loIdx, hiIdx int) {
		count := hiIdx - loIdx
		if count >= hostStragglerMinEagerLaunches {
			a := max(winStart, inWin[loIdx].start)
			b := min(winEnd, inWin[hiIdx-1].end)
			if b > a {
				raw = append(raw, signedInterval{start: a, end: b})
				per := (b - a) / int64(count)
				if per == 0 {
					per = 1
				}
				for k := loIdx; k < hiIdx; k++ {
					names[inWin[k].name] += per
				}
			}
			return
		}
		for k := loIdx; k < hiIdx; k++ {
			a := max(winStart, inWin[k].start)
			b := min(winEnd, inWin[k].end)
			if b > a {
				raw = append(raw, signedInterval{start: a, end: b})
				names[inWin[k].name] += b - a
			}
		}
	}

	for i := 1; i < len(inWin); i++ {
		if inWin[i].start-inWin[i-1].end > hostStragglerEagerGapMaxNanos {
			flush(clusterStart, i)
			clusterStart = i
		}
	}
	flush(clusterStart, len(inWin))
	return unionSigned(raw), names
}

type arrivalAttribution struct {
	lagNanos         int64
	byCause          map[HostStragglerCauseKind]int64
	byCauseIntervals map[HostStragglerCauseKind][]signedInterval
	nameNanos        map[HostStragglerCauseKind]map[string]int64
}

func intersectSigned(a, b []signedInterval) []signedInterval {
	if len(a) == 0 || len(b) == 0 {
		return nil
	}
	var out []signedInterval
	for _, x := range a {
		for _, y := range b {
			lo := max(x.start, y.start)
			hi := min(x.end, y.end)
			if hi > lo {
				out = append(out, signedInterval{start: lo, end: hi})
			}
		}
	}
	return unionSigned(out)
}

func attributeLateArrival(act rankHostActivity, winStart, winEnd int64, runqueueBudget *int64) (arrivalAttribution, bool) {
	if !act.hasJournal || winEnd <= winStart {
		return arrivalAttribution{}, false
	}
	attr := arrivalAttribution{
		lagNanos:         winEnd - winStart,
		byCause:          make(map[HostStragglerCauseKind]int64),
		byCauseIntervals: make(map[HostStragglerCauseKind][]signedInterval),
		nameNanos:        make(map[HostStragglerCauseKind]map[string]int64),
	}
	addName := func(kind HostStragglerCauseKind, name string, ns int64) {
		if name == "" || ns <= 0 {
			return
		}
		m := attr.nameNanos[kind]
		if m == nil {
			m = make(map[string]int64)
			attr.nameNanos[kind] = m
		}
		m[name] += ns
	}

	remaining := []signedInterval{{start: winStart, end: winEnd}}

	// 1. Blocking / synchronous CUDA API calls (plus CUPTI sync activity fallback).
	var syncRaw []signedInterval
	for _, s := range act.syncAPIs {
		if s.start >= winEnd {
			break
		}
		a := max(s.start, winStart)
		b := min(s.end, winEnd)
		if b > a {
			syncRaw = append(syncRaw, signedInterval{start: a, end: b})
			addName(HostStragglerSyncAPI, s.name, b-a)
		}
	}
	syncUnion := unionSigned(syncRaw)
	if len(act.syncFallback) > 0 {
		fb := clipSigned(act.syncFallback, winStart, winEnd)
		extra := subtractSigned(fb, syncUnion)
		if extraNs := sumSigned(extra); extraNs > 0 {
			syncUnion = unionSigned(append(syncUnion, extra...))
			addName(HostStragglerSyncAPI, "cupti-sync", extraNs)
		}
	}
	if syncNs := overlapIntervals(remaining, syncUnion); syncNs > 0 {
		attr.byCause[HostStragglerSyncAPI] = syncNs
		attr.byCauseIntervals[HostStragglerSyncAPI] = append(attr.byCauseIntervals[HostStragglerSyncAPI], intersectSigned(remaining, syncUnion)...)
		remaining = subtractSigned(remaining, syncUnion)
	}

	// 2. Eager CUDA launch bursts (non-graph launches).
	if len(remaining) > 0 {
		eagerUnion, eagerNames := eagerLaunchIntervals(act.eagerLaunch, winStart, winEnd)
		if eagerNs := overlapIntervals(remaining, eagerUnion); eagerNs > 0 {
			attr.byCause[HostStragglerEagerLaunch] = eagerNs
			attr.byCauseIntervals[HostStragglerEagerLaunch] = append(attr.byCauseIntervals[HostStragglerEagerLaunch], intersectSigned(remaining, eagerUnion)...)
			for name, ns := range eagerNames {
				addName(HostStragglerEagerLaunch, name, ns)
			}
			remaining = subtractSigned(remaining, eagerUnion)
		}
	}

	// 3. Overlapping NVTX ranges (exclusive of nested narrower ranges),
	// classified into python-gc, ipc-wait, python-scheduler, sync-api, or
	// generic nvtx-range.
	if len(remaining) > 0 && len(act.nvtxRanges) > 0 {
		var inWin []hostTaggedSpan
		for _, rg := range act.nvtxRanges {
			if rg.start >= winEnd {
				break
			}
			if rg.end > winStart {
				inWin = append(inWin, rg)
			}
		}
		if len(inWin) > 0 {
			// Process narrowest ranges first so inner NVTX spans (e.g. python:gc,
			// ipc recv) claim their time before outer enclosing ranges.
			sort.SliceStable(inWin, func(i, j int) bool {
				di := inWin[i].end - inWin[i].start
				dj := inWin[j].end - inWin[j].start
				if di != dj {
					return di < dj
				}
				return inWin[i].start < inWin[j].start
			})
			for _, rg := range inWin {
				if len(remaining) == 0 {
					break
				}
				iv := []signedInterval{{start: max(rg.start, winStart), end: min(rg.end, winEnd)}}
				ov := overlapIntervals(remaining, iv)
				if ov > 0 {
					kind := classifyNVTXCause(rg.name)
					attr.byCause[kind] += ov
					attr.byCauseIntervals[kind] = append(attr.byCauseIntervals[kind], intersectSigned(remaining, iv)...)
					addName(kind, rg.name, ov)
					remaining = subtractSigned(remaining, iv)
				}
			}
		}
	}

	// 4. OS scheduler runqueue wait (from /proc/<pid>/schedstat) and remaining
	// unattributed host/CPU stall: pre-collective gap not covered by sync APIs,
	// eager launch bursts, NVTX ranges, or GPU compute.
	if len(remaining) > 0 {
		gpuInWin := clipSigned(act.gpuCompute, winStart, winEnd)
		unattr := subtractSigned(remaining, gpuInWin)
		if unattrNs := sumSigned(unattr); unattrNs > 0 {
			if runqueueBudget != nil && *runqueueBudget > 0 {
				osWaitNs := min(unattrNs, *runqueueBudget)
				*runqueueBudget -= osWaitNs
				attr.byCause[HostStragglerOSSchedWait] += osWaitNs
				attr.byCauseIntervals[HostStragglerOSSchedWait] = append(attr.byCauseIntervals[HostStragglerOSSchedWait], unattr...)
				addName(HostStragglerOSSchedWait, "runqueue-wait", osWaitNs)
				unattrNs -= osWaitNs
			}
			if unattrNs > 0 {
				attr.byCause[HostStragglerUnattributed] += unattrNs
				attr.byCauseIntervals[HostStragglerUnattributed] = append(attr.byCauseIntervals[HostStragglerUnattributed], unattr...)
			}
		}
	}

	var hostTotal int64
	for _, ns := range attr.byCause {
		hostTotal += ns
	}
	if hostTotal <= 0 {
		return arrivalAttribution{}, false
	}
	return attr, true
}

// analyzeHostStragglers attributes late collective arrivals across all ranks
// to host-side causes (blocking sync APIs, eager launch bursts, NVTX ranges,
// or unattributed host stalls) and returns a cross-rank summary and finding.
func analyzeHostStragglers(
	ranks []Rank,
	allStreams []map[uint32][]timeline.Event,
	matches []matchedCollective,
	offsets []int64,
	align Alignment,
) (*HostStragglerSummary, *Item) {
	if len(ranks) < 2 || len(matches) == 0 {
		return nil, nil
	}
	acts := make([]rankHostActivity, len(ranks))
	anyJournal := false
	for i, r := range ranks {
		acts[i] = loadRankHostActivity(r, allStreams[i])
		if acts[i].hasJournal {
			anyJournal = true
		}
	}
	if !anyJournal {
		return nil, nil
	}

	byRank := make([]HostStragglerRankCount, len(ranks))
	runqueueBudgets := make([]int64, len(ranks))
	for i, r := range ranks {
		byRank[i].Name = r.Name
		byRank[i].RunqueueWaitNanos = acts[i].runqueueWaitNs
		runqueueBudgets[i] = acts[i].runqueueWaitNs
	}

	type causeAgg struct {
		lagNanos     int64
		arrivalCount int
		names        map[string]int64
	}
	aggs := make(map[HostStragglerCauseKind]*causeAgg)
	getAgg := func(k HostStragglerCauseKind) *causeAgg {
		a := aggs[k]
		if a == nil {
			a = &causeAgg{names: make(map[string]int64)}
			aggs[k] = a
		}
		return a
	}

	var totalArrivals int
	var totalAttributed int64

	for _, m := range matches {
		firstAligned := int64(m.evs[0].Start) + offsets[0]
		for i := 1; i < len(m.evs); i++ {
			if st := int64(m.evs[i].Start) + offsets[i]; st < firstAligned {
				firstAligned = st
			}
		}
		for i, ev := range m.evs {
			collStart := int64(ev.Start)
			peerArrivalRaw := firstAligned - offsets[i]
			lag := collStart - peerArrivalRaw
			if lag < hostStragglerMinLagNanos {
				continue
			}
			attr, ok := attributeLateArrival(acts[i], peerArrivalRaw, collStart, &runqueueBudgets[i])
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

			totalArrivals++
			totalAttributed += arrivalHostNs
			byRank[i].LateArrivals++
			byRank[i].TotalLagNanos += arrivalHostNs

			for k, ns := range attr.byCause {
				a := getAgg(k)
				a.lagNanos += ns
				sharePct := float64(ns) * 100.0 / float64(arrivalHostNs)
				if k == domKind || sharePct >= hostStragglerMinCauseSharePct {
					a.arrivalCount++
				}
				for name, nns := range attr.nameNanos[k] {
					a.names[name] += nns
				}
			}
		}
	}

	if totalArrivals == 0 || totalAttributed <= 0 {
		return nil, nil
	}

	causes := make([]HostStragglerCause, 0, len(aggs))
	for k, a := range aggs {
		if a.lagNanos <= 0 {
			continue
		}
		causes = append(causes, HostStragglerCause{
			Kind:               k,
			AttributedLagNanos: a.lagNanos,
			SharePct:           float64(a.lagNanos) * 100.0 / float64(totalAttributed),
			ArrivalCount:       a.arrivalCount,
			TopNames:           topAttributedNames(a.names, 3),
		})
	}
	sort.Slice(causes, func(i, j int) bool {
		if causes[i].AttributedLagNanos != causes[j].AttributedLagNanos {
			return causes[i].AttributedLagNanos > causes[j].AttributedLagNanos
		}
		return causes[i].Kind < causes[j].Kind
	})

	summary := &HostStragglerSummary{
		LateArrivals:  totalArrivals,
		TotalLagNanos: totalAttributed,
		MinLagNanos:   hostStragglerMinLagNanos,
		ByRank:        byRank,
		Causes:        causes,
	}

	item := buildHostStragglerItem(summary, align)
	return summary, &item
}

func topAttributedNames(m map[string]int64, limit int) []string {
	if len(m) == 0 || limit <= 0 {
		return nil
	}
	type pair struct {
		name string
		ns   int64
	}
	ps := make([]pair, 0, len(m))
	for k, v := range m {
		ps = append(ps, pair{k, v})
	}
	sort.Slice(ps, func(i, j int) bool {
		if ps[i].ns != ps[j].ns {
			return ps[i].ns > ps[j].ns
		}
		return ps[i].name < ps[j].name
	})
	if len(ps) > limit {
		ps = ps[:limit]
	}
	out := make([]string, len(ps))
	for i, p := range ps {
		out[i] = p.name
	}
	return out
}

func buildHostStragglerItem(s *HostStragglerSummary, align Alignment) Item {
	evidence := EvidenceObserved
	if align == AlignCollective {
		evidence = EvidenceSuspected
	}
	ranksWithLate := 0
	var rankParts []string
	for _, r := range s.ByRank {
		if r.LateArrivals > 0 {
			ranksWithLate++
		}
		rankParts = append(rankParts, fmt.Sprintf("%s=%d", r.Name, r.LateArrivals))
	}

	var causeParts []string
	for _, c := range s.Causes {
		part := fmt.Sprintf("%s %.3f ms (%.1f%%, %d arrivals", c.Kind, float64(c.AttributedLagNanos)/1e6, c.SharePct, c.ArrivalCount)
		if len(c.TopNames) > 0 {
			part += "; " + strings.Join(c.TopNames, ", ")
		}
		part += ")"
		causeParts = append(causeParts, part)
	}

	top := s.Causes[0]
	finding := fmt.Sprintf(
		"Host-side straggler attribution across %d late collective arrivals on %d/%d ranks (%.3f ms total attributed lag, threshold >= %.0f us; per-rank late arrivals: %s). Top causes: %s.",
		s.LateArrivals, ranksWithLate, len(s.ByRank),
		float64(s.TotalLagNanos)/1e6, float64(s.MinLagNanos)/1e3,
		strings.Join(rankParts, ", "),
		strings.Join(causeParts, "; "),
	)

	var rec, next string
	switch top.Kind {
	case HostStragglerSyncAPI:
		rec = "Eliminate or make asynchronous the blocking CUDA API calls (" + strings.Join(top.TopNames, ", ") + ") preceding collective barriers: replace synchronous copies/allocations with stream-ordered async variants and remove host-device synchronization from the step loop."
		next = "re-capture all ranks after removing the blocking calls and compare late-arrival lag and sync-api share"
	case HostStragglerEagerLaunch:
		rec = "Reduce eager per-kernel host launch bursts before collectives by capturing steady-state steps into CUDA Graphs or fusing small kernels so host dispatch jitter does not delay barrier entry."
		next = "re-capture all ranks with CUDA Graphs enabled (--graph-trace=node) and compare late-arrival lag"
	case HostStragglerPythonGC:
		rec = "Disable cyclic Python garbage collection in the steady-state serving loop (gc.freeze() after model load and gc.disable() during decode, collecting only between requests) to eliminate stop-the-world GC pauses (" + strings.Join(top.TopNames, ", ") + ") before collectives."
		next = "re-capture all ranks with gc.disable() in the hot loop and confirm python-gc attributed lag drops to zero"
	case HostStragglerIPCWait:
		rec = "Reduce host IPC wait (" + strings.Join(top.TopNames, ", ") + ") before collective entry: minimize ZMQ/pickle payload size, avoid synchronous recv/poll stalls on the TP worker critical path, or overlap request dispatch with GPU execution."
		next = "re-capture all ranks after reducing IPC serialization/wait and compare ipc-wait share and late-arrival lag"
	case HostStragglerPythonScheduler:
		rec = "Reduce Python scheduler dispatch overhead (" + strings.Join(top.TopNames, ", ") + ") preceding collective barriers by enabling overlap scheduling, reducing per-step Python batch-prep work, or capturing steady-state steps into CUDA Graphs."
		next = "profile the named scheduler ranges with py-spy and re-capture all ranks after reducing per-step scheduler time"
	case HostStragglerOSSchedWait:
		rec = "Eliminate Linux OS runqueue wait on late ranks: pin each TP worker process to dedicated isolated CPU cores (taskset/numactl/cpuset) and remove competing host background processes causing preemption before collectives."
		next = "re-capture all ranks with CPU core pinning and compare per-rank schedstat runqueue_wait_ns and os-sched-wait lag"
	case HostStragglerNVTX:
		rec = "Inspect host-side work inside the NVTX ranges overlapping pre-collective gaps (" + strings.Join(top.TopNames, ", ") + ") — such as scheduler dispatch, Python GC, or IPC — and move variable host work off the critical path before collectives."
		next = "profile the named NVTX ranges with a host CPU profiler (perf or py-spy) alongside cudaprof across all ranks"
	default:
		rec = "Pre-collective gaps on late ranks are not covered by CUDA API calls or NVTX ranges, indicating host CPU stalls (Python/GIL contention, GC, IPC, or OS preemption); pin worker threads, disable periodic GC in the hot loop, and inspect host scheduling across all ranks."
		next = "capture a host CPU profile (perf / py-spy) and add NVTX ranges around host scheduler/IPC work on all ranks alongside cudaprof"
	}

	return Item{
		Rule:                     "host-straggler-cause",
		Severity:                 SeverityCost,
		Category:                 CategoryDispatch,
		EvidenceLevel:            evidence,
		HostTimeNanos:            s.TotalLagNanos,
		magnitude:                fmt.Sprintf("%.3f ms across %d late arrivals (%s %.1f%%)", float64(s.TotalLagNanos)/1e6, s.LateArrivals, top.Kind, top.SharePct),
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          next,
	}
}

func (s *HostStragglerSummary) writeMarkdown(sb *strings.Builder) {
	if s == nil || len(s.Causes) == 0 {
		return
	}
	var rankParts []string
	for _, r := range s.ByRank {
		rankParts = append(rankParts, fmt.Sprintf("%s=%d", r.Name, r.LateArrivals))
	}
	fmt.Fprintf(sb, "### Host straggler causes\n\n%d late collective arrivals (%.3f ms attributed lag; per-rank: %s).\n\n",
		s.LateArrivals, float64(s.TotalLagNanos)/1e6, strings.Join(rankParts, ", "))
	sb.WriteString("| cause | attributed ms | share | arrivals | top names |\n|---|---:|---:|---:|---|\n")
	for _, c := range s.Causes {
		names := "-"
		if len(c.TopNames) > 0 {
			names = strings.Join(c.TopNames, ", ")
		}
		fmt.Fprintf(sb, "| %s | %.3f | %.1f%% | %d | %s |\n",
			c.Kind, float64(c.AttributedLagNanos)/1e6, c.SharePct, c.ArrivalCount, names)
	}
	sb.WriteString("\n")
}
