package timeline

import (
	"cmp"
	"regexp"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// Attribution status constants for CUDA graphs and their interior kernels.
const (
	// GraphAttributionCapturedInWindow reports that the graph's capture
	// window (or explicit node creation) was observed in the journal.
	GraphAttributionCapturedInWindow = "captured-in-window"
	// GraphAttributionCaptureOutsideWindow reports that the graph was
	// captured prior to the profiling window; only replays were observed.
	GraphAttributionCaptureOutsideWindow = "capture-outside-window"

	// KernelAttributionCaptureTime reports that an interior kernel was
	// attributed to its capture-time NVTX/op stack.
	KernelAttributionCaptureTime = "captured-in-window"
	// KernelAttributionReplayOnly reports that an interior kernel fell back
	// to the NVTX/op stack active at graph replay time.
	KernelAttributionReplayOnly = "replay-only"
	// KernelAttributionUnattributed reports that neither capture-time nor
	// replay-time NVTX context was available for an interior kernel.
	KernelAttributionUnattributed = "unattributed"
)

// GraphCaptureWindow is one observed CUDA stream capture interval
// (cuStreamBeginCapture*..cuStreamEndCapture* or
// cudaStreamBeginCapture*..cudaStreamEndCapture*) on a single host thread.
type GraphCaptureWindow struct {
	Journal       string         `json:"journal"`
	Process       uint32         `json:"process"`
	Thread        uint32         `json:"thread"`
	Start         int64          `json:"start"`
	End           int64          `json:"end"`
	BeginAPI      string         `json:"begin_api"`
	EndAPI        string         `json:"end_api"`
	NVTXStack     []string       `json:"nvtx_stack,omitempty"`
	NVTXPath      string         `json:"nvtx_path,omitempty"`
	CapturedNodes []CapturedNode `json:"captured_nodes,omitempty"`
	// GraphID is the CUPTI graph ID matched to this capture window, or 0 if unresolved.
	GraphID uint32 `json:"graph_id,omitempty"`
}

// CapturedNode is one kernel launch or explicit graph node creation API call
// observed during graph construction, with the active NVTX stack at capture time.
type CapturedNode struct {
	Journal     string   `json:"journal"`
	Process     uint32   `json:"process"`
	Thread      uint32   `json:"thread"`
	API         string   `json:"api"`
	Correlation uint32   `json:"correlation"`
	NodeID      uint64   `json:"node_id,omitempty"`
	Start       int64    `json:"start"`
	End         int64    `json:"end"`
	NVTXStack   []string `json:"nvtx_stack,omitempty"`
	NVTXPath    string   `json:"nvtx_path,omitempty"`
}

// GraphNodeOrigin records the attributed NVTX/op provenance of one interior
// node of a CUDA graph.
type GraphNodeOrigin struct {
	Journal     string   `json:"journal"`
	GraphID     uint32   `json:"graph_id"`
	GraphNodeID uint64   `json:"graph_node_id,omitempty"`
	NodeIndex   int      `json:"node_index"`
	Kernel      string   `json:"kernel,omitempty"`
	NVTXStack   []string `json:"nvtx_stack,omitempty"`
	NVTXPath    string   `json:"nvtx_path,omitempty"`
	// Source is "captured-in-window", "replay-only", or "unattributed".
	Source string `json:"source"`
}

// GraphOrigin summarizes the capture provenance of one CUDA graph.
type GraphOrigin struct {
	Journal string `json:"journal"`
	GraphID uint32 `json:"graph_id"`
	// AttributionStatus is "captured-in-window" or "capture-outside-window".
	AttributionStatus string              `json:"attribution_status"`
	CaptureWindow     *GraphCaptureWindow `json:"capture_window,omitempty"`
	ReplayNVTXStack   []string            `json:"replay_nvtx_stack,omitempty"`
	ReplayNVTXPath    string              `json:"replay_nvtx_path,omitempty"`
	Nodes             []GraphNodeOrigin   `json:"nodes,omitempty"`
}

type graphOriginKey struct {
	journal string
	graphID uint32
}

type graphNodeOriginKey struct {
	journal     string
	graphID     uint32
	graphNodeID uint64
}

type journalCorrKey struct {
	journal string
	corr    uint32
}

// GraphOriginMap maps CUDA graphs and their interior nodes to capture-time
// (or fallback replay-time) NVTX/op stacks.
type GraphOriginMap struct {
	CaptureWindows []GraphCaptureWindow    `json:"capture_windows,omitempty"`
	Graphs         map[uint32]*GraphOrigin `json:"graphs"`

	byJournalGraph map[graphOriginKey]*GraphOrigin
	byNodeID       map[graphNodeOriginKey]GraphNodeOrigin
	byLifecycleID  map[struct {
		journal string
		nodeID  uint64
	}][]string
	byCaptureCorr map[journalCorrKey][]string
	byReplayCorr  map[journalCorrKey][]string

	// Cross-generation / capture-from merge lookups (journal-independent).
	byMergedNodeID map[struct {
		graphID     uint32
		graphNodeID uint64
	}]GraphNodeOrigin
	byMergedLifecycleID map[uint64][]string
}

// GraphAnalysisOptions controls [AnalyzeGraphs] and [AnalyzeRecordsGraphs].
type GraphAnalysisOptions struct {
	// Keep, when non-nil, selects replayed activities and graph envelopes
	// whose [start, end] interval falls inside the requested window.
	// Origin mapping always reads the full journal so graphs captured earlier
	// in the same run attribute replays inside the window.
	Keep func(start, end int64) bool

	// WindowNanos, when positive, is the duration of the selected window in
	// nanoseconds. When zero, the observed span of kept graph activities is used.
	WindowNanos int64

	// Top caps the number of TopKernels and TopNVTXGroups returned per graph.
	// Zero or negative returns all entries.
	Top int

	// VisitAnchor, when non-nil, slices each graph replay's ordered interior
	// kernel executions into layer visits starting at every kernel whose name
	// matches VisitAnchor.
	VisitAnchor *regexp.Regexp

	// VisitAnchors, when non-empty, provides an ordered list of fallback
	// anchor regular expressions. For each graph, the first regex matching at
	// least 2 visits in a replay (or >= 1 when a single regex is supplied) is
	// selected. Takes precedence over VisitAnchor when non-empty.
	VisitAnchors []*regexp.Regexp

	// LoopRange, when non-nil and valid (with VisitAnchor set), groups layer
	// visits into Prefix, Pass 1..N, and Suffix sections and computes
	// pass-over-pass speedups.
	LoopRange *LoopRange

	// CaptureOrigin, when non-nil, supplies capture-time CUDA graph origins
	// imported from an earlier startup generation or separate capture-only
	// profile. Replayed graphs in this capture that lack an in-window capture
	// inherit capture-time NVTX/op attribution by (GraphID, GraphNodeID),
	// kernel sequence, or capture-window node count.
	CaptureOrigin *GraphOriginMap

	// Roofline, when true, statistically joins PMSample records against
	// graph-node kernel execution intervals across replays to populate
	// GraphStat.NodeRoofline and (when loop slicing is active)
	// GraphStat.PassRoofline.
	Roofline bool

	// PMSamples, when non-empty and Roofline is true, supplies cross-journal PM
	// samples (for example, decoded from all ranks of a multi-process capture)
	// to join by DeviceID against this rank's graph-node executions.
	PMSamples []PMSample

	// MaxRecords and JournalBytes bound journal decoding in [AnalyzeGraphs].
	// Zero uses the package defaults.
	MaxRecords   int64
	JournalBytes int64
}

// GraphInteriorKernelStat summarizes one interior kernel (grouped by kernel
// name and attributed NVTX path) within a CUDA graph.
type GraphInteriorKernelStat struct {
	Kernel     string  `json:"kernel"`
	NVTXPath   string  `json:"nvtx_path,omitempty"`
	Source     string  `json:"source"`
	Count      int     `json:"count"`
	TotalNanos int64   `json:"total_nanos"`
	MeanNanos  int64   `json:"mean_nanos"`
	GraphPct   float64 `json:"graph_pct"`
}

// GraphNVTXGroupStat summarizes GPU time attributed to one NVTX/op path inside
// a CUDA graph.
type GraphNVTXGroupStat struct {
	NVTXPath    string  `json:"nvtx_path"`
	Source      string  `json:"source"`
	KernelCount int     `json:"kernel_count"`
	TotalNanos  int64   `json:"total_nanos"`
	MeanNanos   int64   `json:"mean_nanos"`
	GraphPct    float64 `json:"graph_pct"`
}

// GraphPhaseSummary aggregates graph counts, replays, and GPU time for one
// serving phase (prefill, decode, mixed, or unknown).
type GraphPhaseSummary struct {
	Phase    Phase   `json:"phase"`
	Graphs   int     `json:"graphs"`
	Replays  int     `json:"replays"`
	GPUNanos int64   `json:"gpu_nanos"`
	GPUMS    float64 `json:"gpu_ms"`
}

// GraphStat summarizes one CUDA graph's replays, GPU time, attribution
// coverage, top interior kernels, and top attributed NVTX/op groups.
type GraphStat struct {
	GraphID               uint32                    `json:"graph_id"`
	Phase                 Phase                     `json:"phase,omitempty"`
	AttributionStatus     string                    `json:"attribution_status"`
	ReplayNVTXPath        string                    `json:"replay_nvtx_path,omitempty"`
	ReplayCount           int                       `json:"replay_count"`
	TotalGPUNanos         int64                     `json:"total_gpu_nanos"`
	MeanReplayNanos       int64                     `json:"mean_replay_nanos"`
	InteriorKernelCount   int                       `json:"interior_kernel_count"`
	CapturedInWindowCount int                       `json:"captured_in_window_count"`
	ReplayOnlyCount       int                       `json:"replay_only_count"`
	UnattributedCount     int                       `json:"unattributed_count"`
	TopKernels            []GraphInteriorKernelStat `json:"top_kernels"`
	TopNVTXGroups         []GraphNVTXGroupStat      `json:"top_nvtx_groups"`
	LoopPasses            *GraphLoopPassBreakdown   `json:"loop_passes,omitempty"`
	NodeRoofline          []NodeRoofline            `json:"node_roofline,omitempty"`
	PassRoofline          *PassRoofline             `json:"pass_roofline,omitempty"`
}

// GraphBreakdown summarizes all CUDA graphs for one rank (or capture).
type GraphBreakdown struct {
	Rank                  string              `json:"rank,omitempty"`
	Process               uint64              `json:"process,omitempty"`
	Generation            uint64              `json:"generation,omitempty"`
	Devices               []uint32            `json:"devices,omitempty"`
	Command               string              `json:"command,omitempty"`
	SpanNanos             int64               `json:"span_nanos"`
	TotalGraphs           int                 `json:"total_graphs"`
	TotalReplays          int                 `json:"total_replays"`
	TotalGPUNanos         int64               `json:"total_gpu_nanos"`
	CapturedInWindowCount int                 `json:"captured_in_window_graphs"`
	ReplayOnlyCount       int                 `json:"replay_only_graphs"`
	UniqueGraphNodeCount  int                 `json:"unique_graph_node_count,omitempty"`
	PMSamples             int                 `json:"pm_samples,omitempty"`
	Phases                []GraphPhaseSummary `json:"phases,omitempty"`
	Graphs                []GraphStat         `json:"graphs"`
}

func isStreamBeginCaptureAPI(name string) bool {
	return strings.HasPrefix(name, "cuStreamBeginCapture") || strings.HasPrefix(name, "cudaStreamBeginCapture")
}

func isStreamEndCaptureAPI(name string) bool {
	return strings.HasPrefix(name, "cuStreamEndCapture") || strings.HasPrefix(name, "cudaStreamEndCapture")
}

func isGraphNodeAddAPI(name string) bool {
	return strings.HasPrefix(name, "cuGraphAddKernelNode") ||
		strings.HasPrefix(name, "cudaGraphAddKernelNode") ||
		strings.HasPrefix(name, "cuGraphAddNode") ||
		strings.HasPrefix(name, "cudaGraphAddNode")
}

func isCaptureNodeCall(name string) bool {
	if isGraphNodeAddAPI(name) {
		return true
	}
	return isLaunchAPIName(name) && !isGraphLaunchAPIName(name)
}

func formatNVTXPath(stack []string) string {
	if len(stack) == 0 {
		return ""
	}
	return strings.Join(stack, " > ")
}

func enclosingNVTXStack(call Call, ranges []Range, index *rangeIndex) []string {
	if index == nil || len(ranges) == 0 {
		return nil
	}
	ids := index.enclosing(call)
	if len(ids) == 0 {
		return nil
	}
	type item struct {
		idx   int
		start int64
		end   int64
		name  string
	}
	items := make([]item, 0, len(ids))
	for _, id := range ids {
		r := ranges[id]
		if r.End <= r.Start || r.Name == "" {
			continue
		}
		items = append(items, item{idx: id, start: r.Start, end: r.End, name: r.Name})
	}
	if len(items) == 0 {
		return nil
	}
	slices.SortFunc(items, func(a, b item) int {
		return cmp.Or(
			cmp.Compare(a.start, b.start),
			cmp.Compare(b.end, a.end),
			cmp.Compare(a.idx, b.idx),
		)
	})
	stack := make([]string, len(items))
	for i, it := range items {
		stack[i] = it.name
	}
	return stack
}

// BuildGraphOriginMap decodes cap's journals and builds the CUDA graph capture
// origin map correlating capture windows, node creations, and replays with
// active NVTX stacks.
func BuildGraphOriginMap(cap *obsprofcore.Capture) (*GraphOriginMap, error) {
	return BuildGraphOriginMapWithLimits(cap, MaxRecords, obsprofcore.MaxCaptureInputBytes)
}

// BuildGraphOriginMapWithLimits decodes cap's journals under explicit record
// and byte limits and builds the CUDA graph capture origin map.
func BuildGraphOriginMapWithLimits(cap *obsprofcore.Capture, maxRecords, journalBytes int64) (*GraphOriginMap, error) {
	journals, err := Journals(cap)
	if err != nil {
		return nil, err
	}
	if maxRecords <= 0 {
		maxRecords = MaxRecords
	}
	if journalBytes <= 0 {
		journalBytes = obsprofcore.MaxCaptureInputBytes
	}
	records, err := decodeJournals(journals, maxRecords, journalBytes, false, nil)
	if err != nil {
		return nil, err
	}
	return BuildGraphOriginMapFromRecords(records), nil
}

// BuildGraphOriginMapFromRecords correlates CUDA graph capture windows,
// explicit node additions, lifecycle receipts, and graph replays in records
// with their enclosing NVTX stacks.
func BuildGraphOriginMapFromRecords(records Records) *GraphOriginMap {
	m := &GraphOriginMap{
		Graphs:         make(map[uint32]*GraphOrigin),
		byJournalGraph: make(map[graphOriginKey]*GraphOrigin),
		byNodeID:       make(map[graphNodeOriginKey]GraphNodeOrigin),
		byLifecycleID: make(map[struct {
			journal string
			nodeID  uint64
		}][]string),
		byCaptureCorr: make(map[journalCorrKey][]string),
		byReplayCorr:  make(map[journalCorrKey][]string),
	}

	var rIdx *rangeIndex
	if len(records.Ranges) > 0 {
		rIdx = newRangeIndex(records.Ranges)
	}

	// 1. Sort host calls chronologically per (Journal, Process, Thread) to pair
	// stream capture begin/end windows and index replay/node-creation calls.
	type threadKey struct {
		journal string
		process uint32
		thread  uint32
	}
	callsByThread := make(map[threadKey][]Call)
	// Replay launch calls keyed by (journal, correlation); prefer runtime over driver.
	replayCalls := make(map[journalCorrKey]Call)

	for _, c := range records.Calls {
		if c.End < c.Start || c.Start <= 0 {
			continue
		}
		name := c.Name()
		if isGraphLaunchAPIName(name) && c.Correlation != 0 {
			k := journalCorrKey{c.Journal, c.Correlation}
			if prev, ok := replayCalls[k]; !ok || (prev.Domain != "runtime" && c.Domain == "runtime") {
				replayCalls[k] = c
			}
		}
		if isStreamBeginCaptureAPI(name) || isStreamEndCaptureAPI(name) || isCaptureNodeCall(name) {
			tk := threadKey{c.Journal, c.Process, c.Thread}
			callsByThread[tk] = append(callsByThread[tk], c)
		}
	}

	// Compute replay-time NVTX stacks for every observed graph launch call.
	for k, c := range replayCalls {
		if stack := enclosingNVTXStack(c, records.Ranges, rIdx); len(stack) > 0 {
			m.byReplayCorr[k] = stack
		}
	}

	// Index explicit GraphLifecycle node creation events (when --graph-lifecycle was enabled).
	// Template graph nodes are created during stream capture (SourceNodeID == 0)
	// and cloned into executable graph nodes during instantiation (SourceNodeID != 0).
	// Replayed kernel activities carry the cloned executable GraphNodeID, so we
	// attribute template nodes at creation time and propagate along clone chains.
	type lifecycleNodeKey struct {
		journal string
		nodeID  uint64
	}
	var journalRanges map[string][]Range
	enclosingJournalNVTX := func(journal string, start, end int64) []string {
		if len(records.Ranges) == 0 {
			return nil
		}
		if journalRanges == nil {
			journalRanges = make(map[string][]Range)
			for _, rg := range records.Ranges {
				if rg.End > rg.Start && rg.Name != "" {
					journalRanges[rg.Journal] = append(journalRanges[rg.Journal], rg)
				}
			}
			for j := range journalRanges {
				slices.SortFunc(journalRanges[j], func(a, b Range) int {
					return cmp.Or(
						cmp.Compare(a.Start, b.Start),
						cmp.Compare(b.End, a.End),
					)
				})
			}
		}
		rgs := journalRanges[journal]
		if len(rgs) == 0 {
			return nil
		}
		var stack []string
		for _, rg := range rgs {
			if rg.Start > start {
				break
			}
			if rg.End >= end {
				stack = append(stack, rg.Name)
			}
		}
		return stack
	}

	cloneParent := make(map[lifecycleNodeKey]uint64)
	for _, e := range records.GraphLifecycle {
		if e.NodeID == 0 {
			continue
		}
		k := lifecycleNodeKey{e.Journal, e.NodeID}
		if e.SourceNodeID != 0 && e.SourceNodeID != e.NodeID {
			cloneParent[k] = e.SourceNodeID
			continue
		}
		if e.Start <= 0 || e.End < e.Start {
			continue
		}
		if len(m.byLifecycleID[k]) > 0 {
			continue
		}
		probe := Call{
			Journal: e.Journal,
			Process: e.Process,
			Thread:  e.Thread,
			Start:   e.Start,
			End:     e.End,
		}
		stack := enclosingNVTXStack(probe, records.Ranges, rIdx)
		if len(stack) == 0 {
			stack = enclosingJournalNVTX(e.Journal, e.Start, e.End)
		}
		if len(stack) > 0 {
			m.byLifecycleID[k] = stack
		}
	}
	for k := range cloneParent {
		cur := k
		for depth := 0; depth < 16; depth++ {
			parentID, ok := cloneParent[cur]
			if !ok || parentID == 0 || parentID == cur.nodeID {
				break
			}
			cur = lifecycleNodeKey{cur.journal, parentID}
			if st := m.byLifecycleID[cur]; len(st) > 0 {
				m.byLifecycleID[k] = st
				break
			}
		}
	}

	// Pair stream capture begin/end windows per host thread and collect captured launches.
	threadKeys := make([]threadKey, 0, len(callsByThread))
	for tk := range callsByThread {
		threadKeys = append(threadKeys, tk)
	}
	slices.SortFunc(threadKeys, func(a, b threadKey) int {
		return cmp.Or(
			cmp.Compare(a.journal, b.journal),
			cmp.Compare(a.process, b.process),
			cmp.Compare(a.thread, b.thread),
		)
	})

	for _, tk := range threadKeys {
		calls := callsByThread[tk]
		slices.SortFunc(calls, func(a, b Call) int {
			return cmp.Or(
				cmp.Compare(a.Start, b.Start),
				cmp.Compare(a.Sequence, b.Sequence),
			)
		})

		var openBegin *Call
		var rawCaptured []Call

		for i := range calls {
			c := calls[i]
			name := c.Name()
			switch {
			case isStreamBeginCaptureAPI(name):
				// If both runtime and driver begin-capture calls nest, keep the outer begin.
				if openBegin == nil {
					cp := c
					openBegin = &cp
					rawCaptured = rawCaptured[:0]
				}
			case isStreamEndCaptureAPI(name):
				if openBegin == nil {
					continue
				}
				// Wait for the matching outer end if runtime wrapped driver.
				if openBegin.Domain == "runtime" && c.Domain == "driver" {
					// Check if a runtime end-capture immediately follows.
					hasRuntimeEnd := false
					for j := i + 1; j < len(calls); j++ {
						if isStreamBeginCaptureAPI(calls[j].Name()) {
							break
						}
						if isStreamEndCaptureAPI(calls[j].Name()) && calls[j].Domain == "runtime" {
							hasRuntimeEnd = true
							break
						}
					}
					if hasRuntimeEnd {
						continue
					}
				}
				winCall := Call{
					Journal: tk.journal,
					Process: tk.process,
					Thread:  tk.thread,
					Start:   openBegin.Start,
					End:     c.End,
				}
				winStack := enclosingNVTXStack(winCall, records.Ranges, rIdx)
				nodes := deduplicateCapturedCalls(rawCaptured, records.Ranges, rIdx)
				for _, cn := range nodes {
					if cn.Correlation != 0 && len(cn.NVTXStack) > 0 {
						m.byCaptureCorr[journalCorrKey{cn.Journal, cn.Correlation}] = cn.NVTXStack
					}
				}
				m.CaptureWindows = append(m.CaptureWindows, GraphCaptureWindow{
					Journal:       tk.journal,
					Process:       tk.process,
					Thread:        tk.thread,
					Start:         openBegin.Start,
					End:           c.End,
					BeginAPI:      openBegin.Name(),
					EndAPI:        name,
					NVTXStack:     winStack,
					NVTXPath:      formatNVTXPath(winStack),
					CapturedNodes: nodes,
				})
				openBegin = nil
				rawCaptured = rawCaptured[:0]
			case isCaptureNodeCall(name):
				if openBegin != nil {
					rawCaptured = append(rawCaptured, c)
				} else if isGraphNodeAddAPI(name) && c.Correlation != 0 {
					// Explicit graph construction outside stream capture.
					if stack := enclosingNVTXStack(c, records.Ranges, rIdx); len(stack) > 0 {
						m.byCaptureCorr[journalCorrKey{c.Journal, c.Correlation}] = stack
					}
				}
			}
		}
	}

	slices.SortFunc(m.CaptureWindows, func(a, b GraphCaptureWindow) int {
		return cmp.Or(
			cmp.Compare(a.Journal, b.Journal),
			cmp.Compare(a.Start, b.Start),
			cmp.Compare(a.End, b.End),
		)
	})

	// 2. Collect observed graphs and their first-replay interior kernels.
	type graphObserved struct {
		key              graphOriginKey
		firstReplayStart int64
		firstReplayCorr  uint32
		firstReplayActs  []Activity
		replayNVTX       []string
	}
	observed := make(map[graphOriginKey]*graphObserved)
	ensureObserved := func(journal string, graphID uint32) *graphObserved {
		k := graphOriginKey{journal, graphID}
		if g := observed[k]; g != nil {
			return g
		}
		g := &graphObserved{key: k}
		observed[k] = g
		return g
	}

	// Group interior kernel activities by (journal, graphID, correlation).
	type replayBucketKey struct {
		journal string
		graphID uint32
		corr    uint32
	}
	replayBuckets := make(map[replayBucketKey][]Activity)
	for _, a := range records.Activities {
		if a.GraphID == 0 || a.End <= a.Start {
			continue
		}
		if a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel") {
			continue
		}
		g := ensureObserved(a.Journal, a.GraphID)
		if g.firstReplayStart == 0 || a.Start < g.firstReplayStart {
			g.firstReplayStart = a.Start
			g.firstReplayCorr = a.Correlation
		}
		if len(g.replayNVTX) == 0 && a.Correlation != 0 {
			if st := m.byReplayCorr[journalCorrKey{a.Journal, a.Correlation}]; len(st) > 0 {
				g.replayNVTX = st
			}
		}
		bk := replayBucketKey{a.Journal, a.GraphID, a.Correlation}
		replayBuckets[bk] = append(replayBuckets[bk], a)
	}
	for _, env := range records.Graphs {
		if env.GraphID == 0 || env.End <= env.Start {
			continue
		}
		g := ensureObserved(env.Journal, env.GraphID)
		if g.firstReplayStart == 0 || env.Start < g.firstReplayStart {
			g.firstReplayStart = env.Start
			g.firstReplayCorr = env.Correlation
		}
		if len(g.replayNVTX) == 0 && env.Correlation != 0 {
			if st := m.byReplayCorr[journalCorrKey{env.Journal, env.Correlation}]; len(st) > 0 {
				g.replayNVTX = st
			}
		}
	}

	obsList := make([]*graphObserved, 0, len(observed))
	for _, g := range observed {
		acts := replayBuckets[replayBucketKey{g.key.journal, g.key.graphID, g.firstReplayCorr}]
		slices.SortFunc(acts, func(a, b Activity) int {
			return cmp.Or(
				cmp.Compare(a.Start, b.Start),
				cmp.Compare(a.Sequence, b.Sequence),
			)
		})
		g.firstReplayActs = acts
		obsList = append(obsList, g)
	}
	slices.SortFunc(obsList, func(a, b *graphObserved) int {
		return cmp.Or(
			cmp.Compare(a.key.journal, b.key.journal),
			cmp.Compare(a.firstReplayStart, b.firstReplayStart),
			cmp.Compare(a.key.graphID, b.key.graphID),
		)
	})

	// 3. Match observed graphs to capture windows.
	usedWindow := make([]bool, len(m.CaptureWindows))
	for _, g := range obsList {
		origin := &GraphOrigin{
			Journal:           g.key.journal,
			GraphID:           g.key.graphID,
			AttributionStatus: GraphAttributionCaptureOutsideWindow,
			ReplayNVTXStack:   slices.Clone(g.replayNVTX),
			ReplayNVTXPath:    formatNVTXPath(g.replayNVTX),
		}

		// Try matching a capture window in the same journal that ended before the first replay.
		winIdx := -1
		nodeCount := len(g.firstReplayActs)
		// First pass: exact captured-node count match.
		if nodeCount > 0 {
			for i, w := range m.CaptureWindows {
				if usedWindow[i] || w.Journal != g.key.journal {
					continue
				}
				if g.firstReplayStart > 0 && w.End > g.firstReplayStart {
					continue
				}
				if len(w.CapturedNodes) == nodeCount {
					winIdx = i
					break
				}
			}
		}
		// Second pass: if no exact node-count match, check if there is a unique
		// unmatched capture window before the first replay in this journal.
		if winIdx < 0 {
			candidate := -1
			candidates := 0
			for i, w := range m.CaptureWindows {
				if usedWindow[i] || w.Journal != g.key.journal {
					continue
				}
				if g.firstReplayStart > 0 && w.End > g.firstReplayStart {
					continue
				}
				candidate = i
				candidates++
			}
			if candidates == 1 {
				winIdx = candidate
			}
		}

		if winIdx >= 0 {
			usedWindow[winIdx] = true
			m.CaptureWindows[winIdx].GraphID = g.key.graphID
			wCopy := m.CaptureWindows[winIdx]
			origin.AttributionStatus = GraphAttributionCapturedInWindow
			origin.CaptureWindow = &wCopy
		}

		// Populate per-node origins from the first replay's interior kernels.
		hasAnyCaptureNode := false
		for idx, act := range g.firstReplayActs {
			no := GraphNodeOrigin{
				Journal:     act.Journal,
				GraphID:     act.GraphID,
				GraphNodeID: act.GraphNodeID,
				NodeIndex:   idx,
				Kernel:      act.Name,
				Source:      KernelAttributionUnattributed,
			}

			// Priority 1: explicit GraphLifecycle NodeID match.
			if act.GraphNodeID != 0 {
				if st := m.byLifecycleID[struct {
					journal string
					nodeID  uint64
				}{act.Journal, act.GraphNodeID}]; len(st) > 0 {
					no.NVTXStack = slices.Clone(st)
					no.NVTXPath = formatNVTXPath(st)
					no.Source = KernelAttributionCaptureTime
					hasAnyCaptureNode = true
				}
			}
			// Priority 2: direct capture correlation match.
			if no.Source == KernelAttributionUnattributed {
				if st := m.byCaptureCorr[journalCorrKey{act.Journal, act.Correlation}]; len(st) > 0 {
					no.NVTXStack = slices.Clone(st)
					no.NVTXPath = formatNVTXPath(st)
					no.Source = KernelAttributionCaptureTime
					hasAnyCaptureNode = true
				} else if act.RuntimeCorrelation != 0 {
					if st := m.byCaptureCorr[journalCorrKey{act.Journal, act.RuntimeCorrelation}]; len(st) > 0 {
						no.NVTXStack = slices.Clone(st)
						no.NVTXPath = formatNVTXPath(st)
						no.Source = KernelAttributionCaptureTime
						hasAnyCaptureNode = true
					}
				}
			}
			// Priority 3: positional alignment with matched GraphCaptureWindow.
			if no.Source == KernelAttributionUnattributed && origin.CaptureWindow != nil {
				w := origin.CaptureWindow
				if len(w.CapturedNodes) == len(g.firstReplayActs) {
					cn := w.CapturedNodes[idx]
					if len(cn.NVTXStack) > 0 {
						no.NVTXStack = slices.Clone(cn.NVTXStack)
						no.NVTXPath = cn.NVTXPath
						no.Source = KernelAttributionCaptureTime
						hasAnyCaptureNode = true
					} else if len(w.NVTXStack) > 0 {
						no.NVTXStack = slices.Clone(w.NVTXStack)
						no.NVTXPath = w.NVTXPath
						no.Source = KernelAttributionCaptureTime
						hasAnyCaptureNode = true
					}
				} else if len(w.NVTXStack) > 0 {
					no.NVTXStack = slices.Clone(w.NVTXStack)
					no.NVTXPath = w.NVTXPath
					no.Source = KernelAttributionCaptureTime
					hasAnyCaptureNode = true
				}
			}
			// Priority 4: replay-time NVTX fallback.
			if no.Source == KernelAttributionUnattributed {
				st := m.byReplayCorr[journalCorrKey{act.Journal, act.Correlation}]
				if len(st) == 0 {
					st = origin.ReplayNVTXStack
				}
				if len(st) > 0 {
					no.NVTXStack = slices.Clone(st)
					no.NVTXPath = formatNVTXPath(st)
					no.Source = KernelAttributionReplayOnly
				}
			}

			origin.Nodes = append(origin.Nodes, no)
			if act.GraphNodeID != 0 {
				m.byNodeID[graphNodeOriginKey{act.Journal, act.GraphID, act.GraphNodeID}] = no
			}
		}

		if hasAnyCaptureNode {
			origin.AttributionStatus = GraphAttributionCapturedInWindow
		}

		m.byJournalGraph[g.key] = origin
		if _, exists := m.Graphs[g.key.graphID]; !exists {
			m.Graphs[g.key.graphID] = origin
		}
	}

	return m
}

func deduplicateCapturedCalls(calls []Call, ranges []Range, rIdx *rangeIndex) []CapturedNode {
	if len(calls) == 0 {
		return nil
	}
	// If a runtime launch wraps a driver launch with the same nonzero correlation,
	// keep the runtime call so each captured kernel is counted once.
	byCorr := make(map[uint32]int, len(calls))
	var out []CapturedNode
	for _, c := range calls {
		stack := enclosingNVTXStack(c, ranges, rIdx)
		cn := CapturedNode{
			Journal:     c.Journal,
			Process:     c.Process,
			Thread:      c.Thread,
			API:         c.Name(),
			Correlation: c.Correlation,
			Start:       c.Start,
			End:         c.End,
			NVTXStack:   stack,
			NVTXPath:    formatNVTXPath(stack),
		}
		if c.Correlation != 0 {
			if idx, ok := byCorr[c.Correlation]; ok {
				if c.Domain == "runtime" && !strings.HasPrefix(out[idx].API, "cuda") {
					out[idx] = cn
				}
				continue
			}
			byCorr[c.Correlation] = len(out)
		}
		out = append(out, cn)
	}
	return out
}

// Origin returns the GraphOrigin for (journal, graphID), falling back to a
// GraphID-only lookup if journal is empty.
func (m *GraphOriginMap) Origin(journal string, graphID uint32) (*GraphOrigin, bool) {
	if m == nil || graphID == 0 {
		return nil, false
	}
	if journal != "" {
		if o, ok := m.byJournalGraph[graphOriginKey{journal, graphID}]; ok {
			return o, true
		}
	}
	o, ok := m.Graphs[graphID]
	return o, ok
}

// MergeCaptureOrigins imports capture-time CUDA graph provenance from src
// (for example, an earlier startup generation or a separate capture-only
// .pprof) into m. Graphs in m that were observed only as replays
// (capture-outside-window) inherit capture-time NVTX/op stacks by
// (GraphID, GraphNodeID), explicit GraphLifecycle NodeID, GraphID positional
// alignment, exact interior kernel sequence, or unmatched capture-window node
// count. Existing in-window capture attributions in m are preserved.
func (m *GraphOriginMap) MergeCaptureOrigins(src *GraphOriginMap) {
	if m == nil || src == nil {
		return
	}
	if m.Graphs == nil {
		m.Graphs = make(map[uint32]*GraphOrigin)
	}
	if m.byJournalGraph == nil {
		m.byJournalGraph = make(map[graphOriginKey]*GraphOrigin)
	}
	if m.byNodeID == nil {
		m.byNodeID = make(map[graphNodeOriginKey]GraphNodeOrigin)
	}
	if m.byMergedNodeID == nil {
		m.byMergedNodeID = make(map[struct {
			graphID     uint32
			graphNodeID uint64
		}]GraphNodeOrigin)
	}
	if m.byMergedLifecycleID == nil {
		m.byMergedLifecycleID = make(map[uint64][]string)
	}

	type mergedNodeKey struct {
		graphID     uint32
		graphNodeID uint64
	}
	srcNodeByGraphNode := make(map[mergedNodeKey]GraphNodeOrigin)
	srcGraphByID := make(map[uint32]*GraphOrigin)
	var srcCapturedGraphs []*GraphOrigin

	// Collect src origins deterministically.
	srcKeys := make([]graphOriginKey, 0, len(src.byJournalGraph))
	for k := range src.byJournalGraph {
		srcKeys = append(srcKeys, k)
	}
	slices.SortFunc(srcKeys, func(a, b graphOriginKey) int {
		return cmp.Or(
			cmp.Compare(a.journal, b.journal),
			cmp.Compare(a.graphID, b.graphID),
		)
	})
	for _, k := range srcKeys {
		o := src.byJournalGraph[k]
		if o == nil {
			continue
		}
		if prev, ok := srcGraphByID[o.GraphID]; !ok || (prev.AttributionStatus != GraphAttributionCapturedInWindow && o.AttributionStatus == GraphAttributionCapturedInWindow) {
			srcGraphByID[o.GraphID] = o
		}
		if o.AttributionStatus == GraphAttributionCapturedInWindow {
			srcCapturedGraphs = append(srcCapturedGraphs, o)
		}
		for _, no := range o.Nodes {
			if no.Source == KernelAttributionCaptureTime && no.GraphNodeID != 0 {
				nk := mergedNodeKey{o.GraphID, no.GraphNodeID}
				if _, exists := srcNodeByGraphNode[nk]; !exists {
					srcNodeByGraphNode[nk] = no
					m.byMergedNodeID[struct {
						graphID     uint32
						graphNodeID uint64
					}{o.GraphID, no.GraphNodeID}] = no
				}
			}
		}
	}
	// Also include any entries present only in src.Graphs (e.g. hand-constructed maps).
	srcGraphIDs := make([]uint32, 0, len(src.Graphs))
	for gid := range src.Graphs {
		srcGraphIDs = append(srcGraphIDs, gid)
	}
	slices.Sort(srcGraphIDs)
	for _, gid := range srcGraphIDs {
		o := src.Graphs[gid]
		if o == nil {
			continue
		}
		if _, exists := srcGraphByID[gid]; !exists {
			srcGraphByID[gid] = o
			if o.AttributionStatus == GraphAttributionCapturedInWindow {
				srcCapturedGraphs = append(srcCapturedGraphs, o)
			}
			for _, no := range o.Nodes {
				if no.Source == KernelAttributionCaptureTime && no.GraphNodeID != 0 {
					nk := mergedNodeKey{o.GraphID, no.GraphNodeID}
					if _, ok := srcNodeByGraphNode[nk]; !ok {
						srcNodeByGraphNode[nk] = no
						m.byMergedNodeID[struct {
							graphID     uint32
							graphNodeID uint64
						}{o.GraphID, no.GraphNodeID}] = no
					}
				}
			}
		}
	}

	// Collect journal-independent lifecycle node stacks from src.
	srcLifecycleByNode := make(map[uint64][]string)
	for k, st := range src.byLifecycleID {
		if k.nodeID != 0 && len(st) > 0 {
			if _, exists := srcLifecycleByNode[k.nodeID]; !exists {
				cp := slices.Clone(st)
				srcLifecycleByNode[k.nodeID] = cp
				m.byMergedLifecycleID[k.nodeID] = cp
			}
		}
	}
	for nodeID, st := range src.byMergedLifecycleID {
		if nodeID != 0 && len(st) > 0 {
			if _, exists := srcLifecycleByNode[nodeID]; !exists {
				cp := slices.Clone(st)
				srcLifecycleByNode[nodeID] = cp
				m.byMergedLifecycleID[nodeID] = cp
			}
		}
	}

	// Collect unbound capture windows from src (pure capture-time-only profiles
	// that recorded stream captures without any replays).
	var srcUnboundWindows []GraphCaptureWindow
	for _, w := range src.CaptureWindows {
		if w.GraphID == 0 {
			srcUnboundWindows = append(srcUnboundWindows, w)
		}
	}
	usedUnbound := make([]bool, len(srcUnboundWindows))

	// Walk destination origins deterministically.
	dstKeys := make([]graphOriginKey, 0, len(m.byJournalGraph))
	for k := range m.byJournalGraph {
		dstKeys = append(dstKeys, k)
	}
	slices.SortFunc(dstKeys, func(a, b graphOriginKey) int {
		return cmp.Or(
			cmp.Compare(a.journal, b.journal),
			cmp.Compare(a.graphID, b.graphID),
		)
	})

	kernelSeqMatches := func(a, b []GraphNodeOrigin) bool {
		if len(a) == 0 || len(a) != len(b) {
			return false
		}
		hasName := false
		for i := range a {
			if a[i].Kernel != b[i].Kernel {
				return false
			}
			if a[i].Kernel != "" {
				hasName = true
			}
		}
		return hasName
	}

	applyOriginNodes := func(dst, srcOrig *GraphOrigin) bool {
		changed := false
		if dst.CaptureWindow == nil && srcOrig.CaptureWindow != nil {
			wCopy := *srcOrig.CaptureWindow
			wCopy.GraphID = dst.GraphID
			dst.CaptureWindow = &wCopy
		}
		for idx := range dst.Nodes {
			no := &dst.Nodes[idx]
			if no.Source == KernelAttributionCaptureTime {
				continue
			}
			// 1. Exact (GraphID, GraphNodeID) match.
			if no.GraphNodeID != 0 {
				if sn, ok := srcNodeByGraphNode[mergedNodeKey{srcOrig.GraphID, no.GraphNodeID}]; ok && len(sn.NVTXStack) > 0 {
					no.NVTXStack = slices.Clone(sn.NVTXStack)
					no.NVTXPath = sn.NVTXPath
					no.Source = KernelAttributionCaptureTime
					changed = true
					continue
				}
				if st := srcLifecycleByNode[no.GraphNodeID]; len(st) > 0 {
					no.NVTXStack = slices.Clone(st)
					no.NVTXPath = formatNVTXPath(st)
					no.Source = KernelAttributionCaptureTime
					changed = true
					continue
				}
			}
			// 2. Positional alignment with srcOrig.Nodes.
			if idx < len(srcOrig.Nodes) {
				sn := srcOrig.Nodes[idx]
				if sn.Source == KernelAttributionCaptureTime && len(sn.NVTXStack) > 0 &&
					(sn.Kernel == "" || no.Kernel == "" || sn.Kernel == no.Kernel) {
					no.NVTXStack = slices.Clone(sn.NVTXStack)
					no.NVTXPath = sn.NVTXPath
					no.Source = KernelAttributionCaptureTime
					changed = true
					continue
				}
			}
			// 3. Positional alignment with srcOrig.CaptureWindow.
			if srcOrig.CaptureWindow != nil {
				w := srcOrig.CaptureWindow
				if len(w.CapturedNodes) == len(dst.Nodes) && len(w.CapturedNodes[idx].NVTXStack) > 0 {
					cn := w.CapturedNodes[idx]
					no.NVTXStack = slices.Clone(cn.NVTXStack)
					no.NVTXPath = cn.NVTXPath
					no.Source = KernelAttributionCaptureTime
					changed = true
				} else if len(w.NVTXStack) > 0 {
					no.NVTXStack = slices.Clone(w.NVTXStack)
					no.NVTXPath = w.NVTXPath
					no.Source = KernelAttributionCaptureTime
					changed = true
				}
			}
		}
		return changed
	}

	for _, dk := range dstKeys {
		dst := m.byJournalGraph[dk]
		if dst == nil {
			continue
		}
		hasCapture := dst.AttributionStatus == GraphAttributionCapturedInWindow

		// Tier 1: Direct GraphID match in src.
		if srcOrig, ok := srcGraphByID[dst.GraphID]; ok && srcOrig.AttributionStatus == GraphAttributionCapturedInWindow {
			if applyOriginNodes(dst, srcOrig) {
				hasCapture = true
			}
			if len(dst.Nodes) == 0 && srcOrig.CaptureWindow != nil {
				wCopy := *srcOrig.CaptureWindow
				wCopy.GraphID = dst.GraphID
				dst.CaptureWindow = &wCopy
				hasCapture = true
			}
		}

		// Tier 2: Explicit GraphLifecycle NodeID match from src (even without replays in src).
		for idx := range dst.Nodes {
			no := &dst.Nodes[idx]
			if no.Source == KernelAttributionCaptureTime || no.GraphNodeID == 0 {
				continue
			}
			if st := srcLifecycleByNode[no.GraphNodeID]; len(st) > 0 {
				no.NVTXStack = slices.Clone(st)
				no.NVTXPath = formatNVTXPath(st)
				no.Source = KernelAttributionCaptureTime
				hasCapture = true
			}
		}

		// Tier 3: Exact interior kernel-sequence match against src captured graphs
		// (handles different GraphIDs across separate process runs).
		if !hasCapture && len(dst.Nodes) > 0 {
			for _, srcOrig := range srcCapturedGraphs {
				if kernelSeqMatches(srcOrig.Nodes, dst.Nodes) {
					if applyOriginNodes(dst, srcOrig) {
						hasCapture = true
						break
					}
				}
			}
		}

		// Tier 4: Unbound capture-only windows from src (pure capture-time-only profile
		// with no replays), matched by exact node count or unique remaining window.
		if !hasCapture && len(srcUnboundWindows) > 0 {
			winIdx := -1
			if len(dst.Nodes) > 0 {
				for i, w := range srcUnboundWindows {
					if usedUnbound[i] {
						continue
					}
					if len(w.CapturedNodes) == len(dst.Nodes) {
						winIdx = i
						break
					}
				}
			}
			if winIdx < 0 {
				cand, count := -1, 0
				for i := range srcUnboundWindows {
					if !usedUnbound[i] {
						cand = i
						count++
					}
				}
				if count == 1 {
					winIdx = cand
				}
			}
			if winIdx >= 0 {
				usedUnbound[winIdx] = true
				wCopy := srcUnboundWindows[winIdx]
				wCopy.GraphID = dst.GraphID
				dst.CaptureWindow = &wCopy
				if len(dst.Nodes) == 0 {
					hasCapture = true
				}
				for idx := range dst.Nodes {
					no := &dst.Nodes[idx]
					if no.Source == KernelAttributionCaptureTime {
						continue
					}
					if len(wCopy.CapturedNodes) == len(dst.Nodes) && len(wCopy.CapturedNodes[idx].NVTXStack) > 0 {
						cn := wCopy.CapturedNodes[idx]
						no.NVTXStack = slices.Clone(cn.NVTXStack)
						no.NVTXPath = cn.NVTXPath
						no.Source = KernelAttributionCaptureTime
						hasCapture = true
					} else if len(wCopy.NVTXStack) > 0 {
						no.NVTXStack = slices.Clone(wCopy.NVTXStack)
						no.NVTXPath = wCopy.NVTXPath
						no.Source = KernelAttributionCaptureTime
						hasCapture = true
					}
				}
			}
		}

		for _, no := range dst.Nodes {
			if no.Source == KernelAttributionCaptureTime && no.GraphNodeID != 0 {
				m.byNodeID[graphNodeOriginKey{dst.Journal, dst.GraphID, no.GraphNodeID}] = no
			}
		}
		if hasCapture {
			dst.AttributionStatus = GraphAttributionCapturedInWindow
		}
	}
}

// AttributeActivity returns the attributed NVTX stack, formatted NVTX path, and
// attribution source ("captured-in-window", "replay-only", or "unattributed")
// for a single graph interior activity. nodeIndex is the 0-based execution
// index of the activity within its replay (or -1 if unknown).
func (m *GraphOriginMap) AttributeActivity(a Activity, nodeIndex int) ([]string, string, string) {
	if m == nil || a.GraphID == 0 {
		return nil, "", KernelAttributionUnattributed
	}
	if a.GraphNodeID != 0 {
		if no, ok := m.byNodeID[graphNodeOriginKey{a.Journal, a.GraphID, a.GraphNodeID}]; ok && no.Source != KernelAttributionUnattributed {
			return slices.Clone(no.NVTXStack), no.NVTXPath, no.Source
		}
		if st := m.byLifecycleID[struct {
			journal string
			nodeID  uint64
		}{a.Journal, a.GraphNodeID}]; len(st) > 0 {
			return slices.Clone(st), formatNVTXPath(st), KernelAttributionCaptureTime
		}
		if no, ok := m.byMergedNodeID[struct {
			graphID     uint32
			graphNodeID uint64
		}{a.GraphID, a.GraphNodeID}]; ok && no.Source == KernelAttributionCaptureTime {
			return slices.Clone(no.NVTXStack), no.NVTXPath, no.Source
		}
		if st := m.byMergedLifecycleID[a.GraphNodeID]; len(st) > 0 {
			return slices.Clone(st), formatNVTXPath(st), KernelAttributionCaptureTime
		}
	}
	if a.Correlation != 0 {
		if st := m.byCaptureCorr[journalCorrKey{a.Journal, a.Correlation}]; len(st) > 0 {
			return slices.Clone(st), formatNVTXPath(st), KernelAttributionCaptureTime
		}
	}
	if a.RuntimeCorrelation != 0 {
		if st := m.byCaptureCorr[journalCorrKey{a.Journal, a.RuntimeCorrelation}]; len(st) > 0 {
			return slices.Clone(st), formatNVTXPath(st), KernelAttributionCaptureTime
		}
	}
	origin, ok := m.Origin(a.Journal, a.GraphID)
	if ok && nodeIndex >= 0 && nodeIndex < len(origin.Nodes) {
		no := origin.Nodes[nodeIndex]
		if no.Source != KernelAttributionUnattributed {
			return slices.Clone(no.NVTXStack), no.NVTXPath, no.Source
		}
	}
	if ok && origin.CaptureWindow != nil && len(origin.CaptureWindow.NVTXStack) > 0 {
		st := origin.CaptureWindow.NVTXStack
		return slices.Clone(st), formatNVTXPath(st), KernelAttributionCaptureTime
	}
	if a.Correlation != 0 {
		if st := m.byReplayCorr[journalCorrKey{a.Journal, a.Correlation}]; len(st) > 0 {
			return slices.Clone(st), formatNVTXPath(st), KernelAttributionReplayOnly
		}
	}
	if ok && len(origin.ReplayNVTXStack) > 0 {
		st := origin.ReplayNVTXStack
		return slices.Clone(st), formatNVTXPath(st), KernelAttributionReplayOnly
	}
	return nil, "", KernelAttributionUnattributed
}

// AnalyzeGraphs decodes cap's journals and computes per-GraphID replay, timing,
// and NVTX/op attribution statistics under opts.
func AnalyzeGraphs(cap *obsprofcore.Capture, opts GraphAnalysisOptions) (GraphBreakdown, error) {
	journals, err := Journals(cap)
	if err != nil {
		return GraphBreakdown{}, err
	}
	maxRecords := opts.MaxRecords
	if maxRecords <= 0 {
		maxRecords = MaxRecords
	}
	journalBytes := opts.JournalBytes
	if journalBytes <= 0 {
		journalBytes = obsprofcore.MaxCaptureInputBytes
	}
	records, err := Decode(journals, maxRecords, journalBytes)
	if err != nil {
		return GraphBreakdown{}, err
	}
	return AnalyzeRecordsGraphs(records, opts), nil
}

// AnalyzeRecordsGraphs computes per-GraphID replay, timing, and NVTX/op
// attribution statistics from records under opts.
func AnalyzeRecordsGraphs(records Records, opts GraphAnalysisOptions) GraphBreakdown {
	originMap := BuildGraphOriginMapFromRecords(records)
	if opts.CaptureOrigin != nil {
		originMap.MergeCaptureOrigins(opts.CaptureOrigin)
	}

	type graphAgg struct {
		graphID             uint32
		journal             string
		attributionStatus   string
		replayNVTXPath      string
		scores              phaseScores
		replayCorrs         map[journalCorrKey]bool
		zeroCorrEnvelopes   int
		envelopeGPUNanos    int64
		totalGPUNanos       int64
		interiorKernelCount int
		capturedCount       int
		replayOnlyCount     int
		unattributedCount   int
		kernels             map[struct {
			kernel   string
			nvtxPath string
			source   string
		}]*struct {
			count      int
			totalNanos int64
		}
		nvtxGroups map[struct {
			nvtxPath string
			source   string
		}]*struct {
			count      int
			totalNanos int64
		}
		loopAcc    *loopPassAccumulator
		replayActs [][]Activity
	}

	addPhaseScore := func(g *graphAgg, p Phase, weight int) {
		g.scores.add(p, weight)
	}

	byGraph := make(map[uint32]*graphAgg)
	seenNodeIDs := make(map[uint64]struct{})
	ensureGraph := func(journal string, graphID uint32) *graphAgg {
		if g := byGraph[graphID]; g != nil {
			return g
		}
		status := GraphAttributionCaptureOutsideWindow
		replayPath := ""
		var origin *GraphOrigin
		if o, ok := originMap.Origin(journal, graphID); ok {
			origin = o
			status = o.AttributionStatus
			replayPath = o.ReplayNVTXPath
		}
		g := &graphAgg{
			graphID:           graphID,
			journal:           journal,
			attributionStatus: status,
			replayNVTXPath:    replayPath,
			replayCorrs:       make(map[journalCorrKey]bool),
			kernels: make(map[struct {
				kernel   string
				nvtxPath string
				source   string
			}]*struct {
				count      int
				totalNanos int64
			}),
			nvtxGroups: make(map[struct {
				nvtxPath string
				source   string
			}]*struct {
				count      int
				totalNanos int64
			}),
		}
		if origin != nil {
			if origin.CaptureWindow != nil && origin.CaptureWindow.NVTXPath != "" {
				addPhaseScore(g, classifyNVTXRange(origin.CaptureWindow.NVTXPath), 10)
			}
			if origin.ReplayNVTXPath != "" {
				addPhaseScore(g, classifyNVTXRange(origin.ReplayNVTXPath), 10)
			}
		}
		anchors := opts.VisitAnchors
		if len(anchors) == 0 && opts.VisitAnchor != nil {
			anchors = []*regexp.Regexp{opts.VisitAnchor}
		}
		if len(anchors) > 0 {
			g.loopAcc = newLoopPassAccumulator(anchors, opts.LoopRange)
		}
		byGraph[graphID] = g
		return g
	}

	var minStart, maxEnd int64
	updateSpan := func(start, end int64) {
		if start <= 0 || end < start {
			return
		}
		if minStart == 0 || start < minStart {
			minStart = start
		}
		if end > maxEnd {
			maxEnd = end
		}
	}

	// Track graph replay envelopes in window.
	for _, env := range records.Graphs {
		if env.GraphID == 0 || env.End <= env.Start {
			continue
		}
		if opts.Keep != nil && !opts.Keep(env.Start, env.End) {
			continue
		}
		updateSpan(env.Start, env.End)
		g := ensureGraph(env.Journal, env.GraphID)
		if env.Correlation != 0 {
			g.replayCorrs[journalCorrKey{env.Journal, env.Correlation}] = true
		} else {
			g.zeroCorrEnvelopes++
		}
		if env.Name != "" {
			addPhaseScore(g, classifyNVTXRange(env.Name), 10)
		}
		g.envelopeGPUNanos += env.End - env.Start
	}

	// Collect kept interior kernel activities and group by replay so positional
	// attribution works cleanly even when GraphNodeID == 0.
	type replayKey struct {
		journal string
		graphID uint32
		corr    uint32
	}
	replays := make(map[replayKey][]Activity)
	for _, a := range records.Activities {
		if a.GraphID == 0 || a.End <= a.Start {
			continue
		}
		if a.Subtype != "" && !strings.EqualFold(a.Subtype, "kernel") {
			continue
		}
		if opts.Keep != nil && !opts.Keep(a.Start, a.End) {
			continue
		}
		updateSpan(a.Start, a.End)
		rk := replayKey{a.Journal, a.GraphID, a.Correlation}
		replays[rk] = append(replays[rk], a)
	}

	// Deterministic replay iteration order.
	rKeys := make([]replayKey, 0, len(replays))
	for rk := range replays {
		rKeys = append(rKeys, rk)
	}
	slices.SortFunc(rKeys, func(a, b replayKey) int {
		return cmp.Or(
			cmp.Compare(a.journal, b.journal),
			cmp.Compare(a.graphID, b.graphID),
			cmp.Compare(a.corr, b.corr),
		)
	})

	var pmIdx *pmSampleIndex
	pmSamples := records.PMSamples
	if len(opts.PMSamples) > 0 {
		pmSamples = opts.PMSamples
	}
	if opts.Roofline {
		pmIdx = newPMSampleIndex(pmSamples)
	}

	for _, rk := range rKeys {
		acts := replays[rk]
		slices.SortFunc(acts, func(a, b Activity) int {
			return cmp.Or(
				cmp.Compare(a.Start, b.Start),
				cmp.Compare(a.Sequence, b.Sequence),
			)
		})
		g := ensureGraph(rk.journal, rk.graphID)
		if rk.corr != 0 {
			g.replayCorrs[journalCorrKey{rk.journal, rk.corr}] = true
		}
		if g.loopAcc != nil {
			g.loopAcc.addReplay(acts)
		}
		if opts.Roofline {
			g.replayActs = append(g.replayActs, acts)
		}
		for idx, a := range acts {
			dur := a.End - a.Start
			g.totalGPUNanos += dur
			g.interiorKernelCount++
			if a.GraphNodeID != 0 {
				seenNodeIDs[a.GraphNodeID] = struct{}{}
			}

			_, nvtxPath, source := originMap.AttributeActivity(a, idx)
			if p, w := kernelPhaseSignal(a); w > 0 {
				addPhaseScore(g, p, w)
			}
			if nvtxPath != "" {
				if p := classifyNVTXRange(nvtxPath); p != "" {
					addPhaseScore(g, p, 5)
				}
			}
			switch source {
			case KernelAttributionCaptureTime:
				g.capturedCount++
			case KernelAttributionReplayOnly:
				g.replayOnlyCount++
			default:
				g.unattributedCount++
			}

			kName := a.Name
			if kName == "" {
				kName = "<unnamed>"
			}
			kk := struct {
				kernel   string
				nvtxPath string
				source   string
			}{kName, nvtxPath, source}
			ka := g.kernels[kk]
			if ka == nil {
				ka = &struct {
					count      int
					totalNanos int64
				}{}
				g.kernels[kk] = ka
			}
			ka.count++
			ka.totalNanos += dur

			groupPath := nvtxPath
			if groupPath == "" {
				groupPath = "<unattributed>"
			}
			gk := struct {
				nvtxPath string
				source   string
			}{groupPath, source}
			ga := g.nvtxGroups[gk]
			if ga == nil {
				ga = &struct {
					count      int
					totalNanos int64
				}{}
				g.nvtxGroups[gk] = ga
			}
			ga.count++
			ga.totalNanos += dur
		}
	}

	var out GraphBreakdown
	if opts.WindowNanos > 0 {
		out.SpanNanos = opts.WindowNanos
	} else if maxEnd > minStart {
		out.SpanNanos = maxEnd - minStart
	}
	out.UniqueGraphNodeCount = len(seenNodeIDs)
	if opts.Roofline {
		out.PMSamples = len(pmSamples)
	}

	phaseAgg := map[Phase]*GraphPhaseSummary{
		PhasePrefill:  {Phase: PhasePrefill},
		PhaseDecode:   {Phase: PhaseDecode},
		PhaseDraft:    {Phase: PhaseDraft},
		PhaseVerify:   {Phase: PhaseVerify},
		PhaseRollback: {Phase: PhaseRollback},
		PhaseMixed:    {Phase: PhaseMixed},
		PhaseUnknown:  {Phase: PhaseUnknown},
	}

	out.Graphs = make([]GraphStat, 0, len(byGraph))
	for _, g := range byGraph {
		replayCount := len(g.replayCorrs) + g.zeroCorrEnvelopes
		if replayCount == 0 && g.interiorKernelCount > 0 {
			replayCount = 1
		}
		totalGPU := g.totalGPUNanos
		if g.interiorKernelCount == 0 {
			totalGPU = g.envelopeGPUNanos
		}
		var meanReplay int64
		if replayCount > 0 {
			meanReplay = totalGPU / int64(replayCount)
		}

		topKernels := make([]GraphInteriorKernelStat, 0, len(g.kernels))
		for kk, ka := range g.kernels {
			var pct float64
			if totalGPU > 0 {
				pct = float64(ka.totalNanos) * 100 / float64(totalGPU)
			}
			topKernels = append(topKernels, GraphInteriorKernelStat{
				Kernel:     kk.kernel,
				NVTXPath:   kk.nvtxPath,
				Source:     kk.source,
				Count:      ka.count,
				TotalNanos: ka.totalNanos,
				MeanNanos:  ka.totalNanos / int64(ka.count),
				GraphPct:   pct,
			})
		}
		slices.SortFunc(topKernels, func(a, b GraphInteriorKernelStat) int {
			return cmp.Or(
				cmp.Compare(b.TotalNanos, a.TotalNanos),
				cmp.Compare(b.Count, a.Count),
				cmp.Compare(a.Kernel, b.Kernel),
				cmp.Compare(a.NVTXPath, b.NVTXPath),
			)
		})
		if opts.Top > 0 && len(topKernels) > opts.Top {
			topKernels = topKernels[:opts.Top]
		}

		topGroups := make([]GraphNVTXGroupStat, 0, len(g.nvtxGroups))
		for gk, ga := range g.nvtxGroups {
			var pct float64
			if totalGPU > 0 {
				pct = float64(ga.totalNanos) * 100 / float64(totalGPU)
			}
			topGroups = append(topGroups, GraphNVTXGroupStat{
				NVTXPath:    gk.nvtxPath,
				Source:      gk.source,
				KernelCount: ga.count,
				TotalNanos:  ga.totalNanos,
				MeanNanos:   ga.totalNanos / int64(ga.count),
				GraphPct:    pct,
			})
		}
		slices.SortFunc(topGroups, func(a, b GraphNVTXGroupStat) int {
			return cmp.Or(
				cmp.Compare(b.TotalNanos, a.TotalNanos),
				cmp.Compare(b.KernelCount, a.KernelCount),
				cmp.Compare(a.NVTXPath, b.NVTXPath),
			)
		})
		if opts.Top > 0 && len(topGroups) > opts.Top {
			topGroups = topGroups[:opts.Top]
		}

		phase := classifyGraphPhase(g.scores)
		ps := phaseAgg[phase]
		ps.Graphs++
		ps.Replays += replayCount
		ps.GPUNanos += totalGPU

		loopPasses := g.loopAcc.finalize(totalGPU)
		var nodeRoofline []NodeRoofline
		var passRoofline *PassRoofline
		if opts.Roofline {
			nodeRoofline, passRoofline = buildGraphPMRoofline(pmIdx, g.replayActs, originMap, loopPasses, totalGPU, opts.Top)
		}

		stat := GraphStat{
			GraphID:               g.graphID,
			Phase:                 phase,
			AttributionStatus:     g.attributionStatus,
			ReplayNVTXPath:        g.replayNVTXPath,
			ReplayCount:           replayCount,
			TotalGPUNanos:         totalGPU,
			MeanReplayNanos:       meanReplay,
			InteriorKernelCount:   g.interiorKernelCount,
			CapturedInWindowCount: g.capturedCount,
			ReplayOnlyCount:       g.replayOnlyCount,
			UnattributedCount:     g.unattributedCount,
			TopKernels:            topKernels,
			TopNVTXGroups:         topGroups,
			LoopPasses:            loopPasses,
			NodeRoofline:          nodeRoofline,
			PassRoofline:          passRoofline,
		}
		out.Graphs = append(out.Graphs, stat)
		out.TotalGraphs++
		out.TotalReplays += replayCount
		out.TotalGPUNanos += totalGPU
		if g.attributionStatus == GraphAttributionCapturedInWindow {
			out.CapturedInWindowCount++
		} else {
			out.ReplayOnlyCount++
		}
	}

	if out.TotalGraphs > 0 {
		for _, ps := range phaseAgg {
			ps.GPUMS = float64(ps.GPUNanos) / 1e6
		}
		out.Phases = []GraphPhaseSummary{
			*phaseAgg[PhasePrefill],
			*phaseAgg[PhaseDecode],
		}
		for _, p := range []Phase{PhaseDraft, PhaseVerify, PhaseRollback, PhaseMixed, PhaseUnknown} {
			if phaseAgg[p].Graphs > 0 {
				out.Phases = append(out.Phases, *phaseAgg[p])
			}
		}
	}

	slices.SortFunc(out.Graphs, func(a, b GraphStat) int {
		return cmp.Or(
			cmp.Compare(b.TotalGPUNanos, a.TotalGPUNanos),
			cmp.Compare(b.ReplayCount, a.ReplayCount),
			cmp.Compare(a.GraphID, b.GraphID),
		)
	})

	return out
}

func classifyGraphPhase(scores phaseScores) Phase {
	if scores.hasSpec() {
		return scores.phase()
	}
	if scores.prefill > 0 && scores.decode > 0 {
		lo, hi := min(scores.prefill, scores.decode), max(scores.prefill, scores.decode)
		if lo*4 >= hi {
			return PhaseMixed
		}
	}
	return scoreToPhase(scores.prefill, scores.decode)
}
