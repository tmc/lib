package main

import (
	"encoding/json"
	"sort"
)

const (
	driverCBIDCuGraphLaunch         = 514
	driverCBIDCuGraphLaunchPTSZ     = 515
	runtimeCBIDCudaGraphLaunch      = 311
	runtimeCBIDCudaGraphLaunchPTSZ  = 312
	graphCompletenessOff            = "off"
	graphCompletenessUnrecorded     = "unrecorded"
	graphCompletenessPartial        = "partial"
	graphCompletenessComplete       = "complete"
	graphAttributionSourceNone      = "none"
	graphAttributionSourceKernel    = "kernel"
	graphAttributionSourceGraph     = "graph_trace"
	graphAttributionSourceBoth      = "both"
)

// GraphReplayAttribution summarizes per-graph and per-node durations from
// CUPTI activity records alongside explicit launch-vs-timed coverage.
// Completeness never reports "complete" when no timed graph launches were
// recorded, and counts report 0 when graph tracing is off.
type GraphReplayAttribution struct {
	Mode                 string               `json:"mode"`
	AttributionSource    string               `json:"attribution_source"`
	GraphLaunchesSeen    uint64               `json:"graph_launches_seen"`
	GraphLaunchesTimed   uint64               `json:"graph_launches_timed"`
	KernelNodesSeen      uint64               `json:"kernel_nodes_seen"`
	KernelNodesTimed     uint64               `json:"kernel_nodes_timed"`
	ZeroTimestampRecords uint64               `json:"zero_timestamp_records,omitempty"`
	Completeness         string               `json:"completeness"`
	Graphs               []GraphReplaySummary `json:"graphs,omitempty"`
	Nodes                []GraphNodeSummary   `json:"nodes,omitempty"`
}

// GraphReplaySummary reports the replay count and duration envelope for one
// CUDA graph ID.
type GraphReplaySummary struct {
	GraphID            uint32 `json:"graph_id"`
	Source             string `json:"source"`
	LaunchesSeen       uint64 `json:"launches_seen"`
	LaunchesTimed      uint64 `json:"launches_timed"`
	TotalDurationNanos uint64 `json:"total_duration_nanos"`
	MinDurationNanos   uint64 `json:"min_duration_nanos,omitempty"`
	MaxDurationNanos   uint64 `json:"max_duration_nanos,omitempty"`
}

// GraphNodeSummary reports per-node execution counts, module attribution, and
// duration statistics for one kernel node inside a CUDA graph.
type GraphNodeSummary struct {
	GraphID            uint32 `json:"graph_id"`
	GraphNodeID        uint64 `json:"graph_node_id"`
	Name               string `json:"name,omitempty"`
	ModuleID           uint32 `json:"module_id,omitempty"`
	Source             string `json:"source"`
	ExecutionsSeen     uint64 `json:"executions_seen"`
	ExecutionsTimed    uint64 `json:"executions_timed"`
	TotalDurationNanos uint64 `json:"total_duration_nanos"`
	MinDurationNanos   uint64 `json:"min_duration_nanos,omitempty"`
	MaxDurationNanos   uint64 `json:"max_duration_nanos,omitempty"`
}

func isGraphLaunchAPI(api captureAPI) bool {
	switch api.Domain {
	case "driver":
		return api.CallbackID == driverCBIDCuGraphLaunch || api.CallbackID == driverCBIDCuGraphLaunchPTSZ
	case "runtime":
		return api.CallbackID == runtimeCBIDCudaGraphLaunch || api.CallbackID == runtimeCBIDCudaGraphLaunchPTSZ
	default:
		return false
	}
}

func summarizeGraphReplayAttribution(capability json.RawMessage, activities []captureActivity, apis []captureAPI) *GraphReplayAttribution {
	mode := "off"
	if m, ok := captureGraphTraceMode(capability); ok && m != "" {
		mode = string(m)
	}
	out := &GraphReplayAttribution{
		Mode:              mode,
		AttributionSource: graphAttributionSourceNone,
		Completeness:      graphCompletenessUnrecorded,
	}
	if mode == "off" && len(activities) == 0 && len(apis) == 0 {
		out.Completeness = graphCompletenessOff
		return out
	}

	type launchKey struct {
		process     uint64
		correlation uint32
		ordinal     uint64
	}
	seenLaunches := make(map[launchKey]bool)
	timedLaunches := make(map[launchKey]bool)
	var unkeyedLaunches uint64

	for _, api := range apis {
		if !isGraphLaunchAPI(api) || api.ReturnValue != 0 {
			continue
		}
		if api.Correlation != 0 {
			seenLaunches[launchKey{process: uint64(api.ProcessID), correlation: api.Correlation}] = true
		} else {
			unkeyedLaunches++
			seenLaunches[launchKey{ordinal: unkeyedLaunches}] = true
		}
	}

	type replaySpan struct {
		graphID uint32
		seen    bool
		timed   bool
		minS    uint64
		maxE    uint64
		dur     uint64
		source  string
	}
	replays := make(map[launchKey]*replaySpan)

	type graphAcc struct {
		summary     GraphReplaySummary
		hasKernel   bool
		hasEnvelope bool
	}
	graphs := make(map[uint32]*graphAcc)

	type nodeKey struct {
		graphID uint32
		nodeID  uint64
	}
	nodes := make(map[nodeKey]*GraphNodeSummary)

	var hasKernelSource, hasGraphSource bool
	for _, a := range activities {
		switch a.Subtype {
		case "graph_trace":
			hasGraphSource = true
			valid := a.Valid && a.Start != 0 && a.End != 0 && a.End >= a.Start
			if !valid {
				out.ZeroTimestampRecords++
			}
			var key launchKey
			if a.Correlation != 0 {
				key = launchKey{process: a.Process, correlation: a.Correlation}
			} else {
				unkeyedLaunches++
				key = launchKey{ordinal: unkeyedLaunches}
			}
			seenLaunches[key] = true
			if _, ok := seenLaunches[launchKey{process: 0, correlation: a.Correlation}]; ok && a.Correlation != 0 {
				delete(seenLaunches, launchKey{process: 0, correlation: a.Correlation})
			}
			sp := replays[key]
			if sp == nil {
				sp = &replaySpan{graphID: a.GraphID, seen: true, source: graphAttributionSourceGraph}
				replays[key] = sp
			}
			if a.GraphID != 0 {
				sp.graphID = a.GraphID
			}
			sp.source = mergeSource(sp.source, graphAttributionSourceGraph)
			if valid {
				timedLaunches[key] = true
				d := a.End - a.Start
				sp.timed = true
				sp.dur += d
			}

		case "kernel":
			if a.GraphID == 0 && a.GraphNodeID == 0 {
				continue
			}
			hasKernelSource = true
			out.KernelNodesSeen++
			valid := a.Valid && a.Start != 0 && a.End != 0 && a.End >= a.Start
			if !valid {
				out.ZeroTimestampRecords++
			} else {
				out.KernelNodesTimed++
			}
			var key launchKey
			if a.Correlation != 0 {
				key = launchKey{process: a.Process, correlation: a.Correlation}
				if _, ok := seenLaunches[launchKey{process: 0, correlation: a.Correlation}]; ok {
					delete(seenLaunches, launchKey{process: 0, correlation: a.Correlation})
				}
			} else {
				unkeyedLaunches++
				key = launchKey{ordinal: unkeyedLaunches}
			}
			seenLaunches[key] = true
			sp := replays[key]
			if sp == nil {
				sp = &replaySpan{graphID: a.GraphID, seen: true, source: graphAttributionSourceKernel}
				replays[key] = sp
			}
			if a.GraphID != 0 {
				sp.graphID = a.GraphID
			}
			sp.source = mergeSource(sp.source, graphAttributionSourceKernel)
			if valid {
				timedLaunches[key] = true
				d := a.End - a.Start
				if !sp.timed || a.Start < sp.minS {
					sp.minS = a.Start
				}
				if !sp.timed || a.End > sp.maxE {
					sp.maxE = a.End
				}
				sp.timed = true
				_ = d
			}

			nk := nodeKey{graphID: a.GraphID, nodeID: a.GraphNodeID}
			ns := nodes[nk]
			if ns == nil {
				ns = &GraphNodeSummary{
					GraphID:     a.GraphID,
					GraphNodeID: a.GraphNodeID,
					Name:        a.Name,
					ModuleID:    a.ModuleID,
					Source:      graphAttributionSourceKernel,
				}
				nodes[nk] = ns
			}
			if ns.Name == "" && a.Name != "" {
				ns.Name = a.Name
			}
			if ns.ModuleID == 0 && a.ModuleID != 0 {
				ns.ModuleID = a.ModuleID
			}
			ns.ExecutionsSeen++
			if valid {
				d := a.End - a.Start
				ns.ExecutionsTimed++
				ns.TotalDurationNanos += d
				if ns.MinDurationNanos == 0 || d < ns.MinDurationNanos {
					ns.MinDurationNanos = d
				}
				if d > ns.MaxDurationNanos {
					ns.MaxDurationNanos = d
				}
			}
		}
	}

	// Reconcile process=0 API launch keys with process-stamped activity keys
	// sharing the same non-zero correlation ID.
	byCorr := make(map[uint32]bool, len(replays))
	for k := range replays {
		if k.correlation != 0 {
			byCorr[k.correlation] = true
		}
	}
	for k := range seenLaunches {
		if k.correlation != 0 && byCorr[k.correlation] {
			// Ensure a launch seen via both API (with ProcessID) and activity
			// (with Process) is counted once per correlation ID when one of the
			// two had a different PID representation.
			for rk := range replays {
				if rk.correlation == k.correlation && rk != k {
					delete(seenLaunches, k)
					break
				}
			}
		}
	}

	for _, sp := range replays {
		ga := graphs[sp.graphID]
		if ga == nil {
			ga = &graphAcc{
				summary: GraphReplaySummary{
					GraphID: sp.graphID,
					Source:  sp.source,
				},
			}
			graphs[sp.graphID] = ga
		}
		ga.summary.Source = mergeSource(ga.summary.Source, sp.source)
		ga.summary.LaunchesSeen++
		if sp.timed {
			ga.summary.LaunchesTimed++
			dur := sp.dur
			if dur == 0 && sp.maxE >= sp.minS {
				dur = sp.maxE - sp.minS
			}
			ga.summary.TotalDurationNanos += dur
			if ga.summary.MinDurationNanos == 0 || dur < ga.summary.MinDurationNanos {
				ga.summary.MinDurationNanos = dur
			}
			if dur > ga.summary.MaxDurationNanos {
				ga.summary.MaxDurationNanos = dur
			}
		}
	}

	switch {
	case hasKernelSource && hasGraphSource:
		out.AttributionSource = graphAttributionSourceBoth
	case hasKernelSource:
		out.AttributionSource = graphAttributionSourceKernel
	case hasGraphSource:
		out.AttributionSource = graphAttributionSourceGraph
	default:
		out.AttributionSource = graphAttributionSourceNone
	}

	out.GraphLaunchesSeen = uint64(len(seenLaunches))
	out.GraphLaunchesTimed = uint64(len(timedLaunches))

	if len(graphs) > 0 {
		out.Graphs = make([]GraphReplaySummary, 0, len(graphs))
		for _, ga := range graphs {
			out.Graphs = append(out.Graphs, ga.summary)
		}
		sort.Slice(out.Graphs, func(i, j int) bool {
			return out.Graphs[i].GraphID < out.Graphs[j].GraphID
		})
	}
	if len(nodes) > 0 {
		out.Nodes = make([]GraphNodeSummary, 0, len(nodes))
		for _, ns := range nodes {
			out.Nodes = append(out.Nodes, *ns)
		}
		sort.Slice(out.Nodes, func(i, j int) bool {
			if out.Nodes[i].GraphID != out.Nodes[j].GraphID {
				return out.Nodes[i].GraphID < out.Nodes[j].GraphID
			}
			return out.Nodes[i].GraphNodeID < out.Nodes[j].GraphNodeID
		})
	}

	switch {
	case mode == "off" && out.GraphLaunchesSeen == 0 && out.KernelNodesSeen == 0:
		out.Completeness = graphCompletenessOff
	case out.GraphLaunchesTimed == 0:
		out.Completeness = graphCompletenessUnrecorded
	case out.GraphLaunchesTimed < out.GraphLaunchesSeen || out.KernelNodesTimed < out.KernelNodesSeen || out.ZeroTimestampRecords > 0:
		out.Completeness = graphCompletenessPartial
	default:
		out.Completeness = graphCompletenessComplete
	}
	return out
}

func mergeSource(a, b string) string {
	if a == "" || a == graphAttributionSourceNone {
		return b
	}
	if b == "" || b == graphAttributionSourceNone || a == b {
		return a
	}
	return graphAttributionSourceBoth
}
