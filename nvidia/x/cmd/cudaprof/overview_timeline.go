package main

import (
	"encoding/json"
	"fmt"
	"html/template"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	timelineSignificantGapNanos = int64(1_000_000) // 1 ms
	timelineMaxScopes           = 4000
	timelineMaxKernels          = 12000
	timelineMaxGaps             = 500

	htmlMaxNodeChildren = 200
	htmlMaxNodeRefs     = 50
	htmlMaxNodeUnions   = 50
	htmlMaxRawRows      = 500
)

type overviewTimeline struct {
	Empty          bool                        `json:"empty"`
	OriginNanos    int64                       `json:"origin_ns"`
	SpanNanos      int64                       `json:"span_ns"`
	MultiDevice    bool                        `json:"multi_device,omitempty"`
	WorldSize      int                         `json:"world_size,omitempty"`
	Downsampled    bool                        `json:"downsampled,omitempty"`
	Summary        timelineSummary             `json:"summary"`
	Ranks          []timelineRankStat          `json:"ranks,omitempty"`
	SkewEvents     []timelineSkewEvent         `json:"skew_events,omitempty"`
	Scopes         []timelineScope             `json:"scopes"`
	MaxDepth       int                         `json:"max_depth"`
	GoBuild        *hostGoBuild                `json:"go_build,omitempty"`
	HostLabel      string                      `json:"host_label,omitempty"`
	HostLang       string                      `json:"host_lang,omitempty"`
	HostLaneLabels []string                    `json:"host_lane_labels,omitempty"`
	HostProcesses  []hostProcessInfo           `json:"host_processes,omitempty"`
	HostSpans      []hostTimelineSpan          `json:"host_spans,omitempty"`
	HostMaxDepth   int                         `json:"host_max_depth,omitempty"`
	Sources        map[string]hostCodeSite     `json:"sources,omitempty"`
	Streams        []timelineStream            `json:"streams"`
	Gaps           []timelineGap               `json:"gaps"`
	Tokens         []timelineTokenJump         `json:"tokens"`
	PMSampling     *timeline.PMSamplingSummary `json:"pm_sampling,omitempty"`
}

type timelineSummary struct {
	// KernelCount is the historical count of all timeline activities.
	// Keep the wire field intact. Only native records retain subtypes.
	Launches          int     `json:"-"`
	Copies            int     `json:"-"`
	OtherActivities   int     `json:"-"`
	SpanNanos         int64   `json:"span_ns"`
	SpanText          string  `json:"span_text"`
	GPUActiveNanos    int64   `json:"gpu_active_ns"`
	GPUActivePct      float64 `json:"gpu_active_pct"`
	GPUIdlePct        float64 `json:"gpu_idle_pct"`
	HasGPUUtilization bool    `json:"has_gpu_utilization"`
	LargestGapNanos   int64   `json:"largest_gap_ns"`
	LargestGapText    string  `json:"largest_gap_text"`
	SignificantGaps   int     `json:"significant_gaps"`
	MaxSkewNanos      int64   `json:"max_skew_ns,omitempty"`
	MaxSkewText       string  `json:"max_skew_text,omitempty"`
	MaxSkewStraggler  string  `json:"max_skew_straggler,omitempty"`
	SkewBarrierCount  int     `json:"skew_barrier_count,omitempty"`
	TokenCount        int     `json:"token_count"`
	BatchCount        int     `json:"batch_count"`
	KernelCount       int     `json:"kernel_count"`
	RenderedKernels   int     `json:"rendered_kernels"`
	ScopeCount        int     `json:"scope_count"`
	RenderedScopes    int     `json:"rendered_scopes"`
}

type timelineScope struct {
	Name    string `json:"name"`
	Label   string `json:"label"`
	Kind    string `json:"kind"` // "batch", "token", "phase", "nvtx"
	Start   int64  `json:"start_ns"`
	End     int64  `json:"end_ns"`
	Depth   int    `json:"depth"`
	Process uint32 `json:"process,omitempty"`
	Thread  uint32 `json:"thread,omitempty"`
	Parent  string `json:"parent,omitempty"`
	RefID   string `json:"ref_id,omitempty"`
	SiteID  string `json:"site_id,omitempty"`
}

type timelineStream struct {
	Device      uint32           `json:"device"`
	Stream      uint32           `json:"stream"`
	Process     uint32           `json:"process,omitempty"`
	ProcessName string           `json:"process_name,omitempty"`
	Journal     string           `json:"-"`
	TPRank      *int             `json:"tp_rank,omitempty"`
	Label       string           `json:"label"`
	Kernels     []timelineKernel `json:"kernels"`
}

type timelineKernel struct {
	Name   string `json:"name"`
	Family string `json:"family"` // "gemm", "attn", "norm", "elem", "comm", "mem", "other"
	Start  int64  `json:"start_ns"`
	End    int64  `json:"end_ns"`
	Count  int    `json:"count,omitempty"`
	Parent string `json:"parent,omitempty"`
	RefID  string `json:"ref_id,omitempty"`
	SiteID string `json:"site_id,omitempty"`
}

type timelineGap struct {
	Device uint32 `json:"device"`
	Start  int64  `json:"start_ns"`
	End    int64  `json:"end_ns"`
	Nanos  int64  `json:"duration_ns"`
	Label  string `json:"label"`
}

type timelineTokenJump struct {
	Label string `json:"label"`
	Kind  string `json:"kind"` // "observed", "inferred", "nvtx"
	Start int64  `json:"start_ns"`
	End   int64  `json:"end_ns"`
	RefID string `json:"ref_id,omitempty"`
}

type rawInterval struct {
	start int64
	end   int64
}

type deviceStreamKey struct {
	process    uint64
	generation uint64
	journal    string
	device     uint32
	stream     uint32
}

// buildOverviewTimeline constructs a bounded, deterministic timeline model
// from decoded journal records, overview report, and submission correlations.
// Empty or refused captures yield an Empty timeline.
func buildOverviewTimeline(records timeline.Records, report cudaprof.OverviewReport, links []timeline.Correlation) overviewTimeline {
	return buildOverviewTimelineWithCapture(nil, records, report, links, nil)
}

func buildOverviewTimelineWithHost(records timeline.Records, report cudaprof.OverviewReport, links []timeline.Correlation, host *overviewHostData) overviewTimeline {
	return buildOverviewTimelineWithCapture(nil, records, report, links, host)
}

func buildOverviewTimelineWithCapture(cap *cudaprof.Capture, records timeline.Records, report cudaprof.OverviewReport, links []timeline.Correlation, host *overviewHostData) overviewTimeline {
	rawScopes := make([]timelineScope, 0, len(records.Ranges))
	var minStart, maxEnd int64
	hasTime := false
	updateBounds := func(start, end int64) {
		if !hasTime {
			minStart, maxEnd = start, end
			hasTime = true
			return
		}
		if start < minStart {
			minStart = start
		}
		if end > maxEnd {
			maxEnd = end
		}
	}

	batchCount := 0
	nvtxTokenJumps := make([]timelineTokenJump, 0)
	for i, r := range records.Ranges {
		if r.Start < 0 || r.End <= r.Start {
			continue
		}
		updateBounds(r.Start, r.End)
		kind := classifyScopeKind(r.Name)
		label := formatScopeLabel(r.Name)
		refID := overviewRefID(cudaprof.Reference{Journal: r.Journal, Kind: "range", Index: i})
		siteID := ""
		if host != nil {
			siteID = host.ScopeSites[r.Name]
		}
		if kind == "batch" {
			batchCount++
		}
		if kind == "token" {
			nvtxTokenJumps = append(nvtxTokenJumps, timelineTokenJump{
				Label: label,
				Kind:  "nvtx",
				Start: r.Start,
				End:   r.End,
				RefID: refID,
			})
		}
		rawScopes = append(rawScopes, timelineScope{
			Name:    r.Name,
			Label:   label,
			Kind:    kind,
			Start:   r.Start,
			End:     r.End,
			Process: r.Process,
			Thread:  r.Thread,
			RefID:   refID,
			SiteID:  siteID,
		})
	}

	journalProc := make(map[string]processKey, len(records.Journals))
	for _, j := range records.Journals {
		if j.Name != "" && j.Process != 0 {
			journalProc[j.Name] = processKey{process: j.Process, generation: j.Generation}
		}
	}
	type procIdent struct {
		process    uint64
		generation uint64
		journal    string
	}
	activeProcs := make(map[procIdent]bool)
	for _, a := range records.Activities {
		if a.Start < 0 || a.End <= a.Start {
			continue
		}
		if pk, ok := journalProc[a.Journal]; ok && pk.process != 0 {
			activeProcs[procIdent{process: pk.process, generation: pk.generation}] = true
		} else if a.Journal != "" {
			activeProcs[procIdent{journal: a.Journal}] = true
		}
	}
	multiProcess := len(activeProcs) > 1
	procNames := captureProcessNames(cap)

	deviceIntervals := make(map[uint32][]rawInterval)
	streamMap := make(map[deviceStreamKey][]timelineKernel)
	totalKernels := 0
	var launches, copies int

	for i, a := range records.Activities {
		if a.Start < 0 || a.End <= a.Start {
			continue
		}
		updateBounds(a.Start, a.End)
		totalKernels++
		switch a.Subtype {
		case "kernel":
			launches++
		case "memcpy":
			copies++
		}
		deviceIntervals[a.Device] = append(deviceIntervals[a.Device], rawInterval{start: a.Start, end: a.End})

		parent := ""
		if i < len(links) && links[i].Range >= 0 && links[i].Range < len(records.Ranges) {
			parent = formatScopeLabel(records.Ranges[links[i].Range].Name)
		}
		refID := overviewRefID(cudaprof.Reference{Journal: a.Journal, Kind: "activity", Index: i})
		demName := demangleKernelName(a.Name)
		siteID := ""
		if host != nil {
			siteID = host.KernelSites[a.Name]
			if siteID == "" {
				siteID = host.KernelSites[demName]
			}
		}
		key := deviceStreamKey{device: a.Device, stream: a.Stream}
		if multiProcess {
			pk := journalProc[a.Journal]
			key.process = pk.process
			key.generation = pk.generation
			key.journal = a.Journal
		}
		streamMap[key] = append(streamMap[key], timelineKernel{
			Name:   demName,
			Family: classifyOverviewKernelFamily(a.Subtype, demName),
			Start:  a.Start,
			End:    a.End,
			Count:  1,
			Parent: parent,
			RefID:  refID,
			SiteID: siteID,
		})
	}

	if !hasTime || maxEnd <= minStart {
		return overviewTimeline{
			Empty:   true,
			Scopes:  []timelineScope{},
			Streams: []timelineStream{},
			Gaps:    []timelineGap{},
			Tokens:  []timelineTokenJump{},
		}
	}

	tl := finalizeOverviewTimeline(minStart, maxEnd, rawScopes, streamMap, deviceIntervals, totalKernels, batchCount, report, nvtxTokenJumps, multiProcess, procNames)
	tl.Summary.Launches = launches
	tl.Summary.Copies = copies
	tl.Summary.OtherActivities = totalKernels - launches - copies
	tl.attachHostData(host)
	var mr *multiRankInfo
	if host != nil && host.MultiRank != nil {
		mr = host.MultiRank
	} else if tl.MultiDevice || multiProcess {
		mr = resolveMultiRankFromRecords(cap, records, nil)
	}
	if mr != nil && mr.active() {
		tl.attachMultiRank(mr, records, links)
	}
	tl.PMSampling = records.PMSamplingSummary()
	return tl
}

// buildOverviewTimelineFromResult builds a fallback timeline from result.Raw
// and result.Overview when full timeline.Records were not passed (for example
// in unit tests calling writeOverviewHTML directly).
func buildOverviewTimelineFromResult(result overviewResult) overviewTimeline {
	if len(result.Raw) == 0 {
		return overviewTimeline{
			Empty:   true,
			Scopes:  []timelineScope{},
			Streams: []timelineStream{},
			Gaps:    []timelineGap{},
			Tokens:  []timelineTokenJump{},
		}
	}

	rawScopes := make([]timelineScope, 0)
	streamMap := make(map[deviceStreamKey][]timelineKernel)
	deviceIntervals := make(map[uint32][]rawInterval)
	nvtxTokenJumps := make([]timelineTokenJump, 0)

	var minStart, maxEnd int64
	hasTime := false
	updateBounds := func(start, end int64) {
		if !hasTime {
			minStart, maxEnd = start, end
			hasTime = true
			return
		}
		if start < minStart {
			minStart = start
		}
		if end > maxEnd {
			maxEnd = end
		}
	}

	totalKernels := 0
	batchCount := 0
	for _, r := range result.Raw {
		if r.Start < 0 || r.End <= r.Start {
			continue
		}
		refID := overviewRefID(r.Reference)
		switch r.Reference.Kind {
		case "range":
			updateBounds(r.Start, r.End)
			kind := classifyScopeKind(r.Name)
			label := formatScopeLabel(r.Name)
			if kind == "batch" {
				batchCount++
			}
			if kind == "token" {
				nvtxTokenJumps = append(nvtxTokenJumps, timelineTokenJump{
					Label: label,
					Kind:  "nvtx",
					Start: r.Start,
					End:   r.End,
					RefID: refID,
				})
			}
			rawScopes = append(rawScopes, timelineScope{
				Name:    r.Name,
				Label:   label,
				Kind:    kind,
				Start:   r.Start,
				End:     r.End,
				Process: r.Process,
				Thread:  r.Thread,
				RefID:   refID,
			})
		case "activity":
			updateBounds(r.Start, r.End)
			totalKernels++
			deviceIntervals[0] = append(deviceIntervals[0], rawInterval{start: r.Start, end: r.End})
			key := deviceStreamKey{device: 0, stream: 0}
			demName := demangleKernelName(r.Name)
			streamMap[key] = append(streamMap[key], timelineKernel{
				Name:   demName,
				Family: classifyOverviewKernelFamily("kernel", demName),
				Start:  r.Start,
				End:    r.End,
				Count:  1,
				RefID:  refID,
			})
		}
	}

	if !hasTime || maxEnd <= minStart {
		return overviewTimeline{
			Empty:   true,
			Scopes:  []timelineScope{},
			Streams: []timelineStream{},
			Gaps:    []timelineGap{},
			Tokens:  []timelineTokenJump{},
		}
	}

	return finalizeOverviewTimeline(minStart, maxEnd, rawScopes, streamMap, deviceIntervals, totalKernels, batchCount, result.Overview, nvtxTokenJumps, false, processNameTable{})
}

func finalizeOverviewTimeline(
	origin, maxEnd int64,
	rawScopes []timelineScope,
	streamMap map[deviceStreamKey][]timelineKernel,
	deviceIntervals map[uint32][]rawInterval,
	totalKernels int,
	batchCount int,
	report cudaprof.OverviewReport,
	nvtxTokenJumps []timelineTokenJump,
	multiProcess bool,
	procNames processNameTable,
) overviewTimeline {
	span := maxEnd - origin
	multiDevice := len(deviceIntervals) > 1
	downsampled := false

	// Cap scopes deterministically if huge.
	scopeCount := len(rawScopes)
	if len(rawScopes) > timelineMaxScopes {
		downsampled = true
		rawScopes = capScopes(rawScopes, timelineMaxScopes)
	}

	// Sort scopes deterministically: start asc, end desc (parents before children).
	sort.Slice(rawScopes, func(i, j int) bool {
		a, b := rawScopes[i], rawScopes[j]
		if a.Start != b.Start {
			return a.Start < b.Start
		}
		if a.End != b.End {
			return a.End > b.End
		}
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		if a.Process != b.Process {
			return a.Process < b.Process
		}
		if a.Thread != b.Thread {
			return a.Thread < b.Thread
		}
		return a.RefID < b.RefID
	})

	// Stack scopes by depth and infer parent scope names for nested ranges.
	type activeLane struct {
		end   int64
		label string
	}
	var lanes []activeLane
	maxDepth := 0
	for i := range rawScopes {
		s := &rawScopes[i]
		depth := -1
		for d := range lanes {
			if lanes[d].end <= s.Start {
				depth = d
				break
			}
		}
		if depth == -1 {
			depth = len(lanes)
			lanes = append(lanes, activeLane{})
		}
		if depth > 0 && lanes[depth-1].end >= s.End {
			s.Parent = lanes[depth-1].label
		}
		lanes[depth] = activeLane{end: s.End, label: s.Label}
		s.Depth = depth
		s.Start -= origin
		s.End -= origin
		if depth+1 > maxDepth {
			maxDepth = depth + 1
		}
	}

	// Build sorted stream list and downsample per stream if needed.
	keys := make([]deviceStreamKey, 0, len(streamMap))
	pidGens := make(map[uint64]map[uint64]bool)
	for k := range streamMap {
		keys = append(keys, k)
		if multiProcess && k.process != 0 {
			if pidGens[k.process] == nil {
				pidGens[k.process] = make(map[uint64]bool)
			}
			pidGens[k.process][k.generation] = true
		}
	}
	procLabelForKey := func(k deviceStreamKey) (display, label string) {
		display = procNames.displayName(k.process, k.generation)
		if display != "" {
			return display, display
		}
		if k.process != 0 {
			return "", formatProcessRankName(k.process, k.generation, len(pidGens[k.process]) > 1)
		}
		if k.journal != "" {
			return "", k.journal
		}
		return "", fmt.Sprintf("GPU %d", k.device)
	}
	sort.Slice(keys, func(i, j int) bool {
		if multiProcess {
			_, li := procLabelForKey(keys[i])
			_, lj := procLabelForKey(keys[j])
			if li != lj {
				return li < lj
			}
			if keys[i].process != keys[j].process {
				return keys[i].process < keys[j].process
			}
			if keys[i].generation != keys[j].generation {
				return keys[i].generation < keys[j].generation
			}
			if keys[i].journal != keys[j].journal {
				return keys[i].journal < keys[j].journal
			}
		}
		if keys[i].device != keys[j].device {
			return keys[i].device < keys[j].device
		}
		return keys[i].stream < keys[j].stream
	})

	streams := make([]timelineStream, 0, len(keys))
	renderedKernels := 0
	for _, k := range keys {
		ks := streamMap[k]
		sort.Slice(ks, func(i, j int) bool {
			a, b := ks[i], ks[j]
			if a.Start != b.Start {
				return a.Start < b.Start
			}
			if a.End != b.End {
				return a.End < b.End
			}
			if a.Name != b.Name {
				return a.Name < b.Name
			}
			return a.RefID < b.RefID
		})
		// Convert to relative timestamps.
		for i := range ks {
			ks[i].Start -= origin
			ks[i].End -= origin
		}
		if totalKernels > timelineMaxKernels && len(ks) > 16 {
			budget := (len(ks) * timelineMaxKernels) / totalKernels
			if budget < 16 {
				budget = 16
			}
			if len(ks) > budget {
				ks = coalesceKernels(ks, budget)
				downsampled = true
			}
		}
		renderedKernels += len(ks)
		var label, procName string
		if multiProcess {
			var procLabel string
			procName, procLabel = procLabelForKey(k)
			if multiDevice {
				label = fmt.Sprintf("%s (GPU %d) · S%d", procLabel, k.device, k.stream)
			} else {
				label = fmt.Sprintf("%s · S%d", procLabel, k.stream)
			}
		} else {
			label = fmt.Sprintf("GPU %d · Stream %d", k.device, k.stream)
			if !multiDevice {
				label = fmt.Sprintf("GPU Stream %d", k.stream)
			}
		}
		streams = append(streams, timelineStream{
			Device:      k.device,
			Stream:      k.stream,
			Process:     uint32(k.process),
			ProcessName: procName,
			Journal:     k.journal,
			Label:       label,
			Kernels:     ks,
		})
	}

	// Compute GPU busy union and idle gaps per device.
	deviceIDs := make([]uint32, 0, len(deviceIntervals))
	for dev := range deviceIntervals {
		deviceIDs = append(deviceIDs, dev)
	}
	sort.Slice(deviceIDs, func(i, j int) bool { return deviceIDs[i] < deviceIDs[j] })

	var gaps []timelineGap
	var largestGap int64
	var singleDeviceBusy int64
	for _, dev := range deviceIDs {
		merged := mergeRawIntervals(deviceIntervals[dev])
		var busy int64
		for _, iv := range merged {
			busy += iv.end - iv.start
		}
		if !multiDevice {
			singleDeviceBusy = busy
		}
		for i := 1; i < len(merged); i++ {
			gStart := merged[i-1].end
			gEnd := merged[i].start
			dur := gEnd - gStart
			if dur <= 0 {
				continue
			}
			if dur > largestGap {
				largestGap = dur
			}
			if dur >= timelineSignificantGapNanos {
				gaps = append(gaps, timelineGap{
					Device: dev,
					Start:  gStart - origin,
					End:    gEnd - origin,
					Nanos:  dur,
					Label:  "GPU idle " + formatDurationNanos(dur),
				})
			}
		}
	}

	significantGaps := len(gaps)
	if len(gaps) > timelineMaxGaps {
		downsampled = true
		sort.Slice(gaps, func(i, j int) bool {
			if gaps[i].Nanos != gaps[j].Nanos {
				return gaps[i].Nanos > gaps[j].Nanos
			}
			return gaps[i].Start < gaps[j].Start
		})
		gaps = gaps[:timelineMaxGaps]
	}
	sort.Slice(gaps, func(i, j int) bool {
		if gaps[i].Start != gaps[j].Start {
			return gaps[i].Start < gaps[j].Start
		}
		if gaps[i].End != gaps[j].End {
			return gaps[i].End < gaps[j].End
		}
		return gaps[i].Device < gaps[j].Device
	})
	if gaps == nil {
		gaps = []timelineGap{}
	}

	// Collect token jump targets from observed tokens, inferred tokens, or NVTX token scopes.
	tokens := collectTokenJumps(report, nvtxTokenJumps, origin)
	tokenCount := len(report.Tokens)
	if tokenCount == 0 {
		tokenCount = len(report.Inferred)
	}
	if tokenCount == 0 {
		tokenCount = len(nvtxTokenJumps)
	}
	if batchCount == 0 {
		batchCount = countBatchNodes(report.Hierarchy)
	}

	summary := timelineSummary{
		SpanNanos:       span,
		SpanText:        formatDurationNanos(span),
		LargestGapNanos: largestGap,
		LargestGapText:  formatDurationNanos(largestGap),
		SignificantGaps: significantGaps,
		TokenCount:      tokenCount,
		BatchCount:      batchCount,
		KernelCount:     totalKernels,
		RenderedKernels: renderedKernels,
		ScopeCount:      scopeCount,
		RenderedScopes:  len(rawScopes),
	}
	if !multiDevice && span > 0 && totalKernels > 0 {
		pct := float64(singleDeviceBusy) * 100 / float64(span)
		if pct > 100 {
			pct = 100
		}
		summary.GPUActiveNanos = singleDeviceBusy
		summary.GPUActivePct = pct
		summary.GPUIdlePct = 100 - pct
		summary.HasGPUUtilization = true
	}

	return overviewTimeline{
		Empty:       false,
		OriginNanos: origin,
		SpanNanos:   span,
		MultiDevice: multiDevice,
		Downsampled: downsampled,
		Summary:     summary,
		Scopes:      rawScopes,
		MaxDepth:    maxDepth,
		Streams:     streams,
		Gaps:        gaps,
		Tokens:      tokens,
	}
}

func collectTokenJumps(report cudaprof.OverviewReport, nvtx []timelineTokenJump, origin int64) []timelineTokenJump {
	out := make([]timelineTokenJump, 0, len(report.Tokens)+len(report.Inferred))
	addTokens := func(list []cudaprof.Token, kind string) {
		for _, tok := range list {
			start, end, ok := metricsBounds(tok.Metrics)
			if !ok || end <= start {
				continue
			}
			label := fmt.Sprintf("%s token %d", tok.Phase, tok.Index)
			if tok.Phase == "" {
				label = fmt.Sprintf("token %d", tok.Index)
			}
			refID := ""
			if len(tok.References) > 0 {
				refID = overviewRefID(tok.References[0])
			}
			out = append(out, timelineTokenJump{
				Label: label,
				Kind:  kind,
				Start: start - origin,
				End:   end - origin,
				RefID: refID,
			})
		}
	}
	addTokens(report.Tokens, "observed")
	addTokens(report.Inferred, "inferred")
	if len(out) == 0 {
		for _, j := range nvtx {
			out = append(out, timelineTokenJump{
				Label: j.Label,
				Kind:  j.Kind,
				Start: j.Start - origin,
				End:   j.End - origin,
				RefID: j.RefID,
			})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Start != out[j].Start {
			return out[i].Start < out[j].Start
		}
		if out[i].End != out[j].End {
			return out[i].End < out[j].End
		}
		return out[i].Label < out[j].Label
	})
	if len(out) > 200 {
		out = out[:200]
	}
	for i := range out {
		dur := out[i].End - out[i].Start
		out[i].Label = fmt.Sprintf("#%d %s (+%s, %s)", i+1, out[i].Label, formatDurationNanos(out[i].Start), formatDurationNanos(dur))
	}
	return out
}

func metricsBounds(m cudaprof.Metrics) (start, end int64, ok bool) {
	update := func(s, e int64) {
		if s < 0 || e <= s {
			return
		}
		if !ok {
			start, end, ok = s, e, true
			return
		}
		if s < start {
			start = s
		}
		if e > end {
			end = e
		}
	}
	if m.GPUSpan != nil {
		update(m.GPUSpan.Start, m.GPUSpan.End)
	}
	for _, spans := range m.GPUUnion {
		for _, sp := range spans {
			update(sp.Start, sp.End)
		}
	}
	for _, sp := range m.HostRanges {
		update(sp.Start, sp.End)
	}
	return start, end, ok
}

func countBatchNodes(n *cudaprof.OverviewNode) int {
	if n == nil {
		return 0
	}
	c := 0
	if n.Kind == "component_batch" {
		c = 1
	}
	for _, ch := range n.Children {
		c += countBatchNodes(ch)
	}
	return c
}

func mergeRawIntervals(ivs []rawInterval) []rawInterval {
	if len(ivs) == 0 {
		return nil
	}
	cp := make([]rawInterval, len(ivs))
	copy(cp, ivs)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].start != cp[j].start {
			return cp[i].start < cp[j].start
		}
		return cp[i].end < cp[j].end
	})
	out := []rawInterval{cp[0]}
	for _, iv := range cp[1:] {
		last := &out[len(out)-1]
		if iv.start <= last.end {
			if iv.end > last.end {
				last.end = iv.end
			}
		} else {
			out = append(out, iv)
		}
	}
	return out
}

func capScopes(scopes []timelineScope, limit int) []timelineScope {
	priority := func(kind string) int {
		switch kind {
		case "batch":
			return 0
		case "token":
			return 1
		case "phase":
			return 2
		default:
			return 3
		}
	}
	cp := make([]timelineScope, len(scopes))
	copy(cp, scopes)
	sort.Slice(cp, func(i, j int) bool {
		pi, pj := priority(cp[i].Kind), priority(cp[j].Kind)
		if pi != pj {
			return pi < pj
		}
		di, dj := cp[i].End-cp[i].Start, cp[j].End-cp[j].Start
		if di != dj {
			return di > dj
		}
		return cp[i].Start < cp[j].Start
	})
	return cp[:limit]
}

// coalesceKernels reduces a sorted slice of relative-timestamp kernels to at
// most budget entries by merging adjacent dense micro-kernels while preserving
// significant gaps between bursts.
// attachHostData enriches tl with optional Go/Python host metadata, host track
// spans, multi-process PID labels, and deduplicated source sites. No-op when
// host is nil or empty.
func (tl *overviewTimeline) attachHostData(host *overviewHostData) {
	if tl == nil || tl.Empty || host == nil || !host.hasHostUI() {
		return
	}
	tl.GoBuild = host.GoBuild
	tl.HostLabel = host.HostLabel
	tl.HostLang = host.HostLang
	if len(host.Processes) > 0 {
		tl.HostProcesses = host.Processes
	}
	if len(host.Sources) > 0 {
		tl.Sources = host.Sources
	}
	if len(host.RawSpans) > 0 {
		tl.HostSpans, tl.HostMaxDepth, tl.HostLaneLabels = finalizeHostSpans(host.RawSpans, tl.OriginNanos, host.Processes, host.HostLabel)
	}
	if len(host.ScopeSites) > 0 {
		for i := range tl.Scopes {
			if sid := host.ScopeSites[tl.Scopes[i].Name]; sid != "" {
				tl.Scopes[i].SiteID = sid
			}
		}
	}
	if len(host.KernelSites) > 0 {
		for si := range tl.Streams {
			ks := tl.Streams[si].Kernels
			for ki := range ks {
				if sid := host.KernelSites[ks[ki].Name]; sid != "" {
					ks[ki].SiteID = sid
				}
			}
		}
	}
}

func coalesceKernels(ks []timelineKernel, budget int) []timelineKernel {
	if len(ks) <= budget || budget < 1 {
		return ks
	}
	span := ks[len(ks)-1].End - ks[0].Start
	step := span / int64(budget)
	if step < 1 {
		step = 1
	}
	type band struct {
		k        timelineKernel
		famNanos map[string]int64
	}
	dominantFamily := func(m map[string]int64, fallback string) string {
		bestFam := fallback
		var bestNs int64 = -1
		for fam, ns := range m {
			if fam == "other" && len(m) > 1 {
				continue
			}
			if ns > bestNs || (ns == bestNs && fam < bestFam) {
				bestNs = ns
				bestFam = fam
			}
		}
		return bestFam
	}
	cur := make([]band, len(ks))
	for i, k := range ks {
		dur := k.End - k.Start
		if dur < 1 {
			dur = 1
		}
		cur[i] = band{k: k, famNanos: map[string]int64{k.Family: dur}}
	}
	for len(cur) > budget {
		out := make([]band, 0, budget)
		for _, b := range cur {
			if len(out) == 0 {
				out = append(out, b)
				continue
			}
			last := &out[len(out)-1]
			gap := b.k.Start - last.k.End
			mergedSpan := b.k.End - last.k.Start
			if (gap < timelineSignificantGapNanos || step >= span) && mergedSpan <= step {
				if b.k.End > last.k.End {
					last.k.End = b.k.End
				}
				c := last.k.Count
				if c < 1 {
					c = 1
				}
				kc := b.k.Count
				if kc < 1 {
					kc = 1
				}
				last.k.Count = c + kc
				for fam, ns := range b.famNanos {
					last.famNanos[fam] += ns
				}
				last.k.Family = dominantFamily(last.famNanos, last.k.Family)
				if last.k.SiteID == "" && b.k.SiteID != "" {
					last.k.SiteID = b.k.SiteID
				}
				last.k.Name = fmt.Sprintf("%d kernels (%s)", last.k.Count, last.k.Family)
				continue
			}
			out = append(out, b)
		}
		cur = out
		if len(cur) <= budget {
			break
		}
		if step >= span && len(cur) > budget {
			break
		}
		step *= 2
		if step > span {
			step = span
		}
	}
	res := make([]timelineKernel, len(cur))
	for i, b := range cur {
		res[i] = b.k
	}
	return res
}

func classifyScopeKind(name string) string {
	low := strings.ToLower(name)
	switch {
	case strings.Contains(low, "nvtx:batch") || strings.Contains(low, `"batch"`) || strings.HasPrefix(low, "batch"):
		return "batch"
	case strings.Contains(low, "nvtx:token") || strings.Contains(low, `"token"`) || strings.HasPrefix(low, "token"):
		return "token"
	case strings.Contains(low, "prefill") || strings.Contains(low, "decode") || strings.Contains(low, `"phase"`):
		return "phase"
	default:
		return "nvtx"
	}
}

func formatScopeLabel(name string) string {
	const prefix = "cudaprof:v"
	if strings.HasPrefix(name, prefix) {
		if idx := strings.IndexByte(name, '{'); idx >= 0 {
			var m map[string]any
			if err := json.Unmarshal([]byte(name[idx:]), &m); err == nil {
				var parts []string
				if v, ok := m["phase"].(string); ok && v != "" {
					parts = append(parts, v)
				}
				if v, ok := m["batch"].(float64); ok {
					parts = append(parts, fmt.Sprintf("batch:%d", int(v)))
				}
				if v, ok := m["token"].(float64); ok {
					parts = append(parts, fmt.Sprintf("tok:%d", int(v)))
				}
				if v, ok := m["layer"].(float64); ok {
					parts = append(parts, fmt.Sprintf("L%d", int(v)))
				}
				if v, ok := m["operation"].(string); ok && v != "" {
					parts = append(parts, v)
				}
				if len(parts) > 0 {
					return strings.Join(parts, " ")
				}
			}
		}
	}
	return name
}

func classifyOverviewKernelFamily(subtype, name string) string {
	demangled := demangleKernelName(name)
	if subtype == "memcpy" || subtype == "memset" {
		low := strings.ToLower(demangled)
		if strings.Contains(low, "peer") || strings.Contains(low, "ptop") || strings.Contains(low, "p2p") {
			return "comm"
		}
		return "mem"
	}
	low := strings.ToLower(demangled)
	switch {
	case isCollectiveKernelName(low):
		return "comm"
	case strings.Contains(low, "flashinfer") || strings.Contains(low, "batchdecodewithpagedkvcache") ||
		strings.Contains(low, "batchprefillwith") || strings.Contains(low, "singledecodewith") ||
		strings.Contains(low, "singleprefillwith") || strings.Contains(low, "paged_attention") ||
		strings.Contains(low, "flash") || strings.Contains(low, "fmha") || strings.Contains(low, "sdpa") ||
		strings.Contains(low, "attn") || strings.Contains(low, "attention"):
		return "attn"
	case strings.Contains(low, "triton_") || strings.Contains(low, "_triton_") || strings.Contains(low, "triton") ||
		strings.Contains(low, "fused_moe_kernel"):
		return "triton"
	case strings.Contains(low, "gemm") || strings.Contains(low, "gemv") || strings.Contains(low, "matmul") ||
		strings.Contains(low, "cublas") || strings.Contains(low, "cutlass") || strings.Contains(low, "nvjet") ||
		strings.Contains(low, "xmma") || strings.Contains(low, "tcgen05") || strings.Contains(low, "wgmma") ||
		strings.Contains(low, "scaled_mm") || strings.Contains(low, "marlin") ||
		strings.Contains(low, "wgrad") || strings.Contains(low, "dgrad") || strings.Contains(low, "matvec"):
		return "gemm"
	case strings.Contains(low, "top_k") || strings.Contains(low, "topk") || strings.Contains(low, "top_p") ||
		strings.Contains(low, "topp") || strings.Contains(low, "min_p") || strings.Contains(low, "sampling") ||
		strings.Contains(low, "sample") || strings.Contains(low, "renorm_prob") ||
		strings.Contains(low, "multinomial") || strings.Contains(low, "argmax") || strings.Contains(low, "gumbel"):
		return "sample"
	case strings.Contains(low, "rms_norm") || strings.Contains(low, "rmsnorm") || strings.Contains(low, "fused_add_rms") ||
		strings.Contains(low, "layernorm") || strings.Contains(low, "layer_norm") || strings.Contains(low, "norm") ||
		strings.Contains(low, "rope") || strings.Contains(low, "rotary") || strings.Contains(low, "silu") ||
		strings.Contains(low, "gelu") || strings.Contains(low, "swiglu") || strings.Contains(low, "softmax"):
		return "norm"
	case strings.Contains(low, "memcpy") || strings.Contains(low, "memset"):
		return "mem"
	case strings.Contains(low, "reduce") || strings.Contains(low, "embed") || strings.Contains(low, "gather") ||
		strings.Contains(low, "scatter") || strings.Contains(low, "cast") || strings.Contains(low, "copy") ||
		strings.Contains(low, "transpose") || strings.Contains(low, "concat") || strings.Contains(low, "elementwise") ||
		strings.Contains(stripTemplateArgs(low), "quant") || strings.Contains(stripTemplateArgs(low), "dequant"):
		return "elem"
	}
	// Map remaining semantic families so real LLM/MoE/CUDA kernels don't fall into "other".
	switch classifyKernelFamily(subtype, demangled) {
	case "comm":
		return "comm"
	case "attention":
		return "attn"
	case "gemm":
		return "gemm"
	case "norm", "rope":
		return "norm"
	case "activation":
		return "sample"
	case "moe", "kv_cache", "quant", "memory":
		return "elem"
	default:
		return "other"
	}
}

func formatDurationNanos(ns int64) string {
	switch {
	case ns <= 0:
		return "0 ns"
	case ns < 1_000:
		return fmt.Sprintf("%d ns", ns)
	case ns < 1_000_000:
		return fmt.Sprintf("%.1f µs", float64(ns)/1e3)
	case ns < 1_000_000_000:
		return fmt.Sprintf("%.2f ms", float64(ns)/1e6)
	default:
		return fmt.Sprintf("%.2f s", float64(ns)/1e9)
	}
}

// marshalTimelineJSON encodes tl as compact JSON safe for embedding inside a
// JavaScript script block. Go's encoding/json escapes <, >, &, U+2028, U+2029.
func marshalTimelineJSON(tl overviewTimeline) (template.JS, error) {
	b, err := json.Marshal(tl)
	if err != nil {
		return "", err
	}
	return template.JS(b), nil
}

// htmlOverviewNode is a display-bounded view of cudaprof.OverviewNode used
// only by the standalone HTML template so huge captures stay compact (<2 MB)
// while JSON output remains complete.
type htmlOverviewNode struct {
	Kind              string
	Label             string
	Provenance        string
	Metrics           htmlOverviewMetrics
	References        []cudaprof.Reference
	OmittedReferences int
	Children          []*htmlOverviewNode
	OmittedChildren   int
}

type htmlOverviewMetrics struct {
	KernelSumNanos int64
	KernelCount    int
	HostUnionNanos int64
	GPUSpan        *cudaprof.Interval
	GPUUnion       map[uint32][]cudaprof.Interval
	OmittedUnions  int
	HostRanges     []cudaprof.Interval
	OmittedHost    int
}

type htmlOverviewToken struct {
	cudaprof.Token
	RelSpan           relSpan
	BoundMetrics      htmlOverviewMetrics
	BoundReferences   []cudaprof.Reference
	OmittedReferences int
	BoundCrossing     []cudaprof.Reference
	OmittedCrossing   int
	BoundMatRefs      []cudaprof.Reference
	OmittedMatRefs    int
}

func boundMetricsForHTML(m cudaprof.Metrics) htmlOverviewMetrics {
	hm := htmlOverviewMetrics{
		KernelSumNanos: m.KernelSumNanos,
		KernelCount:    m.KernelCount,
		HostUnionNanos: m.HostUnionNanos,
		GPUSpan:        m.GPUSpan,
		GPUUnion:       make(map[uint32][]cudaprof.Interval, len(m.GPUUnion)),
	}
	for dev, spans := range m.GPUUnion {
		if len(spans) > htmlMaxNodeUnions {
			hm.GPUUnion[dev] = spans[:htmlMaxNodeUnions]
			hm.OmittedUnions += len(spans) - htmlMaxNodeUnions
		} else {
			hm.GPUUnion[dev] = spans
		}
	}
	if len(m.HostRanges) > htmlMaxNodeUnions {
		hm.HostRanges = m.HostRanges[:htmlMaxNodeUnions]
		hm.OmittedHost = len(m.HostRanges) - htmlMaxNodeUnions
	} else {
		hm.HostRanges = m.HostRanges
	}
	return hm
}

func boundRefsForHTML(refs []cudaprof.Reference) ([]cudaprof.Reference, int) {
	if len(refs) <= htmlMaxNodeRefs {
		return refs, 0
	}
	return refs[:htmlMaxNodeRefs], len(refs) - htmlMaxNodeRefs
}

func boundNodeForHTML(n *cudaprof.OverviewNode) *htmlOverviewNode {
	if n == nil {
		return nil
	}
	refs, omittedRefs := boundRefsForHTML(n.References)
	children := n.Children
	omittedChildren := 0
	if len(children) > htmlMaxNodeChildren {
		cp := make([]*cudaprof.OverviewNode, len(children))
		copy(cp, children)
		sort.SliceStable(cp, func(i, j int) bool {
			wi := cp[i].Metrics.KernelSumNanos + cp[i].Metrics.HostUnionNanos
			wj := cp[j].Metrics.KernelSumNanos + cp[j].Metrics.HostUnionNanos
			if wi != wj {
				return wi > wj
			}
			return cp[i].Label < cp[j].Label
		})
		omittedChildren = len(cp) - htmlMaxNodeChildren
		children = cp[:htmlMaxNodeChildren]
	}
	boundChildren := make([]*htmlOverviewNode, 0, len(children))
	for _, ch := range children {
		boundChildren = append(boundChildren, boundNodeForHTML(ch))
	}
	return &htmlOverviewNode{
		Kind:              n.Kind,
		Label:             demangleText(n.Label),
		Provenance:        n.Provenance,
		Metrics:           boundMetricsForHTML(n.Metrics),
		References:        refs,
		OmittedReferences: omittedRefs,
		Children:          boundChildren,
		OmittedChildren:   omittedChildren,
	}
}

func boundTokensForHTML(origin int64, tokens []cudaprof.Token) []htmlOverviewToken {
	out := make([]htmlOverviewToken, 0, len(tokens))
	for _, tok := range tokens {
		refs, omRefs := boundRefsForHTML(tok.References)
		cross, omCross := boundRefsForHTML(tok.Crossing)
		mat, omMat := boundRefsForHTML(tok.Materialization)
		out = append(out, htmlOverviewToken{
			Token:             tok,
			RelSpan:           metricsRelSpan(origin, tok.Metrics),
			BoundMetrics:      boundMetricsForHTML(tok.Metrics),
			BoundReferences:   refs,
			OmittedReferences: omRefs,
			BoundCrossing:     cross,
			OmittedCrossing:   omCross,
			BoundMatRefs:      mat,
			OmittedMatRefs:    omMat,
		})
	}
	return out
}

// boundRawForHTML caps the Referenced Raw Records HTML table to htmlMaxRawRows
// rows, keeping all ranges first and then the longest remaining records so
// high-signal rows remain directly inspectable and clickable.
func boundRawForHTML(raw []overviewRawRecord) ([]overviewRawRecord, int) {
	demangleRows := func(in []overviewRawRecord) []overviewRawRecord {
		out := make([]overviewRawRecord, len(in))
		for i, r := range in {
			r.Name = demangleKernelName(r.Name)
			out[i] = r
		}
		return out
	}
	if len(raw) <= htmlMaxRawRows {
		return demangleRows(raw), 0
	}
	cp := make([]overviewRawRecord, len(raw))
	copy(cp, raw)
	kindPriority := func(kind string) int {
		switch kind {
		case "range":
			return 0
		case "marker":
			return 1
		case "activity":
			return 2
		default:
			return 3
		}
	}
	sort.Slice(cp, func(i, j int) bool {
		pi, pj := kindPriority(cp[i].Reference.Kind), kindPriority(cp[j].Reference.Kind)
		if pi != pj {
			return pi < pj
		}
		di, dj := cp[i].End-cp[i].Start, cp[j].End-cp[j].Start
		if di != dj {
			return di > dj
		}
		if cp[i].Reference.Journal != cp[j].Reference.Journal {
			return cp[i].Reference.Journal < cp[j].Reference.Journal
		}
		return cp[i].Reference.Index < cp[j].Reference.Index
	})
	kept := cp[:htmlMaxRawRows]
	sort.Slice(kept, func(i, j int) bool {
		if kept[i].Start != kept[j].Start {
			return kept[i].Start < kept[j].Start
		}
		if kept[i].Reference.Kind != kept[j].Reference.Kind {
			return kept[i].Reference.Kind < kept[j].Reference.Kind
		}
		return kept[i].Reference.Index < kept[j].Reference.Index
	})
	return demangleRows(kept), len(raw) - htmlMaxRawRows
}
