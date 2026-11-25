package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/host/perfetto"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const (
	simplifiedIdleThresholdNs     uint64 = 1_000_000 // 1 ms
	simplifiedBlockingThresholdNs uint64 = 1_000_000 // 1 ms
	simplifiedCoalesceGapNs       uint64 = 999_999   // < 1 ms so rollups never bridge >= 1 ms idle canyons
	simplifiedMaxFindings         int    = 5
	simplifiedMaxStaticFiles      int    = 512
)

// Simplified Perfetto track names in exact top-to-bottom reading order.
const (
	simplifiedTrackFindings      = "0. Diagnostic Findings"
	simplifiedTrackNVTX          = "1. Consolidated NVTX"
	simplifiedTrackGoHost        = "2. Go Host / Stacks"
	simplifiedTrackPythonHost    = "2. Host · Python"
	simplifiedTrackCrossRankSkew = "3. Cross-Rank Skew"
	simplifiedTrackIdleCanyons   = "3. GPU Idle Canyons (>= 1 ms)"
	simplifiedTrackOpRollup      = "4. Coalesced Op/Family Rollup"
	simplifiedTrackBlockingAPI   = "5. Blocking Host APIs (>= 1 ms)"
	simplifiedTrackSyncMemcpy    = "6. Sync & Memcpy"
)

// goAttribution holds resolved Go or Python host attribution for a record or kernel.
type goAttribution struct {
	Lang       string // "go" (default) or "python"
	Category   string // optional Python host category (e.g. Scheduler, Tokenizer, ZMQ/IPC)
	Func       string
	FileLine   string
	Provenance string // "dynamic_stack", "dynamic_external_stack", "dynamic_trace", "wall_stack_snapshot", "go_cpu_pprof", "static_callgraph", "static_callgraph_ambiguous"
	Candidates []string
	Stack      []string
}

func (a goAttribution) valid() bool {
	return a.Func != "" || a.FileLine != ""
}

func (a goAttribution) isPython() bool {
	if a.Lang == "python" {
		return true
	}
	file, _ := splitFileLine(a.FileLine)
	return isPythonFile(file)
}

func (a goAttribution) annotations() []perfetto.DebugAnnotation {
	if !a.valid() {
		return nil
	}
	prefix := "go"
	if a.isPython() {
		prefix = "python"
	}
	var out []perfetto.DebugAnnotation
	if a.Func != "" {
		out = append(out, perfetto.NewStringAnnotation(prefix+".func", a.Func))
	}
	if a.FileLine != "" {
		out = append(out, perfetto.NewStringAnnotation(prefix+".file_line", a.FileLine))
	}
	if a.Provenance != "" {
		out = append(out, perfetto.NewStringAnnotation(prefix+".provenance", a.Provenance))
	}
	if a.Category != "" {
		out = append(out, perfetto.NewStringAnnotation(prefix+".category", a.Category))
	}
	if len(a.Candidates) > 0 {
		out = append(out, perfetto.NewStringAnnotation(prefix+".candidates", strings.Join(a.Candidates, ", ")))
	}
	return out
}

func (a goAttribution) sourceLocation() *perfetto.SourceLocation {
	if a.FileLine == "" && a.Func == "" {
		return nil
	}
	file, line := splitFileLine(a.FileLine)
	return &perfetto.SourceLocation{
		FileName:     file,
		FunctionName: a.Func,
		LineNumber:   line,
	}
}

type simplifiedInterval struct {
	start, end uint64
}

type simplifiedIdleGap struct {
	start, end    uint64
	attribution   string
	syncOverlayNs uint64
	blockingAPI   string
	goAttr        goAttribution
}

type simplifiedOpBurst struct {
	family      string
	unaligned   bool
	device      uint32
	process     uint64
	journal     string
	start, end  uint64
	activeNs    uint64
	kernelCount int
	topKernel   string
	topKernelNs uint64
	corrs       map[uint32]bool
	goAttr      goAttribution
	flowCorr    uint32 // first matching correlation ID for flow arrow termination
}

type simplifiedSyncBurst struct {
	kind       string // "sync", "memcpy", "memset"
	label      string
	device     uint32
	stream     uint32
	start, end uint64
	activeNs   uint64
	count      int
	bytes      uint64
	corrs      map[uint32]bool
}

type simplifiedGoSpan struct {
	label       string
	start, end  uint64
	attr        goAttribution
	instant     bool
	pid         uint32
	tid         uint32
	processRole string
	extra       []perfetto.DebugAnnotation
}

type simplifiedCPUHotspot struct {
	attr    goAttribution
	samples int64
	pct     float64
	source  string
}

func splitSrcPatterns(raw string) []string {
	var out []string
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part != "" {
			out = append(out, part)
		}
	}
	return out
}

type indexedTraceRecord struct {
	idx int
	tr  traceRecord
}

// writeSimplifiedTrace writes a compact, immediately readable Perfetto trace
// with pinned top-level diagnostic tracks in exact reading order.
func writeSimplifiedTrace(w io.Writer, cap *cudaprof.Capture, records []traceRecord, origin uint64, identity traceExportIdentity, status captureResult, opts exportOptions) (int, error) {
	pw := perfetto.NewWriter(w)
	pw.SequenceID = 100

	// 1. Collect Go attribution from external-stacks-v1.json / external-stacks.json,
	//    stacks-*.jsonl (already attached on traceRecord.stack), stacks-go-*.pprof,
	//    trackStackSample records, and optional -src static Go launch sites.
	extStacks := readSimplifiedExternalStacks(cap)
	cpuHotspots := readSimplifiedGoCPUProfiles(cap)
	staticSites := scanSimplifiedGoLaunchSites(cap, opts.src, records)
	recordGoAttr := resolveSimplifiedRecordGoAttribution(records, extStacks, staticSites)

	// 2. Partition records into NVTX, GPU compute, sync/memcpy, blocking host APIs, and stack samples.
	pidSignals := newProcessSignalSet()
	var (
		nvtxRecs       []traceRecord
		computeRecs    []indexedTraceRecord
		activeRecs     []traceRecord // compute + memcpy + memset (NOT sync)
		syncRecs       []traceRecord
		memcpyRecs     []traceRecord
		blockingAPIs   []indexedTraceRecord
		allHostAPIs    []traceRecord
		stackSamples   []traceRecord
		totalSpanEnd   uint64
		totalComputeNs uint64
	)
	for i := range records {
		r := records[i]
		if r.rec.End > totalSpanEnd {
			totalSpanEnd = r.rec.End
		}
		if r.stack != nil {
			pidSignals.addStackRecord(*r.stack)
		}
		switch r.kind {
		case trackNVTX:
			nvtxRecs = append(nvtxRecs, r)
		case trackStackSample:
			stackSamples = append(stackSamples, r)
			if r.sample != nil {
				pidSignals.addSample(*r.sample)
			}
		case trackHost:
			if r.rec.Kind == cupti.ActivityKindDriver || r.rec.Kind == cupti.ActivityKindRuntime {
				pidSignals.markCUDA(r.rec.ProcessID)
				allHostAPIs = append(allHostAPIs, r)
				if r.rec.End >= r.rec.Start && r.rec.End-r.rec.Start >= simplifiedBlockingThresholdNs {
					blockingAPIs = append(blockingAPIs, indexedTraceRecord{idx: i, tr: r})
				}
			}
		case trackDevice:
			if pid := traceRecordPID(r); pid != 0 {
				pidSignals.markCUDA(pid)
			}
			switch r.rec.Kind {
			case cupti.ActivityKindSynchronization:
				syncRecs = append(syncRecs, r)
			case cupti.ActivityKindMemcpy, cupti.ActivityKindMemset:
				memcpyRecs = append(memcpyRecs, r)
				activeRecs = append(activeRecs, r)
			case cupti.ActivityKindKernel, cupti.ActivityKindConcurrentKernel, cupti.ActivityKindGraphTrace:
				computeRecs = append(computeRecs, indexedTraceRecord{idx: i, tr: r})
				activeRecs = append(activeRecs, r)
				if r.rec.End > r.rec.Start {
					totalComputeNs += r.rec.End - r.rec.Start
				}
			}
		}
	}

	// Collect Python wall samples from both verified trackStackSample records
	// and directly from stacks-python-wall-*.jsonl (so multi-process SGLang
	// scheduler/tokenizer PIDs without a CUPTI journal still align above idle canyons).
	pyWallSamples := collectSimplifiedPythonWallSamples(cap, stackSamples, origin)
	for _, s := range pyWallSamples {
		pidSignals.addSample(s)
	}
	procNames := captureProcessNames(cap)
	for pid := range pidSignals.byPID {
		if cmd := procNames.command(uint64(pid), 0); cmd != "" {
			pidSignals.addName(pid, cmd)
		}
	}
	procMap := pidSignals.resolve()
	multiRank := resolveMultiRankFromTraceRecords(cap, records, procMap)
	applyMultiRankToProcesses(procMap, multiRank)
	processes := sortedProcessInfos(procMap)

	// 3. Compute merged GPU active intervals and >= 1 ms GPU idle canyons.
	mergedActive, activeNs := mergeSimplifiedIntervals(activeRecs)
	var spanStart, spanEnd uint64
	if len(mergedActive) > 0 {
		spanStart = mergedActive[0].start
		spanEnd = mergedActive[len(mergedActive)-1].end
	} else if totalSpanEnd > origin {
		spanStart = origin
		spanEnd = totalSpanEnd
	}
	spanNs := uint64(0)
	if spanEnd > spanStart {
		spanNs = spanEnd - spanStart
	}
	idleNs := uint64(0)
	if spanNs > activeNs {
		idleNs = spanNs - activeNs
	}

	// 4. Build Go and Python host spans before idle gap attribution so Python
	//    wall-clock spans can annotate overlapping GPU idle canyons.
	goSpans := buildSimplifiedGoHostSpans(records, recordGoAttr, stackSamples, cpuHotspots, staticSites, origin)
	pySpans := buildSimplifiedPythonHostSpans(records, recordGoAttr, pyWallSamples, procMap, origin)

	idleGaps := computeSimplifiedIdleGaps(mergedActive, computeRecs, syncRecs, allHostAPIs, blockingAPIs, recordGoAttr, pySpans)

	// 5. Coalesce compute kernels by op family, and sync/memcpy bursts.
	opBursts, familyTotals := coalesceSimplifiedOpBursts(computeRecs, recordGoAttr)
	syncBursts := coalesceSimplifiedSyncMemcpy(syncRecs, memcpyRecs)

	var rankStats []timelineRankStat
	var skewEvents []timelineSkewEvent
	if multiRank != nil && multiRank.active() {
		rankStats, skewEvents = computeSimplifiedMultiRank(multiRank, computeRecs, activeRecs, pySpans, origin, spanNs)
	}

	// 6. Precompute exact CorrelationID flow IDs linking blocking host APIs to GPU ops/sync/memcpy.
	flowByCorr := make(map[uint32]uint64)
	var nextFlowID uint64 = 1
	for _, api := range blockingAPIs {
		if cid := api.tr.rec.CorrelationID; cid != 0 {
			if _, ok := flowByCorr[cid]; !ok {
				flowByCorr[cid] = nextFlowID
				nextFlowID++
			}
		}
	}
	validFlowIDs := make(map[uint64]bool)
	for _, b := range opBursts {
		for cid := range b.corrs {
			if fid, ok := flowByCorr[cid]; ok {
				validFlowIDs[fid] = true
			}
		}
	}
	for _, b := range syncBursts {
		for cid := range b.corrs {
			if fid, ok := flowByCorr[cid]; ok {
				validFlowIDs[fid] = true
			}
		}
	}
	terminatedFlows := make(map[uint64]bool)

	// 7. Assign track UUIDs in exact top-to-bottom reading order.
	var nextUUID uint64
	allocTrack := func(name string) (uint64, error) {
		nextUUID++
		if err := pw.WriteTrackDescriptor(nextUUID, name, 0); err != nil {
			return 0, fmt.Errorf("write track %q: %w", name, err)
		}
		return nextUUID, nil
	}

	// Track 0: Diagnostic Findings (always first, carries capture_sha256 once).
	findingsUUID, err := allocTrack(simplifiedTrackFindings)
	if err != nil {
		return 0, err
	}
	if err := writeSimplifiedFindingsTrack(pw, findingsUUID, origin, spanStart, spanEnd, spanNs, activeNs, idleNs, totalComputeNs, idleGaps, familyTotals, processes, rankStats, skewEvents, identity, status); err != nil {
		return int(nextUUID), err
	}

	// Track 1: Consolidated NVTX.
	if _, err := writeSimplifiedNVTXTracks(pw, allocTrack, nvtxRecs, procMap, origin); err != nil {
		return int(nextUUID), err
	}

	// Track 2: Go Host / Stacks and/or Host · Python (aligned directly above GPU Idle Canyons).
	if len(goSpans) > 0 {
		goUUID, err := allocTrack(simplifiedTrackGoHost)
		if err != nil {
			return int(nextUUID), err
		}
		if err := writeSimplifiedGoHostTrack(pw, goUUID, goSpans, origin); err != nil {
			return int(nextUUID), err
		}
	}
	if len(pySpans) > 0 {
		if err := writeSimplifiedPythonHostTracks(pw, allocTrack, pySpans, processes, origin); err != nil {
			return int(nextUUID), err
		}
	}

	// Track 3 (multi-rank): Pinned Cross-Rank Skew track.
	if len(skewEvents) > 0 {
		skewUUID, err := allocTrack(simplifiedTrackCrossRankSkew)
		if err != nil {
			return int(nextUUID), err
		}
		if err := writeSimplifiedCrossRankSkewTrack(pw, skewUUID, skewEvents); err != nil {
			return int(nextUUID), err
		}
	}

	// Track 3: GPU Idle Canyons (>= 1 ms).
	idleUUID, err := allocTrack(simplifiedTrackIdleCanyons)
	if err != nil {
		return int(nextUUID), err
	}
	if err := writeSimplifiedIdleCanyonsTrack(pw, idleUUID, idleGaps, origin); err != nil {
		return int(nextUUID), err
	}

	// Track 4: Coalesced Op/Family Rollup (per-rank aligned tracks for multi-GPU).
	if multiRank != nil && multiRank.active() {
		if err := writeSimplifiedMultiRankOpRollupTracks(pw, allocTrack, multiRank, opBursts, totalComputeNs, origin, flowByCorr, terminatedFlows); err != nil {
			return int(nextUUID), err
		}
	} else {
		opUUID, err := allocTrack(simplifiedTrackOpRollup)
		if err != nil {
			return int(nextUUID), err
		}
		if err := writeSimplifiedOpRollupTrack(pw, opUUID, opBursts, totalComputeNs, origin, flowByCorr, terminatedFlows); err != nil {
			return int(nextUUID), err
		}
	}

	// Track 5: Blocking Host APIs (>= 1 ms).
	if err := writeSimplifiedBlockingAPITracks(pw, allocTrack, blockingAPIs, recordGoAttr, procMap, origin, flowByCorr, validFlowIDs); err != nil {
		return int(nextUUID), err
	}

	// Track 6: Sync & Memcpy.
	syncUUID, err := allocTrack(simplifiedTrackSyncMemcpy)
	if err != nil {
		return int(nextUUID), err
	}
	if err := writeSimplifiedSyncMemcpyTrack(pw, syncUUID, syncBursts, origin, flowByCorr, terminatedFlows); err != nil {
		return int(nextUUID), err
	}

	// Emit export qualification receipt once at the end (carries sha256 once).
	receipt := exportReceipt("trace export", identity, records, status)
	receipt.Gates["isolation"] = isolationExportGate(captureIsolation(cap))
	receipt.Options["detail"] = "simplified"
	receipt.Options["simplified"] = "true"
	if len(opts.src) > 0 {
		receipt.Options["src"] = strings.Join(opts.src, ",")
	}
	receipt.Limits = map[string]int64{
		"output_bytes":           opts.outputBytes,
		"soft_go_memory_bytes":   opts.memoryBytes,
		"max_tracks":             opts.maxTracks,
		"max_summary_references": opts.maxSummaryReferences,
	}
	if err := writeExportReceipt(pw, receipt, 6<<48, 0); err != nil {
		return int(nextUUID), err
	}
	return int(nextUUID), nil
}

// ---------------------------------------------------------------------------
// Track 0: Diagnostic Findings

type familyTotal struct {
	family      string
	activeNs    uint64
	kernelCount int
	topKernel   string
	topKernelNs uint64
	unaligned   bool
}

func writeSimplifiedFindingsTrack(
	pw *perfetto.Writer,
	trackUUID, origin, spanStart, spanEnd, spanNs, activeNs, idleNs, totalComputeNs uint64,
	idleGaps []simplifiedIdleGap,
	familyTotals []familyTotal,
	processes []hostProcessInfo,
	rankStats []timelineRankStat,
	skewEvents []timelineSkewEvent,
	identity traceExportIdentity,
	status captureResult,
) error {
	// Capture metadata & duty cycle summary (emits cudaprof_capture_sha256 ONCE).
	dutyPct := 0.0
	if spanNs > 0 {
		dutyPct = float64(activeNs) / float64(spanNs) * 100
	}
	summaryArgs := []perfetto.DebugAnnotation{
		perfetto.NewStringAnnotation("finding_kind", "summary"),
		perfetto.NewDoubleAnnotation("gpu_duty_pct", dutyPct),
		perfetto.NewUintAnnotation("span_ns", spanNs),
		perfetto.NewUintAnnotation("active_ns", activeNs),
		perfetto.NewUintAnnotation("idle_ns", idleNs),
		perfetto.NewIntAnnotation("idle_canyons_ge_1ms", int64(len(idleGaps))),
	}
	if identity.sha256 != "" {
		summaryArgs = append(summaryArgs, perfetto.NewStringAnnotation("capture_sha256", identity.sha256))
	}
	summaryLabel := fmt.Sprintf("GPU duty %.1f%% (%s active / %s span, %s idle)",
		dutyPct, formatDurationCompact(activeNs), formatDurationCompact(spanNs), formatDurationCompact(idleNs))
	if err := pw.WriteFlowInstant(trackUUID, 0, summaryLabel, "finding_summary", summaryArgs, nil, nil); err != nil {
		return err
	}

	// Go binary identity from status.target_environment.executable.go.
	if status.Target != nil && status.Target.Executable != nil && status.Target.Executable.Go != nil {
		g := status.Target.Executable.Go
		goArgs := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("finding_kind", "go_binary_identity"),
			perfetto.NewStringAnnotation("go.version", g.GoVersion),
			perfetto.NewStringAnnotation("go.main_module", g.MainModule),
			perfetto.NewStringAnnotation("executable.path", status.Target.Executable.Path),
		}
		if g.VCSRevision != "" {
			goArgs = append(goArgs, perfetto.NewStringAnnotation("go.vcs_revision", g.VCSRevision))
		}
		if g.VCSTime != "" {
			goArgs = append(goArgs, perfetto.NewStringAnnotation("go.vcs_time", g.VCSTime))
		}
		if g.VCSModified != "" {
			goArgs = append(goArgs, perfetto.NewStringAnnotation("go.vcs_modified", g.VCSModified))
		}
		label := fmt.Sprintf("Go binary: %s (%s)", g.MainModule, g.GoVersion)
		if g.VCSRevision != "" {
			rev := g.VCSRevision
			if len(rev) > 10 {
				rev = rev[:10]
			}
			label = fmt.Sprintf("Go binary: %s (%s, %s)", g.MainModule, g.GoVersion, rev)
		}
		if err := pw.WriteFlowInstant(trackUUID, 0, label, "finding_go_identity", goArgs, nil, nil); err != nil {
			return err
		}
	}

	// Multi-process topology summary (e.g. SGLang Tokenizer / Scheduler / TP Rank 0..3).
	if len(processes) > 1 {
		parts := make([]string, 0, len(processes))
		for _, p := range processes {
			if p.TPRank != nil {
				parts = append(parts, p.Label)
			} else {
				parts = append(parts, fmt.Sprintf("%s (PID %d)", p.Role, p.PID))
			}
		}
		procLabel := "Multi-process: " + strings.Join(parts, ", ")
		procArgs := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("finding_kind", "process_topology"),
			perfetto.NewIntAnnotation("process_count", int64(len(processes))),
			perfetto.NewStringAnnotation("processes", strings.Join(parts, "; ")),
		}
		if err := pw.WriteFlowInstant(trackUUID, 0, procLabel, "finding_process_topology", procArgs, nil, nil); err != nil {
			return err
		}
	}

	// Per-rank GPU duty & exposed NVLink collective summary for multi-GPU captures.
	if len(rankStats) >= 2 {
		parts := make([]string, 0, len(rankStats))
		for _, r := range rankStats {
			parts = append(parts, fmt.Sprintf("%s: %.1f%% duty / %.1f%% NVLink", r.Label, r.DutyPct, r.ExposedCommPct))
		}
		rankArgs := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("finding_kind", "multirank_summary"),
			perfetto.NewIntAnnotation("world_size", int64(rankStats[0].WorldSize)),
			perfetto.NewIntAnnotation("rank_count", int64(len(rankStats))),
			perfetto.NewStringAnnotation("ranks", strings.Join(parts, "; ")),
		}
		if err := pw.WriteFlowInstant(trackUUID, 0, "Multi-rank: "+strings.Join(parts, ", "), "finding_multirank", rankArgs, nil, nil); err != nil {
			return err
		}
	}
	if len(skewEvents) > 0 {
		best := skewEvents[0]
		for _, ev := range skewEvents[1:] {
			if ev.SkewNanos > best.SkewNanos {
				best = ev
			}
		}
		skewArgs := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("finding_kind", "cross_rank_skew"),
			perfetto.NewIntAnnotation("barrier_count", int64(len(skewEvents))),
			perfetto.NewIntAnnotation("max_skew_ns", best.SkewNanos),
			perfetto.NewIntAnnotation("straggler_rank", int64(best.StragglerRank)),
			perfetto.NewStringAnnotation("straggler", best.StragglerLabel),
			perfetto.NewStringAnnotation("op", best.Op),
		}
		if best.StragglerHostLabel != "" {
			skewArgs = append(skewArgs, perfetto.NewStringAnnotation("straggler_host_label", best.StragglerHostLabel))
		}
		if err := pw.WriteFlowInstant(trackUUID, 0, "Max cross-rank skew: "+best.Label, "finding_skew", skewArgs, nil, nil); err != nil {
			return err
		}
	}

	// Top idle canyons anchored at their exact timestamps (up to 5 longest).
	topGaps := append([]simplifiedIdleGap(nil), idleGaps...)
	sort.Slice(topGaps, func(i, j int) bool {
		di := topGaps[i].end - topGaps[i].start
		dj := topGaps[j].end - topGaps[j].start
		if di != dj {
			return di > dj
		}
		return topGaps[i].start < topGaps[j].start
	})
	if len(topGaps) > simplifiedMaxFindings {
		topGaps = topGaps[:simplifiedMaxFindings]
	}
	// Sort chosen top gaps chronologically so Perfetto slices never cross.
	sort.Slice(topGaps, func(i, j int) bool { return topGaps[i].start < topGaps[j].start })
	for _, g := range topGaps {
		dur := g.end - g.start
		label := fmt.Sprintf("Top idle canyon: %s [%s]", formatDurationCompact(dur), g.attribution)
		args := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("finding_kind", "idle_canyon"),
			perfetto.NewUintAnnotation("gap_ns", dur),
			perfetto.NewDoubleAnnotation("gap_ms", float64(dur)/1e6),
			perfetto.NewStringAnnotation("attribution", g.attribution),
		}
		if g.blockingAPI != "" {
			args = append(args, perfetto.NewStringAnnotation("blocking_api", g.blockingAPI))
		}
		args = append(args, g.goAttr.annotations()...)
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, g.start-origin, label, "finding_idle", args, g.goAttr.sourceLocation()); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, g.end-origin); err != nil {
			return err
		}
	}

	// Top hot / unaligned kernel families as instant findings at timestamp 0.
	limit := min(simplifiedMaxFindings, len(familyTotals))
	for i := 0; i < limit; i++ {
		ft := familyTotals[i]
		pctGPU := 0.0
		if totalComputeNs > 0 {
			pctGPU = float64(ft.activeNs) / float64(totalComputeNs) * 100
		}
		prefix := "Hot family"
		if ft.unaligned {
			prefix = "Unaligned hot family"
		}
		label := fmt.Sprintf("%s #%d: %s (%s, %.1f%% GPU, %dx)", prefix, i+1, ft.family, formatDurationCompact(ft.activeNs), pctGPU, ft.kernelCount)
		args := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("finding_kind", "hot_family"),
			perfetto.NewStringAnnotation("family", ft.family),
			perfetto.NewUintAnnotation("active_ns", ft.activeNs),
			perfetto.NewDoubleAnnotation("pct_of_gpu", pctGPU),
			perfetto.NewIntAnnotation("kernel_count", int64(ft.kernelCount)),
			perfetto.NewStringAnnotation("top_kernel", ft.topKernel),
			perfetto.NewBoolAnnotation("unaligned", ft.unaligned),
		}
		if err := pw.WriteFlowInstant(trackUUID, 0, label, "finding_hotspot", args, nil, nil); err != nil {
			return err
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Track 1: Consolidated NVTX

func writeSimplifiedNVTXTracks(pw *perfetto.Writer, allocTrack func(string) (uint64, error), nvtxRecs []traceRecord, procMap map[uint32]hostProcessInfo, origin uint64) (int, error) {
	mainUUID, err := allocTrack(simplifiedTrackNVTX)
	if err != nil {
		return 0, err
	}
	if len(nvtxRecs) == 0 {
		return 1, nil
	}
	sorted := append([]traceRecord(nil), nvtxRecs...)
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].rec.Start != sorted[j].rec.Start {
			return sorted[i].rec.Start < sorted[j].rec.Start
		}
		// Longer enclosing ranges open before shorter nested ranges.
		return sorted[i].rec.End > sorted[j].rec.End
	})

	type nvtxLane struct {
		uuid     uint64
		endStack []uint64
		events   []traceRecord
	}
	lanes := []*nvtxLane{{uuid: mainUUID}}

	for _, r := range sorted {
		if r.rec.Start == r.rec.End {
			// Instantaneous marker fits cleanly on main lane.
			lanes[0].events = append(lanes[0].events, r)
			continue
		}
		placed := false
		for _, lane := range lanes {
			// Pop closed scopes.
			for len(lane.endStack) > 0 && lane.endStack[len(lane.endStack)-1] <= r.rec.Start {
				lane.endStack = lane.endStack[:len(lane.endStack)-1]
			}
			// Properly nested if stack empty or r.End <= top.
			if len(lane.endStack) == 0 || r.rec.End <= lane.endStack[len(lane.endStack)-1] {
				lane.endStack = append(lane.endStack, r.rec.End)
				lane.events = append(lane.events, r)
				placed = true
				break
			}
		}
		if !placed {
			name := fmt.Sprintf("%s (overlap %d)", simplifiedTrackNVTX, len(lanes))
			uuid, err := allocTrack(name)
			if err != nil {
				return len(lanes), err
			}
			lanes = append(lanes, &nvtxLane{
				uuid:     uuid,
				endStack: []uint64{r.rec.End},
				events:   []traceRecord{r},
			})
		}
	}

	type sliceOp struct {
		ts    uint64
		end   bool
		rec   traceRecord
		order int
	}
	for _, lane := range lanes {
		var ops []sliceOp
		for idx, r := range lane.events {
			if r.rec.Start == r.rec.End {
				args := []perfetto.DebugAnnotation{
					perfetto.NewUintAnnotation("process_id", uint64(r.rec.ProcessID)),
					perfetto.NewUintAnnotation("thread_id", uint64(r.rec.ThreadID)),
				}
				if err := pw.WriteFlowInstant(lane.uuid, r.rec.Start-origin, r.rec.Name, "nvtx", args, nil, nil); err != nil {
					return len(lanes), err
				}
				continue
			}
			ops = append(ops,
				sliceOp{ts: r.rec.Start, end: false, rec: r, order: idx},
				sliceOp{ts: r.rec.End, end: true, rec: r, order: idx},
			)
		}
		sort.SliceStable(ops, func(i, j int) bool {
			if ops[i].ts != ops[j].ts {
				return ops[i].ts < ops[j].ts
			}
			// Close before open at identical timestamps; for simultaneous closes,
			// close inner (later order) before outer.
			if ops[i].end != ops[j].end {
				return ops[i].end
			}
			if ops[i].end {
				return ops[i].order > ops[j].order
			}
			return ops[i].order < ops[j].order
		})
		for _, op := range ops {
			if op.end {
				if err := pw.WriteSliceEnd(lane.uuid, op.ts-origin); err != nil {
					return len(lanes), err
				}
				continue
			}
			args := []perfetto.DebugAnnotation{
				perfetto.NewUintAnnotation("process_id", uint64(op.rec.rec.ProcessID)),
				perfetto.NewUintAnnotation("thread_id", uint64(op.rec.rec.ThreadID)),
			}
			if p, ok := procMap[op.rec.rec.ProcessID]; ok && p.Role != "" {
				args = append(args, perfetto.NewStringAnnotation("process_role", p.Role))
			}
			if err := pw.WriteSliceBeginWithAnnotations(lane.uuid, op.ts-origin, op.rec.rec.Name, "nvtx", args, nil); err != nil {
				return len(lanes), err
			}
		}
	}
	return len(lanes), nil
}

// ---------------------------------------------------------------------------
// Track 2: Go Host / Stacks

type externalStackIndex struct {
	byProcKindID map[[3]uint64]goAttribution
	byKindID     map[[2]uint64]goAttribution
}

func readSimplifiedExternalStacks(cap *cudaprof.Capture) externalStackIndex {
	idx := externalStackIndex{
		byProcKindID: make(map[[3]uint64]goAttribution),
		byKindID:     make(map[[2]uint64]goAttribution),
	}
	if cap == nil {
		return idx
	}
	candidateNames := []string{"external-stacks-v1.json", cudaprof.ExternalStacksName}
	for _, name := range candidateNames {
		data, ok := cap.Files[name]
		if !ok || len(data) == 0 {
			continue
		}
		var table cudaprof.ExternalStackTable
		if err := json.Unmarshal(data, &table); err != nil {
			continue
		}
		for _, row := range table.Stacks {
			attr := parseExternalFrames(row.Frames, "dynamic_external_stack")
			if !attr.valid() {
				continue
			}
			if row.Process != 0 {
				idx.byProcKindID[[3]uint64{row.Process, uint64(row.ExternalKind), row.ExternalID}] = attr
			}
			if _, exists := idx.byKindID[[2]uint64{uint64(row.ExternalKind), row.ExternalID}]; !exists {
				idx.byKindID[[2]uint64{uint64(row.ExternalKind), row.ExternalID}] = attr
			}
		}
	}
	return idx
}

func (idx externalStackIndex) lookup(process uint64, kind uint32, id uint64) (goAttribution, bool) {
	if process != 0 {
		if a, ok := idx.byProcKindID[[3]uint64{process, uint64(kind), id}]; ok {
			return a, true
		}
	}
	if a, ok := idx.byKindID[[2]uint64{uint64(kind), id}]; ok {
		return a, true
	}
	return goAttribution{}, false
}

func readSimplifiedGoCPUProfiles(cap *cudaprof.Capture) []simplifiedCPUHotspot {
	if cap == nil {
		return nil
	}
	var names []string
	for name := range cap.Files {
		if strings.HasPrefix(name, "stacks-go-") && strings.HasSuffix(name, ".pprof") {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	var out []simplifiedCPUHotspot
	for _, name := range names {
		p, err := profile.ParseData(cap.Files[name])
		if err != nil || p == nil || len(p.Sample) == 0 {
			continue
		}
		valIdx := 0
		for i, st := range p.SampleType {
			if st.Type == "cpu" || st.Unit == "nanoseconds" {
				valIdx = i
				break
			}
		}
		type agg struct {
			attr  goAttribution
			total int64
		}
		byFunc := make(map[string]*agg)
		var grandTotal int64
		for _, s := range p.Sample {
			if valIdx >= len(s.Value) {
				continue
			}
			v := s.Value[valIdx]
			if v <= 0 {
				continue
			}
			grandTotal += v
			fn, fileLine := pickPprofUserFrame(s.Location)
			if fn == "" {
				continue
			}
			entry := byFunc[fn]
			if entry == nil {
				entry = &agg{attr: goAttribution{Func: fn, FileLine: fileLine, Provenance: "go_cpu_pprof"}}
				byFunc[fn] = entry
			}
			entry.total += v
		}
		if grandTotal == 0 {
			continue
		}
		var list []*agg
		for _, a := range byFunc {
			list = append(list, a)
		}
		sort.Slice(list, func(i, j int) bool {
			if list[i].total != list[j].total {
				return list[i].total > list[j].total
			}
			return list[i].attr.Func < list[j].attr.Func
		})
		if len(list) > 10 {
			list = list[:10]
		}
		for _, item := range list {
			out = append(out, simplifiedCPUHotspot{
				attr:    item.attr,
				samples: item.total,
				pct:     float64(item.total) / float64(grandTotal) * 100,
				source:  name,
			})
		}
	}
	return out
}

func pickPprofUserFrame(locs []*profile.Location) (string, string) {
	var fallbackFn, fallbackFL string
	for _, loc := range locs {
		for _, line := range loc.Line {
			if line.Function == nil || line.Function.Name == "" {
				continue
			}
			fn := line.Function.Name
			fl := formatFileLine(line.Function.Filename, uint32(line.Line))
			if fallbackFn == "" {
				fallbackFn, fallbackFL = fn, fl
			}
			if !isInternalExportGoFrame(fn) {
				return fn, fl
			}
		}
	}
	return fallbackFn, fallbackFL
}

// scanSimplifiedGoLaunchSites performs a lightweight Go AST scan over -src
// paths (and any bundled .go files in cap.Files) to map observed kernel names
// to static Go launch sites when dynamic stacks are absent.
func scanSimplifiedGoLaunchSites(cap *cudaprof.Capture, srcPatterns []string, records []traceRecord) map[string]goAttribution {
	kernels := make(map[string]bool)
	for _, r := range records {
		if r.kind == trackDevice && (r.rec.Kind == cupti.ActivityKindKernel || r.rec.Kind == cupti.ActivityKindConcurrentKernel) && r.rec.Name != "" {
			kernels[r.rec.Name] = true
		}
	}
	if len(kernels) == 0 {
		return nil
	}

	type site struct {
		fn       string
		fileLine string
	}
	matches := make(map[string][]site)
	seenSite := make(map[string]map[string]bool)
	addMatch := func(kernel, fn, fileLine string) {
		if seenSite[kernel] == nil {
			seenSite[kernel] = make(map[string]bool)
		}
		key := fn + "@" + fileLine
		if seenSite[kernel][key] {
			return
		}
		seenSite[kernel][key] = true
		matches[kernel] = append(matches[kernel], site{fn: fn, fileLine: fileLine})
	}

	fset := token.NewFileSet()
	scanFile := func(filename string, src any) {
		file, err := parser.ParseFile(fset, filename, src, 0)
		if err != nil {
			return
		}
		pkgName := ""
		if file.Name != nil {
			pkgName = file.Name.Name
		}
		for _, decl := range file.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			fnName := formatExportFuncDeclName(pkgName, fd)
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				lit, ok := n.(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					return true
				}
				val, err := strconv.Unquote(lit.Value)
				if err != nil || val == "" {
					return true
				}
				if kernels[val] {
					pos := fset.Position(lit.Pos())
					addMatch(val, fnName, formatFileLine(filename, uint32(pos.Line)))
				}
				return true
			})
		}
	}

	filesScanned := 0
	// 1. Check any bundled .go files in cap.Files.
	if cap != nil {
		var bundled []string
		for name := range cap.Files {
			if strings.HasSuffix(name, ".go") {
				bundled = append(bundled, name)
			}
		}
		sort.Strings(bundled)
		for _, name := range bundled {
			if filesScanned >= simplifiedMaxStaticFiles {
				break
			}
			scanFile(name, cap.Files[name])
			filesScanned++
		}
	}

	// 2. Walk -src paths / patterns.
	for _, pat := range srcPatterns {
		if filesScanned >= simplifiedMaxStaticFiles {
			break
		}
		recursive := strings.HasSuffix(pat, "/...") || pat == "..."
		root := strings.TrimSuffix(pat, "/...")
		if root == "..." || root == "" {
			root = "."
		}
		info, err := os.Stat(root)
		if err != nil {
			continue
		}
		if !info.IsDir() {
			if strings.HasSuffix(root, ".go") {
				scanFile(root, nil)
				filesScanned++
			}
			continue
		}
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				if p != root && (!recursive || strings.HasPrefix(d.Name(), ".") || d.Name() == "testdata" || d.Name() == "vendor") {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
				return nil
			}
			if filesScanned >= simplifiedMaxStaticFiles {
				return fs.SkipAll
			}
			scanFile(p, nil)
			filesScanned++
			return nil
		})
	}

	if len(matches) == 0 {
		return nil
	}
	out := make(map[string]goAttribution, len(matches))
	for kernel, sites := range matches {
		sort.Slice(sites, func(i, j int) bool { return sites[i].fileLine < sites[j].fileLine })
		if len(sites) == 1 {
			out[kernel] = goAttribution{
				Func:       sites[0].fn,
				FileLine:   sites[0].fileLine,
				Provenance: "static_callgraph",
			}
			continue
		}
		cands := make([]string, len(sites))
		for i, s := range sites {
			cands[i] = s.fileLine
		}
		out[kernel] = goAttribution{
			Func:       sites[0].fn,
			FileLine:   sites[0].fileLine,
			Provenance: "static_callgraph_ambiguous",
			Candidates: cands,
		}
	}
	return out
}

func formatExportFuncDeclName(pkgName string, fd *ast.FuncDecl) string {
	name := fd.Name.Name
	if fd.Recv != nil && len(fd.Recv.List) > 0 {
		recv := exprString(fd.Recv.List[0].Type)
		if recv != "" {
			name = "(" + recv + ")." + name
		}
	}
	if pkgName != "" {
		return pkgName + "." + name
	}
	return name
}

func exprString(e ast.Expr) string {
	switch t := e.(type) {
	case *ast.Ident:
		return t.Name
	case *ast.StarExpr:
		return "*" + exprString(t.X)
	case *ast.IndexExpr:
		return exprString(t.X)
	case *ast.IndexListExpr:
		return exprString(t.X)
	}
	return ""
}

func resolveSimplifiedRecordGoAttribution(records []traceRecord, extStacks externalStackIndex, staticSites map[string]goAttribution) map[int]goAttribution {
	out := make(map[int]goAttribution)
	// First pass: resolve dynamic stacks directly on each record (stacks-*.jsonl or external-stacks-v1.json).
	corrAttr := make(map[uint32]goAttribution)
	for i, r := range records {
		if r.stack != nil && len(r.stack.Frames) > 0 {
			attr := pickStackRecordFrame(r.stack.Frames, r.stack.Language, "dynamic_stack")
			if attr.valid() {
				out[i] = attr
				if r.rec.CorrelationID != 0 {
					if _, exists := corrAttr[r.rec.CorrelationID]; !exists {
						corrAttr[r.rec.CorrelationID] = attr
					}
				}
				continue
			}
		}
		if len(r.external) > 0 {
			for kind, match := range r.external {
				if match.Status != "matched" {
					continue
				}
				if attr, ok := extStacks.lookup(r.process, kind, match.ExternalID); ok {
					out[i] = attr
					if r.rec.CorrelationID != 0 {
						if _, exists := corrAttr[r.rec.CorrelationID]; !exists {
							corrAttr[r.rec.CorrelationID] = attr
						}
					}
					break
				}
			}
		}
	}
	// Second pass: propagate CorrelationID-matched host stack to correlated kernels,
	// and apply static -src fallback only when no dynamic stack exists.
	for i, r := range records {
		if _, ok := out[i]; ok {
			continue
		}
		if r.rec.CorrelationID != 0 {
			if attr, ok := corrAttr[r.rec.CorrelationID]; ok {
				out[i] = attr
				continue
			}
		}
		if r.kind == trackDevice && staticSites != nil {
			if attr, ok := staticSites[r.rec.Name]; ok {
				out[i] = attr
			}
		}
	}
	return out
}

func buildSimplifiedGoHostSpans(
	records []traceRecord,
	recordGoAttr map[int]goAttribution,
	stackSamples []traceRecord,
	cpuHotspots []simplifiedCPUHotspot,
	staticSites map[string]goAttribution,
	origin uint64,
) []simplifiedGoSpan {
	var spans []simplifiedGoSpan

	// 1. Dynamic host/device spans that carry dynamic Go stacks (coalesced by caller).
	type rawSpan struct {
		start, end uint64
		attr       goAttribution
	}
	var dynamicSpans []rawSpan
	for i, r := range records {
		attr, ok := recordGoAttr[i]
		if !ok || attr.isPython() || (attr.Provenance != "dynamic_stack" && attr.Provenance != "dynamic_external_stack") {
			continue
		}
		if r.rec.End <= r.rec.Start {
			continue
		}
		dynamicSpans = append(dynamicSpans, rawSpan{start: r.rec.Start, end: r.rec.End, attr: attr})
	}
	sort.Slice(dynamicSpans, func(i, j int) bool { return dynamicSpans[i].start < dynamicSpans[j].start })
	for _, ds := range dynamicSpans {
		if len(spans) > 0 && !spans[len(spans)-1].instant &&
			spans[len(spans)-1].attr.Func == ds.attr.Func &&
			spans[len(spans)-1].attr.FileLine == ds.attr.FileLine &&
			ds.start <= spans[len(spans)-1].end+simplifiedCoalesceGapNs {
			if ds.end > spans[len(spans)-1].end {
				spans[len(spans)-1].end = ds.end
			}
			continue
		}
		label := ds.attr.Func
		if ds.attr.FileLine != "" {
			label = fmt.Sprintf("%s (%s)", ds.attr.Func, filepath.Base(ds.attr.FileLine))
		}
		spans = append(spans, simplifiedGoSpan{
			label: label,
			start: ds.start,
			end:   ds.end,
			attr:  ds.attr,
		})
	}

	// 2. Stack samples (from stacks-go-*.trace), rolled up by leaf frame (Python wall samples go to Host · Python).
	if len(stackSamples) > 0 {
		sorted := append([]traceRecord(nil), stackSamples...)
		sort.Slice(sorted, func(i, j int) bool { return sorted[i].rec.Start < sorted[j].rec.Start })
		for _, s := range sorted {
			if s.sample == nil || s.sample.Language == "python" {
				continue
			}
			attr := pickStackRecordFrame(s.sample.Frames, s.sample.Language, "dynamic_trace")
			if !attr.valid() || attr.isPython() {
				continue
			}
			label := attr.Func
			if attr.FileLine != "" {
				label = fmt.Sprintf("%s (%s)", attr.Func, filepath.Base(attr.FileLine))
			}
			spans = append(spans, simplifiedGoSpan{
				label:   label,
				start:   s.rec.Start,
				end:     s.rec.Start,
				attr:    attr,
				instant: true,
			})
		}
	}

	// 3. Go CPU profile hotspots from stacks-go-*.pprof.
	for _, h := range cpuHotspots {
		label := fmt.Sprintf("Go CPU %.1f%%: %s", h.pct, h.attr.Func)
		spans = append(spans, simplifiedGoSpan{
			label:   label,
			start:   origin,
			end:     origin,
			attr:    h.attr,
			instant: true,
			extra: []perfetto.DebugAnnotation{
				perfetto.NewDoubleAnnotation("cpu_pct", h.pct),
				perfetto.NewIntAnnotation("samples", h.samples),
				perfetto.NewStringAnnotation("source_profile", h.source),
			},
		})
	}

	// 4. Static -src Go launch sites summary (when -src matched kernels and no dynamic stacks were present).
	if len(staticSites) > 0 && len(dynamicSpans) == 0 {
		names := make([]string, 0, len(staticSites))
		for k := range staticSites {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, k := range names {
			attr := staticSites[k]
			label := fmt.Sprintf("Static launch %s -> %s", attr.Func, k)
			spans = append(spans, simplifiedGoSpan{
				label:   label,
				start:   origin,
				end:     origin,
				attr:    attr,
				instant: true,
				extra:   []perfetto.DebugAnnotation{perfetto.NewStringAnnotation("kernel", k)},
			})
		}
	}

	return spans
}

func writeSimplifiedGoHostTrack(pw *perfetto.Writer, trackUUID uint64, spans []simplifiedGoSpan, origin uint64) error {
	var lastEnd uint64
	for _, s := range spans {
		args := append([]perfetto.DebugAnnotation(nil), s.attr.annotations()...)
		args = append(args, s.extra...)
		if s.instant || s.end <= s.start {
			ts := uint64(0)
			if s.start >= origin {
				ts = s.start - origin
			}
			if err := pw.WriteFlowInstant(trackUUID, ts, s.label, "go_host", args, nil, nil); err != nil {
				return err
			}
			continue
		}
		start := s.start
		if start < lastEnd {
			start = lastEnd
		}
		if s.end <= start {
			continue
		}
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, start-origin, s.label, "go_host", args, s.attr.sourceLocation()); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, s.end-origin); err != nil {
			return err
		}
		lastEnd = s.end
	}
	return nil
}

// collectSimplifiedPythonWallSamples gathers Python wall-clock samples from
// both already-attached trackStackSample records and directly from any
// stacks-python-wall-*.jsonl attachments (so multi-process SGLang scheduler
// and tokenizer PIDs without CUPTI journals are still aligned above GPU idle
// canyons).
func collectSimplifiedPythonWallSamples(cap *cudaprof.Capture, stackSamples []traceRecord, origin uint64) []cudaprof.StackSample {
	type sampleKey struct {
		pid  int
		tid  uint64
		time uint64
	}
	seen := make(map[sampleKey]bool)
	var out []cudaprof.StackSample
	for _, r := range stackSamples {
		if r.sample == nil || r.sample.Language != "python" || len(r.sample.Frames) == 0 || r.sample.Time == 0 {
			continue
		}
		k := sampleKey{pid: r.sample.PID, tid: r.sample.TID, time: r.sample.Time}
		if seen[k] {
			continue
		}
		seen[k] = true
		out = append(out, *r.sample)
	}
	for _, s := range readPythonWallSamples(cap) {
		if s.Time < origin {
			continue
		}
		k := sampleKey{pid: s.PID, tid: s.TID, time: s.Time}
		if seen[k] {
			continue
		}
		seen[k] = true
		out = append(out, s)
	}
	return out
}

func buildSimplifiedPythonHostSpans(
	records []traceRecord,
	recordAttr map[int]goAttribution,
	pyWallSamples []cudaprof.StackSample,
	procMap map[uint32]hostProcessInfo,
	origin uint64,
) []simplifiedGoSpan {
	var spans []simplifiedGoSpan

	// 1. Dynamic Python launch/scope spans from stacks-python-*.jsonl or external-stacks.
	type rawPySpan struct {
		start, end uint64
		pid, tid   uint32
		attr       goAttribution
	}
	var launchSpans []rawPySpan
	for i, r := range records {
		attr, ok := recordAttr[i]
		if !ok || !attr.isPython() {
			continue
		}
		if r.rec.End <= r.rec.Start {
			continue
		}
		pid := r.rec.ProcessID
		if pid == 0 && r.process != 0 {
			pid = uint32(r.process)
		}
		launchSpans = append(launchSpans, rawPySpan{
			start: r.rec.Start,
			end:   r.rec.End,
			pid:   pid,
			tid:   r.rec.ThreadID,
			attr:  attr,
		})
	}
	sort.Slice(launchSpans, func(i, j int) bool {
		if launchSpans[i].pid != launchSpans[j].pid {
			return launchSpans[i].pid < launchSpans[j].pid
		}
		return launchSpans[i].start < launchSpans[j].start
	})
	for _, ls := range launchSpans {
		role := ""
		if p, ok := procMap[ls.pid]; ok {
			role = p.Role
		}
		if len(spans) > 0 && spans[len(spans)-1].pid == ls.pid &&
			spans[len(spans)-1].attr.Func == ls.attr.Func &&
			spans[len(spans)-1].attr.FileLine == ls.attr.FileLine &&
			ls.start <= spans[len(spans)-1].end+simplifiedCoalesceGapNs {
			if ls.end > spans[len(spans)-1].end {
				spans[len(spans)-1].end = ls.end
			}
			continue
		}
		label := ls.attr.Func
		if ls.attr.Category != "" {
			label = ls.attr.Category + " · " + label
		}
		if ls.attr.FileLine != "" {
			label = fmt.Sprintf("%s (%s)", label, filepath.Base(ls.attr.FileLine))
		}
		spans = append(spans, simplifiedGoSpan{
			label:       label,
			start:       ls.start,
			end:         ls.end,
			attr:        ls.attr,
			pid:         ls.pid,
			tid:         ls.tid,
			processRole: role,
		})
	}

	// 2. Python wall-clock stack samples coalesced per (PID, TID) into duration slices.
	type threadKey struct {
		pid uint32
		tid uint32
	}
	byThread := make(map[threadKey][]cudaprof.StackSample)
	for _, s := range pyWallSamples {
		if s.PID <= 0 || s.Time == 0 || len(s.Frames) == 0 {
			continue
		}
		k := threadKey{pid: uint32(s.PID), tid: uint32(s.TID)}
		byThread[k] = append(byThread[k], s)
	}
	keys := make([]threadKey, 0, len(byThread))
	for k := range byThread {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].pid != keys[j].pid {
			return keys[i].pid < keys[j].pid
		}
		return keys[i].tid < keys[j].tid
	})

	for _, k := range keys {
		list := byThread[k]
		sort.Slice(list, func(i, j int) bool { return list[i].Time < list[j].Time })
		width := uint64(estimateWallSampleWidth(list))
		role := ""
		if p, ok := procMap[k.pid]; ok {
			role = p.Role
		}
		var threadSpans []simplifiedGoSpan
		for idx, s := range list {
			start := s.Time
			if start < origin {
				start = origin
			}
			end := start + width
			if idx+1 < len(list) && list[idx+1].Time > start && list[idx+1].Time < end {
				end = list[idx+1].Time
			}
			if end <= start {
				end = start + 1
			}
			_, cat, shortLbl := classifyPythonWallSample(s.Frames)
			chosen := pickPythonFrame(s.Frames)
			fl := formatFileLine(chosen.File, chosen.Line)
			attr := goAttribution{
				Lang:       "python",
				Category:   cat,
				Func:       chosen.Function,
				FileLine:   fl,
				Provenance: "wall_stack_snapshot",
				Stack:      formatStackLines(s.Frames, 8),
			}
			label := shortLbl
			if fl != "" {
				label = fmt.Sprintf("%s (%s)", shortLbl, filepath.Base(fl))
			}
			if len(threadSpans) > 0 {
				last := &threadSpans[len(threadSpans)-1]
				if last.attr.Func == attr.Func && last.attr.FileLine == attr.FileLine &&
					last.attr.Category == attr.Category &&
					start <= last.end+uint64(pyWallMaxCoalesceGapNanos) {
					if end > last.end {
						last.end = end
					}
					continue
				}
			}
			threadSpans = append(threadSpans, simplifiedGoSpan{
				label:       label,
				start:       start,
				end:         end,
				attr:        attr,
				pid:         k.pid,
				tid:         k.tid,
				processRole: role,
			})
		}
		spans = append(spans, threadSpans...)
	}

	return spans
}

func writeSimplifiedPythonHostTracks(
	pw *perfetto.Writer,
	allocTrack func(string) (uint64, error),
	spans []simplifiedGoSpan,
	processes []hostProcessInfo,
	origin uint64,
) error {
	if len(spans) == 0 {
		return nil
	}
	byPID := make(map[uint32][]simplifiedGoSpan)
	var pids []uint32
	for _, s := range spans {
		if _, exists := byPID[s.pid]; !exists {
			pids = append(pids, s.pid)
		}
		byPID[s.pid] = append(byPID[s.pid], s)
	}
	if len(pids) <= 1 {
		uuid, err := allocTrack(simplifiedTrackPythonHost)
		if err != nil {
			return err
		}
		return writeSimplifiedPythonTrackEvents(pw, uuid, spans, origin)
	}

	procOrder := make(map[uint32]int, len(processes))
	procLabel := make(map[uint32]string, len(processes))
	for i, p := range processes {
		procOrder[p.PID] = i
		procLabel[p.PID] = p.Label
	}
	sort.Slice(pids, func(i, j int) bool {
		oi, oki := procOrder[pids[i]]
		oj, okj := procOrder[pids[j]]
		if oki != okj {
			return oki
		}
		if oki && oi != oj {
			return oi < oj
		}
		return pids[i] < pids[j]
	})

	for _, pid := range pids {
		lbl := procLabel[pid]
		if lbl == "" {
			lbl = fmt.Sprintf("PID %d", pid)
		}
		trackName := fmt.Sprintf("%s [%s]", simplifiedTrackPythonHost, lbl)
		uuid, err := allocTrack(trackName)
		if err != nil {
			return err
		}
		if err := writeSimplifiedPythonTrackEvents(pw, uuid, byPID[pid], origin); err != nil {
			return err
		}
	}
	return nil
}

func writeSimplifiedPythonTrackEvents(pw *perfetto.Writer, trackUUID uint64, spans []simplifiedGoSpan, origin uint64) error {
	sorted := append([]simplifiedGoSpan(nil), spans...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].start != sorted[j].start {
			return sorted[i].start < sorted[j].start
		}
		return sorted[i].end < sorted[j].end
	})
	var lastEnd uint64
	for _, s := range sorted {
		args := append([]perfetto.DebugAnnotation(nil), s.attr.annotations()...)
		if s.pid != 0 {
			args = append(args, perfetto.NewUintAnnotation("process_id", uint64(s.pid)))
		}
		if s.tid != 0 {
			args = append(args, perfetto.NewUintAnnotation("thread_id", uint64(s.tid)))
		}
		if s.processRole != "" {
			args = append(args, perfetto.NewStringAnnotation("process_role", s.processRole))
		}
		args = append(args, s.extra...)
		if s.instant || s.end <= s.start {
			ts := uint64(0)
			if s.start >= origin {
				ts = s.start - origin
			}
			if err := pw.WriteFlowInstant(trackUUID, ts, s.label, "python_host", args, nil, nil); err != nil {
				return err
			}
			continue
		}
		start := s.start
		if start < lastEnd {
			start = lastEnd
		}
		if s.end <= start {
			continue
		}
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, start-origin, s.label, "python_host", args, s.attr.sourceLocation()); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, s.end-origin); err != nil {
			return err
		}
		lastEnd = s.end
	}
	return nil
}

func mergeSimplifiedIntervals(recs []traceRecord) ([]simplifiedInterval, uint64) {
	if len(recs) == 0 {
		return nil, 0
	}
	ivs := make([]simplifiedInterval, 0, len(recs))
	for _, r := range recs {
		if r.rec.End > r.rec.Start {
			ivs = append(ivs, simplifiedInterval{start: r.rec.Start, end: r.rec.End})
		}
	}
	if len(ivs) == 0 {
		return nil, 0
	}
	sort.Slice(ivs, func(i, j int) bool {
		if ivs[i].start != ivs[j].start {
			return ivs[i].start < ivs[j].start
		}
		return ivs[i].end < ivs[j].end
	})
	merged := []simplifiedInterval{ivs[0]}
	for _, iv := range ivs[1:] {
		last := &merged[len(merged)-1]
		if iv.start <= last.end {
			if iv.end > last.end {
				last.end = iv.end
			}
			continue
		}
		merged = append(merged, iv)
	}
	var total uint64
	for _, iv := range merged {
		total += iv.end - iv.start
	}
	return merged, total
}

func computeSimplifiedIdleGaps(
	mergedActive []simplifiedInterval,
	computeRecs []indexedTraceRecord,
	syncRecs []traceRecord,
	allHostAPIs []traceRecord,
	blockingAPIs []indexedTraceRecord,
	recordGoAttr map[int]goAttribution,
	pySpans []simplifiedGoSpan,
) []simplifiedIdleGap {
	if len(mergedActive) < 2 {
		return nil
	}
	// Index earliest kernel start -> queued/submitted timestamps for hw-queue detection.
	nextQueued := make(map[uint64]uint64, len(computeRecs))
	for _, item := range computeRecs {
		r := item.tr
		q := r.rec.Submitted
		if q == 0 || (r.rec.Queued != 0 && r.rec.Queued < q) {
			q = r.rec.Queued
		}
		if q != 0 {
			if prev, ok := nextQueued[r.rec.Start]; !ok || q < prev {
				nextQueued[r.rec.Start] = q
			}
		}
	}
	// Sort blocking APIs and sync records by start for linear-ish scanning.
	sortedSync := append([]traceRecord(nil), syncRecs...)
	sort.Slice(sortedSync, func(i, j int) bool { return sortedSync[i].rec.Start < sortedSync[j].rec.Start })
	sortedBlock := append([]indexedTraceRecord(nil), blockingAPIs...)
	sort.Slice(sortedBlock, func(i, j int) bool { return sortedBlock[i].tr.rec.Start < sortedBlock[j].tr.rec.Start })
	sortedAPIs := append([]traceRecord(nil), allHostAPIs...)
	sort.Slice(sortedAPIs, func(i, j int) bool { return sortedAPIs[i].rec.Start < sortedAPIs[j].rec.Start })

	var gaps []simplifiedIdleGap
	syncIdx, blockIdx, apiIdx := 0, 0, 0
	for i := 0; i+1 < len(mergedActive); i++ {
		gapStart := mergedActive[i].end
		gapEnd := mergedActive[i+1].start
		if gapEnd <= gapStart || gapEnd-gapStart < simplifiedIdleThresholdNs {
			continue
		}

		// Compute overlapping sync overlay.
		for syncIdx < len(sortedSync) && sortedSync[syncIdx].rec.End <= gapStart {
			syncIdx++
		}
		var syncOverlay uint64
		for j := syncIdx; j < len(sortedSync) && sortedSync[j].rec.Start < gapEnd; j++ {
			ovStart := max(gapStart, sortedSync[j].rec.Start)
			ovEnd := min(gapEnd, sortedSync[j].rec.End)
			if ovEnd > ovStart {
				syncOverlay += ovEnd - ovStart
			}
		}

		// Find longest overlapping blocking host API.
		for blockIdx < len(sortedBlock) && sortedBlock[blockIdx].tr.rec.End <= gapStart {
			blockIdx++
		}
		var bestAPI string
		var bestAPIOverlap uint64
		var bestGoAttr goAttribution
		for j := blockIdx; j < len(sortedBlock) && sortedBlock[j].tr.rec.Start < gapEnd; j++ {
			rec := sortedBlock[j].tr.rec
			ovStart := max(gapStart, rec.Start)
			ovEnd := min(gapEnd, rec.End)
			if ovEnd > ovStart && ovEnd-ovStart > bestAPIOverlap {
				bestAPIOverlap = ovEnd - ovStart
				bestAPI = decodeAPIName(rec.Kind, rec.CallbackID, rec.Name)
				bestGoAttr = recordGoAttr[sortedBlock[j].idx]
			}
		}

		// Determine attribution: hw-queue vs driver-submission vs host-behind.
		attr := "host-behind"
		if q := nextQueued[gapEnd]; q != 0 && q <= gapStart {
			attr = "hw-queue"
		} else {
			for apiIdx < len(sortedAPIs) && sortedAPIs[apiIdx].rec.End <= gapStart {
				apiIdx++
			}
			var apiOverlay uint64
			for j := apiIdx; j < len(sortedAPIs) && sortedAPIs[j].rec.Start < gapEnd; j++ {
				ovStart := max(gapStart, sortedAPIs[j].rec.Start)
				ovEnd := min(gapEnd, sortedAPIs[j].rec.End)
				if ovEnd > ovStart {
					apiOverlay += ovEnd - ovStart
				}
			}
			if apiOverlay > (gapEnd-gapStart)/2 && bestAPIOverlap == 0 {
				attr = "driver-submission"
			}
		}

		// If no blocking API Go attribution matched, attribute to dominant overlapping Python host span.
		if !bestGoAttr.valid() && len(pySpans) > 0 {
			var bestPyOverlap uint64
			for _, ps := range pySpans {
				if ps.end <= gapStart || ps.start >= gapEnd {
					continue
				}
				ovStart := max(gapStart, ps.start)
				ovEnd := min(gapEnd, ps.end)
				if ovEnd > ovStart && ovEnd-ovStart > bestPyOverlap {
					bestPyOverlap = ovEnd - ovStart
					bestGoAttr = ps.attr
				}
			}
		}

		gaps = append(gaps, simplifiedIdleGap{
			start:         gapStart,
			end:           gapEnd,
			attribution:   attr,
			syncOverlayNs: syncOverlay,
			blockingAPI:   bestAPI,
			goAttr:        bestGoAttr,
		})
	}
	return gaps
}

func writeSimplifiedIdleCanyonsTrack(pw *perfetto.Writer, trackUUID uint64, gaps []simplifiedIdleGap, origin uint64) error {
	for _, g := range gaps {
		dur := g.end - g.start
		label := fmt.Sprintf("IDLE %s [%s]", formatDurationCompact(dur), g.attribution)
		args := []perfetto.DebugAnnotation{
			perfetto.NewUintAnnotation("gap_ns", dur),
			perfetto.NewDoubleAnnotation("gap_ms", float64(dur)/1e6),
			perfetto.NewStringAnnotation("attribution", g.attribution),
		}
		if g.syncOverlayNs > 0 {
			args = append(args, perfetto.NewDoubleAnnotation("sync_overlay_ms", float64(g.syncOverlayNs)/1e6))
		}
		if g.blockingAPI != "" {
			args = append(args, perfetto.NewStringAnnotation("blocking_api", g.blockingAPI))
		}
		args = append(args, g.goAttr.annotations()...)
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, g.start-origin, label, "gpu_idle_canyon", args, g.goAttr.sourceLocation()); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, g.end-origin); err != nil {
			return err
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Track 4: Coalesced Op/Family Rollup

// classifyExportKernelFamily maps a CUDA kernel symbol to a readable family
// name, covering SGLang / PyTorch kernels (FlashInfer, Triton, cuBLAS/CUTLASS,
// NCCL, RoPE/RMSNorm, Sampling/Top-K) and distinguishing unaligned ds4_q8_0_matvec
// from aligned Q8_1.
func classifyExportKernelFamily(name string) (family string, unaligned bool) {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "q8_0_matvec_q8_1") || (strings.Contains(lower, "q8_1") && strings.Contains(lower, "aligned")):
		return "Q8_1 Aligned Matvec", false
	case strings.Contains(lower, "ds4_q8_0_matvec") || (strings.Contains(lower, "q8_0_matvec") && !strings.Contains(lower, "q8_1")):
		return "Unaligned Q8_0 Matvec (ds4_q8_0_matvec)", true
	case strings.Contains(lower, "d2r") || strings.Contains(lower, "dense_q8"):
		return "Batch Verify D2R", false
	case isCollectiveKernelName(lower):
		return "Collective / NVLink", false
	case strings.Contains(lower, "flashinfer") || strings.Contains(lower, "batchdecodewithpagedkvcache") ||
		strings.Contains(lower, "batchprefillwith") || strings.Contains(lower, "singledecodewith") ||
		strings.Contains(lower, "singleprefillwith") || strings.Contains(lower, "paged_attention") ||
		strings.Contains(lower, "attn") || strings.Contains(lower, "flash") || strings.Contains(lower, "fmha") ||
		strings.Contains(lower, "mla") || strings.Contains(lower, "kv_cache") || strings.Contains(lower, "sdpa"):
		return "FlashInfer / Attention", false
	case strings.Contains(lower, "triton_") || strings.Contains(lower, "_triton_") || strings.Contains(lower, "triton") ||
		strings.Contains(lower, "fused_moe_kernel"):
		return "Triton", false
	case strings.Contains(lower, "top_k") || strings.Contains(lower, "topk") || strings.Contains(lower, "top_p") ||
		strings.Contains(lower, "topp") || strings.Contains(lower, "min_p") || strings.Contains(lower, "sampling") ||
		strings.Contains(lower, "sample") || strings.Contains(lower, "renorm_prob") ||
		strings.Contains(lower, "multinomial") || strings.Contains(lower, "argmax") || strings.Contains(lower, "gumbel"):
		return "Sampling / Top-K", false
	case strings.Contains(lower, "rms_norm") || strings.Contains(lower, "rmsnorm") || strings.Contains(lower, "fused_add_rms") ||
		strings.Contains(lower, "layernorm") || strings.Contains(lower, "layer_norm") || strings.Contains(lower, "rope") ||
		strings.Contains(lower, "rotary") || strings.Contains(lower, "norm") || strings.Contains(lower, "hc_"):
		return "RoPE / RMSNorm", false
	case strings.Contains(lower, "moe") || strings.Contains(lower, "swiglu") || strings.Contains(lower, "silu") ||
		strings.Contains(lower, "gelu") || strings.Contains(lower, "expert"):
		return "MoE / FFN", false
	case strings.Contains(lower, "cublas") || strings.Contains(lower, "cutlass") || strings.Contains(lower, "nvjet") ||
		strings.Contains(lower, "xmma_gemm") || strings.Contains(lower, "scaled_mm") || strings.Contains(lower, "marlin") ||
		strings.Contains(lower, "gemm") || strings.Contains(lower, "gemv") || strings.Contains(lower, "matmul") ||
		strings.Contains(lower, "mmq") || strings.Contains(lower, "matvec"):
		return "cuBLAS / CUTLASS GEMM", false
	case strings.Contains(lower, "softmax") || strings.Contains(lower, "reduce"):
		return "Reduce / Softmax", false
	case strings.Contains(lower, "embed") || strings.Contains(lower, "cast") || strings.Contains(stripTemplateArgs(lower), "quant") ||
		strings.Contains(stripTemplateArgs(lower), "dequant") || strings.Contains(lower, "pack") || strings.Contains(lower, "unpack") ||
		strings.Contains(lower, "copy") || strings.Contains(lower, "transpose") || strings.Contains(lower, "elementwise"):
		return "Quant / Copy / Prep", false
	case name == "":
		return "Other Kernels", false
	default:
		return shortKernelFamily(name), false
	}
}

func shortKernelFamily(name string) string {
	// Trim template args and parameter lists for concise family labels.
	if idx := strings.IndexAny(name, "<("); idx > 0 {
		name = name[:idx]
	}
	if idx := strings.LastIndex(name, "::"); idx >= 0 && idx+2 < len(name) {
		name = name[idx+2:]
	}
	if len(name) > 40 {
		name = name[:40]
	}
	return name
}

func coalesceSimplifiedOpBursts(computeRecs []indexedTraceRecord, recordGoAttr map[int]goAttribution) ([]simplifiedOpBurst, []familyTotal) {
	if len(computeRecs) == 0 {
		return nil, nil
	}
	sorted := append([]indexedTraceRecord(nil), computeRecs...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].tr.rec.Start != sorted[j].tr.rec.Start {
			return sorted[i].tr.rec.Start < sorted[j].tr.rec.Start
		}
		return sorted[i].tr.rec.End < sorted[j].tr.rec.End
	})

	totalsMap := make(map[string]*familyTotal)
	var bursts []simplifiedOpBurst
	for _, item := range sorted {
		r := item.tr
		if r.rec.End <= r.rec.Start {
			continue
		}
		dur := r.rec.End - r.rec.Start
		name := r.rec.DisplayName
		if name == "" {
			name = r.rec.Name
		}
		fam, unaligned := classifyExportKernelFamily(name)
		attr := recordGoAttr[item.idx]

		ft := totalsMap[fam]
		if ft == nil {
			ft = &familyTotal{family: fam, unaligned: unaligned}
			totalsMap[fam] = ft
		}
		ft.activeNs += dur
		ft.kernelCount++
		if dur > ft.topKernelNs {
			ft.topKernelNs = dur
			ft.topKernel = name
		}

		// Coalesce contiguous same-family kernels on the same device and process with gap < 1 ms.
		pid := uint64(traceRecordPID(r))
		if len(bursts) > 0 {
			last := &bursts[len(bursts)-1]
			if last.family == fam && last.device == r.rec.DeviceID && last.process == pid && last.journal == r.journal && r.rec.Start <= last.end+simplifiedCoalesceGapNs {
				if r.rec.End > last.end {
					last.end = r.rec.End
				}
				last.activeNs += dur
				last.kernelCount++
				if dur > last.topKernelNs {
					last.topKernelNs = dur
					last.topKernel = name
					if attr.valid() {
						last.goAttr = attr
					}
				} else if !last.goAttr.valid() && attr.valid() {
					last.goAttr = attr
				}
				if r.rec.CorrelationID != 0 {
					last.corrs[r.rec.CorrelationID] = true
				}
				continue
			}
		}
		corrs := make(map[uint32]bool)
		if r.rec.CorrelationID != 0 {
			corrs[r.rec.CorrelationID] = true
		}
		bursts = append(bursts, simplifiedOpBurst{
			family:      fam,
			unaligned:   unaligned,
			device:      r.rec.DeviceID,
			process:     pid,
			journal:     r.journal,
			start:       r.rec.Start,
			end:         r.rec.End,
			activeNs:    dur,
			kernelCount: 1,
			topKernel:   name,
			topKernelNs: dur,
			corrs:       corrs,
			goAttr:      attr,
		})
	}

	// When interleaved micro-kernels (e.g. RMSNorm -> Matvec -> RoPE -> Attn)
	// still produce > 1000 bursts, roll adjacent micro-bursts within each
	// contiguous active window (< 1 ms gap) into dominant-family spans while
	// keeping unaligned ds4_q8_0_matvec bursts separate and never bridging
	// >= 1 ms GPU idle canyons.
	if len(bursts) > 1000 {
		bursts = compactSimplifiedOpBursts(bursts)
	}

	totals := make([]familyTotal, 0, len(totalsMap))
	for _, ft := range totalsMap {
		totals = append(totals, *ft)
	}
	sort.Slice(totals, func(i, j int) bool {
		if totals[i].activeNs != totals[j].activeNs {
			return totals[i].activeNs > totals[j].activeNs
		}
		return totals[i].family < totals[j].family
	})
	return bursts, totals
}

func compactSimplifiedOpBursts(bursts []simplifiedOpBurst) []simplifiedOpBurst {
	const targetChunkNs uint64 = 4_000_000 // ~4 ms active compute rollups
	var out []simplifiedOpBurst
	var famNs map[string]uint64
	var domFam string
	var domNs uint64

	flush := func() {
		if len(out) > 0 && domFam != "" {
			out[len(out)-1].family = domFam
		}
	}

	for _, b := range bursts {
		if len(out) > 0 {
			last := &out[len(out)-1]
			sameWindow := last.device == b.device &&
				last.process == b.process &&
				last.journal == b.journal &&
				b.start <= last.end+simplifiedCoalesceGapNs &&
				b.end-last.start <= targetChunkNs
			if sameWindow {
				if b.end > last.end {
					last.end = b.end
				}
				last.activeNs += b.activeNs
				last.kernelCount += b.kernelCount
				if b.topKernelNs > last.topKernelNs {
					last.topKernelNs = b.topKernelNs
					last.topKernel = b.topKernel
					if b.goAttr.valid() {
						last.goAttr = b.goAttr
					}
				} else if !last.goAttr.valid() && b.goAttr.valid() {
					last.goAttr = b.goAttr
				}
				for cid := range b.corrs {
					last.corrs[cid] = true
				}
				famNs[b.family] += b.activeNs
				if famNs[b.family] > domNs {
					domNs = famNs[b.family]
					domFam = b.family
				}
				continue
			}
			flush()
		}
		corrs := make(map[uint32]bool, len(b.corrs))
		for cid := range b.corrs {
			corrs[cid] = true
		}
		b.corrs = corrs
		out = append(out, b)
		famNs = map[string]uint64{b.family: b.activeNs}
		domFam = b.family
		domNs = b.activeNs
	}
	flush()
	return out
}

func writeSimplifiedOpRollupTrack(
	pw *perfetto.Writer,
	trackUUID uint64,
	bursts []simplifiedOpBurst,
	totalComputeNs, origin uint64,
	flowByCorr map[uint32]uint64,
	matchedFlowIDs map[uint64]bool,
) error {
	var lastEnd uint64
	for _, b := range bursts {
		start := b.start
		if start < lastEnd {
			start = lastEnd
		}
		if b.end <= start {
			continue
		}
		pctGPU := 0.0
		if totalComputeNs > 0 {
			pctGPU = float64(b.activeNs) / float64(totalComputeNs) * 100
		}
		label := b.family
		if b.kernelCount > 1 {
			label = fmt.Sprintf("%s (%dx, %s)", b.family, b.kernelCount, formatDurationCompact(b.activeNs))
		}
		args := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("family", b.family),
			perfetto.NewIntAnnotation("kernel_count", int64(b.kernelCount)),
			perfetto.NewUintAnnotation("active_ns", b.activeNs),
			perfetto.NewStringAnnotation("top_kernel", b.topKernel),
			perfetto.NewDoubleAnnotation("pct_of_gpu", pctGPU),
		}
		args = append(args, b.goAttr.annotations()...)
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, start-origin, label, "gpu_op_rollup", args, b.goAttr.sourceLocation()); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, b.end-origin); err != nil {
			return err
		}
		lastEnd = b.end

		// Terminate any CorrelationID-matched flow arrows from blocking host APIs.
		var termFlows []uint64
		for corr := range b.corrs {
			if fid, ok := flowByCorr[corr]; ok && !matchedFlowIDs[fid] {
				termFlows = append(termFlows, fid)
				matchedFlowIDs[fid] = true
			}
		}
		if len(termFlows) > 0 {
			sort.Slice(termFlows, func(i, j int) bool { return termFlows[i] < termFlows[j] })
			if err := pw.WriteFlowInstant(trackUUID, start-origin, "correlated_gpu_op", "cuda_flow", nil, nil, termFlows); err != nil {
				return err
			}
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Track 5: Blocking Host APIs (>= 1 ms)

// decodeAPIName decodes a CUPTI Driver/Runtime CallbackID into a readable CUDA
// symbol name (e.g. cuStreamSynchronize, cudaMemcpy) instead of literal "driver".
func decodeAPIName(kind cupti.ActivityKind, cbid uint32, fallback string) string {
	if cbid != 0 {
		switch kind {
		case cupti.ActivityKindDriver:
			s := cupti.DriverTraceCBID(cbid).String()
			if strings.HasPrefix(s, "DriverCBID") && s != "DriverCBIDInvalid" {
				return formatCBIDSymbol(strings.TrimPrefix(s, "DriverCBID"))
			}
		case cupti.ActivityKindRuntime:
			s := cupti.RuntimeTraceCBID(cbid).String()
			if strings.HasPrefix(s, "RuntimeCBID") && s != "RuntimeCBIDInvalid" {
				return formatCBIDSymbol(strings.TrimPrefix(s, "RuntimeCBID"))
			}
		}
	}
	if fallback != "" && fallback != "driver" && fallback != "runtime" {
		return fallback
	}
	if cbid != 0 {
		if kind == cupti.ActivityKindDriver {
			return fmt.Sprintf("cuDriverAPI(%d)", cbid)
		}
		return fmt.Sprintf("cudaRuntimeAPI(%d)", cbid)
	}
	if kind == cupti.ActivityKindDriver {
		return "cuDriverAPI"
	}
	return "cudaRuntimeAPI"
}

func formatCBIDSymbol(s string) string {
	if s == "" {
		return s
	}
	// Strip version suffix like V3020, V12020, V2 if preceded by letters.
	for i := len(s) - 1; i > 0; i-- {
		if s[i] == 'V' && i+1 < len(s) && allDigits(s[i+1:]) {
			s = s[:i]
			break
		}
	}
	r := []rune(s)
	r[0] = unicode.ToLower(r[0])
	return string(r)
}

func allDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func writeSimplifiedBlockingAPITracks(
	pw *perfetto.Writer,
	allocTrack func(string) (uint64, error),
	blockingAPIs []indexedTraceRecord,
	recordGoAttr map[int]goAttribution,
	procMap map[uint32]hostProcessInfo,
	origin uint64,
	flowByCorr map[uint32]uint64,
	validFlowIDs map[uint64]bool,
) error {
	mainUUID, err := allocTrack(simplifiedTrackBlockingAPI)
	if err != nil {
		return err
	}
	if len(blockingAPIs) == 0 {
		return nil
	}
	sorted := append([]indexedTraceRecord(nil), blockingAPIs...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].tr.rec.Start != sorted[j].tr.rec.Start {
			return sorted[i].tr.rec.Start < sorted[j].tr.rec.Start
		}
		return sorted[i].tr.rec.End < sorted[j].tr.rec.End
	})

	type apiLane struct {
		uuid uint64
		end  uint64
	}
	lanes := []apiLane{{uuid: mainUUID}}

	for _, item := range sorted {
		r := item.tr
		slot := -1
		for j := range lanes {
			if lanes[j].end <= r.rec.Start {
				slot = j
				break
			}
		}
		if slot < 0 {
			uuid, err := allocTrack(fmt.Sprintf("%s (overlap %d)", simplifiedTrackBlockingAPI, len(lanes)))
			if err != nil {
				return err
			}
			lanes = append(lanes, apiLane{uuid: uuid})
			slot = len(lanes) - 1
		}
		lanes[slot].end = r.rec.End
		trackUUID := lanes[slot].uuid

		name := decodeAPIName(r.rec.Kind, r.rec.CallbackID, r.rec.Name)
		args := []perfetto.DebugAnnotation{
			perfetto.NewUintAnnotation("callback_id", uint64(r.rec.CallbackID)),
			perfetto.NewUintAnnotation("correlation_id", uint64(r.rec.CorrelationID)),
			perfetto.NewUintAnnotation("process_id", uint64(r.rec.ProcessID)),
			perfetto.NewUintAnnotation("thread_id", uint64(r.rec.ThreadID)),
			perfetto.NewDoubleAnnotation("dur_ms", float64(r.rec.End-r.rec.Start)/1e6),
		}
		if p, ok := procMap[r.rec.ProcessID]; ok && p.Role != "" {
			args = append(args, perfetto.NewStringAnnotation("process_role", p.Role))
		}
		attr := recordGoAttr[item.idx]
		args = append(args, attr.annotations()...)
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, r.rec.Start-origin, name, "blocking_host_api", args, attr.sourceLocation()); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, r.rec.End-origin); err != nil {
			return err
		}
		// Emit outgoing CorrelationID flow arrow if a GPU op or sync/memcpy matched it.
		if fid, ok := flowByCorr[r.rec.CorrelationID]; ok && validFlowIDs[fid] {
			if err := pw.WriteFlowInstant(trackUUID, r.rec.Start-origin, name+" -> GPU", "cuda_flow", nil, []uint64{fid}, nil); err != nil {
				return err
			}
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Track 6: Sync & Memcpy

func coalesceSimplifiedSyncMemcpy(syncRecs, memcpyRecs []traceRecord) []simplifiedSyncBurst {
	all := make([]traceRecord, 0, len(syncRecs)+len(memcpyRecs))
	all = append(all, syncRecs...)
	all = append(all, memcpyRecs...)
	if len(all) == 0 {
		return nil
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].rec.Start != all[j].rec.Start {
			return all[i].rec.Start < all[j].rec.Start
		}
		return all[i].rec.End < all[j].rec.End
	})

	var bursts []simplifiedSyncBurst
	for _, r := range all {
		if r.rec.End <= r.rec.Start {
			continue
		}
		dur := r.rec.End - r.rec.Start
		kind := "sync"
		label := r.rec.Name
		switch r.rec.Kind {
		case cupti.ActivityKindMemcpy:
			kind = "memcpy"
			if label == "" {
				label = "Memcpy " + r.rec.CopyKind.String()
			}
		case cupti.ActivityKindMemset:
			kind = "memset"
			if label == "" {
				label = "Memset"
			}
		case cupti.ActivityKindSynchronization:
			kind = "sync"
			if label == "" {
				label = r.rec.Synchronization.String()
			}
		}
		if len(bursts) > 0 {
			last := &bursts[len(bursts)-1]
			if last.kind == kind && last.label == label && last.device == r.rec.DeviceID && last.stream == r.rec.StreamID && r.rec.Start <= last.end+simplifiedCoalesceGapNs {
				if r.rec.End > last.end {
					last.end = r.rec.End
				}
				last.activeNs += dur
				last.count++
				last.bytes += r.rec.Bytes
				if r.rec.CorrelationID != 0 {
					last.corrs[r.rec.CorrelationID] = true
				}
				continue
			}
		}
		corrs := make(map[uint32]bool)
		if r.rec.CorrelationID != 0 {
			corrs[r.rec.CorrelationID] = true
		}
		bursts = append(bursts, simplifiedSyncBurst{
			kind:     kind,
			label:    label,
			device:   r.rec.DeviceID,
			stream:   r.rec.StreamID,
			start:    r.rec.Start,
			end:      r.rec.End,
			activeNs: dur,
			count:    1,
			bytes:    r.rec.Bytes,
			corrs:    corrs,
		})
	}
	return bursts
}

func writeSimplifiedSyncMemcpyTrack(
	pw *perfetto.Writer,
	trackUUID uint64,
	bursts []simplifiedSyncBurst,
	origin uint64,
	flowByCorr map[uint32]uint64,
	matchedFlowIDs map[uint64]bool,
) error {
	var lastEnd uint64
	for _, b := range bursts {
		start := b.start
		if start < lastEnd {
			start = lastEnd
		}
		if b.end <= start {
			continue
		}
		label := b.label
		if b.count > 1 {
			if b.bytes > 0 {
				label = fmt.Sprintf("%s (%dx, %s)", b.label, b.count, formatBytesCompact(b.bytes))
			} else {
				label = fmt.Sprintf("%s (%dx, %s)", b.label, b.count, formatDurationCompact(b.activeNs))
			}
		}
		streamLabel := strconv.FormatUint(uint64(b.stream), 10)
		if b.stream == 0xffffffff {
			streamLabel = "default/null stream"
		}
		args := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("kind", b.kind),
			perfetto.NewStringAnnotation("stream", streamLabel),
			perfetto.NewIntAnnotation("count", int64(b.count)),
			perfetto.NewUintAnnotation("active_ns", b.activeNs),
		}
		if b.bytes > 0 {
			args = append(args, perfetto.NewUintAnnotation("bytes", b.bytes))
		}
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, start-origin, label, "cuda_sync_memcpy", args, nil); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, b.end-origin); err != nil {
			return err
		}
		lastEnd = b.end

		var termFlows []uint64
		for corr := range b.corrs {
			if fid, ok := flowByCorr[corr]; ok && !matchedFlowIDs[fid] {
				termFlows = append(termFlows, fid)
				matchedFlowIDs[fid] = true
			}
		}
		if len(termFlows) > 0 {
			sort.Slice(termFlows, func(i, j int) bool { return termFlows[i] < termFlows[j] })
			if err := pw.WriteFlowInstant(trackUUID, start-origin, "correlated_sync_memcpy", "cuda_flow", nil, nil, termFlows); err != nil {
				return err
			}
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Multi-rank GPU stats, Cross-Rank Skew track, and stacked rank op rollups

func computeSimplifiedMultiRank(
	mr *multiRankInfo,
	computeRecs []indexedTraceRecord,
	activeRecs []traceRecord,
	pySpans []simplifiedGoSpan,
	origin, spanNs uint64,
) ([]timelineRankStat, []timelineSkewEvent) {
	if mr == nil || !mr.active() {
		return nil, nil
	}
	rankAll := make(map[int][]rawInterval)
	rankComm := make(map[int][]rawInterval)
	rankComp := make(map[int][]rawInterval)
	rankCounts := make(map[int]int)
	rankCommCounts := make(map[int]int)
	deviceAll := make(map[uint32][]rawInterval)

	for _, r := range activeRecs {
		if r.rec.End <= r.rec.Start || r.rec.Start < origin {
			continue
		}
		iv := rawInterval{start: int64(r.rec.Start - origin), end: int64(r.rec.End - origin)}
		deviceAll[r.rec.DeviceID] = append(deviceAll[r.rec.DeviceID], iv)
		if ridx, ok := mr.rankIndexFor(traceRecordPID(r), r.journal, r.rec.DeviceID); ok {
			rankAll[ridx] = append(rankAll[ridx], iv)
		}
	}

	var arrivals []collectiveArrival
	for _, item := range computeRecs {
		r := item.tr
		if r.rec.End <= r.rec.Start || r.rec.Start < origin {
			continue
		}
		relStart := int64(r.rec.Start - origin)
		relEnd := int64(r.rec.End - origin)
		iv := rawInterval{start: relStart, end: relEnd}
		ridx, ok := mr.rankIndexFor(traceRecordPID(r), r.journal, r.rec.DeviceID)
		if !ok {
			continue
		}
		rankCounts[ridx]++

		name := r.rec.DisplayName
		if name == "" {
			name = r.rec.Name
		}
		if isCollectiveKernelName(strings.ToLower(name)) {
			rankComm[ridx] = append(rankComm[ridx], iv)
			rankCommCounts[ridx]++
			rankInfo := mr.Ranks[ridx]
			arrivals = append(arrivals, collectiveArrival{
				rank:   rankInfo.TPRank,
				device: r.rec.DeviceID,
				pid:    rankInfo.PID,
				start:  relStart,
				end:    relEnd,
				name:   name,
				op:     collectiveOpShortName(name),
			})
		} else {
			rankComp[ridx] = append(rankComp[ridx], iv)
		}
	}

	stats := computeRankStats(mr, int64(spanNs), rankAll, rankComm, rankComp, rankCounts, rankCommCounts)

	deviceMerged := make(map[uint32][]rawInterval, len(deviceAll))
	for dev, ivs := range deviceAll {
		deviceMerged[dev] = mergeRawIntervals(ivs)
	}
	hostSpans := make([]hostTimelineSpan, 0, len(pySpans))
	for _, ps := range pySpans {
		if ps.end <= ps.start || ps.start < origin {
			continue
		}
		hostSpans = append(hostSpans, hostTimelineSpan{
			Kind:        "py_wall",
			Label:       ps.label,
			Category:    ps.attr.Category,
			Start:       int64(ps.start - origin),
			End:         int64(ps.end - origin),
			Process:     ps.pid,
			Thread:      ps.tid,
			ProcessRole: ps.processRole,
		})
	}
	skew := computeCrossRankSkew(mr, arrivals, hostSpans, deviceMerged)
	return stats, skew
}

func writeSimplifiedCrossRankSkewTrack(pw *perfetto.Writer, trackUUID uint64, events []timelineSkewEvent) error {
	var lastEnd uint64
	for _, ev := range events {
		start := uint64(max(int64(0), ev.Start))
		end := uint64(max(int64(0), ev.End))
		if start < lastEnd {
			start = lastEnd
		}
		if end <= start {
			end = start + 1
		}
		args := []perfetto.DebugAnnotation{
			perfetto.NewStringAnnotation("op", ev.Op),
			perfetto.NewStringAnnotation("kernel", ev.Kernel),
			perfetto.NewIntAnnotation("skew_ns", ev.SkewNanos),
			perfetto.NewDoubleAnnotation("skew_us", float64(ev.SkewNanos)/1e3),
			perfetto.NewIntAnnotation("early_rank", int64(ev.EarlyRank)),
			perfetto.NewIntAnnotation("straggler_rank", int64(ev.StragglerRank)),
			perfetto.NewUintAnnotation("straggler_device", uint64(ev.StragglerDevice)),
			perfetto.NewStringAnnotation("straggler", ev.StragglerLabel),
			perfetto.NewIntAnnotation("participating_ranks", int64(ev.ParticipatingRanks)),
			perfetto.NewIntAnnotation("world_size", int64(ev.WorldSize)),
		}
		if ev.StragglerPID != 0 {
			args = append(args, perfetto.NewUintAnnotation("straggler_pid", uint64(ev.StragglerPID)))
		}
		if ev.StragglerHostLabel != "" {
			args = append(args, perfetto.NewStringAnnotation("straggler_host_label", ev.StragglerHostLabel))
		}
		if ev.StragglerIdleNanos > 0 {
			args = append(args, perfetto.NewIntAnnotation("straggler_idle_ns", ev.StragglerIdleNanos))
		}
		if err := pw.WriteSliceBeginWithAnnotations(trackUUID, start, ev.Label, "cross_rank_skew", args, nil); err != nil {
			return err
		}
		if err := pw.WriteSliceEnd(trackUUID, end); err != nil {
			return err
		}
		lastEnd = end
	}
	return nil
}

func writeSimplifiedMultiRankOpRollupTracks(
	pw *perfetto.Writer,
	allocTrack func(string) (uint64, error),
	mr *multiRankInfo,
	bursts []simplifiedOpBurst,
	totalComputeNs, origin uint64,
	flowByCorr map[uint32]uint64,
	matchedFlowIDs map[uint64]bool,
) error {
	byRank := make(map[int][]simplifiedOpBurst)
	for _, b := range bursts {
		if idx, ok := mr.rankIndexFor(uint32(b.process), b.journal, b.device); ok {
			byRank[idx] = append(byRank[idx], b)
		}
	}
	for idx, r := range mr.Ranks {
		trackName := fmt.Sprintf("%s [%s]", simplifiedTrackOpRollup, r.Label)
		uuid, err := allocTrack(trackName)
		if err != nil {
			return err
		}
		if err := writeSimplifiedOpRollupTrack(pw, uuid, byRank[idx], totalComputeNs, origin, flowByCorr, matchedFlowIDs); err != nil {
			return err
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Frame & formatting helpers

func pickStackRecordFrame(frames []cudaprof.StackFrame, language, provenance string) goAttribution {
	if len(frames) == 0 {
		return goAttribution{}
	}
	isPy := language == "python" || framesHavePython(frames)
	if isPy {
		chosen := pickPythonFrame(frames)
		_, cat, _ := classifyPythonWallSample(frames)
		return goAttribution{
			Lang:       "python",
			Category:   cat,
			Func:       chosen.Function,
			FileLine:   formatFileLine(chosen.File, chosen.Line),
			Provenance: provenance,
			Stack:      formatStackLines(frames, 8),
		}
	}
	var stack []string
	var chosen *cudaprof.StackFrame
	for i := range frames {
		f := &frames[i]
		if len(stack) < 8 {
			entry := f.Function
			if f.File != "" {
				entry += " (" + formatFileLine(f.File, f.Line) + ")"
			}
			stack = append(stack, entry)
		}
		if chosen == nil && !isInternalExportGoFrame(f.Function) {
			chosen = f
		}
	}
	if chosen == nil {
		chosen = &frames[0]
	}
	return goAttribution{
		Lang:       "go",
		Func:       chosen.Function,
		FileLine:   formatFileLine(chosen.File, chosen.Line),
		Provenance: provenance,
		Stack:      stack,
	}
}

func parseExternalFrames(frames []string, provenance string) goAttribution {
	if len(frames) == 0 {
		return goAttribution{}
	}
	parsed := parseExternalFramesToStackFrames(frames)
	if framesHavePython(parsed) {
		return pickStackRecordFrame(parsed, "python", provenance)
	}
	var chosenFn, chosenFL string
	for _, raw := range frames {
		fn, fl := parseExternalFrameString(raw)
		if fn == "" {
			continue
		}
		if chosenFn == "" {
			chosenFn, chosenFL = fn, fl
		}
		if !isInternalExportGoFrame(fn) {
			chosenFn, chosenFL = fn, fl
			break
		}
	}
	if chosenFn == "" {
		return goAttribution{}
	}
	limit := min(8, len(frames))
	return goAttribution{
		Lang:       "go",
		Func:       chosenFn,
		FileLine:   chosenFL,
		Provenance: provenance,
		Stack:      append([]string(nil), frames[:limit]...),
	}
}

func parseExternalFrameString(raw string) (fn, fileLine string) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", ""
	}
	// Handle "pkg.Func (file.go:123)" or "pkg.Func file.go:123" or "pkg.Func".
	if idx := strings.LastIndex(raw, "("); idx > 0 && strings.HasSuffix(raw, ")") {
		inside := strings.TrimSpace(raw[idx+1 : len(raw)-1])
		if strings.Contains(inside, ":") {
			return strings.TrimSpace(raw[:idx]), inside
		}
	}
	if idx := strings.LastIndex(raw, " "); idx > 0 {
		right := strings.TrimSpace(raw[idx+1:])
		if strings.Contains(right, ":") {
			return strings.TrimSpace(raw[:idx]), right
		}
	}
	return raw, ""
}

func isInternalExportGoFrame(fn string) bool {
	return strings.HasPrefix(fn, "runtime.") ||
		strings.HasPrefix(fn, "runtime/") ||
		strings.HasPrefix(fn, "github.com/ebitengine/purego.") ||
		strings.Contains(fn, "nvidia/internal/cudainject") ||
		strings.Contains(fn, "obs/internal/obsprofcore")
}

func formatFileLine(file string, line uint32) string {
	if file == "" {
		return ""
	}
	if line == 0 {
		return file
	}
	return fmt.Sprintf("%s:%d", file, line)
}

func splitFileLine(fl string) (string, uint32) {
	if fl == "" {
		return "", 0
	}
	idx := strings.LastIndex(fl, ":")
	if idx < 0 {
		return fl, 0
	}
	n, err := strconv.ParseUint(fl[idx+1:], 10, 32)
	if err != nil {
		return fl, 0
	}
	return fl[:idx], uint32(n)
}

func formatDurationCompact(ns uint64) string {
	switch {
	case ns >= 1_000_000_000:
		return fmt.Sprintf("%.3f s", float64(ns)/1e9)
	case ns >= 1_000_000:
		return fmt.Sprintf("%.1f ms", float64(ns)/1e6)
	case ns >= 1_000:
		return fmt.Sprintf("%.1f us", float64(ns)/1e3)
	default:
		return fmt.Sprintf("%d ns", ns)
	}
}

func formatBytesCompact(b uint64) string {
	switch {
	case b >= 1<<30:
		return fmt.Sprintf("%.1f GB", float64(b)/float64(1<<30))
	case b >= 1<<20:
		return fmt.Sprintf("%.1f MB", float64(b)/float64(1<<20))
	case b >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(b)/float64(1<<10))
	default:
		return fmt.Sprintf("%d B", b)
	}
}
