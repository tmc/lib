package advise

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// iketWarpSkewMinShare is the minimum fraction of kernel time (10%) a stage
	// must represent before warp skew is flagged.
	iketWarpSkewMinShare = 0.10
	// iketWarpSkewMinNs is the minimum absolute warp skew (1,000 ns) required
	// to emit an iket-warp-skew advisory.
	iketWarpSkewMinNs uint64 = 1_000
	// iketEventOverheadNs is the calibrated per-event device %globaltimer
	// instrumentation cost (120 ns/range/warp).
	iketEventOverheadNs uint64 = 120
	// iketRawHeaderSize is the 64-byte header size of a binary IKET buffer.
	iketRawHeaderSize = 64
	// iketRawSegmentSize is the 72-byte per-warp segment header size of a binary IKET buffer.
	iketRawSegmentSize = 72
	// cprfMagic is the 32-bit little-endian magic ("CPRF") of a cudaprofile buffer.
	cprfMagic uint32 = 0x50524f43
)

type iketOverflowSummary struct {
	KernelName         string
	TotalDropped       uint64
	OverflowSegments   int
	MaxSegmentOverflow uint64
	MaxSegmentUsed     uint64
	MaxEventsPerWarp   uint64
}

func analyzeIKET(cap *obsprofcore.Capture, rep *Report) error {
	if cap == nil || rep == nil {
		return nil
	}
	rawOverflows, trace, traceFile, err := loadIKETFromCapture(cap)
	if err != nil {
		return err
	}
	dag, _, err := capturefiles.IKETDAG(cap)
	if err != nil {
		return err
	}
	if trace == nil && len(rawOverflows) == 0 {
		return nil
	}
	return analyzeIKETWithOverflows(trace, dag, traceFile, rawOverflows, rep)
}

// analyzeIKETTrace runs all trace-intrinsic IKET advisory rules whenever
// trace != nil and runs DAG-specific rules when dag != nil.
func analyzeIKETTrace(trace *iket.Trace, dag *iket.DAG, traceFile string, rep *Report) error {
	if rep == nil || trace == nil {
		return nil
	}
	return analyzeIKETWithOverflows(trace, dag, traceFile, nil, rep)
}

func analyzeIKETWithOverflows(trace *iket.Trace, dag *iket.DAG, traceFile string, extraOverflows []iketOverflowSummary, rep *Report) error {
	if rep == nil {
		return nil
	}
	var kernelName string
	if trace != nil {
		kernelName = primaryIKETKernelName(trace)
	}
	if kernelName == "" && len(extraOverflows) > 0 {
		kernelName = extraOverflows[0].KernelName
	}
	loc := Location{
		Kernel: kernelName,
		File:   traceFile,
	}

	// 1. Trace-intrinsic rules run whenever trace != nil (or raw buffer overflow was detected),
	// even when dag == nil.
	emitIKETBufferOverflowAdvisories(trace, loc, extraOverflows, rep)
	if trace != nil {
		if err := emitIKETStageAdvisories(trace, loc, rep); err != nil {
			return err
		}
		emitIKETSMWaveImbalanceAdvisories(trace, loc, rep)
	}

	// 2. DAG-specific rules run only when both trace != nil and dag != nil.
	if trace == nil || dag == nil {
		return nil
	}
	return emitIKETDAGAdvisories(trace, dag, loc, rep)
}

func primaryIKETKernelName(trace *iket.Trace) string {
	if trace == nil {
		return ""
	}
	if len(trace.Launches) > 0 {
		return trace.Launches[0].KernelName
	}
	keys := make([]string, 0, len(trace.GraphLaunches))
	for k := range trace.GraphLaunches {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		if gls := trace.GraphLaunches[k]; len(gls) > 0 {
			return gls[0].KernelName
		}
	}
	return ""
}

func orderedIKETLaunches(trace *iket.Trace) []iket.Launch {
	if trace == nil {
		return nil
	}
	var out []iket.Launch
	out = append(out, trace.Launches...)
	if len(trace.GraphLaunches) > 0 {
		keys := make([]string, 0, len(trace.GraphLaunches))
		for k := range trace.GraphLaunches {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			out = append(out, trace.GraphLaunches[k]...)
		}
	}
	return out
}

func loadIKETFromCapture(cap *obsprofcore.Capture) ([]iketOverflowSummary, *iket.Trace, string, error) {
	if cap == nil {
		return nil, nil, "", nil
	}
	var overflows []iketOverflowSummary

	// Inspect any raw binary IKET or cudaprofile buffers present in cap.Files.
	names := make([]string, 0, len(cap.Files))
	for name := range cap.Files {
		names = append(names, name)
	}
	slices.Sort(names)
	var firstBinFile string
	for _, name := range names {
		data := cap.Files[name]
		if ov, ok := parseRawIKETBufferOverflow(name, data); ok {
			if firstBinFile == "" {
				firstBinFile = name
			}
			if ov.TotalDropped > 0 {
				overflows = append(overflows, ov)
			}
		}
	}

	trace, traceName, err := capturefiles.IKET(cap)
	if err != nil {
		if traceName != "" {
			rawJSON := cap.Files[traceName]
			jsonOverflows, cleanedJSON := extractJSONOverflowEnvelope(rawJSON)
			if len(jsonOverflows) > 0 {
				if tr, pErr := iket.ParseTrace(bytes.NewReader(cleanedJSON)); pErr == nil {
					overflows = append(overflows, jsonOverflows...)
					return overflows, tr, traceName, nil
				}
			}
		}
		return nil, nil, "", err
	}
	if trace == nil {
		return overflows, nil, firstBinFile, nil
	}
	return overflows, trace, traceName, nil
}

func parseRawIKETBufferOverflow(name string, b []byte) (iketOverflowSummary, bool) {
	if len(b) < 16 {
		return iketOverflowSummary{}, false
	}
	le := binary.LittleEndian
	magic := le.Uint32(b[0:4])
	switch magic {
	case iket.Magic:
		if len(b) < iketRawHeaderSize {
			return iketOverflowSummary{}, false
		}
		numSegments := int(le.Uint32(b[8:12]))
		maxEvents := uint64(le.Uint32(b[12:16]))
		if maxEvents == 0 {
			maxEvents = iket.DefaultMaxEventsPerWarp
		}
		var totalDropped, maxSegOverflow, maxSegUsed uint64
		var overflowSegs int
		for s := range numSegments {
			off := iketRawHeaderSize + s*iketRawSegmentSize
			if off+iketRawSegmentSize > len(b) {
				break
			}
			seg := b[off : off+iketRawSegmentSize]
			used := uint64(le.Uint32(seg[0:4]))
			overflow := uint64(le.Uint32(seg[4:8]))
			dropped := overflow
			if used > maxEvents {
				if extra := used - maxEvents; extra > dropped {
					dropped = extra
				}
			}
			if dropped > 0 {
				totalDropped += dropped
				overflowSegs++
				if dropped > maxSegOverflow {
					maxSegOverflow = dropped
				}
				if used > maxSegUsed {
					maxSegUsed = used
				}
			}
		}
		return iketOverflowSummary{
			KernelName:         name,
			TotalDropped:       totalDropped,
			OverflowSegments:   overflowSegs,
			MaxSegmentOverflow: maxSegOverflow,
			MaxSegmentUsed:     maxSegUsed,
			MaxEventsPerWarp:   maxEvents,
		}, true

	case cprfMagic:
		capPerRing := uint64(le.Uint32(b[8:12]))
		if capPerRing == 0 {
			capPerRing = iket.DefaultMaxEventsPerWarp
		}
		dropped := uint64(le.Uint32(b[12:16]))
		var segs int
		if dropped > 0 {
			segs = 1
		}
		return iketOverflowSummary{
			KernelName:         name,
			TotalDropped:       dropped,
			OverflowSegments:   segs,
			MaxSegmentOverflow: dropped,
			MaxSegmentUsed:     capPerRing + dropped,
			MaxEventsPerWarp:   capPerRing,
		}, true

	default:
		return iketOverflowSummary{}, false
	}
}

type jsonHeaderEnvelope struct {
	Dropped          uint64 `json:"dropped"`
	MaxEventsPerWarp uint64 `json:"maxEventsPerWarp"`
	MaxTsPerWarp     uint64 `json:"max_ts_per_warp"`
}

type jsonSegmentEnvelope struct {
	Used     uint64 `json:"used"`
	Overflow uint64 `json:"overflow"`
}

// extractJSONOverflowEnvelope extracts optional "header" / "segments" /
// "dropped" / "overflow" metadata from raw JSON and removes non-CUTLASS keys
// before iket.ParseTrace (which uses DisallowUnknownFields).
func extractJSONOverflowEnvelope(raw []byte) ([]iketOverflowSummary, []byte) {
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return nil, raw
	}
	var (
		hasExtra   bool
		hdrDropped uint64
		maxEvents  uint64
		segDropSum uint64
		segDropMax uint64
		segUsedMax uint64
		segCount   int
	)
	if hRaw, ok := top["header"]; ok {
		hasExtra = true
		delete(top, "header")
		var h jsonHeaderEnvelope
		if json.Unmarshal(hRaw, &h) == nil {
			hdrDropped += h.Dropped
			if h.MaxEventsPerWarp > 0 {
				maxEvents = h.MaxEventsPerWarp
			} else if h.MaxTsPerWarp > 0 {
				maxEvents = h.MaxTsPerWarp
			}
		}
	}
	if sRaw, ok := top["segments"]; ok {
		hasExtra = true
		delete(top, "segments")
		var segs []jsonSegmentEnvelope
		if json.Unmarshal(sRaw, &segs) == nil {
			for _, seg := range segs {
				if seg.Overflow > 0 {
					segDropSum += seg.Overflow
					segCount++
					if seg.Overflow > segDropMax {
						segDropMax = seg.Overflow
					}
					if seg.Used > segUsedMax {
						segUsedMax = seg.Used
					}
				}
			}
		}
	}
	if dRaw, ok := top["dropped"]; ok {
		hasExtra = true
		delete(top, "dropped")
		var d uint64
		if json.Unmarshal(dRaw, &d) == nil {
			hdrDropped += d
		}
	}
	if oRaw, ok := top["overflow"]; ok {
		hasExtra = true
		delete(top, "overflow")
		var o uint64
		if json.Unmarshal(oRaw, &o) == nil {
			segDropSum += o
			if segCount == 0 && o > 0 {
				segCount = 1
				segDropMax = o
			}
		}
	}
	if mRaw, ok := top["maxEventsPerWarp"]; ok {
		hasExtra = true
		delete(top, "maxEventsPerWarp")
		var m uint64
		if json.Unmarshal(mRaw, &m) == nil && m > 0 {
			maxEvents = m
		}
	}
	if !hasExtra {
		return nil, raw
	}
	cleaned, err := json.Marshal(top)
	if err != nil {
		cleaned = raw
	}
	totalDropped := hdrDropped + segDropSum
	if totalDropped == 0 {
		return nil, cleaned
	}
	if maxEvents == 0 {
		maxEvents = iket.DefaultMaxEventsPerWarp
	}
	if segCount == 0 {
		segCount = 1
	}
	if segDropMax == 0 {
		segDropMax = totalDropped
	}
	return []iketOverflowSummary{{
		TotalDropped:       totalDropped,
		OverflowSegments:   segCount,
		MaxSegmentOverflow: segDropMax,
		MaxSegmentUsed:     segUsedMax,
		MaxEventsPerWarp:   maxEvents,
	}}, cleaned
}

func detectTraceBufferOverflows(trace *iket.Trace) []iketOverflowSummary {
	if trace == nil {
		return nil
	}
	stringAt := func(idx int) string {
		if idx >= 0 && idx < len(trace.StringTable) {
			return trace.StringTable[idx]
		}
		if idx >= 1 && idx <= len(trace.StringTable) {
			return trace.StringTable[idx-1]
		}
		return ""
	}
	isOverflowName := func(name string) bool {
		lower := strings.ToLower(strings.TrimSpace(name))
		return strings.Contains(lower, "overflow") ||
			strings.Contains(lower, "dropped") ||
			strings.Contains(lower, "header.dropped") ||
			strings.Contains(lower, "segment.overflow") ||
			strings.Contains(lower, "smem_flush")
	}
	isCapacityName := func(name string) bool {
		lower := strings.ToLower(strings.TrimSpace(name))
		return lower == "max_events_per_warp" ||
			lower == "maxeventsperwarp" ||
			lower == "max_ts_per_warp"
	}
	parsePositiveUint := func(p iket.Payload) (uint64, bool) {
		s := strings.TrimSpace(string(p))
		if s == "" {
			return 0, false
		}
		if v, err := strconv.ParseUint(s, 10, 64); err == nil && v > 0 {
			return v, true
		}
		if v, err := strconv.ParseInt(s, 10, 64); err == nil && v > 0 {
			return uint64(v), true
		}
		return 0, false
	}

	var out []iketOverflowSummary
	for _, launch := range orderedIKETLaunches(trace) {
		var (
			maxEvents        uint64
			launchDropEvents uint64
		)
		warpUsed := make(map[int]uint64)
		warpOverflow := make(map[int]uint64)

		for _, r := range launch.Ranges {
			locIdx := r.PrimaryLocIdx()
			rName := stringAt(r.RangeNameIdx)
			if isOverflowName(rName) {
				if v, ok := parsePositiveUint(r.PayloadVal); ok {
					warpOverflow[locIdx] += v
				} else {
					warpOverflow[locIdx]++
				}
			} else {
				// Each normal range consumes start + end raw events.
				warpUsed[locIdx] += 2
			}
			for _, ie := range r.InternalEvents {
				ieName := stringAt(ie.EventID)
				if isCapacityName(ieName) {
					if v, ok := parsePositiveUint(ie.PayloadVal); ok {
						maxEvents = v
					}
					continue
				}
				if isOverflowName(ieName) {
					if v, ok := parsePositiveUint(ie.PayloadVal); ok {
						warpOverflow[locIdx] += v
					} else {
						warpOverflow[locIdx]++
					}
				} else {
					warpUsed[locIdx]++
				}
			}
		}

		for _, m := range launch.Markers {
			mName := stringAt(m.MarkerNameIdx)
			if isCapacityName(mName) {
				if v, ok := parsePositiveUint(m.PayloadVal); ok {
					maxEvents = v
				}
				continue
			}
			if isOverflowName(mName) {
				if v, ok := parsePositiveUint(m.PayloadVal); ok {
					warpOverflow[m.LocIdx] += v
				} else {
					warpOverflow[m.LocIdx]++
				}
			} else {
				warpUsed[m.LocIdx]++
			}
		}

		if maxEvents == 0 {
			maxEvents = iket.DefaultMaxEventsPerWarp
		}

		// Also check if any warp's recorded raw event count exceeds maxEvents.
		for locIdx, used := range warpUsed {
			if used > maxEvents {
				extra := used - maxEvents
				if extra > warpOverflow[locIdx] {
					warpOverflow[locIdx] = extra
				}
			}
		}

		var (
			totalDropped uint64
			overflowSegs int
			maxSegDrop   uint64
			maxSegUsed   uint64
		)
		for locIdx, drop := range warpOverflow {
			if drop == 0 {
				continue
			}
			totalDropped += drop
			overflowSegs++
			if drop > maxSegDrop {
				maxSegDrop = drop
			}
			used := warpUsed[locIdx]
			if used > maxSegUsed {
				maxSegUsed = used
			}
		}
		totalDropped += launchDropEvents
		if totalDropped > 0 {
			if overflowSegs == 0 {
				overflowSegs = 1
			}
			if maxSegDrop == 0 {
				maxSegDrop = totalDropped
			}
			out = append(out, iketOverflowSummary{
				KernelName:         launch.KernelName,
				TotalDropped:       totalDropped,
				OverflowSegments:   overflowSegs,
				MaxSegmentOverflow: maxSegDrop,
				MaxSegmentUsed:     maxSegUsed,
				MaxEventsPerWarp:   maxEvents,
			})
		}
	}
	return out
}

func nextPowerOfTwoUint64(v uint64) uint64 {
	if v <= 1 {
		return 1
	}
	p := uint64(1)
	for p < v && p < (1<<62) {
		p <<= 1
	}
	return p
}

func emitIKETBufferOverflowAdvisories(trace *iket.Trace, defaultLoc Location, extra []iketOverflowSummary, rep *Report) {
	all := make([]iketOverflowSummary, 0, len(extra)+2)
	all = append(all, extra...)
	all = append(all, detectTraceBufferOverflows(trace)...)
	if len(all) == 0 {
		return
	}

	var (
		totalDropped     uint64
		overflowSegments int
		maxSegOverflow   uint64
		maxSegUsed       uint64
		currentMaxEvents uint64
		kernelName       = defaultLoc.Kernel
	)
	for _, ov := range all {
		if ov.TotalDropped == 0 {
			continue
		}
		totalDropped += ov.TotalDropped
		overflowSegments += ov.OverflowSegments
		if ov.MaxSegmentOverflow > maxSegOverflow {
			maxSegOverflow = ov.MaxSegmentOverflow
		}
		if ov.MaxSegmentUsed > maxSegUsed {
			maxSegUsed = ov.MaxSegmentUsed
		}
		if currentMaxEvents == 0 && ov.MaxEventsPerWarp > 0 {
			currentMaxEvents = ov.MaxEventsPerWarp
		}
		if kernelName == "" && ov.KernelName != "" {
			kernelName = ov.KernelName
		}
	}
	if totalDropped == 0 {
		return
	}
	if currentMaxEvents == 0 {
		currentMaxEvents = iket.DefaultMaxEventsPerWarp
	}
	if maxSegOverflow == 0 {
		maxSegOverflow = totalDropped
	}
	requiredMin := currentMaxEvents + maxSegOverflow
	if maxSegUsed > requiredMin {
		requiredMin = maxSegUsed
	}
	increaseBy := requiredMin - currentMaxEvents
	recommendedCap := max(requiredMin, nextPowerOfTwoUint64(requiredMin))

	loc := defaultLoc
	if loc.Kernel == "" {
		loc.Kernel = kernelName
	}

	rep.Items = append(rep.Items, Item{
		Rule:           "iket-buffer-overflow",
		Severity:       SeverityReadFirst,
		severityByKind: true,
		Category:       CategoryArchitecture,
		EvidenceLevel:  EvidenceObserved,
		Location:       loc,
		Finding: fmt.Sprintf("iket-buffer-overflow: kernel %q dropped %d event(s) across %d warp segment(s) (Header.Dropped/Segment.Overflow > 0; current MaxEventsPerWarp=%d, required MaxEventsPerWarp>=%d, +%d events/warp)",
			loc.Kernel, totalDropped, overflowSegments, currentMaxEvents, requiredMin, increaseBy),
		ActionableRecommendation: fmt.Sprintf("Increase iket.Config.MaxEventsPerWarp by at least +%d (from %d to >= %d, e.g. MaxEventsPerWarp=%d) or restrict traced CTAs via EnabledCluster so per-warp segments do not overflow.",
			increaseBy, currentMaxEvents, requiredMin, recommendedCap),
		NextMeasurement: "re-collect IKET trace with increased MaxEventsPerWarp and verify zero dropped or overflow events",
	})
}

func emitIKETStageAdvisories(trace *iket.Trace, defaultLoc Location, rep *Report) error {
	summaries, err := obsotlp.SummarizeIKETStages(trace, nil)
	if err != nil {
		return err
	}
	if len(summaries) == 0 {
		return nil
	}

	type stageTraceStats struct {
		kernelName     string
		distinctWarps  int
		internalEvents int
		stragglerLoc   iket.Location
		maxDurNs       uint64
		hasStraggler   bool
	}

	statsByStage := make(map[string]*stageTraceStats, len(summaries))
	warpSeenByStage := make(map[string]map[iket.Location]bool, len(summaries))
	var globalMinStart, globalMaxEnd uint64
	hasGlobalSpan := false

	for _, launch := range orderedIKETLaunches(trace) {
		for _, wl := range launch.WarpLifetimes {
			if wl.EndTs > wl.StartTs {
				if !hasGlobalSpan {
					globalMinStart, globalMaxEnd = wl.StartTs, wl.EndTs
					hasGlobalSpan = true
				} else {
					globalMinStart = min(globalMinStart, wl.StartTs)
					globalMaxEnd = max(globalMaxEnd, wl.EndTs)
				}
			}
		}
		for _, r := range launch.Ranges {
			if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(trace.StringTable) {
				continue
			}
			stageName := trace.StringTable[r.RangeNameIdx]
			st, ok := statsByStage[stageName]
			if !ok {
				st = &stageTraceStats{kernelName: launch.KernelName}
				statsByStage[stageName] = st
				warpSeenByStage[stageName] = make(map[iket.Location]bool)
			}
			if st.kernelName == "" {
				st.kernelName = launch.KernelName
			}
			st.internalEvents += len(r.InternalEvents)

			var rLoc iket.Location
			locIdx := r.PrimaryLocIdx()
			if locIdx >= 0 && locIdx < len(trace.LocationTable) {
				rLoc = trace.LocationTable[locIdx]
			}
			if !warpSeenByStage[stageName][rLoc] {
				warpSeenByStage[stageName][rLoc] = true
				st.distinctWarps++
			}
			if r.EndTs >= r.StartTs {
				dur := r.EndTs - r.StartTs
				if !st.hasStraggler || dur > st.maxDurNs {
					st.maxDurNs = dur
					st.stragglerLoc = rLoc
					st.hasStraggler = true
				}
				if !hasGlobalSpan {
					globalMinStart, globalMaxEnd = r.StartTs, r.EndTs
					hasGlobalSpan = true
				} else {
					globalMinStart = min(globalMinStart, r.StartTs)
					globalMaxEnd = max(globalMaxEnd, r.EndTs)
				}
			}
		}
	}

	var kernelWallNs uint64
	if hasGlobalSpan && globalMaxEnd > globalMinStart {
		kernelWallNs = globalMaxEnd - globalMinStart
	}

	for _, s := range summaries {
		if s.Ranges == 0 {
			continue
		}
		st := statsByStage[s.StageName]
		loc := defaultLoc
		if st != nil && st.kernelName != "" {
			loc.Kernel = st.kernelName
		}

		// Compute effective kernel share for the stage (coarse or sub-stage).
		stageShare := s.CriticalPathShare
		if kernelWallNs > 0 {
			wallShare := float64(s.MaxDurNs) / float64(kernelWallNs)
			if wallShare > 1.0 {
				wallShare = 1.0
			}
			if wallShare > stageShare {
				stageShare = wallShare
			}
		}

		// Rule 1: iket-warp-skew
		// Flag any coarse stage or sub-stage representing >= 10% of kernel time
		// across >= 2 distinct warps where WarpSkewNs (MaxDurNs - MinDurNs)
		// exceeds 25% of MaxDurNs and >= 1,000 ns.
		if st != nil && st.distinctWarps >= 2 &&
			stageShare >= iketWarpSkewMinShare &&
			s.WarpSkewNs >= iketWarpSkewMinNs &&
			s.MaxDurNs > 0 && s.WarpSkewNs*4 > s.MaxDurNs {
			skewPct := float64(s.WarpSkewNs) / float64(s.MaxDurNs) * 100.0
			sharePct := stageShare * 100.0
			straggler := st.stragglerLoc
			rep.Items = append(rep.Items, Item{
				Rule:            "iket-warp-skew",
				Severity:        SeverityCost,
				severityByKind:  true,
				Category:        CategoryCompute,
				EvidenceLevel:   EvidenceObserved,
				Location:        loc,
				DeviceTimeNanos: int64(s.WarpSkewNs),
				ShareOfProfile:  sharePct,
				magnitude:       fmt.Sprintf("%d ns warp skew (%.1f%% of %d ns max)", s.WarpSkewNs, skewPct, s.MaxDurNs),
				Finding: fmt.Sprintf("iket-warp-skew: stage %q (%.1f%% of kernel time) has warp skew %d ns (%.1f%% of max; min=%d ns, p50=%d ns, max=%d ns); straggler at (SMID=%d, CTAID=[%d,%d,%d], WarpID=%d)",
					s.StageName, sharePct, s.WarpSkewNs, skewPct, s.MinDurNs, s.P50DurNs, s.MaxDurNs,
					straggler.SMID, straggler.CTAID[0], straggler.CTAID[1], straggler.CTAID[2], straggler.WarpID),
				ActionableRecommendation: fmt.Sprintf("Rebalance per-warp work in stage %q around straggler (SMID=%d, CTAID=[%d,%d,%d], WarpID=%d), such as unequal sequence lengths across decode slots, causal mask work imbalance, or split-K tail imbalance.",
					s.StageName, straggler.SMID, straggler.CTAID[0], straggler.CTAID[1], straggler.CTAID[2], straggler.WarpID),
				NextMeasurement: "re-collect IKET trace and verify WarpSkewNs <= 25% of MaxDurNs across warps",
			})
		}

		// Rule 2: iket-unresolved-substage
		// Flag stages/sub-stages where Unresolved == true (P50DurNs < 4 * TickResolutionNs)
		// or where event_count * 120ns instrumentation cost exceeds 20% of the stage's
		// measured duration.
		eventCount := s.Ranges + s.Markers
		if st != nil {
			eventCount += st.internalEvents
		}
		instCostNs := uint64(eventCount) * iketEventOverheadNs
		highOverhead := s.TotalDurNs > 0 && instCostNs*5 > s.TotalDurNs
		if s.Unresolved || highOverhead {
			var overheadPct float64
			if s.TotalDurNs > 0 {
				overheadPct = float64(instCostNs) / float64(s.TotalDurNs) * 100.0
			}
			minResolvedNs := obsotlp.UnresolvedStageMultiplier * s.TickResolutionNs
			rep.Items = append(rep.Items, Item{
				Rule:            "iket-unresolved-substage",
				Severity:        SeverityCost,
				severityByKind:  true,
				Category:        CategoryArchitecture,
				EvidenceLevel:   EvidenceObserved,
				Location:        loc,
				DeviceTimeNanos: int64(instCostNs),
				magnitude:       fmt.Sprintf("p50=%d ns (4x tick=%d ns), overhead=%.1f%%", s.P50DurNs, minResolvedNs, overheadPct),
				Finding: fmt.Sprintf("iket-unresolved-substage: stage %q has p50=%d ns (tick_resolution=%d ns, 4x_threshold=%d ns, unresolved=%t) and instrumentation cost %d ns (%d event(s) * %d ns = %.1f%% of %d ns measured duration)",
					s.StageName, s.P50DurNs, s.TickResolutionNs, minResolvedNs, s.Unresolved,
					instCostNs, eventCount, iketEventOverheadNs, overheadPct, s.TotalDurNs),
				ActionableRecommendation: fmt.Sprintf("Coarsen sub-stage instrumentation for %q, hoist %%globaltimer probes outside inner loops, or disable sub-stage tracing when P50DurNs < %d ns (4x tick resolution) or instrumentation overhead exceeds 20%%.",
					s.StageName, minResolvedNs),
				NextMeasurement: "re-collect with coarse stage brackets only or compare ABBA traced vs untraced makespan",
			})
		}
	}
	return nil
}

func emitIKETSMWaveImbalanceAdvisories(trace *iket.Trace, defaultLoc Location, rep *Report) {
	type ctaKey struct {
		smID  int
		ctaID [3]int
	}
	type timeSpan struct {
		startTs uint64
		endTs   uint64
	}

	for _, launch := range orderedIKETLaunches(trace) {
		ctas := make(map[ctaKey]timeSpan)
		addWarpSpan := func(locIdx int, startTs, endTs uint64) {
			if locIdx < 0 || locIdx >= len(trace.LocationTable) || endTs <= startTs {
				return
			}
			loc := trace.LocationTable[locIdx]
			k := ctaKey{smID: loc.SMID, ctaID: loc.CTAID}
			if cur, ok := ctas[k]; !ok {
				ctas[k] = timeSpan{startTs: startTs, endTs: endTs}
			} else {
				cur.startTs = min(cur.startTs, startTs)
				cur.endTs = max(cur.endTs, endTs)
				ctas[k] = cur
			}
		}

		if len(launch.WarpLifetimes) > 0 {
			for _, wl := range launch.WarpLifetimes {
				addWarpSpan(wl.LocIdx, wl.StartTs, wl.EndTs)
			}
		} else {
			for _, r := range launch.Ranges {
				addWarpSpan(r.PrimaryLocIdx(), r.StartTs, r.EndTs)
			}
		}

		if len(ctas) < 2 {
			continue
		}

		bySM := make(map[int][]timeSpan)
		var kernelStart, kernelEnd uint64
		first := true
		for k, sp := range ctas {
			bySM[k.smID] = append(bySM[k.smID], sp)
			if first {
				kernelStart, kernelEnd = sp.startTs, sp.endTs
				first = false
			} else {
				kernelStart = min(kernelStart, sp.startTs)
				kernelEnd = max(kernelEnd, sp.endTs)
			}
		}

		activeSMs := len(bySM)
		if activeSMs < 2 || kernelEnd <= kernelStart {
			continue
		}
		kernelWallNs := kernelEnd - kernelStart

		smIDs := make([]int, 0, activeSMs)
		for smID := range bySM {
			smIDs = append(smIDs, smID)
		}
		slices.Sort(smIDs)

		wavesBySM := make(map[int][]timeSpan, activeSMs)
		smEndTs := make(map[int]uint64, activeSMs)
		maxWaves := 0
		minWaves := int(^uint(0) >> 1)

		for _, smID := range smIDs {
			spans := bySM[smID]
			slices.SortFunc(spans, func(a, b timeSpan) int {
				if a.startTs != b.startTs {
					if a.startTs < b.startTs {
						return -1
					}
					return 1
				}
				if a.endTs < b.endTs {
					return -1
				}
				if a.endTs > b.endTs {
					return 1
				}
				return 0
			})
			var waves []timeSpan
			for _, sp := range spans {
				if len(waves) == 0 {
					waves = append(waves, sp)
					continue
				}
				last := &waves[len(waves)-1]
				waveDur := last.endTs - last.startTs
				// A new sequential wave on the same SM begins when a CTA starts
				// at or after the previous wave's end (or past the midpoint of
				// the previous wave).
				if sp.startTs >= last.endTs || sp.startTs > last.startTs+waveDur/2 {
					waves = append(waves, sp)
				} else if sp.endTs > last.endTs {
					last.endTs = sp.endTs
				}
			}
			wavesBySM[smID] = waves
			smEndTs[smID] = waves[len(waves)-1].endTs
			if len(waves) > maxWaves {
				maxWaves = len(waves)
			}
			if len(waves) < minWaves {
				minWaves = len(waves)
			}
		}

		if maxWaves <= 1 {
			continue
		}

		var tailSMs []int
		var tailWaveNs uint64

		if minWaves < maxWaves {
			var maxEarlyEnd uint64
			for _, smID := range smIDs {
				waves := wavesBySM[smID]
				if len(waves) == maxWaves {
					tailSMs = append(tailSMs, smID)
					lastWave := waves[len(waves)-1]
					if dur := lastWave.endTs - lastWave.startTs; dur > tailWaveNs {
						tailWaveNs = dur
					}
				} else if smEndTs[smID] > maxEarlyEnd {
					maxEarlyEnd = smEndTs[smID]
				}
			}
			if tailWaveNs == 0 && maxEarlyEnd > 0 && kernelEnd > maxEarlyEnd {
				tailWaveNs = kernelEnd - maxEarlyEnd
			}
		} else {
			// All active SMs executed maxWaves waves; check if a strict subset
			// of SMs ran a prolonged tail after early SMs finished.
			var minEnd uint64
			for i, smID := range smIDs {
				if i == 0 || smEndTs[smID] < minEnd {
					minEnd = smEndTs[smID]
				}
			}
			if kernelEnd > minEnd {
				tailWaveNs = kernelEnd - minEnd
				thresholdTs := minEnd + tailWaveNs/2
				for _, smID := range smIDs {
					if smEndTs[smID] >= thresholdTs {
						tailSMs = append(tailSMs, smID)
					}
				}
			}
		}

		if len(tailSMs) == 0 || len(tailSMs) >= activeSMs {
			continue
		}
		// Require tail wave duration > 30% of kernel wall time.
		if tailWaveNs*10 <= kernelWallNs*3 {
			continue
		}

		tailSharePct := float64(tailWaveNs) / float64(kernelWallNs) * 100.0
		loc := defaultLoc
		if launch.KernelName != "" {
			loc.Kernel = launch.KernelName
		}
		rep.Items = append(rep.Items, Item{
			Rule:            "iket-sm-wave-imbalance",
			Severity:        SeverityCost,
			severityByKind:  true,
			Category:        CategoryArchitectureDispatch,
			EvidenceLevel:   EvidenceObserved,
			Location:        loc,
			DeviceTimeNanos: int64(tailWaveNs),
			ShareOfProfile:  tailSharePct,
			magnitude:       fmt.Sprintf("%d ns tail wave (%.1f%% of %d ns kernel)", tailWaveNs, tailSharePct, kernelWallNs),
			Finding: fmt.Sprintf("iket-sm-wave-imbalance: kernel %q has CTA wave quantization across active_sms=%d (wave_count=%d, total_ctas=%d): tail wave on tail_sms=%v takes %d ns (%.1f%% of %d ns kernel wall time)",
				loc.Kernel, activeSMs, maxWaves, len(ctas), tailSMs, tailWaveNs, tailSharePct, kernelWallNs),
			ActionableRecommendation: fmt.Sprintf("Adjust grid dimensions (%d CTAs across %d active SMs) to an integer multiple of active SMs, adjust split-K/tile sizes, or use persistent CTA scheduling so tail SMs %v do not execute a trailing partial wave.",
				len(ctas), activeSMs, tailSMs),
			NextMeasurement: "re-collect IKET trace and verify uniform CTA wave counts across active SMs",
		})
	}
}

func emitIKETDAGAdvisories(trace *iket.Trace, dag *iket.DAG, loc Location, rep *Report) error {
	_, violations, err := dag.CheckTraceWithDefaultTolerance(trace)
	if err != nil {
		return err
	}

	type violationKey struct {
		source string
		target string
		kind   iket.DAGViolationKind
	}
	type violationGroup struct {
		key              violationKey
		count            int
		worstInversionNs uint64
		firstSrcCount    int
		firstDstCount    int
	}
	var order []violationKey
	groups := make(map[violationKey]*violationGroup)
	for _, v := range violations {
		k := violationKey{source: v.Source, target: v.Target, kind: v.Kind}
		g, ok := groups[k]
		if !ok {
			g = &violationGroup{
				key:           k,
				firstSrcCount: v.SourceCount,
				firstDstCount: v.TargetCount,
			}
			groups[k] = g
			order = append(order, k)
		}
		g.count++
		if v.Kind == iket.ViolationOrdering && v.SourceEnd > v.TargetStart {
			if inv := v.SourceEnd - v.TargetStart; inv > g.worstInversionNs {
				g.worstInversionNs = inv
			}
		}
	}

	for _, k := range order {
		g := groups[k]
		edge := fmt.Sprintf("%s -> %s", k.source, k.target)
		var finding, rec, next string
		switch k.kind {
		case iket.ViolationOrdering:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): %d violation(s), worst inversion %d ns",
				dag.Name, edge, k.kind, g.count, g.worstInversionNs)
			rec = fmt.Sprintf("Synchronize producer region %q before consumer region %q begins (for example via mbarrier or bar.sync), or verify that the DAG edge matches the kernel's pipeline stage pairing.", k.source, k.target)
			next = "re-collect IKET trace and verify zero ordering violations with cudaprof iket -dag"
		case iket.ViolationUnpairedEdge:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): 0 matched region pairs in trace",
				dag.Name, edge, k.kind)
			rec = fmt.Sprintf("Ensure both endpoint regions %q and %q are instrumented and emitted on matching scope locations, or remove the unused edge from the DAG.", k.source, k.target)
			next = "re-collect IKET trace and verify non-zero pair counts on every DAG edge"
		case iket.ViolationCountMismatch:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): %d scope group(s) with unequal source/target counts (first %d vs %d)",
				dag.Name, edge, k.kind, g.count, g.firstSrcCount, g.firstDstCount)
			rec = fmt.Sprintf("Ensure producer region %q and consumer region %q execute an equal number of times per warp/CTA, or pair cross-warp producer/consumer iterations by payload.", k.source, k.target)
			next = "re-collect IKET trace and verify matching source/target counts across warps"
		default:
			finding = fmt.Sprintf("iket-dag-violation: DAG %q edge %s (%s): %d violation(s)",
				dag.Name, edge, k.kind, g.count)
			rec = fmt.Sprintf("Inspect IKET trace events along edge %s.", edge)
			next = "re-collect IKET trace and re-run cudaprof iket -dag"
		}

		rep.Items = append(rep.Items, Item{
			Rule:                     "iket-dag-violation",
			Severity:                 SeverityReadFirst,
			severityByKind:           true,
			Category:                 CategoryArchitecture,
			EvidenceLevel:            EvidenceObserved,
			Location:                 loc,
			Finding:                  finding,
			ActionableRecommendation: rec,
			NextMeasurement:          next,
		})
	}

	if cp, err := dag.CriticalPath(trace); err == nil && cp != nil && cp.MakespanNs > 0 && cp.BottleneckRegion != "" {
		var bottleneckDurNs uint64
		for _, nd := range cp.Nodes {
			if nd.Region == cp.BottleneckRegion {
				bottleneckDurNs = nd.TotalDurNs
				break
			}
		}
		sharePct := float64(bottleneckDurNs) / float64(cp.MakespanNs) * 100.0
		rep.Items = append(rep.Items, Item{
			Rule:            "iket-critical-path",
			Severity:        SeverityCost,
			severityByKind:  true,
			Category:        CategoryCompute,
			EvidenceLevel:   EvidenceObserved,
			Location:        loc,
			DeviceTimeNanos: int64(bottleneckDurNs),
			ShareOfProfile:  sharePct,
			magnitude:       fmt.Sprintf("%.1f%% of %d ns critical-path makespan", sharePct, cp.MakespanNs),
			Finding: fmt.Sprintf("iket-critical-path: DAG %q bottleneck region %q accounts for %.1f%% (%d ns) of %d ns critical-path makespan (chain: %s)",
				cp.DAGName, cp.BottleneckRegion, sharePct, bottleneckDurNs, cp.MakespanNs, strings.Join(cp.CriticalChain, " -> ")),
			ActionableRecommendation: fmt.Sprintf("Prioritize optimizing or overlapping critical-path bottleneck region %q (%d ns of %d ns makespan); regions with positive slack off the critical chain will not shorten end-to-end kernel makespan.",
				cp.BottleneckRegion, bottleneckDurNs, cp.MakespanNs),
			NextMeasurement: "re-collect IKET trace after optimizing the bottleneck region and compare DAG critical-path makespan",
		})
	}

	return nil
}
