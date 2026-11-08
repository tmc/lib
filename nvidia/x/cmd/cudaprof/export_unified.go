package main

import (
	"bytes"
	"cmp"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprof/iteration"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/ncclinspector"
	"github.com/tmc/lib/nvidia/x/perfetto"
)

// parseTimeRangeFlag parses a "start_ns:end_ns" flag value.
func parseTimeRangeFlag(raw string) (int64, int64, error) {
	startStr, endStr, ok := strings.Cut(strings.TrimSpace(raw), ":")
	if !ok || startStr == "" || endStr == "" {
		return 0, 0, fmt.Errorf("invalid -time-range %q (want start_ns:end_ns)", raw)
	}
	startNs, err := strconv.ParseInt(startStr, 10, 64)
	if err != nil || startNs < 0 {
		return 0, 0, fmt.Errorf("invalid -time-range start %q", startStr)
	}
	endNs, err := strconv.ParseInt(endStr, 10, 64)
	if err != nil || endNs < startNs {
		return 0, 0, fmt.Errorf("invalid -time-range end %q (must be >= start)", endStr)
	}
	return startNs, endNs, nil
}

// resolveTraceWindow converts a [startNs, endNs] window (which may be either
// absolute capture timestamps or relative to the earliest record origin) into
// absolute [absStart, absEnd] timestamps.
func resolveTraceWindow(records []traceRecord, startNs, endNs int64) (uint64, uint64) {
	origin := traceOrigin(records)
	var maxEnd uint64
	for _, r := range records {
		if r.rec.End > maxEnd {
			maxEnd = r.rec.End
		}
	}
	uStart, uEnd := uint64(startNs), uint64(endNs)
	if origin > 0 && uEnd < origin && origin+uEnd <= maxEnd+origin {
		return origin + uStart, origin + uEnd
	}
	return uStart, uEnd
}

// filterTraceRecordsByWindow retains records whose interval [Start, End]
// overlaps [absStart, absEnd].
func filterTraceRecordsByWindow(records []traceRecord, absStart, absEnd uint64) []traceRecord {
	var out []traceRecord
	for _, r := range records {
		if r.rec.End >= absStart && r.rec.Start <= absEnd {
			out = append(out, r)
		}
	}
	return out
}

// filterTimelineRecordsByWindow retains timeline activities and API calls
// overlapping [absStart, absEnd].
func filterTimelineRecordsByWindow(records timeline.Records, absStart, absEnd int64) timeline.Records {
	out := records
	out.Activities = nil
	out.Calls = nil
	for _, a := range records.Activities {
		if a.End >= absStart && a.Start <= absEnd {
			out.Activities = append(out.Activities, a)
		}
	}
	for _, c := range records.Calls {
		if c.End >= absStart && c.Start <= absEnd {
			out.Calls = append(out.Calls, c)
		}
	}
	return out
}

// selectStepsWindow selects the timestamp window covering the first N steps in
// records. Step boundaries come from marker (when non-nil), NVTX ranges on
// trackNVTX, or distinct kernel launches in chronological order.
func selectStepsWindow(records []traceRecord, steps int, marker *regexp.Regexp) (uint64, uint64, bool) {
	if steps <= 0 || len(records) == 0 {
		return 0, 0, false
	}
	type span struct {
		start, end uint64
	}
	var marks []span
	if marker != nil {
		for _, r := range records {
			if r.rec.Kind != cupti.ActivityKindConcurrentKernel && r.rec.Kind != cupti.ActivityKindKernel {
				continue
			}
			if marker.MatchString(iteration.KernelName(r.rec.Name)) || marker.MatchString(r.rec.Name) {
				marks = append(marks, span{r.rec.Start, r.rec.End})
			}
		}
	}
	if len(marks) == 0 {
		for _, r := range records {
			if r.kind == trackNVTX && r.rec.End > r.rec.Start {
				marks = append(marks, span{r.rec.Start, r.rec.End})
			}
		}
	}
	if len(marks) == 0 {
		for _, r := range records {
			if r.rec.Kind == cupti.ActivityKindConcurrentKernel || r.rec.Kind == cupti.ActivityKindKernel {
				marks = append(marks, span{r.rec.Start, r.rec.End})
			}
		}
	}
	if len(marks) == 0 {
		return 0, 0, false
	}
	sort.Slice(marks, func(i, j int) bool { return marks[i].start < marks[j].start })
	start := marks[0].start
	if steps < len(marks) {
		end := marks[steps].start
		if marks[steps-1].end > end {
			end = marks[steps-1].end
		}
		return start, end, true
	}
	end := marks[len(marks)-1].end
	for _, r := range records {
		if r.rec.End > end {
			end = r.rec.End
		}
	}
	return start, end, true
}

func isNCCLInspectorFile(name string) bool {
	lower := strings.ToLower(name)
	if !strings.HasSuffix(lower, ".jsonl") {
		return false
	}
	base := lower
	if idx := strings.LastIndexByte(lower, '/'); idx >= 0 {
		base = lower[idx+1:]
	}
	return strings.HasPrefix(base, "nccl") ||
		strings.HasPrefix(base, "inspector") ||
		strings.Contains(base, "nccl_inspector") ||
		strings.Contains(base, "nccl-inspector") ||
		strings.HasSuffix(base, ".nccl.jsonl")
}

func loadUnifiedIKET(cap *cudacapture.Capture, iketPath string) (*iket.Trace, error) {
	if iketPath != "" {
		return readIKETTraceFile(iketPath)
	}
	tr, _, err := capturefiles.IKET(cap)
	return tr, err
}

func loadUnifiedNCCLInspector(cap *cudacapture.Capture, ncclPath string) ([]ncclinspector.Record, error) {
	if ncclPath != "" {
		f, err := os.Open(ncclPath)
		if err != nil {
			return nil, fmt.Errorf("open nccl inspector %s: %w", ncclPath, err)
		}
		defer f.Close()
		recs, err := ncclinspector.Read(f, ncclinspector.Limits{})
		if err != nil {
			return nil, fmt.Errorf("read nccl inspector %s: %w", ncclPath, err)
		}
		return recs, nil
	}
	if cap == nil || len(cap.Files) == 0 {
		return nil, nil
	}
	var names []string
	for name := range cap.Files {
		if isNCCLInspectorFile(name) {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	var out []ncclinspector.Record
	for _, name := range names {
		data := cap.Files[name]
		if len(bytes.TrimSpace(data)) == 0 {
			continue
		}
		if data[len(data)-1] != '\n' {
			data = append(append([]byte(nil), data...), '\n')
		}
		recs, err := ncclinspector.Read(bytes.NewReader(data), ncclinspector.Limits{})
		if err != nil {
			return nil, fmt.Errorf("parse nccl inspector %s: %w", name, err)
		}
		out = append(out, recs...)
	}
	return out, nil
}

// unifiedTrackBound returns a conservative upper bound on the number of
// Perfetto tracks emitted by writeUnifiedAuxTracks.
func unifiedTrackBound(records []traceRecord, iketTrace *iket.Trace, ncclRecords []ncclinspector.Record) int64 {
	var bound int64
	for _, r := range records {
		if r.rec.GraphID != 0 || r.rec.GraphNodeID != 0 || r.rec.Kind == cupti.ActivityKindGraphTrace {
			bound++
		}
	}
	if iketTrace != nil {
		launches := len(iketTrace.Launches)
		for _, gl := range iketTrace.GraphLaunches {
			launches += len(gl)
		}
		// Each launch can emit a launch track plus SM/CTA/warp/stage tracks.
		bound += int64(launches) * int64(1+len(iketTrace.LocationTable)*4+len(iketTrace.StringTable))
	}
	if len(ncclRecords) > 0 {
		bound += int64(len(ncclRecords))*2 + 2
	}
	return bound
}

// writeUnifiedAuxTracks emits time-aligned CUDA Graph node tracks, in-kernel
// IKET warp/stage tracks, and NCCL Inspector collective tracks onto out.
func writeUnifiedAuxTracks(out io.Writer, records []traceRecord, iketTrace *iket.Trace, ncclRecords []ncclinspector.Record, origin, shift, clockID uint64, label string, identity traceExportIdentity) (int, error) {
	var total int
	nGraph, err := writeGraphNodeTracks(out, records, origin, 9<<48, shift, clockID, label, identity)
	if err != nil {
		return total, err
	}
	total += nGraph

	if iketTrace != nil {
		nIKET, err := writeUnifiedIKETTracks(out, records, iketTrace, origin, 10<<48, shift, clockID, label)
		if err != nil {
			return total, err
		}
		total += nIKET
	}

	if len(ncclRecords) > 0 {
		nNCCL, err := writeUnifiedNCCLTracks(out, records, ncclRecords, origin, 11<<48, shift, clockID, label)
		if err != nil {
			return total, err
		}
		total += nNCCL
	}
	return total, nil
}

func writeGraphNodeTracks(out io.Writer, records []traceRecord, origin, base, shift, clockID uint64, label string, identity traceExportIdentity) (int, error) {
	var graphRecs []traceRecord
	for _, r := range records {
		if r.rec.GraphID != 0 || r.rec.GraphNodeID != 0 || r.rec.Kind == cupti.ActivityKindGraphTrace {
			graphRecs = append(graphRecs, r)
		}
	}
	if len(graphRecs) == 0 {
		return 0, nil
	}
	sort.SliceStable(graphRecs, func(i, j int) bool {
		a, b := graphRecs[i].rec, graphRecs[j].rec
		if a.GraphID != b.GraphID {
			return a.GraphID < b.GraphID
		}
		if a.GraphNodeID != b.GraphNodeID {
			return a.GraphNodeID < b.GraphNodeID
		}
		return a.Start < b.Start
	})

	type graphKey struct {
		graphID uint32
		nodeID  uint64
		kind    cupti.ActivityKind
	}
	type lane struct {
		uuid uint64
		end  uint64
	}
	lanes := make(map[graphKey][]lane)
	var trackNames []string
	var trackUUIDs []uint64
	recTrack := make([]uint64, len(graphRecs))

	for i, r := range graphRecs {
		k := graphKey{graphID: r.rec.GraphID, nodeID: r.rec.GraphNodeID}
		if r.rec.Kind == cupti.ActivityKindGraphTrace && r.rec.GraphNodeID == 0 {
			k.kind = cupti.ActivityKindGraphTrace
		}
		group := lanes[k]
		slot := -1
		for j := range group {
			if group[j].end <= r.rec.Start {
				slot = j
				break
			}
		}
		if slot < 0 {
			var name string
			if k.kind == cupti.ActivityKindGraphTrace && k.nodeID == 0 {
				name = fmt.Sprintf("%scuda graph %d envelope", label, k.graphID)
			} else {
				name = fmt.Sprintf("%scuda graph %d node %d", label, k.graphID, k.nodeID)
			}
			if len(group) > 0 {
				name += fmt.Sprintf(" (overlap %d)", len(group))
			}
			uuid := base + uint64(len(trackNames)+1)
			trackNames = append(trackNames, name)
			trackUUIDs = append(trackUUIDs, uuid)
			group = append(group, lane{uuid: uuid})
			slot = len(group) - 1
		}
		group[slot].end = r.rec.End
		lanes[k] = group
		recTrack[i] = group[slot].uuid
	}

	pw := perfetto.NewWriter(out)
	pw.SequenceID = 100 + (base >> 32)
	pw.TimestampClockID = clockID
	for i, name := range trackNames {
		if err := pw.WriteTrackDescriptor(trackUUIDs[i], name, 0); err != nil {
			return 0, fmt.Errorf("write graph track descriptor: %w", err)
		}
	}
	for i, r := range graphRecs {
		if r.rec.Start < origin {
			continue
		}
		name := r.rec.Name
		if r.rec.DisplayName != "" {
			name = r.rec.DisplayName
		}
		if name == "" {
			name = r.rec.Kind.String()
		}
		ann := []perfetto.DebugAnnotation{
			perfetto.NewUintAnnotation("graph_id", uint64(r.rec.GraphID)),
			perfetto.NewUintAnnotation("graph_node_id", r.rec.GraphNodeID),
			perfetto.NewUintAnnotation("correlation_id", uint64(r.rec.CorrelationID)),
			perfetto.NewUintAnnotation("device_id", uint64(r.rec.DeviceID)),
			perfetto.NewUintAnnotation("stream_id", uint64(r.rec.StreamID)),
			perfetto.NewStringAnnotation("cudaprof_activity_kind", traceRecordKind(r)),
		}
		if identity.sha256 != "" {
			ann = append(ann, perfetto.NewStringAnnotation("cudaprof_capture_sha256", identity.sha256))
		}
		start := r.rec.Start - origin + shift
		end := r.rec.End - origin + shift
		if err := pw.WriteSliceBeginWithAnnotations(recTrack[i], start, name, "cuda_graph", ann, nil); err != nil {
			return len(trackNames), err
		}
		if err := pw.WriteSliceEnd(recTrack[i], end); err != nil {
			return len(trackNames), err
		}
	}
	return len(trackNames), nil
}

func writeUnifiedIKETTracks(out io.Writer, records []traceRecord, it *iket.Trace, origin, base, shift, clockID uint64, label string) (int, error) {
	if err := it.Validate(); err != nil {
		return 0, fmt.Errorf("validate IKET trace: %w", err)
	}

	type namedLaunch struct {
		trackName string
		launch    iket.Launch
	}
	var launches []namedLaunch
	for i, l := range it.Launches {
		launches = append(launches, namedLaunch{
			trackName: fmt.Sprintf("%siket launch %d: %s (gridId=%d)", label, i, l.KernelName, l.GridID),
			launch:    l,
		})
	}
	if len(it.GraphLaunches) > 0 {
		keys := make([]string, 0, len(it.GraphLaunches))
		for k := range it.GraphLaunches {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			for i, l := range it.GraphLaunches[k] {
				launches = append(launches, namedLaunch{
					trackName: fmt.Sprintf("%siket graph %s launch %d: %s (gridId=%d)", label, k, i, l.KernelName, l.GridID),
					launch:    l,
				})
			}
		}
	}
	if len(launches) == 0 {
		return 0, nil
	}

	// Collect kernel records from CUPTI trace for time alignment.
	var kernels []cuptiactivity.Record
	for _, r := range records {
		if r.rec.Kind == cupti.ActivityKindConcurrentKernel || r.rec.Kind == cupti.ActivityKindKernel {
			kernels = append(kernels, r.rec)
		}
	}
	usedKernel := make([]bool, len(kernels))
	matchKernelStart := func(l iket.Launch) uint64 {
		// 1. Match by GridID when non-zero.
		if l.GridID != 0 {
			for i, k := range kernels {
				if !usedKernel[i] && k.GridID == int64(l.GridID) {
					usedKernel[i] = true
					return k.Start
				}
			}
		}
		// 2. Match by kernel name (exact or substring).
		if l.KernelName != "" {
			for i, k := range kernels {
				if !usedKernel[i] && (k.Name == l.KernelName || k.DisplayName == l.KernelName || strings.Contains(k.Name, l.KernelName) || strings.Contains(l.KernelName, k.Name)) {
					usedKernel[i] = true
					return k.Start
				}
			}
		}
		// 3. Fallback to next unused kernel in launch order, or earliest kernel, or origin.
		for i, k := range kernels {
			if !usedKernel[i] {
				usedKernel[i] = true
				return k.Start
			}
		}
		if len(kernels) > 0 {
			return kernels[0].Start
		}
		return origin
	}

	var maxTraceEnd uint64
	for _, r := range records {
		if r.rec.End > maxTraceEnd {
			maxTraceEnd = r.rec.End
		}
	}

	alignLaunchTimestamp := func(l iket.Launch, anchorStart uint64) func(uint64) uint64 {
		minTs := uint64(math.MaxUint64)
		for _, wl := range l.WarpLifetimes {
			minTs = min(minTs, wl.StartTs)
		}
		for _, r := range l.Ranges {
			minTs = min(minTs, r.StartTs)
		}
		for _, m := range l.Markers {
			minTs = min(minTs, m.Timestamp)
		}
		if minTs == math.MaxUint64 {
			minTs = 0
		}
		var anchorRel uint64
		if anchorStart >= origin {
			anchorRel = anchorStart - origin
		}
		// If the IKET timestamps already lie inside the absolute capture window
		// [origin, maxTraceEnd] and origin > 0, rebase directly against origin.
		if origin > 0 && minTs >= origin && minTs <= maxTraceEnd {
			return func(ts uint64) uint64 {
				return ts - origin + shift
			}
		}
		return func(ts uint64) uint64 {
			rel := uint64(0)
			if ts >= minTs {
				rel = ts - minTs
			}
			return anchorRel + rel + shift
		}
	}

	type warpCoord struct {
		smID   int
		ctaID  [3]int
		warpID int
	}
	compareWarpCoord := func(a, b warpCoord) int {
		if a.smID != b.smID {
			return cmp.Compare(a.smID, b.smID)
		}
		if a.ctaID[0] != b.ctaID[0] {
			return cmp.Compare(a.ctaID[0], b.ctaID[0])
		}
		if a.ctaID[1] != b.ctaID[1] {
			return cmp.Compare(a.ctaID[1], b.ctaID[1])
		}
		if a.ctaID[2] != b.ctaID[2] {
			return cmp.Compare(a.ctaID[2], b.ctaID[2])
		}
		return cmp.Compare(a.warpID, b.warpID)
	}
	coordOf := func(locIdx int) warpCoord {
		loc := it.LocationTable[locIdx]
		return warpCoord{smID: loc.SMID, ctaID: loc.CTAID, warpID: loc.WarpID}
	}

	type warpBucket struct {
		lifetimes   []iket.WarpLifetime
		stacked     []iket.Range
		namedRanges map[string][]iket.Range
		markers     []iket.Marker
	}

	pw := perfetto.NewWriter(out)
	pw.SequenceID = 100 + (base >> 32)
	pw.TimestampClockID = clockID

	trackCount := 0
	allocUUID := func() uint64 {
		trackCount++
		return base + uint64(trackCount)
	}

	payloadAnnotations := func(typ iket.PayloadType, val iket.Payload) []perfetto.DebugAnnotation {
		if typ == iket.PayloadNone || val.IsZero() {
			return nil
		}
		switch typ {
		case iket.PayloadI8, iket.PayloadI16, iket.PayloadI32, iket.PayloadI64:
			if v, err := val.Int(); err == nil {
				return []perfetto.DebugAnnotation{perfetto.NewIntAnnotation("payload", v)}
			}
		case iket.PayloadUI8, iket.PayloadUI16, iket.PayloadUI32:
			if u, err := val.Uint(); err == nil {
				return []perfetto.DebugAnnotation{perfetto.NewUintAnnotation("payload", u)}
			}
		case iket.PayloadFP4, iket.PayloadFP8, iket.PayloadFP16, iket.PayloadBF16, iket.PayloadFP32, iket.PayloadFP64:
			if f, err := val.FloatForType(typ); err == nil {
				return []perfetto.DebugAnnotation{perfetto.NewDoubleAnnotation("payload", f)}
			}
		case iket.PayloadPTR:
			if u, err := val.Uint(); err == nil {
				return []perfetto.DebugAnnotation{perfetto.NewUintAnnotation("payload", u)}
			}
			return []perfetto.DebugAnnotation{perfetto.NewStringAnnotation("payload", val.String())}
		}
		return nil
	}

	for _, nl := range launches {
		l := nl.launch
		anchorStart := matchKernelStart(l)
		toTs := alignLaunchTimestamp(l, anchorStart)

		launchUUID := allocUUID()
		if err := pw.WriteTrackDescriptor(launchUUID, nl.trackName, 0); err != nil {
			return trackCount, err
		}

		buckets := make(map[warpCoord]*warpBucket)
		var coords []warpCoord
		getBucket := func(c warpCoord) *warpBucket {
			b, ok := buckets[c]
			if !ok {
				b = &warpBucket{namedRanges: make(map[string][]iket.Range)}
				buckets[c] = b
				coords = append(coords, c)
			}
			return b
		}

		for _, wl := range l.WarpLifetimes {
			b := getBucket(coordOf(wl.LocIdx))
			b.lifetimes = append(b.lifetimes, wl)
		}
		for _, r := range l.Ranges {
			seenCoord := make(map[warpCoord]bool, len(r.WarpLocIdxs))
			for _, locIdx := range r.WarpLocIdxs {
				c := coordOf(locIdx)
				if seenCoord[c] {
					continue
				}
				seenCoord[c] = true
				b := getBucket(c)
				if r.RangeType == iket.RangePushPop {
					b.stacked = append(b.stacked, r)
				} else {
					rName := it.StringTable[r.RangeNameIdx]
					b.namedRanges[rName] = append(b.namedRanges[rName], r)
				}
			}
		}
		for _, m := range l.Markers {
			b := getBucket(coordOf(m.LocIdx))
			b.markers = append(b.markers, m)
		}

		slices.SortFunc(coords, compareWarpCoord)

		type smKey struct{ smID int }
		type ctaKey struct {
			smID  int
			ctaID [3]int
		}
		smUUIDs := make(map[smKey]uint64)
		ctaUUIDs := make(map[ctaKey]uint64)

		emitRanges := func(trackUUID uint64, ranges []iket.Range) error {
			sorted := append([]iket.Range(nil), ranges...)
			sort.SliceStable(sorted, func(i, j int) bool {
				if sorted[i].StartTs != sorted[j].StartTs {
					return sorted[i].StartTs < sorted[j].StartTs
				}
				return sorted[i].EndTs > sorted[j].EndTs
			})
			for _, r := range sorted {
				rName := it.StringTable[r.RangeNameIdx]
				pType, pVal := r.EffectivePayload()
				anns := payloadAnnotations(pType, pVal)
				anns = append(anns,
					perfetto.NewStringAnnotation("iket_kernel", l.KernelName),
					perfetto.NewIntAnnotation("iket_grid_id", int64(l.GridID)),
				)
				if err := pw.WriteSliceBeginWithAnnotations(trackUUID, toTs(r.StartTs), rName, "iket_stage", anns, nil); err != nil {
					return err
				}
				for _, ie := range r.InternalEvents {
					if err := pw.WriteInstant(trackUUID, toTs(ie.Timestamp), "internal_event", "iket_internal"); err != nil {
						return err
					}
				}
				if err := pw.WriteSliceEnd(trackUUID, toTs(r.EndTs)); err != nil {
					return err
				}
			}
			return nil
		}

		for _, c := range coords {
			sk := smKey{smID: c.smID}
			smUUID, ok := smUUIDs[sk]
			if !ok {
				smUUID = allocUUID()
				smUUIDs[sk] = smUUID
				if err := pw.WriteTrackDescriptor(smUUID, fmt.Sprintf("sm%d", c.smID), launchUUID); err != nil {
					return trackCount, err
				}
			}

			ck := ctaKey{smID: c.smID, ctaID: c.ctaID}
			ctaUUID, ok := ctaUUIDs[ck]
			if !ok {
				ctaUUID = allocUUID()
				ctaUUIDs[ck] = ctaUUID
				if err := pw.WriteTrackDescriptor(ctaUUID, fmt.Sprintf("CTA (%d,%d,%d)", c.ctaID[0], c.ctaID[1], c.ctaID[2]), smUUID); err != nil {
					return trackCount, err
				}
			}

			warpUUID := allocUUID()
			if err := pw.WriteTrackDescriptor(warpUUID, fmt.Sprintf("warp %d", c.warpID), ctaUUID); err != nil {
				return trackCount, err
			}

			b := buckets[c]
			if len(b.lifetimes) > 0 {
				wlUUID := allocUUID()
				if err := pw.WriteTrackDescriptor(wlUUID, "WarpLifeTime", warpUUID); err != nil {
					return trackCount, err
				}
				for _, wl := range b.lifetimes {
					if err := pw.WriteSliceBegin(wlUUID, toTs(wl.StartTs), "warp_lifetime", "iket_warp"); err != nil {
						return trackCount, err
					}
					if err := pw.WriteSliceEnd(wlUUID, toTs(wl.EndTs)); err != nil {
						return trackCount, err
					}
				}
			}
			if len(b.stacked) > 0 {
				srUUID := allocUUID()
				if err := pw.WriteTrackDescriptor(srUUID, "StackedRanges", warpUUID); err != nil {
					return trackCount, err
				}
				if err := emitRanges(srUUID, b.stacked); err != nil {
					return trackCount, err
				}
			}
			if len(b.namedRanges) > 0 {
				rNames := make([]string, 0, len(b.namedRanges))
				for name := range b.namedRanges {
					rNames = append(rNames, name)
				}
				slices.Sort(rNames)
				for _, rName := range rNames {
					rUUID := allocUUID()
					if err := pw.WriteTrackDescriptor(rUUID, rName, warpUUID); err != nil {
						return trackCount, err
					}
					if err := emitRanges(rUUID, b.namedRanges[rName]); err != nil {
						return trackCount, err
					}
				}
			}
			if len(b.markers) > 0 {
				mUUID := allocUUID()
				if err := pw.WriteTrackDescriptor(mUUID, "Marker", warpUUID); err != nil {
					return trackCount, err
				}
				for _, m := range b.markers {
					mName := it.StringTable[m.MarkerNameIdx]
					if err := pw.WriteInstant(mUUID, toTs(m.Timestamp), mName, "iket_marker"); err != nil {
						return trackCount, err
					}
				}
			}
		}
	}
	return trackCount, nil
}

func writeUnifiedNCCLTracks(out io.Writer, records []traceRecord, ncclRecords []ncclinspector.Record, origin, base, shift, clockID uint64, label string) (int, error) {
	type ncclSlice struct {
		commID   string
		commName string
		rank     int
		nRanks   int
		nNodes   uint64
		channel  int // -1 for collective/p2p main track, >= 0 for channel event
		name     string
		category string
		startNs  uint64
		endNs    uint64
		ann      []perfetto.DebugAnnotation
	}

	var rawSlices []ncclSlice
	minStart := uint64(math.MaxUint64)
	for _, rec := range ncclRecords {
		if rec.Collective != nil {
			c := rec.Collective
			durNs := c.Micros * 1000
			var startNs, endNs uint64
			if c.EventTraceTS != nil && c.EventTraceTS.CollectiveStartTS > 0 {
				startNs = c.EventTraceTS.CollectiveStartTS * 1000
				if c.EventTraceTS.CollectiveStopTS >= c.EventTraceTS.CollectiveStartTS {
					endNs = c.EventTraceTS.CollectiveStopTS * 1000
				} else {
					endNs = startNs + durNs
				}
			} else {
				endNs = rec.Metadata.TimestampMicros * 1000
				if endNs >= durNs {
					startNs = endNs - durNs
				} else {
					startNs = 0
					endNs = durNs
				}
			}
			if startNs < minStart {
				minStart = startNs
			}
			ann := []perfetto.DebugAnnotation{
				perfetto.NewStringAnnotation("comm_id", rec.Header.ID),
				perfetto.NewStringAnnotation("comm_name", rec.Header.Name),
				perfetto.NewIntAnnotation("rank", int64(rec.Header.Rank)),
				perfetto.NewIntAnnotation("n_ranks", int64(rec.Header.Ranks)),
				perfetto.NewUintAnnotation("nnodes", rec.Header.Nodes),
				perfetto.NewUintAnnotation("coll_sn", c.Sequence),
				perfetto.NewUintAnnotation("msg_size_bytes", c.Bytes),
				perfetto.NewUintAnnotation("exec_time_us", c.Micros),
				perfetto.NewDoubleAnnotation("algobw_gbs", c.AlgorithmBandwidth),
				perfetto.NewDoubleAnnotation("busbw_gbs", c.BusBandwidth),
				perfetto.NewStringAnnotation("timing_source", c.TimingSource),
			}
			rawSlices = append(rawSlices, ncclSlice{
				commID:   rec.Header.ID,
				commName: rec.Header.Name,
				rank:     rec.Header.Rank,
				nRanks:   rec.Header.Ranks,
				nNodes:   rec.Header.Nodes,
				channel:  -1,
				name:     c.Name,
				category: "nccl_collective",
				startNs:  startNs,
				endNs:    endNs,
				ann:      ann,
			})
			if c.EventTraceTS != nil {
				for _, ke := range c.EventTraceTS.KernelEvents {
					if ke.KernelStartTS == 0 || ke.KernelStopTS < ke.KernelStartTS {
						continue
					}
					kStart := ke.KernelStartTS * 1000
					kEnd := ke.KernelStopTS * 1000
					if kStart < minStart {
						minStart = kStart
					}
					rawSlices = append(rawSlices, ncclSlice{
						commID:   rec.Header.ID,
						commName: rec.Header.Name,
						rank:     rec.Header.Rank,
						nRanks:   rec.Header.Ranks,
						nNodes:   rec.Header.Nodes,
						channel:  ke.ChannelID,
						name:     fmt.Sprintf("%s ch%d", c.Name, ke.ChannelID),
						category: "nccl_channel",
						startNs:  kStart,
						endNs:    kEnd,
						ann: []perfetto.DebugAnnotation{
							perfetto.NewStringAnnotation("comm_id", rec.Header.ID),
							perfetto.NewIntAnnotation("rank", int64(rec.Header.Rank)),
							perfetto.NewIntAnnotation("channel_id", int64(ke.ChannelID)),
							perfetto.NewUintAnnotation("coll_sn", c.Sequence),
						},
					})
				}
			}
		} else if rec.PointToPoint != nil {
			p := rec.PointToPoint
			durNs := p.Micros * 1000
			endNs := rec.Metadata.TimestampMicros * 1000
			var startNs uint64
			if endNs >= durNs {
				startNs = endNs - durNs
			} else {
				startNs = 0
				endNs = durNs
			}
			if startNs < minStart {
				minStart = startNs
			}
			ann := []perfetto.DebugAnnotation{
				perfetto.NewStringAnnotation("comm_id", rec.Header.ID),
				perfetto.NewIntAnnotation("rank", int64(rec.Header.Rank)),
				perfetto.NewIntAnnotation("peer", int64(p.Peer)),
				perfetto.NewUintAnnotation("p2p_sn", p.Sequence),
				perfetto.NewUintAnnotation("msg_size_bytes", p.Bytes),
				perfetto.NewUintAnnotation("exec_time_us", p.Micros),
				perfetto.NewDoubleAnnotation("algobw_gbs", p.AlgorithmBandwidth),
				perfetto.NewDoubleAnnotation("busbw_gbs", p.BusBandwidth),
			}
			rawSlices = append(rawSlices, ncclSlice{
				commID:   rec.Header.ID,
				commName: rec.Header.Name,
				rank:     rec.Header.Rank,
				nRanks:   rec.Header.Ranks,
				nNodes:   rec.Header.Nodes,
				channel:  -1,
				name:     p.Name,
				category: "nccl_p2p",
				startNs:  startNs,
				endNs:    endNs,
				ann:      ann,
			})
		}
	}
	if len(rawSlices) == 0 {
		return 0, nil
	}

	var maxTraceEnd uint64
	var ncclKernelAnchor uint64
	for _, r := range records {
		if r.rec.End > maxTraceEnd {
			maxTraceEnd = r.rec.End
		}
		if ncclKernelAnchor == 0 && strings.Contains(strings.ToLower(r.rec.Name), "nccl") && r.rec.Start >= origin {
			ncclKernelAnchor = r.rec.Start - origin
		}
	}

	toRelTs := func(ts uint64) uint64 {
		if origin > 0 && minStart >= origin && minStart <= maxTraceEnd {
			return ts - origin + shift
		}
		rel := uint64(0)
		if ts >= minStart {
			rel = ts - minStart
		}
		return ncclKernelAnchor + rel + shift
	}

	sort.SliceStable(rawSlices, func(i, j int) bool {
		a, b := rawSlices[i], rawSlices[j]
		if a.commID != b.commID {
			return a.commID < b.commID
		}
		if a.rank != b.rank {
			return a.rank < b.rank
		}
		if a.channel != b.channel {
			return a.channel < b.channel
		}
		return a.startNs < b.startNs
	})

	type trackKey struct {
		commID  string
		rank    int
		nRanks  int
		channel int
	}
	type lane struct {
		uuid uint64
		end  uint64
	}
	lanes := make(map[trackKey][]lane)
	var trackNames []string
	var trackUUIDs []uint64
	sliceTrack := make([]uint64, len(rawSlices))

	for i, s := range rawSlices {
		k := trackKey{commID: s.commID, rank: s.rank, nRanks: s.nRanks, channel: s.channel}
		group := lanes[k]
		slot := -1
		for j := range group {
			if group[j].end <= s.startNs {
				slot = j
				break
			}
		}
		if slot < 0 {
			var name string
			if s.channel >= 0 {
				name = fmt.Sprintf("%snccl comm %s rank %d/%d channel %d", label, s.commID, s.rank, s.nRanks, s.channel)
			} else {
				name = fmt.Sprintf("%snccl comm %s rank %d/%d", label, s.commID, s.rank, s.nRanks)
			}
			if len(group) > 0 {
				name += fmt.Sprintf(" (overlap %d)", len(group))
			}
			uuid := base + uint64(len(trackNames)+1)
			trackNames = append(trackNames, name)
			trackUUIDs = append(trackUUIDs, uuid)
			group = append(group, lane{uuid: uuid})
			slot = len(group) - 1
		}
		group[slot].end = s.endNs
		lanes[k] = group
		sliceTrack[i] = group[slot].uuid
	}

	pw := perfetto.NewWriter(out)
	pw.SequenceID = 100 + (base >> 32)
	pw.TimestampClockID = clockID
	for i, name := range trackNames {
		if err := pw.WriteTrackDescriptor(trackUUIDs[i], name, 0); err != nil {
			return 0, fmt.Errorf("write nccl track descriptor: %w", err)
		}
	}
	for i, s := range rawSlices {
		if err := pw.WriteSliceBeginWithAnnotations(sliceTrack[i], toRelTs(s.startNs), s.name, s.category, s.ann, nil); err != nil {
			return len(trackNames), err
		}
		if err := pw.WriteSliceEnd(sliceTrack[i], toRelTs(s.endNs)); err != nil {
			return len(trackNames), err
		}
	}
	return len(trackNames), nil
}
