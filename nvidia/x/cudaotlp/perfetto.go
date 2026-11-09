package cudaotlp

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// Perfetto protobuf wire-type constants.
const (
	pbWireVarint  = 0
	pbWireFixed64 = 1
	pbWireBytes   = 2
	pbWireFixed32 = 5
)

// Perfetto Trace / TracePacket / TrackDescriptor / TrackEvent / DebugAnnotation
// protobuf field numbers (protos/perfetto/trace/).
const (
	pbTraceFieldPacket = 1

	pbPacketFieldTimestamp           = 8
	pbPacketFieldTrustedSeqID        = 10
	pbPacketFieldTrackEvent          = 11
	pbPacketFieldSequenceFlags       = 13
	pbPacketFieldTrackDescriptor     = 60
	pbDefaultTrustedPacketSeqUUID    = 1
	pbSeqFlagIncrementalStateCleared = 1

	pbTrackDescFieldUUID         = 1
	pbTrackDescFieldName         = 2
	pbTrackDescFieldParentUUID   = 5
	pbTrackDescFieldStaticName   = 10
	pbTrackDescFieldSiblingMerge = 15
	pbSiblingMergeBehaviorNone   = 2

	pbTrackEventFieldDebugAnnotations = 4
	pbTrackEventFieldType             = 9
	pbTrackEventFieldTrackUUID        = 11
	pbTrackEventFieldCategories       = 22
	pbTrackEventFieldName             = 23
	pbTrackEventFieldFlowIDs          = 47

	pbTrackEventTypeSliceBegin = 1
	pbTrackEventTypeSliceEnd   = 2
	pbTrackEventTypeInstant    = 3

	pbDebugAnnotFieldBoolVal    = 2
	pbDebugAnnotFieldUintVal    = 3
	pbDebugAnnotFieldIntVal     = 4
	pbDebugAnnotFieldDoubleVal  = 5
	pbDebugAnnotFieldStringVal  = 6
	pbDebugAnnotFieldPointerVal = 7
	pbDebugAnnotFieldName       = 10
)

func pbAppendTag(dst []byte, fieldNum uint32, wireType uint32) []byte {
	return binary.AppendUvarint(dst, uint64(fieldNum<<3|wireType))
}

func pbAppendVarintField(dst []byte, fieldNum uint32, v uint64) []byte {
	dst = pbAppendTag(dst, fieldNum, pbWireVarint)
	return binary.AppendUvarint(dst, v)
}

func pbAppendFixed64Field(dst []byte, fieldNum uint32, v uint64) []byte {
	dst = pbAppendTag(dst, fieldNum, pbWireFixed64)
	return binary.LittleEndian.AppendUint64(dst, v)
}

func pbAppendBytesField(dst []byte, fieldNum uint32, b []byte) []byte {
	dst = pbAppendTag(dst, fieldNum, pbWireBytes)
	dst = binary.AppendUvarint(dst, uint64(len(b)))
	return append(dst, b...)
}

func pbAppendStringField(dst []byte, fieldNum uint32, s string) []byte {
	dst = pbAppendTag(dst, fieldNum, pbWireBytes)
	dst = binary.AppendUvarint(dst, uint64(len(s)))
	return append(dst, s...)
}

func encodePerfettoTrackDescriptor(dst []byte, uuid, parentUUID uint64, name string, clearSeq bool) []byte {
	var td []byte
	td = pbAppendVarintField(td, pbTrackDescFieldUUID, uuid)
	td = pbAppendStringField(td, pbTrackDescFieldName, name)
	if parentUUID != 0 {
		td = pbAppendVarintField(td, pbTrackDescFieldParentUUID, parentUUID)
	}
	td = pbAppendVarintField(td, pbTrackDescFieldSiblingMerge, pbSiblingMergeBehaviorNone)

	var pkt []byte
	pkt = pbAppendVarintField(pkt, pbPacketFieldTrustedSeqID, pbDefaultTrustedPacketSeqUUID)
	if clearSeq {
		pkt = pbAppendVarintField(pkt, pbPacketFieldSequenceFlags, pbSeqFlagIncrementalStateCleared)
	}
	pkt = pbAppendBytesField(pkt, pbPacketFieldTrackDescriptor, td)
	return pbAppendBytesField(dst, pbTraceFieldPacket, pkt)
}

func encodePerfettoDebugAnnotations(dst []byte, attrs map[string]any) []byte {
	if len(attrs) == 0 {
		return dst
	}
	keys := make([]string, 0, len(attrs))
	for k, v := range attrs {
		if v != nil {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)

	var da []byte
	for _, k := range keys {
		da = da[:0]
		da = pbAppendStringField(da, pbDebugAnnotFieldName, k)
		switch v := attrs[k].(type) {
		case string:
			da = pbAppendStringField(da, pbDebugAnnotFieldStringVal, v)
		case bool:
			var b uint64
			if v {
				b = 1
			}
			da = pbAppendVarintField(da, pbDebugAnnotFieldBoolVal, b)
		case int:
			da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(int64(v)))
		case int8:
			da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(int64(v)))
		case int16:
			da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(int64(v)))
		case int32:
			da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(int64(v)))
		case int64:
			da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(v))
		case uint:
			da = pbAppendVarintField(da, pbDebugAnnotFieldUintVal, uint64(v))
		case uint8:
			da = pbAppendVarintField(da, pbDebugAnnotFieldUintVal, uint64(v))
		case uint16:
			da = pbAppendVarintField(da, pbDebugAnnotFieldUintVal, uint64(v))
		case uint32:
			da = pbAppendVarintField(da, pbDebugAnnotFieldUintVal, uint64(v))
		case uint64:
			da = pbAppendVarintField(da, pbDebugAnnotFieldUintVal, v)
		case float32:
			da = pbAppendFixed64Field(da, pbDebugAnnotFieldDoubleVal, math.Float64bits(float64(v)))
		case float64:
			da = pbAppendFixed64Field(da, pbDebugAnnotFieldDoubleVal, math.Float64bits(v))
		case json.Number:
			s := string(v)
			if !strings.ContainsAny(s, ".eE") {
				if i, err := v.Int64(); err == nil {
					da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(i))
					dst = pbAppendBytesField(dst, pbTrackEventFieldDebugAnnotations, da)
					continue
				}
				if u, err := strconv.ParseUint(s, 10, 64); err == nil {
					da = pbAppendVarintField(da, pbDebugAnnotFieldUintVal, u)
					dst = pbAppendBytesField(dst, pbTrackEventFieldDebugAnnotations, da)
					continue
				}
			}
			f, _ := v.Float64()
			da = pbAppendFixed64Field(da, pbDebugAnnotFieldDoubleVal, math.Float64bits(f))
		default:
			continue
		}
		dst = pbAppendBytesField(dst, pbTrackEventFieldDebugAnnotations, da)
	}
	return dst
}

type perfettoTrackInstant struct {
	timestamp   uint64
	order       int
	name        string
	category    string
	annotations []byte
	flowIDs     []uint64
}

type perfettoTrackSlice struct {
	spanIdx      int
	spanID       string
	parentSpanID string
	start        uint64
	end          uint64
	stackDepth   int
	order        int
	name         string
	category     string
	annotations  []byte
	flowIDs      []uint64
	instants     []perfettoTrackInstant
}

type perfettoTrack struct {
	uuid       uint64
	parentUUID uint64
	name       string
	slices     []perfettoTrackSlice
}

func appendPerfettoTrackEventPacket(
	dst []byte,
	timestamp uint64,
	evType uint64,
	trackUUID uint64,
	name string,
	category string,
	annotations []byte,
	flowIDs []uint64,
) []byte {
	var te []byte
	te = pbAppendVarintField(te, pbTrackEventFieldType, evType)
	te = pbAppendVarintField(te, pbTrackEventFieldTrackUUID, trackUUID)
	if category != "" {
		te = pbAppendStringField(te, pbTrackEventFieldCategories, category)
	}
	if name != "" {
		te = pbAppendStringField(te, pbTrackEventFieldName, name)
	}
	if len(annotations) > 0 {
		te = append(te, annotations...)
	}
	for _, fid := range flowIDs {
		te = pbAppendFixed64Field(te, pbTrackEventFieldFlowIDs, fid)
	}

	var pkt []byte
	pkt = pbAppendVarintField(pkt, pbPacketFieldTimestamp, timestamp)
	pkt = pbAppendVarintField(pkt, pbPacketFieldTrustedSeqID, pbDefaultTrustedPacketSeqUUID)
	pkt = pbAppendBytesField(pkt, pbPacketFieldTrackEvent, te)
	return pbAppendBytesField(dst, pbTraceFieldPacket, pkt)
}

func hashPerfettoFlowID(parts ...string) uint64 {
	sum := sha256.Sum256([]byte(strings.Join(parts, "|")))
	id := binary.LittleEndian.Uint64(sum[:8])
	if id == 0 {
		id = 1
	}
	return id
}

func parsePerfettoFlowIDValue(v any) (uint64, bool) {
	switch v := v.(type) {
	case uint64:
		if v == 0 {
			return hashPerfettoFlowID("flow_id:0"), true
		}
		return v, true
	case uint:
		return parsePerfettoFlowIDValue(uint64(v))
	case uint32:
		return parsePerfettoFlowIDValue(uint64(v))
	case uint16:
		return parsePerfettoFlowIDValue(uint64(v))
	case uint8:
		return parsePerfettoFlowIDValue(uint64(v))
	case int64:
		return parsePerfettoFlowIDValue(uint64(v))
	case int:
		return parsePerfettoFlowIDValue(uint64(int64(v)))
	case int32:
		return parsePerfettoFlowIDValue(uint64(int64(v)))
	case int16:
		return parsePerfettoFlowIDValue(uint64(int64(v)))
	case int8:
		return parsePerfettoFlowIDValue(uint64(int64(v)))
	case float64:
		return parsePerfettoFlowIDValue(uint64(v))
	case float32:
		return parsePerfettoFlowIDValue(uint64(v))
	case json.Number:
		s := strings.TrimSpace(string(v))
		if u, err := strconv.ParseUint(s, 10, 64); err == nil {
			return parsePerfettoFlowIDValue(u)
		}
		if i, err := v.Int64(); err == nil {
			return parsePerfettoFlowIDValue(uint64(i))
		}
		return hashPerfettoFlowID("flow_id", s), true
	case string:
		s := strings.TrimSpace(v)
		if s == "" {
			return 0, false
		}
		if u, err := strconv.ParseUint(s, 0, 64); err == nil && u != 0 {
			return u, true
		}
		if u, err := strconv.ParseUint(s, 16, 64); err == nil && u != 0 {
			return u, true
		}
		return hashPerfettoFlowID("flow_id", s), true
	default:
		return 0, false
	}
}

func attrString(m map[string]any, key string) string {
	if len(m) == 0 {
		return ""
	}
	v, ok := m[key]
	if !ok || v == nil {
		return ""
	}
	if s, ok := v.(string); ok {
		return s
	}
	return fmt.Sprint(v)
}

func attrInt(m map[string]any, key string) (int, bool) {
	if len(m) == 0 {
		return 0, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return 0, false
	}
	switch v := v.(type) {
	case int:
		return v, true
	case int64:
		return int(v), true
	case int32:
		return int(v), true
	case int16:
		return int(v), true
	case int8:
		return int(v), true
	case uint:
		return int(v), true
	case uint64:
		return int(v), true
	case uint32:
		return int(v), true
	case uint16:
		return int(v), true
	case uint8:
		return int(v), true
	case float64:
		return int(v), true
	case float32:
		return int(v), true
	case json.Number:
		if i, err := v.Int64(); err == nil {
			return int(i), true
		}
		if f, err := v.Float64(); err == nil {
			return int(f), true
		}
	}
	return 0, false
}

func attrBool(m map[string]any, key string) bool {
	if len(m) == 0 {
		return false
	}
	b, ok := m[key].(bool)
	return ok && b
}

func isFlowEventName(name string) (isOut, isIn bool) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "dag_flow_out", "flow_out":
		return true, false
	case "dag_flow_in", "flow_in":
		return false, true
	default:
		return false, false
	}
}

func resolvePerfettoFlows(spans []Span, idxBySpanID map[string]int) [][]uint64 {
	flows := make([][]uint64, len(spans))
	addFlow := func(spanIdx int, fid uint64) {
		if spanIdx < 0 || spanIdx >= len(spans) || fid == 0 {
			return
		}
		if !slices.Contains(flows[spanIdx], fid) {
			flows[spanIdx] = append(flows[spanIdx], fid)
		}
	}

	for i := range spans {
		s := &spans[i]
		selfID := strings.ToLower(strings.TrimSpace(s.SpanID))

		if prodID := strings.ToLower(strings.TrimSpace(attrString(s.Attrs, "dag.producer_span_id"))); prodID != "" {
			fid := hashPerfettoFlowID("dag_link", prodID, selfID)
			addFlow(i, fid)
			if pIdx, ok := idxBySpanID[prodID]; ok {
				addFlow(pIdx, fid)
			}
		}

		for evIdx := range s.Events {
			ev := &s.Events[evIdx]
			isOut, isIn := isFlowEventName(ev.Name)
			if !isOut && !isIn {
				continue
			}
			var fid uint64
			var hasExplicit bool
			for _, k := range []string{"flow_id", "id", "edge_id", "link_id"} {
				if v, ok := ev.Attrs[k]; ok {
					if parsed, ok := parsePerfettoFlowIDValue(v); ok {
						fid = parsed
						hasExplicit = true
						break
					}
				}
			}

			var peerID string
			if isOut {
				for _, k := range []string{"to_span_id", "consumer_span_id", "target_span_id", "span_id"} {
					if v := strings.ToLower(strings.TrimSpace(attrString(ev.Attrs, k))); v != "" {
						peerID = v
						break
					}
				}
				if !hasExplicit {
					if peerID != "" {
						fid = hashPerfettoFlowID("dag_flow", selfID, peerID)
					} else {
						fid = hashPerfettoFlowID("dag_flow_out", selfID, strconv.Itoa(evIdx))
					}
				}
			} else {
				for _, k := range []string{"from_span_id", "producer_span_id", "source_span_id", "span_id"} {
					if v := strings.ToLower(strings.TrimSpace(attrString(ev.Attrs, k))); v != "" {
						peerID = v
						break
					}
				}
				if !hasExplicit {
					if peerID != "" {
						fid = hashPerfettoFlowID("dag_flow", peerID, selfID)
					} else {
						fid = hashPerfettoFlowID("dag_flow_in", selfID, strconv.Itoa(evIdx))
					}
				}
			}

			addFlow(i, fid)
			if peerID != "" {
				if peerIdx, ok := idxBySpanID[peerID]; ok {
					addFlow(peerIdx, fid)
				}
			}
		}
	}
	return flows
}

func comparePerfettoTrackSlices(a, b perfettoTrackSlice, isAncestor func(ancIdx, descIdx int) bool) int {
	if a.start != b.start {
		return cmp.Compare(a.start, b.start)
	}
	if a.spanIdx != b.spanIdx {
		if isAncestor(a.spanIdx, b.spanIdx) {
			return -1
		}
		if isAncestor(b.spanIdx, a.spanIdx) {
			return 1
		}
	}
	if a.stackDepth != b.stackDepth {
		if a.stackDepth < b.stackDepth && b.end <= a.end {
			return -1
		}
		if b.stackDepth < a.stackDepth && a.end <= b.end {
			return 1
		}
	}
	if a.end != b.end {
		if a.stackDepth == b.stackDepth {
			return cmp.Compare(a.end, b.end)
		}
		return cmp.Compare(b.end, a.end)
	}
	if a.stackDepth != b.stackDepth {
		return cmp.Compare(a.stackDepth, b.stackDepth)
	}
	return cmp.Compare(a.order, b.order)
}

func shouldPopBeforeNextSlice(top, next perfettoTrackSlice, isAncestor func(ancIdx, descIdx int) bool) bool {
	if top.end < next.start {
		return true
	}
	if top.end > next.start {
		return false
	}
	// top.end == next.start:
	if next.end > top.end {
		return true
	}
	// Both end at next.start (next is zero-length at top.end):
	if isAncestor(top.spanIdx, next.spanIdx) {
		return false
	}
	return top.stackDepth >= next.stackDepth || top.spanIdx != next.spanIdx
}

func canStackSlicesOnTrack(
	existing []perfettoTrackSlice,
	candidates []perfettoTrackSlice,
	isAncestor func(ancIdx, descIdx int) bool,
) bool {
	all := make([]perfettoTrackSlice, 0, len(existing)+len(candidates))
	all = append(all, existing...)
	all = append(all, candidates...)
	slices.SortFunc(all, func(a, b perfettoTrackSlice) int {
		return comparePerfettoTrackSlices(a, b, isAncestor)
	})

	var stack []perfettoTrackSlice
	for _, s := range all {
		for len(stack) > 0 {
			top := stack[len(stack)-1]
			if shouldPopBeforeNextSlice(top, s, isAncestor) {
				stack = stack[:len(stack)-1]
				continue
			}
			break
		}
		if len(stack) > 0 {
			top := stack[len(stack)-1]
			if s.start < top.start || s.end > top.end {
				return false
			}
			if !isAncestor(top.spanIdx, s.spanIdx) && s.stackDepth <= top.stackDepth {
				return false
			}
		}
		stack = append(stack, s)
	}
	return true
}

func emitPerfettoTrackEvents(
	dst []byte,
	trackUUID uint64,
	trackSlices []perfettoTrackSlice,
	isAncestor func(ancIdx, descIdx int) bool,
) []byte {
	if len(trackSlices) == 0 {
		return dst
	}
	sorted := make([]perfettoTrackSlice, len(trackSlices))
	copy(sorted, trackSlices)
	slices.SortFunc(sorted, func(a, b perfettoTrackSlice) int {
		return comparePerfettoTrackSlices(a, b, isAncestor)
	})

	type openSlice struct {
		slice   perfettoTrackSlice
		instIdx int
	}
	var stack []openSlice

	flushAllInstantsUpTo := func(maxTs uint64) {
		for {
			bestStackIdx := -1
			var bestInst perfettoTrackInstant
			for i := range stack {
				os := &stack[i]
				if os.instIdx >= len(os.slice.instants) {
					continue
				}
				cand := os.slice.instants[os.instIdx]
				if cand.timestamp > maxTs {
					continue
				}
				if bestStackIdx == -1 || cand.timestamp < bestInst.timestamp || (cand.timestamp == bestInst.timestamp && cand.order < bestInst.order) {
					bestStackIdx = i
					bestInst = cand
				}
			}
			if bestStackIdx < 0 {
				break
			}
			dst = appendPerfettoTrackEventPacket(
				dst,
				bestInst.timestamp,
				pbTrackEventTypeInstant,
				trackUUID,
				bestInst.name,
				bestInst.category,
				bestInst.annotations,
				bestInst.flowIDs,
			)
			stack[bestStackIdx].instIdx++
		}
	}

	popTop := func() {
		top := &stack[len(stack)-1]
		flushAllInstantsUpTo(top.slice.end)
		dst = appendPerfettoTrackEventPacket(
			dst,
			top.slice.end,
			pbTrackEventTypeSliceEnd,
			trackUUID,
			"",
			"",
			nil,
			nil,
		)
		stack = stack[:len(stack)-1]
	}

	for _, s := range sorted {
		for len(stack) > 0 {
			top := &stack[len(stack)-1]
			if shouldPopBeforeNextSlice(top.slice, s, isAncestor) {
				popTop()
				continue
			}
			break
		}
		flushAllInstantsUpTo(s.start)
		dst = appendPerfettoTrackEventPacket(
			dst,
			s.start,
			pbTrackEventTypeSliceBegin,
			trackUUID,
			s.name,
			s.category,
			s.annotations,
			s.flowIDs,
		)
		stack = append(stack, openSlice{slice: s})
	}

	for len(stack) > 0 {
		popTop()
	}
	return dst
}

// WritePerfetto encodes spans as a hierarchical Perfetto .pftrace protobuf
// stream to w.
//
// Parent-child SpanID and ParentID relationships across Session, Step, Layer,
// Op, and Kernel spans are emitted as nested Perfetto TrackDescriptor records.
// Intra-kernel stage (iket_depth=0) and sub-stage (iket_depth>=1) spans are
// emitted as stacked slices on their parent kernel track when non-overlapping,
// with additional warps nested under per-SM and warp (including [straggler])
// TrackDescriptor sub-tracks.
//
// Span attributes are encoded as Perfetto DebugAnnotation entries on each
// span's TYPE_SLICE_BEGIN TrackEvent, and dag_flow_in/dag_flow_out events or
// dag.producer_span_id attributes are encoded as fixed64 TrackEvent.flow_ids.
//
// WritePerfetto fails closed with [ErrEmptyOTLPBatch] when spans is empty and
// with [ErrInvertedStageSpan] when any span has End < Start.
func WritePerfetto(w io.Writer, spans []Span) error {
	if w == nil {
		return errors.New("cudaotlp: nil writer")
	}
	if len(spans) == 0 {
		return ErrEmptyOTLPBatch
	}

	idxBySpanID := make(map[string]int, len(spans))
	for i := range spans {
		s := &spans[i]
		if s.End < s.Start {
			return fmt.Errorf("%w: span %q end %d < start %d", ErrInvertedStageSpan, s.Name, s.End, s.Start)
		}
		if err := checkAttrs(s.Attrs); err != nil {
			return fmt.Errorf("cudaotlp: span %q: %w", s.Name, err)
		}
		for j := range s.Events {
			if err := checkAttrs(s.Events[j].Attrs); err != nil {
				return fmt.Errorf("cudaotlp: span %q event %q: %w", s.Name, s.Events[j].Name, err)
			}
		}
		id := strings.ToLower(strings.TrimSpace(s.SpanID))
		if id != "" {
			if _, exists := idxBySpanID[id]; !exists {
				idxBySpanID[id] = i
			}
		}
	}

	parentIdx := make([]int, len(spans))
	for i := range spans {
		parentIdx[i] = -1
		pid := strings.ToLower(strings.TrimSpace(spans[i].ParentID))
		if pid != "" {
			if p, ok := idxBySpanID[pid]; ok && p != i {
				parentIdx[i] = p
			}
		}
	}

	isAncestor := func(ancIdx, descIdx int) bool {
		if ancIdx < 0 || descIdx < 0 || ancIdx == descIdx {
			return false
		}
		cur := parentIdx[descIdx]
		for steps := 0; cur >= 0 && steps < len(spans); steps++ {
			if cur == ancIdx {
				return true
			}
			cur = parentIdx[cur]
		}
		return false
	}

	isStage := make([]bool, len(spans))
	for i := range spans {
		kind := strings.ToLower(strings.TrimSpace(attrString(spans[i].Attrs, "span_kind")))
		if kind == SpanKindIKETStage || kind == "iket_substage" {
			isStage[i] = true
			continue
		}
		if _, hasDepth := attrInt(spans[i].Attrs, "iket_depth"); hasDepth {
			isStage[i] = true
		}
	}
	for changed := true; changed; {
		changed = false
		for i := range spans {
			if !isStage[i] && parentIdx[i] >= 0 && isStage[parentIdx[i]] {
				isStage[i] = true
				changed = true
			}
		}
	}

	stageStackDepth := make([]int, len(spans))
	for i := range spans {
		if !isStage[i] {
			continue
		}
		if d, ok := attrInt(spans[i].Attrs, "iket_depth"); ok && d >= 0 {
			stageStackDepth[i] = d + 1
			continue
		}
		depth := 1
		cur := parentIdx[i]
		for steps := 0; cur >= 0 && isStage[cur] && steps < 16; steps++ {
			depth++
			cur = parentIdx[cur]
		}
		stageStackDepth[i] = depth
	}

	flowsBySpan := resolvePerfettoFlows(spans, idxBySpanID)

	buildTrackSlice := func(i int, stackDepth int) perfettoTrackSlice {
		s := &spans[i]
		cat := attrString(s.Attrs, "span_kind")
		if cat == "" {
			cat = "cudaotlp"
		}
		name := s.Name
		if name == "" {
			name = cat
		}
		annots := encodePerfettoDebugAnnotations(nil, s.Attrs)

		var instants []perfettoTrackInstant
		for evIdx := range s.Events {
			ev := &s.Events[evIdx]
			if isOut, isIn := isFlowEventName(ev.Name); isOut || isIn {
				continue
			}
			ts := ev.Time
			if ts < s.Start {
				ts = s.Start
			} else if ts > s.End {
				ts = s.End
			}
			evName := ev.Name
			if evName == "" {
				evName = "event"
			}
			instants = append(instants, perfettoTrackInstant{
				timestamp:   ts,
				order:       evIdx,
				name:        evName,
				category:    cat,
				annotations: encodePerfettoDebugAnnotations(nil, ev.Attrs),
			})
		}
		slices.SortFunc(instants, func(a, b perfettoTrackInstant) int {
			if a.timestamp != b.timestamp {
				return cmp.Compare(a.timestamp, b.timestamp)
			}
			return cmp.Compare(a.order, b.order)
		})

		return perfettoTrackSlice{
			spanIdx:      i,
			spanID:       strings.ToLower(strings.TrimSpace(s.SpanID)),
			parentSpanID: strings.ToLower(strings.TrimSpace(s.ParentID)),
			start:        s.Start,
			end:          s.End,
			stackDepth:   stackDepth,
			order:        i,
			name:         name,
			category:     cat,
			annotations:  annots,
			flowIDs:      flowsBySpan[i],
			instants:     instants,
		}
	}

	var tracks []*perfettoTrack
	nextUUID := uint64(1)
	allocTrack := func(parentUUID uint64, name string) *perfettoTrack {
		t := &perfettoTrack{
			uuid:       nextUUID,
			parentUUID: parentUUID,
			name:       name,
		}
		nextUUID++
		tracks = append(tracks, t)
		return t
	}

	// Allocate TrackDescriptors for all non-IKET-stage spans in parent-before-child order.
	structuralTrackBySpan := make(map[int]*perfettoTrack, len(spans))
	var ensureStructuralTrack func(i int) *perfettoTrack
	ensureStructuralTrack = func(i int) *perfettoTrack {
		if t, ok := structuralTrackBySpan[i]; ok {
			return t
		}
		var parentUUID uint64
		p := parentIdx[i]
		for steps := 0; p >= 0 && isStage[p] && steps < len(spans); steps++ {
			p = parentIdx[p]
		}
		if p >= 0 {
			parentUUID = ensureStructuralTrack(p).uuid
		}
		name := spans[i].Name
		if name == "" {
			name = attrString(spans[i].Attrs, "span_kind")
		}
		if name == "" {
			name = fmt.Sprintf("span_%d", i)
		}
		t := allocTrack(parentUUID, name)
		structuralTrackBySpan[i] = t
		return t
	}

	for i := range spans {
		if isStage[i] {
			continue
		}
		t := ensureStructuralTrack(i)
		sl := buildTrackSlice(i, 0)
		if canStackSlicesOnTrack(t.slices, []perfettoTrackSlice{sl}, isAncestor) {
			t.slices = append(t.slices, sl)
		} else {
			overflow := allocTrack(t.parentUUID, t.name)
			overflow.slices = append(overflow.slices, sl)
			structuralTrackBySpan[i] = overflow
		}
	}

	// Group IKET stage and sub-stage spans by their enclosing non-stage ancestor (kernel) and warp coordinates.
	type warpCoord struct {
		smID    int
		blockID int
		warpID  int
	}
	compareWarpCoord := func(a, b warpCoord) int {
		if a.smID != b.smID {
			return cmp.Compare(a.smID, b.smID)
		}
		if a.blockID != b.blockID {
			return cmp.Compare(a.blockID, b.blockID)
		}
		return cmp.Compare(a.warpID, b.warpID)
	}

	resolveWarpCoord := func(i int) warpCoord {
		cur := i
		var smID, blockID, warpID int
		var hasSM, hasBlock, hasWarp bool
		for steps := 0; cur >= 0 && isStage[cur] && steps < 16; steps++ {
			attrs := spans[cur].Attrs
			if !hasSM {
				if v, ok := attrInt(attrs, "sm_id"); ok {
					smID, hasSM = v, true
				}
			}
			if !hasBlock {
				if v, ok := attrInt(attrs, "block_id"); ok {
					blockID, hasBlock = v, true
				} else if v, ok := attrInt(attrs, "cta_id"); ok {
					blockID, hasBlock = v, true
				}
			}
			if !hasWarp {
				if v, ok := attrInt(attrs, "warp_id"); ok {
					warpID, hasWarp = v, true
				}
			}
			if hasSM && hasBlock && hasWarp {
				break
			}
			cur = parentIdx[cur]
		}
		return warpCoord{smID: smID, blockID: blockID, warpID: warpID}
	}

	enclosingKernelIdx := func(i int) int {
		cur := parentIdx[i]
		for steps := 0; cur >= 0 && steps < len(spans); steps++ {
			if !isStage[cur] {
				return cur
			}
			cur = parentIdx[cur]
		}
		return -1
	}

	type warpGroup struct {
		coord        warpCoord
		hasStraggler bool
		slices       []perfettoTrackSlice
	}
	type kernelStageGroups struct {
		kernelIdx int
		byWarp    map[warpCoord]*warpGroup
		coords    []warpCoord
	}

	var kernelOrder []int
	kernelGroups := make(map[int]*kernelStageGroups)
	for i := range spans {
		if !isStage[i] {
			continue
		}
		kIdx := enclosingKernelIdx(i)
		kg, ok := kernelGroups[kIdx]
		if !ok {
			kg = &kernelStageGroups{
				kernelIdx: kIdx,
				byWarp:    make(map[warpCoord]*warpGroup),
			}
			kernelGroups[kIdx] = kg
			kernelOrder = append(kernelOrder, kIdx)
		}
		wc := resolveWarpCoord(i)
		wg, ok := kg.byWarp[wc]
		if !ok {
			wg = &warpGroup{coord: wc}
			kg.byWarp[wc] = wg
			kg.coords = append(kg.coords, wc)
		}
		if attrBool(spans[i].Attrs, "is_straggler_warp") {
			wg.hasStraggler = true
		}
		wg.slices = append(wg.slices, buildTrackSlice(i, stageStackDepth[i]))
	}

	placeSlicesOnTrackOrOverflow := func(target *perfettoTrack, candidates []perfettoTrackSlice) {
		if canStackSlicesOnTrack(target.slices, candidates, isAncestor) {
			target.slices = append(target.slices, candidates...)
			return
		}
		for _, sl := range candidates {
			if canStackSlicesOnTrack(target.slices, []perfettoTrackSlice{sl}, isAncestor) {
				target.slices = append(target.slices, sl)
				continue
			}
			placed := false
			for _, tr := range tracks {
				if tr.parentUUID == target.uuid && tr.name == sl.name {
					if canStackSlicesOnTrack(tr.slices, []perfettoTrackSlice{sl}, isAncestor) {
						tr.slices = append(tr.slices, sl)
						placed = true
						break
					}
				}
			}
			if !placed {
				sub := allocTrack(target.uuid, sl.name)
				sub.slices = append(sub.slices, sl)
			}
		}
	}

	for _, kIdx := range kernelOrder {
		kg := kernelGroups[kIdx]
		slices.SortFunc(kg.coords, compareWarpCoord)

		var kTrack *perfettoTrack
		if kIdx >= 0 {
			kTrack = ensureStructuralTrack(kIdx)
		} else {
			kTrack = allocTrack(0, "iket_stages")
		}

		stackedCoordIdx := -1
		if len(kg.coords) == 1 {
			wg := kg.byWarp[kg.coords[0]]
			if canStackSlicesOnTrack(kTrack.slices, wg.slices, isAncestor) {
				kTrack.slices = append(kTrack.slices, wg.slices...)
				stackedCoordIdx = 0
			}
		} else if len(kg.coords) > 1 {
			// Prefer stacking a non-straggler warp directly on the parent kernel track
			// so straggler warps remain visible on dedicated [straggler] warp sub-tracks.
			for pass := range 2 {
				for idx, wc := range kg.coords {
					wg := kg.byWarp[wc]
					if pass == 0 && wg.hasStraggler {
						continue
					}
					if canStackSlicesOnTrack(kTrack.slices, wg.slices, isAncestor) {
						kTrack.slices = append(kTrack.slices, wg.slices...)
						stackedCoordIdx = idx
						break
					}
				}
				if stackedCoordIdx >= 0 {
					break
				}
			}
		}

		smTracks := make(map[int]*perfettoTrack)
		for idx, wc := range kg.coords {
			if idx == stackedCoordIdx {
				continue
			}
			wg := kg.byWarp[wc]
			smTrack, ok := smTracks[wc.smID]
			if !ok {
				smTrack = allocTrack(kTrack.uuid, fmt.Sprintf("sm%d", wc.smID))
				smTracks[wc.smID] = smTrack
			}
			warpTrackName := fmt.Sprintf("cta %d warp %d", wc.blockID, wc.warpID)
			if wg.hasStraggler {
				warpTrackName += " [straggler]"
			}
			warpTrack := allocTrack(smTrack.uuid, warpTrackName)
			placeSlicesOnTrackOrOverflow(warpTrack, wg.slices)
		}
	}

	var out []byte
	for i, tr := range tracks {
		out = encodePerfettoTrackDescriptor(out, tr.uuid, tr.parentUUID, tr.name, i == 0)
	}
	for _, tr := range tracks {
		out = emitPerfettoTrackEvents(out, tr.uuid, tr.slices, isAncestor)
	}

	n, err := w.Write(out)
	if err != nil {
		return err
	}
	if n != len(out) {
		return io.ErrShortWrite
	}
	return nil
}
