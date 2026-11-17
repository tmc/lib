package ikettrace

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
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

	pbPacketFieldTimestamp        = 8
	pbPacketFieldTrustedSeqID     = 10
	pbPacketFieldTrackEvent       = 11
	pbPacketFieldTrackDescriptor  = 60
	pbDefaultTrustedPacketSeqUUID = 1

	pbTrackDescFieldUUID       = 1
	pbTrackDescFieldName       = 2
	pbTrackDescFieldParentUUID = 5
	pbTrackDescFieldStaticName = 10

	pbTrackEventFieldDebugAnnotations = 4
	pbTrackEventFieldType             = 9
	pbTrackEventFieldTrackUUID        = 11
	pbTrackEventFieldCategories       = 22
	pbTrackEventFieldName             = 23

	pbTrackEventTypeSliceBegin = 1
	pbTrackEventTypeSliceEnd   = 2
	pbTrackEventTypeInstant    = 3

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

func encodeTrackDescriptorPacket(dst []byte, uuid, parentUUID uint64, name string) []byte {
	var td []byte
	td = pbAppendVarintField(td, pbTrackDescFieldUUID, uuid)
	td = pbAppendStringField(td, pbTrackDescFieldName, name)
	if parentUUID != 0 {
		td = pbAppendVarintField(td, pbTrackDescFieldParentUUID, parentUUID)
	}
	var pkt []byte
	pkt = pbAppendBytesField(pkt, pbPacketFieldTrackDescriptor, td)
	return pbAppendBytesField(dst, pbTraceFieldPacket, pkt)
}

func encodePayloadDebugAnnotation(typ PayloadType, val Payload) []byte {
	if typ == PayloadNone || val.IsZero() {
		return nil
	}
	var da []byte
	da = pbAppendStringField(da, pbDebugAnnotFieldName, "payload")
	switch typ {
	case PayloadI8, PayloadI16, PayloadI32, PayloadI64:
		v, err := val.Int()
		if err != nil {
			return nil
		}
		da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(v))
	case PayloadUI8, PayloadUI16, PayloadUI32:
		u, err := val.Uint()
		if err != nil {
			return nil
		}
		da = pbAppendVarintField(da, pbDebugAnnotFieldUintVal, u)
	case PayloadFP4, PayloadFP8, PayloadFP16, PayloadBF16, PayloadFP32, PayloadFP64:
		f, err := val.FloatForType(typ)
		if err != nil {
			return nil
		}
		da = pbAppendFixed64Field(da, pbDebugAnnotFieldDoubleVal, math.Float64bits(f))
	case PayloadPTR:
		if u, err := val.Uint(); err == nil {
			da = pbAppendVarintField(da, pbDebugAnnotFieldPointerVal, u)
		} else {
			da = pbAppendStringField(da, pbDebugAnnotFieldStringVal, val.String())
		}
	default:
		return nil
	}
	return da
}

func encodeIntDebugAnnotation(name string, v int64) []byte {
	var da []byte
	da = pbAppendStringField(da, pbDebugAnnotFieldName, name)
	da = pbAppendVarintField(da, pbDebugAnnotFieldIntVal, uint64(v))
	return da
}

type perfettoEvent struct {
	timestamp  uint64
	otherTs    uint64
	seq        int
	subSeq     int
	evType     uint64
	trackUUID  uint64
	name       string
	annotation []byte
}

func compareTrackEvents(a, b perfettoEvent) int {
	if a.timestamp != b.timestamp {
		return cmp.Compare(a.timestamp, b.timestamp)
	}
	if a.seq == b.seq {
		if a.evType != b.evType {
			// Within the same range: SLICE_BEGIN (1) < INSTANT (3) < SLICE_END (2).
			rank := func(t uint64) int {
				switch t {
				case pbTrackEventTypeSliceBegin:
					return 0
				case pbTrackEventTypeInstant:
					return 1
				case pbTrackEventTypeSliceEnd:
					return 2
				default:
					return 3
				}
			}
			return cmp.Compare(rank(a.evType), rank(b.evType))
		}
		return cmp.Compare(a.subSeq, b.subSeq)
	}
	if a.evType == pbTrackEventTypeSliceEnd && b.evType == pbTrackEventTypeSliceBegin {
		// If 'a' is a zero-length inner range pushed after 'b', 'b' begins first.
		if a.otherTs == a.timestamp && b.seq < a.seq {
			return 1
		}
		// Otherwise an earlier range ending at t closes before a new range starts at t.
		return -1
	}
	if a.evType == pbTrackEventTypeSliceBegin && b.evType == pbTrackEventTypeSliceEnd {
		if b.otherTs == b.timestamp && a.seq < b.seq {
			return -1
		}
		return 1
	}
	if a.evType == pbTrackEventTypeSliceBegin && b.evType == pbTrackEventTypeSliceBegin {
		// Outer range (larger EndTs, then earlier seq) opens first.
		if a.otherTs != b.otherTs {
			return cmp.Compare(b.otherTs, a.otherTs)
		}
		return cmp.Compare(a.seq, b.seq)
	}
	if a.evType == pbTrackEventTypeSliceEnd && b.evType == pbTrackEventTypeSliceEnd {
		// Inner range (larger StartTs, then later seq) closes first.
		if a.otherTs != b.otherTs {
			return cmp.Compare(b.otherTs, a.otherTs)
		}
		return cmp.Compare(b.seq, a.seq)
	}
	if a.evType != b.evType {
		return cmp.Compare(a.evType, b.evType)
	}
	return cmp.Compare(a.seq, b.seq)
}

func encodeTrackEventPacket(dst []byte, ev perfettoEvent) []byte {
	var te []byte
	te = pbAppendVarintField(te, pbTrackEventFieldType, ev.evType)
	te = pbAppendVarintField(te, pbTrackEventFieldTrackUUID, ev.trackUUID)
	if ev.name != "" {
		te = pbAppendStringField(te, pbTrackEventFieldName, ev.name)
	}
	if len(ev.annotation) > 0 {
		te = pbAppendBytesField(te, pbTrackEventFieldDebugAnnotations, ev.annotation)
	}
	var pkt []byte
	pkt = pbAppendVarintField(pkt, pbPacketFieldTimestamp, ev.timestamp)
	pkt = pbAppendVarintField(pkt, pbPacketFieldTrustedSeqID, pbDefaultTrustedPacketSeqUUID)
	pkt = pbAppendBytesField(pkt, pbPacketFieldTrackEvent, te)
	return pbAppendBytesField(dst, pbTraceFieldPacket, pkt)
}

// WritePerfetto validates it and encodes it to w as a Perfetto .pftrace
// protobuf stream using CUTLASS's track hierarchy:
//
//	launch -> sm<smId> -> CTA (x,y,z) -> warp N -> WarpLifeTime | StackedRanges | <rangeName> | Marker
func (it *Trace) WritePerfetto(w io.Writer) error {
	if w == nil {
		return errors.New("iket: nil writer")
	}
	if err := it.Validate(); err != nil {
		return err
	}

	type namedLaunch struct {
		trackName string
		launch    Launch
	}
	var launches []namedLaunch
	for i, l := range it.Launches {
		launches = append(launches, namedLaunch{
			trackName: fmt.Sprintf("launch %d: %s (gridId=%d)", i, l.KernelName, l.GridID),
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
					trackName: fmt.Sprintf("graph %s launch %d: %s (gridId=%d)", k, i, l.KernelName, l.GridID),
					launch:    l,
				})
			}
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
		return warpCoord{
			smID:   loc.SMID,
			ctaID:  loc.CTAID,
			warpID: loc.WarpID,
		}
	}

	type warpBucket struct {
		lifetimes   []WarpLifetime
		stacked     []Range
		namedRanges map[string][]Range
		markers     []Marker
	}

	var out []byte
	nextUUID := uint64(1)
	allocUUID := func() uint64 {
		id := nextUUID
		nextUUID++
		return id
	}

	for _, nl := range launches {
		l := nl.launch
		launchUUID := allocUUID()
		out = encodeTrackDescriptorPacket(out, launchUUID, 0, nl.trackName)

		buckets := make(map[warpCoord]*warpBucket)
		var coords []warpCoord
		getBucket := func(c warpCoord) *warpBucket {
			b, ok := buckets[c]
			if !ok {
				b = &warpBucket{
					namedRanges: make(map[string][]Range),
				}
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
				if r.RangeType == RangePushPop {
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

		emitRangeTrackEvents := func(trackUUID uint64, ranges []Range) {
			var evs []perfettoEvent
			for idx, r := range ranges {
				rName := it.StringTable[r.RangeNameIdx]
				pType, pVal := r.EffectivePayload()
				evs = append(evs, perfettoEvent{
					timestamp:  r.StartTs,
					otherTs:    r.EndTs,
					seq:        idx,
					evType:     pbTrackEventTypeSliceBegin,
					trackUUID:  trackUUID,
					name:       rName,
					annotation: encodePayloadDebugAnnotation(pType, pVal),
				})
				for ieIdx, ie := range r.InternalEvents {
					evs = append(evs, perfettoEvent{
						timestamp:  ie.Timestamp,
						otherTs:    ie.Timestamp,
						seq:        idx,
						subSeq:     ieIdx + 1,
						evType:     pbTrackEventTypeInstant,
						trackUUID:  trackUUID,
						name:       "internal_event",
						annotation: encodeIntDebugAnnotation("eventId", int64(ie.EventID)),
					})
				}
				evs = append(evs, perfettoEvent{
					timestamp: r.EndTs,
					otherTs:   r.StartTs,
					seq:       idx,
					evType:    pbTrackEventTypeSliceEnd,
					trackUUID: trackUUID,
				})
			}
			slices.SortFunc(evs, compareTrackEvents)
			for _, ev := range evs {
				out = encodeTrackEventPacket(out, ev)
			}
		}

		for _, c := range coords {
			sk := smKey{smID: c.smID}
			smUUID, ok := smUUIDs[sk]
			if !ok {
				smUUID = allocUUID()
				smUUIDs[sk] = smUUID
				out = encodeTrackDescriptorPacket(out, smUUID, launchUUID, fmt.Sprintf("sm%d", c.smID))
			}

			ck := ctaKey{smID: c.smID, ctaID: c.ctaID}
			ctaUUID, ok := ctaUUIDs[ck]
			if !ok {
				ctaUUID = allocUUID()
				ctaUUIDs[ck] = ctaUUID
				out = encodeTrackDescriptorPacket(out, ctaUUID, smUUID, fmt.Sprintf("CTA (%d,%d,%d)", c.ctaID[0], c.ctaID[1], c.ctaID[2]))
			}

			warpUUID := allocUUID()
			out = encodeTrackDescriptorPacket(out, warpUUID, ctaUUID, fmt.Sprintf("warp %d", c.warpID))

			b := buckets[c]

			if len(b.lifetimes) > 0 {
				wlUUID := allocUUID()
				out = encodeTrackDescriptorPacket(out, wlUUID, warpUUID, "WarpLifeTime")
				var evs []perfettoEvent
				for idx, wl := range b.lifetimes {
					evs = append(evs,
						perfettoEvent{
							timestamp: wl.StartTs,
							otherTs:   wl.EndTs,
							seq:       idx,
							evType:    pbTrackEventTypeSliceBegin,
							trackUUID: wlUUID,
							name:      "warp_lifetime",
						},
						perfettoEvent{
							timestamp: wl.EndTs,
							otherTs:   wl.StartTs,
							seq:       idx,
							evType:    pbTrackEventTypeSliceEnd,
							trackUUID: wlUUID,
						},
					)
				}
				slices.SortFunc(evs, compareTrackEvents)
				for _, ev := range evs {
					out = encodeTrackEventPacket(out, ev)
				}
			}

			if len(b.stacked) > 0 {
				srUUID := allocUUID()
				out = encodeTrackDescriptorPacket(out, srUUID, warpUUID, "StackedRanges")
				emitRangeTrackEvents(srUUID, b.stacked)
			}

			if len(b.namedRanges) > 0 {
				rNames := make([]string, 0, len(b.namedRanges))
				for name := range b.namedRanges {
					rNames = append(rNames, name)
				}
				slices.Sort(rNames)
				for _, rName := range rNames {
					rUUID := allocUUID()
					out = encodeTrackDescriptorPacket(out, rUUID, warpUUID, rName)
					emitRangeTrackEvents(rUUID, b.namedRanges[rName])
				}
			}

			if len(b.markers) > 0 {
				mUUID := allocUUID()
				out = encodeTrackDescriptorPacket(out, mUUID, warpUUID, "Marker")
				var evs []perfettoEvent
				for idx, m := range b.markers {
					evs = append(evs, perfettoEvent{
						timestamp:  m.Timestamp,
						otherTs:    m.Timestamp,
						seq:        idx,
						evType:     pbTrackEventTypeInstant,
						trackUUID:  mUUID,
						name:       it.StringTable[m.MarkerNameIdx],
						annotation: encodePayloadDebugAnnotation(m.PayloadType, m.PayloadVal),
					})
				}
				slices.SortFunc(evs, compareTrackEvents)
				for _, ev := range evs {
					out = encodeTrackEventPacket(out, ev)
				}
			}
		}
	}

	_, err := w.Write(out)
	return err
}

func pbSkipField(buf []byte, wireType uint32) ([]byte, error) {
	switch wireType {
	case pbWireVarint:
		_, n := binary.Uvarint(buf)
		if n <= 0 {
			return nil, errors.New("iket: truncated protobuf varint")
		}
		return buf[n:], nil
	case pbWireFixed64:
		if len(buf) < 8 {
			return nil, errors.New("iket: truncated protobuf fixed64")
		}
		return buf[8:], nil
	case pbWireBytes:
		length, n := binary.Uvarint(buf)
		if n <= 0 || uint64(len(buf)-n) < length {
			return nil, errors.New("iket: truncated protobuf length-delimited field")
		}
		return buf[n+int(length):], nil
	case pbWireFixed32:
		if len(buf) < 4 {
			return nil, errors.New("iket: truncated protobuf fixed32")
		}
		return buf[4:], nil
	default:
		return nil, fmt.Errorf("iket: unsupported protobuf wire type %d", wireType)
	}
}

func decodeDebugAnnotation(buf []byte) (string, error) {
	var name string
	var valStr string
	for len(buf) > 0 {
		tag, n := binary.Uvarint(buf)
		if n <= 0 {
			return "", errors.New("iket: invalid DebugAnnotation tag")
		}
		buf = buf[n:]
		fieldNum := uint32(tag >> 3)
		wireType := uint32(tag & 7)
		switch {
		case fieldNum == pbDebugAnnotFieldName && wireType == pbWireBytes:
			length, m := binary.Uvarint(buf)
			if m <= 0 || uint64(len(buf)-m) < length {
				return "", errors.New("iket: truncated DebugAnnotation.name")
			}
			name = string(buf[m : m+int(length)])
			buf = buf[m+int(length):]
		case fieldNum == pbDebugAnnotFieldIntVal && wireType == pbWireVarint:
			v, m := binary.Uvarint(buf)
			if m <= 0 {
				return "", errors.New("iket: truncated DebugAnnotation.int_value")
			}
			valStr = strconv.FormatInt(int64(v), 10)
			buf = buf[m:]
		case fieldNum == pbDebugAnnotFieldUintVal && wireType == pbWireVarint:
			u, m := binary.Uvarint(buf)
			if m <= 0 {
				return "", errors.New("iket: truncated DebugAnnotation.uint_value")
			}
			valStr = strconv.FormatUint(u, 10)
			buf = buf[m:]
		case fieldNum == pbDebugAnnotFieldDoubleVal && wireType == pbWireFixed64:
			if len(buf) < 8 {
				return "", errors.New("iket: truncated DebugAnnotation.double_value")
			}
			bits := binary.LittleEndian.Uint64(buf[:8])
			valStr = strconv.FormatFloat(math.Float64frombits(bits), 'g', -1, 64)
			buf = buf[8:]
		case fieldNum == pbDebugAnnotFieldPointerVal && wireType == pbWireVarint:
			u, m := binary.Uvarint(buf)
			if m <= 0 {
				return "", errors.New("iket: truncated DebugAnnotation.pointer_value")
			}
			valStr = fmt.Sprintf("0x%x", u)
			buf = buf[m:]
		case fieldNum == pbDebugAnnotFieldStringVal && wireType == pbWireBytes:
			length, m := binary.Uvarint(buf)
			if m <= 0 || uint64(len(buf)-m) < length {
				return "", errors.New("iket: truncated DebugAnnotation.string_value")
			}
			valStr = string(buf[m : m+int(length)])
			buf = buf[m+int(length):]
		default:
			var err error
			buf, err = pbSkipField(buf, wireType)
			if err != nil {
				return "", err
			}
		}
	}
	if name == "" && valStr == "" {
		return "", nil
	}
	if name == "" {
		return valStr, nil
	}
	return name + "=" + valStr, nil
}

// SummarizePerfettoTrace parses a Perfetto .pftrace protobuf stream from r,
// reconstructs the slash-separated TrackDescriptor hierarchy, counts
// SLICE_BEGIN, SLICE_END, INSTANT, and DebugAnnotation entries per track path,
// and returns a deterministic lexicographically sorted text summary.
func SummarizePerfettoTrace(r io.Reader) (string, error) {
	if r == nil {
		return "", errors.New("iket: nil reader")
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return "", fmt.Errorf("iket: read perfetto trace: %w", err)
	}
	if len(data) == 0 {
		return "", errors.New("iket: empty perfetto trace")
	}

	type trackDesc struct {
		uuid       uint64
		parentUUID uint64
		name       string
	}
	type trackStats struct {
		sliceBegin  int
		sliceEnd    int
		instant     int
		annotations int
		annotVals   []string
	}

	descs := make(map[uint64]trackDesc)
	stats := make(map[uint64]*trackStats)
	getStats := func(uuid uint64) *trackStats {
		st, ok := stats[uuid]
		if !ok {
			st = &trackStats{}
			stats[uuid] = st
		}
		return st
	}

	packets := 0
	buf := data
	for len(buf) > 0 {
		tag, n := binary.Uvarint(buf)
		if n <= 0 {
			return "", errors.New("iket: invalid Trace protobuf tag")
		}
		buf = buf[n:]
		fieldNum := uint32(tag >> 3)
		wireType := uint32(tag & 7)
		if fieldNum != pbTraceFieldPacket || wireType != pbWireBytes {
			buf, err = pbSkipField(buf, wireType)
			if err != nil {
				return "", err
			}
			continue
		}
		pktLen, m := binary.Uvarint(buf)
		if m <= 0 || uint64(len(buf)-m) < pktLen {
			return "", errors.New("iket: truncated TracePacket")
		}
		pkt := buf[m : m+int(pktLen)]
		buf = buf[m+int(pktLen):]
		packets++

		for len(pkt) > 0 {
			ptag, pn := binary.Uvarint(pkt)
			if pn <= 0 {
				return "", errors.New("iket: invalid TracePacket tag")
			}
			pkt = pkt[pn:]
			pField := uint32(ptag >> 3)
			pWire := uint32(ptag & 7)
			switch {
			case pField == pbPacketFieldTrackDescriptor && pWire == pbWireBytes:
				tdLen, tm := binary.Uvarint(pkt)
				if tm <= 0 || uint64(len(pkt)-tm) < tdLen {
					return "", errors.New("iket: truncated TrackDescriptor")
				}
				tdBuf := pkt[tm : tm+int(tdLen)]
				pkt = pkt[tm+int(tdLen):]
				var td trackDesc
				for len(tdBuf) > 0 {
					ttag, tn := binary.Uvarint(tdBuf)
					if tn <= 0 {
						return "", errors.New("iket: invalid TrackDescriptor tag")
					}
					tdBuf = tdBuf[tn:]
					tField := uint32(ttag >> 3)
					tWire := uint32(ttag & 7)
					switch {
					case tField == pbTrackDescFieldUUID && tWire == pbWireVarint:
						v, vn := binary.Uvarint(tdBuf)
						if vn <= 0 {
							return "", errors.New("iket: truncated TrackDescriptor.uuid")
						}
						td.uuid = v
						tdBuf = tdBuf[vn:]
					case (tField == pbTrackDescFieldName || tField == pbTrackDescFieldStaticName) && tWire == pbWireBytes:
						sLen, sn := binary.Uvarint(tdBuf)
						if sn <= 0 || uint64(len(tdBuf)-sn) < sLen {
							return "", errors.New("iket: truncated TrackDescriptor.name")
						}
						if td.name == "" || tField == pbTrackDescFieldName {
							td.name = string(tdBuf[sn : sn+int(sLen)])
						}
						tdBuf = tdBuf[sn+int(sLen):]
					case tField == pbTrackDescFieldParentUUID && tWire == pbWireVarint:
						v, vn := binary.Uvarint(tdBuf)
						if vn <= 0 {
							return "", errors.New("iket: truncated TrackDescriptor.parent_uuid")
						}
						td.parentUUID = v
						tdBuf = tdBuf[vn:]
					default:
						tdBuf, err = pbSkipField(tdBuf, tWire)
						if err != nil {
							return "", err
						}
					}
				}
				if td.uuid != 0 {
					descs[td.uuid] = td
					getStats(td.uuid)
				}
			case pField == pbPacketFieldTrackEvent && pWire == pbWireBytes:
				teLen, tm := binary.Uvarint(pkt)
				if tm <= 0 || uint64(len(pkt)-tm) < teLen {
					return "", errors.New("iket: truncated TrackEvent")
				}
				teBuf := pkt[tm : tm+int(teLen)]
				pkt = pkt[tm+int(teLen):]
				var evType uint64
				var trackUUID uint64
				var annots int
				var annotVals []string
				for len(teBuf) > 0 {
					etag, en := binary.Uvarint(teBuf)
					if en <= 0 {
						return "", errors.New("iket: invalid TrackEvent tag")
					}
					teBuf = teBuf[en:]
					eField := uint32(etag >> 3)
					eWire := uint32(etag & 7)
					switch {
					case eField == pbTrackEventFieldType && eWire == pbWireVarint:
						v, vn := binary.Uvarint(teBuf)
						if vn <= 0 {
							return "", errors.New("iket: truncated TrackEvent.type")
						}
						evType = v
						teBuf = teBuf[vn:]
					case eField == pbTrackEventFieldTrackUUID && eWire == pbWireVarint:
						v, vn := binary.Uvarint(teBuf)
						if vn <= 0 {
							return "", errors.New("iket: truncated TrackEvent.track_uuid")
						}
						trackUUID = v
						teBuf = teBuf[vn:]
					case eField == pbTrackEventFieldDebugAnnotations && eWire == pbWireBytes:
						daLen, dn := binary.Uvarint(teBuf)
						if dn <= 0 || uint64(len(teBuf)-dn) < daLen {
							return "", errors.New("iket: truncated DebugAnnotation")
						}
						daBuf := teBuf[dn : dn+int(daLen)]
						teBuf = teBuf[dn+int(daLen):]
						annots++
						s, err := decodeDebugAnnotation(daBuf)
						if err != nil {
							return "", err
						}
						if s != "" {
							annotVals = append(annotVals, s)
						}
					default:
						teBuf, err = pbSkipField(teBuf, eWire)
						if err != nil {
							return "", err
						}
					}
				}
				st := getStats(trackUUID)
				switch evType {
				case pbTrackEventTypeSliceBegin:
					st.sliceBegin++
				case pbTrackEventTypeSliceEnd:
					st.sliceEnd++
				case pbTrackEventTypeInstant:
					st.instant++
				}
				st.annotations += annots
				st.annotVals = append(st.annotVals, annotVals...)
			default:
				pkt, err = pbSkipField(pkt, pWire)
				if err != nil {
					return "", err
				}
			}
		}
	}

	if packets == 0 {
		return "", errors.New("iket: no TracePacket entries in perfetto trace")
	}

	buildPath := func(uuid uint64) string {
		var parts []string
		visited := make(map[uint64]bool)
		cur := uuid
		for cur != 0 && !visited[cur] {
			visited[cur] = true
			td, ok := descs[cur]
			if !ok {
				parts = append(parts, fmt.Sprintf("uuid:%d", cur))
				break
			}
			name := td.name
			if name == "" {
				name = fmt.Sprintf("uuid:%d", cur)
			}
			parts = append(parts, name)
			cur = td.parentUUID
		}
		slices.Reverse(parts)
		return strings.Join(parts, "/")
	}

	type lineItem struct {
		path string
		line string
	}
	items := make([]lineItem, 0, len(descs))
	for uuid := range descs {
		path := buildPath(uuid)
		st := getStats(uuid)
		line := fmt.Sprintf("%s\tslice_begin=%d slice_end=%d instant=%d annotations=%d",
			path, st.sliceBegin, st.sliceEnd, st.instant, st.annotations)
		if len(st.annotVals) > 0 {
			line += " [" + strings.Join(st.annotVals, ", ") + "]"
		}
		items = append(items, lineItem{path: path, line: line})
	}
	slices.SortFunc(items, func(a, b lineItem) int {
		if a.path != b.path {
			return cmp.Compare(a.path, b.path)
		}
		return cmp.Compare(a.line, b.line)
	})

	var sb strings.Builder
	for _, it := range items {
		sb.WriteString(it.line)
		sb.WriteByte('\n')
	}
	return sb.String(), nil
}
