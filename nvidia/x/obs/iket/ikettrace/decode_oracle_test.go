package ikettrace

import (

	// This file holds a frozen copy of Decode and its payload helpers as of
	// 5e50a675a, before Decode was rewritten on top of rawBuffer.walk. It is
	// the oracle for TestDecodeMatchesOriginal. Do not edit it to follow
	// changes in device.go: a difference between the two is what the test
	// exists to find.

	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
)

// originalDecode is Decode at 5e50a675a.
func originalDecode(b []byte, info LaunchInfo) (*Trace, error) {
	if len(b) < iketBufferHeaderSize {
		return nil, fmt.Errorf("iket: buffer of %d bytes is shorter than its %d-byte header", len(b), iketBufferHeaderSize)
	}
	le := binary.LittleEndian
	if m := le.Uint32(b[0:]); m != Magic {
		return nil, fmt.Errorf("iket: bad magic %#x, want %#x", m, uint32(Magic))
	}
	if v := le.Uint32(b[4:]); v != Version {
		return nil, fmt.Errorf("iket: unsupported version %d", v)
	}
	flags := le.Uint32(b[60:])
	if flags&^ValidFlagsMask != 0 {
		return nil, fmt.Errorf("iket: unknown header flags %#x (valid mask %#x)", flags, ValidFlagsMask)
	}
	numSegments := int(le.Uint32(b[8:]))
	maxEvents := int(le.Uint32(b[12:]))
	hdrGrid := [3]int{int(le.Uint32(b[16:])), int(le.Uint32(b[20:])), int(le.Uint32(b[24:]))}
	hdrWPB := int(le.Uint32(b[28:]))

	cfg := Config{
		Warps:            numSegments,
		MaxEventsPerWarp: maxEvents,
	}
	wantSize, err := cfg.Size()
	if err != nil {
		return nil, err
	}
	if len(b) != wantSize {
		return nil, fmt.Errorf("iket: buffer is %d bytes, want %d for %d segments of %d events", len(b), wantSize, numSegments, maxEvents)
	}

	if info.KernelName == "" {
		return nil, errors.New("iket: empty kernel name in LaunchInfo")
	}
	grid := info.Grid
	if grid == ([3]int{}) && hdrGrid[0] > 0 && hdrGrid[1] > 0 && hdrGrid[2] > 0 {
		grid = hdrGrid
	}
	if grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 {
		return nil, fmt.Errorf("iket: invalid grid dimensions %v", grid)
	}
	block := info.Block
	if block == ([3]int{}) && hdrWPB > 0 {
		block = [3]int{hdrWPB * 32, 1, 1}
	}
	if block[0] <= 0 || block[1] <= 0 || block[2] <= 0 {
		return nil, fmt.Errorf("iket: invalid block dimensions %v", block)
	}

	var stringTable []string
	stringIdx := make(map[string]int)
	internString := func(s string) (int, error) {
		if idx, ok := stringIdx[s]; ok {
			return idx, nil
		}
		if err := validateName("event", s); err != nil {
			return 0, err
		}
		idx := len(stringTable)
		stringTable = append(stringTable, s)
		stringIdx[s] = idx
		return idx, nil
	}
	resolveName := func(eventID uint16) (int, error) {
		name := info.Names[eventID]
		if name == "" {
			name = "id_" + strconv.Itoa(int(eventID))
		}
		return internString(name)
	}

	var locTable []Location
	locIdxMap := make(map[Location]int)
	internLoc := func(loc Location) int {
		if idx, ok := locIdxMap[loc]; ok {
			return idx
		}
		idx := len(locTable)
		locTable = append(locTable, loc)
		locIdxMap[loc] = idx
		return idx
	}

	launch := Launch{
		ContextID:     info.ContextID,
		GridID:        info.GridID,
		KernelName:    info.KernelName,
		GridDimX:      grid[0],
		GridDimY:      grid[1],
		GridDimZ:      grid[2],
		BlockDimX:     block[0],
		BlockDimY:     block[1],
		BlockDimZ:     block[2],
		Ranges:        []Range{},
		Markers:       []Marker{},
		WarpLifetimes: []WarpLifetime{},
	}

	type openRange struct {
		eventID        uint16
		eventIdx       int
		nameIdx        int
		rangeType      RangeType
		startTs        uint64
		payloadType    PayloadType
		payloadVal     Payload
		internalEvents []InternalEvent
		closed         bool
	}

	eventsBaseOff := iketBufferHeaderSize + numSegments*iketWarpSegmentSize
	var totalDropped uint64
	nextRangeID := 0
	seenGridID := false

	for s := range numSegments {
		segOff := iketBufferHeaderSize + s*iketWarpSegmentSize
		seg := b[segOff : segOff+iketWarpSegmentSize]

		usedAttempted := le.Uint32(seg[0:])
		overflow := le.Uint32(seg[4:])
		smIDPlus1 := le.Uint32(seg[8:])
		tpcID := int(le.Uint32(seg[12:]))
		gpcID := int(le.Uint32(seg[16:]))
		ctaX := int(le.Uint32(seg[20:]))
		ctaY := int(le.Uint32(seg[24:]))
		ctaZ := int(le.Uint32(seg[28:]))
		warpID := int(le.Uint32(seg[44:]))
		gridID := int(le.Uint64(seg[48:]))
		warpStartTs := le.Uint64(seg[56:])
		warpEndTs := le.Uint64(seg[64:])

		if usedAttempted == 0 && overflow == 0 && smIDPlus1 == 0 && warpStartTs == 0 && warpEndTs == 0 {
			continue
		}

		smID := 0
		if smIDPlus1 > 0 {
			smID = int(smIDPlus1 - 1)
		}
		if !seenGridID && launch.GridID == 0 && gridID != 0 {
			launch.GridID = gridID
			seenGridID = true
		}

		loc := Location{
			SMID:   smID,
			TPCID:  tpcID,
			GPCID:  gpcID,
			CTAID:  [3]int{ctaX, ctaY, ctaZ},
			WarpID: warpID,
		}
		locIdx := internLoc(loc)

		used := min(int(usedAttempted), maxEvents)
		dropped := uint64(overflow)
		if int(usedAttempted) > used {
			if extra := uint64(int(usedAttempted) - used); extra > dropped {
				dropped = extra
			}
		}
		totalDropped += dropped

		var pushStack []*openRange
		startEndOpen := make(map[uint16][]*openRange)
		var openOrder []*openRange

		currentInnermost := func() *openRange {
			for len(openOrder) > 0 {
				top := openOrder[len(openOrder)-1]
				if !top.closed {
					return top
				}
				openOrder = openOrder[:len(openOrder)-1]
			}
			return nil
		}

		var minEvTs, maxEvTs uint64
		hasEvTs := false

		for i := range maxEvents {
			evOff := eventsBaseOff + (s*maxEvents+i)*iketRawEventSize
			ev := b[evOff : evOff+iketRawEventSize]
			if i >= used {
				if !originalZero(ev) {
					return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) slot %d past used=%d is not zero", s, loc.CTAID, warpID, i, used)
				}
				continue
			}

			ts := le.Uint64(ev[0:])
			eventID := le.Uint16(ev[8:])
			pos := EventPos(ev[10])
			rawPType := PayloadType(ev[11])
			sealed := le.Uint32(ev[12:])
			payloadBits := le.Uint64(ev[16:])

			if (sealed & 0xffffff00) != iketEventSealMask {
				return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d is unsealed (%#x)", s, loc.CTAID, warpID, i, sealed)
			}
			rangeType := RangeType(sealed & 0xff)

			pType, pVal, err := decodeRawPayload(rawPType, payloadBits)
			if err != nil {
				return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: %w", s, loc.CTAID, warpID, i, err)
			}

			if !hasEvTs {
				minEvTs, maxEvTs = ts, ts
				hasEvTs = true
			} else {
				minEvTs = min(minEvTs, ts)
				maxEvTs = max(maxEvTs, ts)
			}

			switch pos {
			case EventPosNone:
				nameIdx, err := resolveName(eventID)
				if err != nil {
					return nil, err
				}
				launch.Markers = append(launch.Markers, Marker{
					MarkerNameIdx: nameIdx,
					Timestamp:     ts,
					Color:         0,
					LocIdx:        locIdx,
					PayloadType:   pType,
					PayloadVal:    pVal,
				})

			case EventPosInternal:
				active := currentInnermost()
				if active == nil {
					return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: internal event %d outside any open range", s, loc.CTAID, warpID, i, eventID)
				}
				active.internalEvents = append(active.internalEvents, InternalEvent{
					Timestamp: ts,
					EventID:   int(eventID),
				})

			case EventPosStart:
				if eventID == EventPop {
					return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: reserved pop event id %d used in range start/push", s, loc.CTAID, warpID, i, eventID)
				}
				nameIdx, err := resolveName(eventID)
				if err != nil {
					return nil, err
				}
				rt := rangeType
				if rt == RangeInvalid {
					rt = RangeStartEnd
				}
				or := &openRange{
					eventID:        eventID,
					eventIdx:       i,
					nameIdx:        nameIdx,
					rangeType:      rt,
					startTs:        ts,
					payloadType:    pType,
					payloadVal:     pVal,
					internalEvents: []InternalEvent{},
				}
				openOrder = append(openOrder, or)
				if rt == RangePushPop {
					pushStack = append(pushStack, or)
				} else {
					startEndOpen[eventID] = append(startEndOpen[eventID], or)
				}

			case EventPosEnd:
				var cycles uint64
				if rawPType == PayloadCycles {
					cycles = payloadBits
				}
				if eventID == EventPop || rangeType == RangePushPop {
					if len(pushStack) == 0 {
						return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unbalanced range_pop with empty stack", s, loc.CTAID, warpID, i)
					}
					or := pushStack[len(pushStack)-1]
					pushStack = pushStack[:len(pushStack)-1]
					or.closed = true
					if ts < or.startTs {
						return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_pop timestamp %d < push timestamp %d", s, loc.CTAID, warpID, i, ts, or.startTs)
					}
					launch.Ranges = append(launch.Ranges, Range{
						RangeID:        nextRangeID,
						RangeNameIdx:   or.nameIdx,
						RangeColor:     0,
						RangeScope:     ScopeIntraWarp,
						RangeType:      RangePushPop,
						StartTs:        or.startTs,
						EndTs:          ts,
						Cycles:         cycles,
						InternalEvents: or.internalEvents,
						WarpLocIdxs:    []int{locIdx},
						PayloadType:    or.payloadType,
						PayloadVal:     or.payloadVal,
					})
					nextRangeID++
				} else {
					q := startEndOpen[eventID]
					if len(q) == 0 {
						return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unmatched range_end for event id %d", s, loc.CTAID, warpID, i, eventID)
					}
					or := q[0]
					if len(q) == 1 {
						delete(startEndOpen, eventID)
					} else {
						startEndOpen[eventID] = q[1:]
					}
					or.closed = true
					if rawPType != PayloadCycles && or.payloadType != pType {
						return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_end for event id %d has payloadType %d, want %d from range_start",
							s, loc.CTAID, warpID, i, eventID, pType, or.payloadType)
					}
					if ts < or.startTs {
						return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_end timestamp %d < start timestamp %d", s, loc.CTAID, warpID, i, ts, or.startTs)
					}
					launch.Ranges = append(launch.Ranges, Range{
						RangeID:        nextRangeID,
						RangeNameIdx:   or.nameIdx,
						RangeColor:     0,
						RangeScope:     ScopeIntraWarp,
						RangeType:      RangeStartEnd,
						StartTs:        or.startTs,
						EndTs:          ts,
						Cycles:         cycles,
						InternalEvents: or.internalEvents,
						WarpLocIdxs:    []int{locIdx},
						PayloadType:    or.payloadType,
						PayloadVal:     or.payloadVal,
					})
					nextRangeID++
				}

			case EventPosStartEnd:
				nameIdx, err := resolveName(eventID)
				if err != nil {
					return nil, err
				}
				rt := rangeType
				if rt == RangeInvalid {
					rt = RangeStartEnd
				}
				launch.Ranges = append(launch.Ranges, Range{
					RangeID:        nextRangeID,
					RangeNameIdx:   nameIdx,
					RangeColor:     0,
					RangeScope:     ScopeIntraWarp,
					RangeType:      rt,
					StartTs:        ts,
					EndTs:          ts,
					InternalEvents: []InternalEvent{},
					WarpLocIdxs:    []int{locIdx},
					PayloadType:    pType,
					PayloadVal:     pVal,
				})
				nextRangeID++

			default:
				return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: invalid EventPos %d", s, loc.CTAID, warpID, i, pos)
			}
		}

		if len(pushStack) > 0 {
			top := pushStack[len(pushStack)-1]
			return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unclosed range_push for event id %d (%d open on stack)",
				s, loc.CTAID, warpID, top.eventIdx, top.eventID, len(pushStack))
		}
		if len(startEndOpen) > 0 {
			ids := make([]uint16, 0, len(startEndOpen))
			for id := range startEndOpen {
				ids = append(ids, id)
			}
			slices.Sort(ids)
			first := startEndOpen[ids[0]][0]
			return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unclosed range_start for event id %d",
				s, loc.CTAID, warpID, first.eventIdx, first.eventID)
		}

		wlStart := warpStartTs
		wlEnd := warpEndTs
		if hasEvTs {
			if wlStart == 0 || minEvTs < wlStart {
				wlStart = minEvTs
			}
			if wlEnd == 0 || maxEvTs > wlEnd {
				wlEnd = maxEvTs
			}
		}
		if wlEnd < wlStart {
			return nil, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d): warpEndTs %d < warpStartTs %d", s, loc.CTAID, warpID, wlEnd, wlStart)
		}
		if wlStart > 0 || wlEnd > 0 || hasEvTs {
			launch.WarpLifetimes = append(launch.WarpLifetimes, WarpLifetime{
				StartTs: wlStart,
				EndTs:   wlEnd,
				LocIdx:  locIdx,
			})
		}
	}

	if stringTable == nil {
		stringTable = []string{}
	}
	if locTable == nil {
		locTable = []Location{}
	}
	it := &Trace{
		StringTable:   stringTable,
		LocationTable: locTable,
		Launches:      []Launch{launch},
		Flags:         flags,
	}
	if flags != 0 {
		it.XLib = &LibExt{Flags: flags}
	}

	if totalDropped > 0 {
		return it, &DropError{Dropped: totalDropped}
	}
	if len(launch.Ranges) == 0 && len(launch.Markers) == 0 && len(launch.WarpLifetimes) == 0 {
		return nil, ErrNoEvents
	}
	return it, nil
}

func originalDecodeRawPayload(pt PayloadType, bits uint64) (PayloadType, Payload, error) {
	switch pt {
	case PayloadNone:
		return PayloadNone, "", nil
	case PayloadI8:
		return pt, Int64Payload(int64(int8(bits))), nil
	case PayloadUI8:
		return pt, Uint64Payload(uint64(uint8(bits))), nil
	case PayloadI16:
		return pt, Int64Payload(int64(int16(bits))), nil
	case PayloadUI16:
		return pt, Uint64Payload(uint64(uint16(bits))), nil
	case PayloadI32:
		return pt, Int64Payload(int64(int32(bits))), nil
	case PayloadUI32:
		return pt, Uint64Payload(uint64(uint32(bits))), nil
	case PayloadI64:
		return pt, Int64Payload(int64(bits)), nil
	case PayloadCycles:
		return PayloadCycles, Uint64Payload(bits), nil
	case PayloadFP4, PayloadFP8:
		return pt, Uint64Payload(uint64(uint8(bits))), nil
	case PayloadFP16:
		f := float16ToFloat64(uint16(bits))
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, "", fmt.Errorf("non-finite FP16 payload %#04x", uint16(bits))
		}
		return pt, Float64Payload(f), nil
	case PayloadBF16:
		f := float64(math.Float32frombits(uint32(uint16(bits)) << 16))
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, "", fmt.Errorf("non-finite BF16 payload %#04x", uint16(bits))
		}
		return pt, Float64Payload(f), nil
	case PayloadFP32:
		f32 := math.Float32frombits(uint32(bits))
		f := float64(f32)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, "", fmt.Errorf("non-finite FP32 payload %#08x", uint32(bits))
		}
		return pt, Payload(strconv.FormatFloat(f, 'g', -1, 32)), nil
	case PayloadFP64:
		f := math.Float64frombits(bits)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, "", fmt.Errorf("non-finite FP64 payload %#016x", bits)
		}
		return pt, Float64Payload(f), nil
	case PayloadPTR:
		return pt, Uint64Payload(bits), nil
	default:
		return 0, "", fmt.Errorf("unsupported IKET payload type %d", pt)
	}
}

func originalFloat16ToFloat64(h uint16) float64 {
	sign := uint32(h>>15) & 1
	exp := int((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	var f32Bits uint32
	switch exp {
	case 0:
		if mant == 0 {
			f32Bits = sign << 31
		} else {
			e := -14
			for (mant & 0x400) == 0 {
				mant <<= 1
				e--
			}
			mant &= 0x3ff
			f32Bits = (sign << 31) | (uint32(e+127) << 23) | (mant << 13)
		}
	case 31:
		f32Bits = (sign << 31) | (0xff << 23) | (mant << 13)
	default:
		f32Bits = (sign << 31) | (uint32(exp-15+127) << 23) | (mant << 13)
	}
	return float64(math.Float32frombits(f32Bits))
}

func originalCompareLocations(a, b Location) int {
	if a.SMID != b.SMID {
		return cmp.Compare(a.SMID, b.SMID)
	}
	for i := range 3 {
		if a.CTAID[i] != b.CTAID[i] {
			return cmp.Compare(a.CTAID[i], b.CTAID[i])
		}
	}
	return cmp.Compare(a.WarpID, b.WarpID)
}

func originalZero(b []byte) bool {
	for _, x := range b {
		if x != 0 {
			return false
		}
	}
	return true
}
