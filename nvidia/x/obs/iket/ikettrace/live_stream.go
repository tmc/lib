package ikettrace

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strconv"
	"sync/atomic"
	"unsafe"
)

// DefaultMaxUnsealedPolls is the default number of consecutive
// [LiveConsumer.Poll] calls an allocated event slot (index < used) in an
// iket_warp_segment may remain unsealed before Poll returns a
// [*StuckSegmentError].
const DefaultMaxUnsealedPolls = 4

// StuckSegmentError reports a warp segment in an IKET buffer whose used
// counter advanced past a slot that remained unsealed across at least
// MaxUnsealedPolls consecutive polls.
type StuckSegmentError struct {
	Segment int
	CTAID   [3]int
	WarpID  int
	Slot    int
	Polls   int
}

// StuckRingError is an alias for [StuckSegmentError].
type StuckRingError = StuckSegmentError

func (e *StuckSegmentError) Error() string {
	return fmt.Sprintf("iket: warp segment %d (cta=%v, warp=%d) slot %d stuck unsealed for %d polls",
		e.Segment, e.CTAID, e.WarpID, e.Slot, e.Polls)
}

type liveOpenRange struct {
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

type liveWarpState struct {
	cursor          int
	reportedDrops   uint64
	stuckSlot       int
	stuckPolls      int
	pushStack       []*liveOpenRange
	startEndOpen    map[uint16][]*liveOpenRange
	openOrder       []*liveOpenRange
	emittedLifetime bool
	lastEndTs       uint64
}

func (ws *liveWarpState) currentInnermost() *liveOpenRange {
	for len(ws.openOrder) > 0 {
		top := ws.openOrder[len(ws.openOrder)-1]
		if !top.closed {
			return top
		}
		ws.openOrder = ws.openOrder[:len(ws.openOrder)-1]
	}
	return nil
}

// LiveConsumer incrementally polls a coherent or host-mapped [Header]
// (iket.cuh) buffer while a persistent kernel executes, decoding newly sealed
// events, closed ranges, and completed warp lifetimes once and only once.
type LiveConsumer struct {
	// MaxUnsealedPolls is the number of consecutive Poll calls an allocated
	// raw event slot (slot < used) may remain unsealed (sealed == 0) before
	// Poll returns a [*StuckSegmentError]. When <= 0, stuck-segment detection
	// is disabled.
	MaxUnsealedPolls int

	cfg         Config
	numSegments int
	maxEvents   int
	info        LaunchInfo
	warps       []liveWarpState

	stringTable []string
	stringIdx   map[string]int
	locTable    []Location
	locIdxMap   map[Location]int
	launch      Launch
	nextRangeID int
	seenGridID  bool
	flags       uint32
}

// IKETLiveConsumer is an alias for [LiveConsumer].
type IKETLiveConsumer = LiveConsumer

// NewLiveConsumer constructs a [LiveConsumer] for buffers created with c and
// launch metadata info.
func NewLiveConsumer(c Config, info LaunchInfo) (*LiveConsumer, error) {
	numSegments, maxEvents, warpsPerBlock, cfgGrid, _, err := c.resolve()
	if err != nil {
		return nil, err
	}
	if info.KernelName == "" {
		return nil, errors.New("iket: empty kernel name in LaunchInfo")
	}
	grid := info.Grid
	if grid == ([3]int{}) && cfgGrid[0] > 0 && cfgGrid[1] > 0 && cfgGrid[2] > 0 {
		grid = cfgGrid
	}
	if grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 {
		return nil, fmt.Errorf("iket: invalid grid dimensions %v", grid)
	}
	block := info.Block
	if block == ([3]int{}) && warpsPerBlock > 0 {
		block = [3]int{warpsPerBlock * 32, 1, 1}
	}
	if block[0] <= 0 || block[1] <= 0 || block[2] <= 0 {
		return nil, fmt.Errorf("iket: invalid block dimensions %v", block)
	}
	info.Grid = grid
	info.Block = block

	warps := make([]liveWarpState, numSegments)
	for i := range warps {
		warps[i].stuckSlot = -1
		warps[i].startEndOpen = make(map[uint16][]*liveOpenRange)
	}
	return &LiveConsumer{
		MaxUnsealedPolls: DefaultMaxUnsealedPolls,
		cfg:              c,
		numSegments:      numSegments,
		maxEvents:        maxEvents,
		info:             info,
		warps:            warps,
		stringIdx:        make(map[string]int),
		locIdxMap:        make(map[Location]int),
		launch: Launch{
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
		},
	}, nil
}

// NewIKETLiveConsumer is an alias for [NewLiveConsumer].
func NewIKETLiveConsumer(c Config, info LaunchInfo) (*LiveConsumer, error) {
	return NewLiveConsumer(c, info)
}

// SetMaxUnsealedPolls configures the number of consecutive polls an allocated
// event slot may remain unsealed before [LiveConsumer.Poll] returns a
// [*StuckSegmentError]. Setting n <= 0 disables stuck-segment detection.
func (lc *LiveConsumer) SetMaxUnsealedPolls(n int) {
	if lc != nil {
		lc.MaxUnsealedPolls = n
	}
}

func loadUint32Acquire(b []byte, off int) uint32 {
	return atomic.LoadUint32((*uint32)(unsafe.Pointer(&b[off])))
}

func loadUint64Acquire(b []byte, off int) uint64 {
	return atomic.LoadUint64((*uint64)(unsafe.Pointer(&b[off])))
}

func storeUint32Release(b []byte, off int, v uint32) {
	atomic.StoreUint32((*uint32)(unsafe.Pointer(&b[off])), v)
}

func storeUint64Release(b []byte, off int, v uint64) {
	atomic.StoreUint64((*uint64)(unsafe.Pointer(&b[off])), v)
}

func (lc *LiveConsumer) internString(s string) (int, error) {
	if idx, ok := lc.stringIdx[s]; ok {
		return idx, nil
	}
	if err := validateName("event", s); err != nil {
		return 0, err
	}
	idx := len(lc.stringTable)
	lc.stringTable = append(lc.stringTable, s)
	lc.stringIdx[s] = idx
	return idx, nil
}

func (lc *LiveConsumer) resolveName(eventID uint16) (int, error) {
	name := lc.info.Names[eventID]
	if name == "" {
		name = "id_" + strconv.Itoa(int(eventID))
	}
	return lc.internString(name)
}

func (lc *LiveConsumer) internLoc(loc Location) int {
	if idx, ok := lc.locIdxMap[loc]; ok {
		return idx
	}
	idx := len(lc.locTable)
	lc.locTable = append(lc.locTable, loc)
	lc.locIdxMap[loc] = idx
	return idx
}

func (lc *LiveConsumer) validateBuffer(b []byte) error {
	if lc == nil {
		return errors.New("iket: nil LiveConsumer")
	}
	if len(b) < iketBufferHeaderSize {
		return fmt.Errorf("iket: buffer of %d bytes is shorter than its %d-byte header", len(b), iketBufferHeaderSize)
	}
	le := binary.LittleEndian
	if m := le.Uint32(b[0:]); m != Magic {
		return fmt.Errorf("iket: bad magic %#x, want %#x", m, uint32(Magic))
	}
	if v := le.Uint32(b[4:]); v != Version {
		return fmt.Errorf("iket: unsupported version %d", v)
	}
	flags := le.Uint32(b[60:])
	if flags&^ValidFlagsMask != 0 {
		return fmt.Errorf("iket: unknown header flags %#x (valid mask %#x)", flags, ValidFlagsMask)
	}
	lc.flags = flags
	numSegments := int(le.Uint32(b[8:]))
	maxEvents := int(le.Uint32(b[12:]))
	if numSegments != lc.numSegments || maxEvents != lc.maxEvents {
		return fmt.Errorf("iket: buffer layout (%d segments, %d events) does not match consumer (%d segments, %d events)",
			numSegments, maxEvents, lc.numSegments, lc.maxEvents)
	}
	wantSize, err := lc.cfg.Size()
	if err != nil {
		return err
	}
	if len(b) != wantSize {
		return fmt.Errorf("iket: buffer is %d bytes, want %d for %d segments of %d events", len(b), wantSize, lc.numSegments, lc.maxEvents)
	}
	return nil
}

// Poll scans b from each warp segment's current cursor, decoding newly sealed
// events (`reserved & 0xffffff00 == 0x4c414500`) and completed warp lifetimes
// (`warp_end_ts != 0` with no open ranges).
//
// An unsealed event slot (`sealed == 0`) stops scanning for that warp segment
// without advancing past the slot. If the same slot remains unsealed across
// MaxUnsealedPolls consecutive Poll calls while `used > cursor`, Poll returns
// a [*StuckSegmentError].
//
// If any warp segment's overflow/dropped count increased since the previous
// Poll call, Poll returns the newly decoded items along with a [*DropError]
// reporting the delta of newly dropped events.
func (lc *LiveConsumer) Poll(b []byte) (ranges []Range, markers []Marker, lifetimes []WarpLifetime, err error) {
	if err := lc.validateBuffer(b); err != nil {
		return nil, nil, nil, err
	}
	le := binary.LittleEndian
	eventsBaseOff := iketBufferHeaderSize + lc.numSegments*iketWarpSegmentSize
	var deltaDrops uint64

	for s := range lc.numSegments {
		ws := &lc.warps[s]
		segOff := iketBufferHeaderSize + s*iketWarpSegmentSize
		seg := b[segOff : segOff+iketWarpSegmentSize]

		usedAttempted := loadUint32Acquire(seg, 0)
		overflow := loadUint32Acquire(seg, 4)
		smIDPlus1 := loadUint32Acquire(seg, 8)
		tpcID := int(le.Uint32(seg[12:]))
		gpcID := int(le.Uint32(seg[16:]))
		ctaX := int(le.Uint32(seg[20:]))
		ctaY := int(le.Uint32(seg[24:]))
		ctaZ := int(le.Uint32(seg[28:]))
		warpID := int(le.Uint32(seg[44:]))
		gridID := int(le.Uint64(seg[48:]))
		warpStartTs := loadUint64Acquire(seg, 56)
		warpEndTs := loadUint64Acquire(seg, 64)

		if usedAttempted == 0 && overflow == 0 && smIDPlus1 == 0 && warpStartTs == 0 && warpEndTs == 0 {
			continue
		}

		smID := 0
		if smIDPlus1 > 0 {
			smID = int(smIDPlus1 - 1)
		}
		if !lc.seenGridID && lc.launch.GridID == 0 && gridID != 0 {
			lc.launch.GridID = gridID
			lc.seenGridID = true
		}

		loc := Location{
			SMID:   smID,
			TPCID:  tpcID,
			GPCID:  gpcID,
			CTAID:  [3]int{ctaX, ctaY, ctaZ},
			WarpID: warpID,
			BlockX: ctaX,
		}
		locIdx := lc.internLoc(loc)

		used := min(int(usedAttempted), lc.maxEvents)
		totalSegDrops := uint64(overflow)
		if int(usedAttempted) > used {
			if extra := uint64(int(usedAttempted) - used); extra > totalSegDrops {
				totalSegDrops = extra
			}
		}
		if totalSegDrops > ws.reportedDrops {
			deltaDrops += totalSegDrops - ws.reportedDrops
			ws.reportedDrops = totalSegDrops
		}

		for ws.cursor < used {
			i := ws.cursor
			evOff := eventsBaseOff + (s*lc.maxEvents+i)*iketRawEventSize
			ev := b[evOff : evOff+iketRawEventSize]

			sealed := loadUint32Acquire(ev, 12)
			if sealed == 0 {
				if ws.stuckPolls > 0 && ws.stuckSlot == i {
					ws.stuckPolls++
				} else {
					ws.stuckSlot = i
					ws.stuckPolls = 1
				}
				if lc.MaxUnsealedPolls > 0 && ws.stuckPolls >= lc.MaxUnsealedPolls {
					return ranges, markers, lifetimes, &StuckSegmentError{
						Segment: s,
						CTAID:   loc.CTAID,
						WarpID:  warpID,
						Slot:    i,
						Polls:   ws.stuckPolls,
					}
				}
				break
			}
			if (sealed & 0xffffff00) != iketEventSealMask {
				return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d has corrupt seal %#x",
					s, loc.CTAID, warpID, i, sealed)
			}
			ws.stuckPolls = 0
			ws.stuckSlot = -1

			ts := le.Uint64(ev[0:])
			eventID := le.Uint16(ev[8:])
			pos := EventPos(ev[10])
			rawPType := PayloadType(ev[11])
			payloadBits := le.Uint64(ev[16:])
			rangeType := RangeType(sealed & 0xff)

			pType, pVal, err := decodeRawPayload(rawPType, payloadBits)
			if err != nil {
				return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: %w",
					s, loc.CTAID, warpID, i, err)
			}

			switch pos {
			case EventPosNone:
				nameIdx, err := lc.resolveName(eventID)
				if err != nil {
					return ranges, markers, lifetimes, err
				}
				m := Marker{
					MarkerNameIdx: nameIdx,
					Timestamp:     ts,
					Color:         0,
					LocIdx:        locIdx,
					PayloadType:   pType,
					PayloadVal:    pVal,
				}
				lc.launch.Markers = append(lc.launch.Markers, m)
				markers = append(markers, m)

			case EventPosInternal:
				active := ws.currentInnermost()
				if active == nil {
					return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: internal event %d outside any open range",
						s, loc.CTAID, warpID, i, eventID)
				}
				active.internalEvents = append(active.internalEvents, InternalEvent{
					Timestamp: ts,
					EventID:   int(eventID),
				})

			case EventPosStart:
				if eventID == EventPop {
					return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: reserved pop event id %d used in range start/push",
						s, loc.CTAID, warpID, i, eventID)
				}
				nameIdx, err := lc.resolveName(eventID)
				if err != nil {
					return ranges, markers, lifetimes, err
				}
				rt := rangeType
				if rt == RangeInvalid {
					rt = RangeStartEnd
				}
				or := &liveOpenRange{
					eventID:        eventID,
					eventIdx:       i,
					nameIdx:        nameIdx,
					rangeType:      rt,
					startTs:        ts,
					payloadType:    pType,
					payloadVal:     pVal,
					internalEvents: []InternalEvent{},
				}
				ws.openOrder = append(ws.openOrder, or)
				if rt == RangePushPop {
					ws.pushStack = append(ws.pushStack, or)
				} else {
					ws.startEndOpen[eventID] = append(ws.startEndOpen[eventID], or)
				}

			case EventPosEnd:
				var cycles uint64
				if rawPType == PayloadCycles {
					cycles = payloadBits
				}
				if eventID == EventPop || rangeType == RangePushPop {
					if len(ws.pushStack) == 0 {
						return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unbalanced range_pop with empty stack",
							s, loc.CTAID, warpID, i)
					}
					or := ws.pushStack[len(ws.pushStack)-1]
					ws.pushStack = ws.pushStack[:len(ws.pushStack)-1]
					or.closed = true
					if ts < or.startTs {
						return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_pop timestamp %d < push timestamp %d",
							s, loc.CTAID, warpID, i, ts, or.startTs)
					}
					rng := Range{
						RangeID:        lc.nextRangeID,
						RangeNameIdx:   or.nameIdx,
						RangeColor:     0,
						RangeScope:     ScopeIntraWarp,
						RangeType:      RangePushPop,
						StartTs:        or.startTs,
						EndTs:          ts,
						Cycles:         cycles,
						InternalEvents: or.internalEvents,
						WarpLocIdxs:    []int{locIdx},
						LocIdx:         locIdx,
						PayloadType:    or.payloadType,
						PayloadVal:     or.payloadVal,
					}
					lc.nextRangeID++
					lc.launch.Ranges = append(lc.launch.Ranges, rng)
					ranges = append(ranges, rng)
				} else {
					q := ws.startEndOpen[eventID]
					if len(q) == 0 {
						return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unmatched range_end for event id %d",
							s, loc.CTAID, warpID, i, eventID)
					}
					or := q[0]
					if len(q) == 1 {
						delete(ws.startEndOpen, eventID)
					} else {
						ws.startEndOpen[eventID] = q[1:]
					}
					or.closed = true
					if rawPType != PayloadCycles && or.payloadType != pType {
						return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_end for event id %d has payloadType %d, want %d from range_start",
							s, loc.CTAID, warpID, i, eventID, pType, or.payloadType)
					}
					if ts < or.startTs {
						return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_end timestamp %d < start timestamp %d",
							s, loc.CTAID, warpID, i, ts, or.startTs)
					}
					rng := Range{
						RangeID:        lc.nextRangeID,
						RangeNameIdx:   or.nameIdx,
						RangeColor:     0,
						RangeScope:     ScopeIntraWarp,
						RangeType:      RangeStartEnd,
						StartTs:        or.startTs,
						EndTs:          ts,
						Cycles:         cycles,
						InternalEvents: or.internalEvents,
						WarpLocIdxs:    []int{locIdx},
						LocIdx:         locIdx,
						PayloadType:    or.payloadType,
						PayloadVal:     or.payloadVal,
					}
					lc.nextRangeID++
					lc.launch.Ranges = append(lc.launch.Ranges, rng)
					ranges = append(ranges, rng)
				}

			case EventPosStartEnd:
				nameIdx, err := lc.resolveName(eventID)
				if err != nil {
					return ranges, markers, lifetimes, err
				}
				rt := rangeType
				if rt == RangeInvalid {
					rt = RangeStartEnd
				}
				rng := Range{
					RangeID:        lc.nextRangeID,
					RangeNameIdx:   nameIdx,
					RangeColor:     0,
					RangeScope:     ScopeIntraWarp,
					RangeType:      rt,
					StartTs:        ts,
					EndTs:          ts,
					InternalEvents: []InternalEvent{},
					WarpLocIdxs:    []int{locIdx},
					LocIdx:         locIdx,
					PayloadType:    pType,
					PayloadVal:     pVal,
				}
				lc.nextRangeID++
				lc.launch.Ranges = append(lc.launch.Ranges, rng)
				ranges = append(ranges, rng)

			default:
				return ranges, markers, lifetimes, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unsupported EventPos %d",
					s, loc.CTAID, warpID, i, pos)
			}

			ws.cursor++
		}

		if ws.cursor == used {
			ws.stuckPolls = 0
			ws.stuckSlot = -1
		}

		// Emit a WarpLifetime once the warp has recorded warp_end_ts (or both
		// warp_start_ts and warp_end_ts), all its used events up to warp_end_ts
		// are consumed, and no ranges remain open on the warp.
		if ws.cursor == used && len(ws.pushStack) == 0 && len(ws.startEndOpen) == 0 && warpEndTs != 0 && (!ws.emittedLifetime || warpEndTs > ws.lastEndTs) {
			startTs := warpStartTs
			if startTs == 0 || startTs > warpEndTs {
				startTs = warpEndTs
			}
			wl := WarpLifetime{
				StartTs: startTs,
				EndTs:   warpEndTs,
				LocIdx:  locIdx,
			}
			ws.emittedLifetime = true
			ws.lastEndTs = warpEndTs
			lc.launch.WarpLifetimes = append(lc.launch.WarpLifetimes, wl)
			lifetimes = append(lifetimes, wl)
		}
	}

	if deltaDrops > 0 {
		return ranges, markers, lifetimes, &DropError{Dropped: deltaDrops}
	}
	return ranges, markers, lifetimes, nil
}

// Trace returns a snapshot of the cumulative [*Trace] decoded across all
// [LiveConsumer.Poll] calls so far.
func (lc *LiveConsumer) Trace() *Trace {
	if lc == nil {
		return nil
	}
	st := make([]string, len(lc.stringTable))
	copy(st, lc.stringTable)
	lt := make([]Location, len(lc.locTable))
	copy(lt, lc.locTable)
	rngs := make([]Range, len(lc.launch.Ranges))
	copy(rngs, lc.launch.Ranges)
	mkrs := make([]Marker, len(lc.launch.Markers))
	copy(mkrs, lc.launch.Markers)
	wls := make([]WarpLifetime, len(lc.launch.WarpLifetimes))
	copy(wls, lc.launch.WarpLifetimes)

	l := lc.launch
	l.Ranges = rngs
	l.Markers = mkrs
	l.WarpLifetimes = wls

	tr := &Trace{
		Meta:          &Meta{Version: Version},
		StringTable:   st,
		LocationTable: lt,
		Launches:      []Launch{l},
		Flags:         lc.flags,
	}
	if lc.flags != 0 {
		tr.XLib = &LibExt{Flags: lc.flags}
	}
	return tr
}

// DrainAndReset polls any remaining sealed events across all warp segments,
// clears the consumed event slots and segment counters (`used`, `overflow`,
// `warp_start_ts`, `warp_end_ts`), and resets the consumer's per-warp cursors
// so b can be reused for a subsequent epoch without reallocating.
//
// The producer kernel MUST be quiesced before calling DrainAndReset.
func (lc *LiveConsumer) DrainAndReset(b []byte) (ranges []Range, markers []Marker, lifetimes []WarpLifetime, err error) {
	ranges, markers, lifetimes, err = lc.Poll(b)
	if err != nil {
		var dropErr *DropError
		if !errors.As(err, &dropErr) {
			return ranges, markers, lifetimes, err
		}
	}
	eventsBaseOff := iketBufferHeaderSize + lc.numSegments*iketWarpSegmentSize
	for s := range lc.numSegments {
		ws := &lc.warps[s]
		for i := range ws.cursor {
			evOff := eventsBaseOff + (s*lc.maxEvents+i)*iketRawEventSize
			clear(b[evOff : evOff+iketRawEventSize])
		}
		segOff := iketBufferHeaderSize + s*iketWarpSegmentSize
		storeUint64Release(b, segOff+56, 0)
		storeUint64Release(b, segOff+64, 0)
		storeUint32Release(b, segOff+4, 0)
		storeUint32Release(b, segOff+0, 0)

		ws.cursor = 0
		ws.reportedDrops = 0
		ws.stuckSlot = -1
		ws.stuckPolls = 0
		ws.pushStack = ws.pushStack[:0]
		clear(ws.startEndOpen)
		ws.openOrder = ws.openOrder[:0]
		ws.emittedLifetime = false
		ws.lastEndTs = 0
	}
	return ranges, markers, lifetimes, err
}
