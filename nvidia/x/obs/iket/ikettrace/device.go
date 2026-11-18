package ikettrace

import (
	"cmp"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"strings"
)

// Header is iket.cuh, the CUTLASS-compatible raw-event device tracer:
// iket_warp_begin, iket_warp_end, iket_mark, iket_range_push, iket_range_pop,
// iket_range_start, iket_range_end, iket_sentinel_token, iket_internal_event,
// iket_cluster_filter, and the PTX 9.5 iket_hw_trace_mark_b32 and
// iket_hw_trace_mark_b64 macros.
//
//go:embed iket.cuh
var Header string

// FlightHeader is iket_flight.cuh, the Gear-0 uniform-gated flight recorder
// companion header for [Header]: iket_flight_cfg, __iket_flight_cfg,
// iket_flight_begin, iket_flight_end, iket_flight_mark,
// iket_flight_range_push, iket_flight_range_pop, iket_staging_ring, and
// iket_flight_step. Keep it separate from [Header] so existing kernels that
// include only [Header] incur zero .nv.global footprint.
//
//go:embed iket_flight.cuh
var FlightHeader string

// Layout and protocol constants shared with [Header].
const (
	// Magic is the 32-bit little-endian header magic ("IKET") of a buffer
	// allocated by [NewBuffer].
	Magic = 0x54454b49 // "IKET"
	// Version is the binary format version of an IKET raw capture buffer.
	Version = 1
	// DefaultMaxTimestamps is the default per-warp raw event capacity
	// used by [NewBuffer] when [Config.MaxEventsPerWarp] is 0.
	DefaultMaxTimestamps = 256
	// DefaultMaxEventsPerWarp is an alias for [DefaultMaxTimestamps].
	DefaultMaxEventsPerWarp = DefaultMaxTimestamps
	// MaxEventID is the highest standard 5-bit event ID before [EventPop].
	MaxEventID uint16 = 30
	// EventPop is the reserved event ID (31) used by iket_range_pop,
	// matching CUTLASS iket.range_pop.
	EventPop uint16 = 31
	// MaxClusterSelect is the maximum cluster count per dimension before
	// device-side cluster selection falls back or clamps.
	MaxClusterSelect = 16
	// FlagSubStages enables fine-grained nested sub-stage instrumentation in
	// iket_buffer_header.flags (offset 60).
	FlagSubStages uint32 = 1 << 0
	// FlagRingWrap enables multi-step ring-buffer slot wrap mode in
	// iket_buffer_header.flags (offset 60).
	FlagRingWrap uint32 = 1 << 1
	// ValidFlagsMask is the bitmask of all defined iket_buffer_header.flags bits.
	ValidFlagsMask uint32 = FlagSubStages | FlagRingWrap

	// FlightModeOff (0) disables flight recording; trampolines and markers
	// exit in a single uniform branch without calling warp intrinsics or
	// writing global memory records.
	FlightModeOff uint32 = 0
	// FlightModeEntryExit (1) records only warp entry and exit timestamps,
	// plus intermediate steps whose cycle latency exceeds a caller threshold.
	FlightModeEntryExit uint32 = 1
	// FlightModeFull (2) records all warp lifetimes, markers, and range events.
	FlightModeFull uint32 = 2

	// FlightCfgSymbol is the .nv.global symbol name for the flight recorder control block.
	FlightCfgSymbol = "__iket_flight_cfg"
	// FlightCfgSize is the ABI size (16 bytes) of [FlightCfgSymbol].
	FlightCfgSize = 16
)

// FlightConfig describes the 16-byte .nv.global [FlightCfgSymbol] layout:
// uint64 ring_ptr (0..7), uint32 mode (8..11), uint32 mask (12..15).
type FlightConfig struct {
	RingPtr uint64
	Mode    uint32
	Mask    uint32
}

// Bytes serializes c into a 16-byte little-endian slice matching [FlightCfgSymbol] ABI.
func (c FlightConfig) Bytes() []byte {
	b := make([]byte, FlightCfgSize)
	binary.LittleEndian.PutUint64(b[0:8], c.RingPtr)
	binary.LittleEndian.PutUint32(b[8:12], c.Mode)
	binary.LittleEndian.PutUint32(b[12:16], c.Mask)
	return b
}

// ParseFlightConfig parses a 16-byte buffer into a [FlightConfig].
func ParseFlightConfig(b []byte) (FlightConfig, error) {
	if len(b) < FlightCfgSize {
		return FlightConfig{}, fmt.Errorf("iket: flight config requires %d bytes, got %d", FlightCfgSize, len(b))
	}
	return FlightConfig{
		RingPtr: binary.LittleEndian.Uint64(b[0:8]),
		Mode:    binary.LittleEndian.Uint32(b[8:12]),
		Mask:    binary.LittleEndian.Uint32(b[12:16]),
	}, nil
}

const (
	iketBufferHeaderSize = 64
	iketWarpSegmentSize  = 72
	iketRawEventSize     = 24
	iketEventSealMask    = 0x4c414500
)

// Names is a registry mapping human-readable region and marker names to
// compact uint16 event IDs (1..30, skipping reserved ID 31 for range_pop,
// and 32..65535 for wider IDs).
type Names struct {
	byName map[string]uint16
	byID   map[uint16]string
	order  []uint16
	nextID uint16
}

// NewNames constructs a [Names] registry and registers any initial
// names in order.
func NewNames(names ...string) (*Names, error) {
	reg := &Names{
		byName: make(map[string]uint16, len(names)),
		byID:   make(map[uint16]string, len(names)),
		nextID: 1,
	}
	for _, name := range names {
		if _, err := reg.Register(name); err != nil {
			return nil, err
		}
	}
	return reg, nil
}

// Register assigns and returns the uint16 event ID for name, or returns its
// existing ID if name was already registered. Event ID 31 is skipped because
// it is reserved for [EventPop].
func (n *Names) Register(name string) (uint16, error) {
	if n == nil {
		return 0, errors.New("iket: nil Names")
	}
	if err := validateName("event", name); err != nil {
		return 0, err
	}
	if id, ok := n.byName[name]; ok {
		return id, nil
	}
	if n.byName == nil {
		n.byName = make(map[string]uint16)
		n.byID = make(map[uint16]string)
	}
	if n.nextID == 0 {
		n.nextID = 1
	}
	if n.nextID == EventPop {
		n.nextID++
	}
	if n.nextID == math.MaxUint16 {
		return 0, errors.New("iket: Names ID space exhausted")
	}
	id := n.nextID
	n.nextID++
	n.byName[name] = id
	n.byID[id] = name
	n.order = append(n.order, id)
	return id, nil
}

// ID returns the event ID registered for name.
func (n *Names) ID(name string) (uint16, bool) {
	if n == nil {
		return 0, false
	}
	id, ok := n.byName[name]
	return id, ok
}

// Name returns the event name registered for id.
func (n *Names) Name(id uint16) (string, bool) {
	if n == nil {
		return "", false
	}
	s, ok := n.byID[id]
	return s, ok
}

// Len returns the number of registered event names.
func (n *Names) Len() int {
	if n == nil {
		return 0
	}
	return len(n.order)
}

// Map returns a copy of the ID-to-name mapping suitable for [LaunchInfo.Names].
func (n *Names) Map() map[uint16]string {
	if n == nil {
		return nil
	}
	out := make(map[uint16]string, len(n.byID))
	for id, name := range n.byID {
		out[id] = name
	}
	return out
}

// HeaderDefines emits C preprocessor #define lines mapping "<prefix><NAME>"
// to "<id>u" in registration order for inclusion in NVRTC or cudahostemu
// kernel sources.
func (n *Names) HeaderDefines(prefix string) string {
	if n == nil || len(n.order) == 0 {
		return ""
	}
	var b strings.Builder
	for _, id := range n.order {
		name := n.byID[id]
		macro := sanitizeMacroIdent(prefix + name)
		fmt.Fprintf(&b, "#define %s %du\n", macro, id)
	}
	return b.String()
}

func sanitizeMacroIdent(s string) string {
	if s == "" {
		return "IKET_ID_0"
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z':
			b.WriteByte(c - 'a' + 'A')
		case (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_':
			b.WriteByte(c)
		default:
			b.WriteByte('_')
		}
	}
	out := b.String()
	if out[0] >= '0' && out[0] <= '9' {
		return "IKET_ID_" + out
	}
	return out
}

// Config configures a per-warp raw-event capture buffer for
// kernels instrumented with [Header] (iket.cuh).
type Config struct {
	// Grid and Block optionally specify the launch dimensions used to derive
	// the total number of warp segments when Warps is 0.
	Grid  [3]int
	Block [3]int
	// Cluster optionally specifies the cluster dimensions (CTAs per cluster);
	// zero values default to (1, 1, 1).
	Cluster [3]int
	// Warps specifies the total number of warp segments to allocate. When 0,
	// it is computed from Grid and Block.
	Warps int
	// MaxEventsPerWarp is the raw event capacity per warp segment. When 0,
	// DefaultMaxTimestamps (256) is used.
	MaxEventsPerWarp int
	// EnabledCluster optionally restricts device recording to a single cluster
	// coordinate (falling back to (0, 0, 0) if out of range of the launch).
	EnabledCluster *[3]int
	// Flags is an optional bitmask of FlagSubStages / FlagRingWrap written to
	// iket_buffer_header.flags at offset 60.
	Flags uint32
}

func (c Config) resolve() (numSegments, maxEvents, warpsPerBlock int, grid, cluster [3]int, err error) {
	if c.Flags&^ValidFlagsMask != 0 {
		return 0, 0, 0, [3]int{}, [3]int{}, fmt.Errorf("iket: unsupported header flags %#x (valid mask %#x)", c.Flags, ValidFlagsMask)
	}
	maxEvents = c.MaxEventsPerWarp
	if maxEvents == 0 {
		maxEvents = DefaultMaxTimestamps
	}
	if maxEvents < 1 || uint64(maxEvents) > math.MaxUint32 {
		return 0, 0, 0, [3]int{}, [3]int{}, fmt.Errorf("iket: invalid MaxEventsPerWarp %d", c.MaxEventsPerWarp)
	}

	grid = c.Grid
	if grid != ([3]int{}) {
		if grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 {
			return 0, 0, 0, [3]int{}, [3]int{}, fmt.Errorf("iket: invalid Config grid %v", grid)
		}
	}
	if c.Block != ([3]int{}) {
		if c.Block[0] <= 0 || c.Block[1] <= 0 || c.Block[2] <= 0 {
			return 0, 0, 0, [3]int{}, [3]int{}, fmt.Errorf("iket: invalid Config block %v", c.Block)
		}
		threadsPerBlock := c.Block[0] * c.Block[1] * c.Block[2]
		warpsPerBlock = (threadsPerBlock + 31) / 32
	}

	numSegments = c.Warps
	if grid != ([3]int{}) && warpsPerBlock > 0 {
		gridWarps := grid[0] * grid[1] * grid[2] * warpsPerBlock
		if gridWarps > numSegments {
			numSegments = gridWarps
		}
	}
	if numSegments < 1 || uint64(numSegments) > math.MaxUint32 {
		return 0, 0, 0, [3]int{}, [3]int{}, fmt.Errorf("iket: invalid warp segment count %d (set Warps or Grid+Block)", numSegments)
	}

	cluster = c.Cluster
	for i := range 3 {
		if cluster[i] <= 0 {
			cluster[i] = 1
		}
	}
	if c.EnabledCluster != nil {
		if c.EnabledCluster[0] < 0 || c.EnabledCluster[1] < 0 || c.EnabledCluster[2] < 0 {
			return 0, 0, 0, [3]int{}, [3]int{}, fmt.Errorf("iket: negative EnabledCluster %v", *c.EnabledCluster)
		}
	}
	return numSegments, maxEvents, warpsPerBlock, grid, cluster, nil
}

// Size returns the size in bytes of an IKET capture buffer laid out for c.
func (c Config) Size() (int, error) {
	numSegments, maxEvents, _, _, _, err := c.resolve()
	if err != nil {
		return 0, err
	}
	hi1, segBytes := bits.Mul64(uint64(numSegments), iketWarpSegmentSize)
	hi2, totalEvents := bits.Mul64(uint64(numSegments), uint64(maxEvents))
	hi3, evBytes := bits.Mul64(totalEvents, iketRawEventSize)
	total := uint64(iketBufferHeaderSize) + segBytes + evBytes
	if hi1 != 0 || hi2 != 0 || hi3 != 0 || total < evBytes || total > math.MaxInt {
		return 0, fmt.Errorf("iket: Config (%d warps, %d events/warp) overflows", numSegments, maxEvents)
	}
	return int(total), nil
}

// NewBuffer returns a zeroed host buffer initialized with an
// iket_buffer_header for c. Copy it to device memory (or pass it to
// cudahostemu), launch the kernel using [Header], and pass the resulting
// buffer to [Decode].
func NewBuffer(c Config) ([]byte, error) {
	numSegments, maxEvents, warpsPerBlock, grid, cluster, err := c.resolve()
	if err != nil {
		return nil, err
	}
	size, err := c.Size()
	if err != nil {
		return nil, err
	}
	b := make([]byte, size)
	le := binary.LittleEndian
	le.PutUint32(b[0:], Magic)
	le.PutUint32(b[4:], Version)
	le.PutUint32(b[8:], uint32(numSegments))
	le.PutUint32(b[12:], uint32(maxEvents))
	le.PutUint32(b[16:], uint32(max(0, grid[0])))
	le.PutUint32(b[20:], uint32(max(0, grid[1])))
	le.PutUint32(b[24:], uint32(max(0, grid[2])))
	le.PutUint32(b[28:], uint32(max(0, warpsPerBlock)))
	if c.EnabledCluster != nil {
		le.PutUint32(b[32:], 1)
		le.PutUint32(b[36:], uint32(c.EnabledCluster[0]))
		le.PutUint32(b[40:], uint32(c.EnabledCluster[1]))
		le.PutUint32(b[44:], uint32(c.EnabledCluster[2]))
	}
	le.PutUint32(b[48:], uint32(cluster[0]))
	le.PutUint32(b[52:], uint32(cluster[1]))
	le.PutUint32(b[56:], uint32(cluster[2]))
	le.PutUint32(b[60:], c.Flags)
	return b, nil
}

// Decode decodes a raw per-warp event buffer written by [Header] into
// a CUTLASS-schema [*Trace]:
//   - iket_range_push and iket_range_pop (reserved ID 31) pair in LIFO order
//     per warp with unbounded depth, producing ranges with [RangePushPop].
//     An unbalanced pop or unclosed push returns an error naming the warp and
//     event index.
//   - iket_range_start and iket_range_end pair by event ID per warp, producing
//     ranges with [RangeStartEnd]. A payload-type mismatch between start
//     and end returns an error.
//   - Zero-length ranges (EndTs == StartTs) remain [Range] entries because
//     EventPos disambiguates ranges from markers.
//   - Events with [EventPosInternal] (8) attach to the currently open range
//     on the warp.
//   - True warp entry/exit lifetimes from iket_warp_begin and iket_warp_end
//     populate [Launch.WarpLifetimes].
//
// If any warp segment overflowed max_ts_per_warp, Decode returns the
// decoded trace and a [*DropError]. If nothing was recorded or dropped, it
// returns nil and [ErrNoEvents].
func Decode(b []byte, info LaunchInfo) (*Trace, error) {
	r, err := newRawBuffer(b, info)
	if err != nil {
		return nil, err
	}
	launch := Launch{
		ContextID:     info.ContextID,
		GridID:        info.GridID,
		KernelName:    info.KernelName,
		GridDimX:      r.grid[0],
		GridDimY:      r.grid[1],
		GridDimZ:      r.grid[2],
		BlockDimX:     r.block[0],
		BlockDimY:     r.block[1],
		BlockDimZ:     r.block[2],
		Ranges:        []Range{},
		Markers:       []Marker{},
		WarpLifetimes: []WarpLifetime{},
	}
	locTable := []Location{}
	locIdxMap := make(map[Location]int)
	locIdx := 0
	seenGridID := false
	dropped, err := r.walk(rawVisitor{
		segment: func(loc Location, gridID int) {
			if !seenGridID && launch.GridID == 0 && gridID != 0 {
				launch.GridID = gridID
				seenGridID = true
			}
			idx, ok := locIdxMap[loc]
			if !ok {
				idx = len(locTable)
				locTable = append(locTable, loc)
				locIdxMap[loc] = idx
			}
			locIdx = idx
		},
		marker: func(m Marker) {
			m.LocIdx = locIdx
			launch.Markers = append(launch.Markers, m)
		},
		rng: func(rg Range, _ string) error {
			rg.WarpLocIdxs = []int{locIdx}
			launch.Ranges = append(launch.Ranges, rg)
			return nil
		},
		lifetime: func(w WarpLifetime) {
			w.LocIdx = locIdx
			launch.WarpLifetimes = append(launch.WarpLifetimes, w)
		},
	})
	if err != nil {
		return nil, err
	}
	it := &Trace{
		StringTable:   r.strings,
		LocationTable: locTable,
		Launches:      []Launch{launch},
		Flags:         r.flags,
	}
	if r.flags != 0 {
		it.XLib = &LibExt{Flags: r.flags}
	}
	if dropped > 0 {
		return it, &DropError{Dropped: dropped}
	}
	if len(launch.Ranges) == 0 && len(launch.Markers) == 0 && len(launch.WarpLifetimes) == 0 {
		return nil, ErrNoEvents
	}
	return it, nil
}

// Ranges decodes b as [Decode] does, with the same checks and errors, but
// builds no [Trace]: it calls fn with each range in the order Decode
// returns them, with the range's name and the location of the warp that
// recorded it. The range's RangeNameIdx and WarpLocIdxs index nothing.
// Markers and warp lifetimes are checked but not reported.
//
// Ranges is for buffers too large to hold as a Trace, such as one per warp
// of a grid-wide megakernel: its cost per warp does not grow with the
// warps before it.
//
// If fn returns an error, Ranges stops and returns it. Otherwise, if any
// warp segment overflowed, Ranges returns a [*DropError] after reporting
// every range, and if nothing was recorded or dropped, [ErrNoEvents].
func Ranges(b []byte, info LaunchInfo, fn func(r Range, name string, loc Location) error) error {
	r, err := newRawBuffer(b, info)
	if err != nil {
		return err
	}
	var loc Location
	events := 0
	dropped, err := r.walk(rawVisitor{
		segment: func(l Location, _ int) { loc = l },
		marker:  func(Marker) { events++ },
		rng: func(rg Range, name string) error {
			events++
			return fn(rg, name, loc)
		},
		lifetime: func(WarpLifetime) { events++ },
	})
	if err != nil {
		return err
	}
	if dropped > 0 {
		return &DropError{Dropped: dropped}
	}
	if events == 0 {
		return ErrNoEvents
	}
	return nil
}

// A rawBuffer is a raw per-warp event buffer whose header has been checked.
type rawBuffer struct {
	b                      []byte
	info                   LaunchInfo
	grid, block            [3]int
	flags                  uint32
	numSegments, maxEvents int
	strings                []string // event names, by first use
	stringIdx              map[string]int
	byID                   [256]int // 1 + the strings index of event IDs below 256, or 0
}

// newRawBuffer checks b's header against info.
func newRawBuffer(b []byte, info LaunchInfo) (*rawBuffer, error) {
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
	return &rawBuffer{
		b: b, info: info, grid: grid, block: block, flags: flags,
		numSegments: numSegments, maxEvents: maxEvents,
		strings: []string{}, stringIdx: make(map[string]int),
	}, nil
}

// name returns the string table index of eventID's name, adding it.
func (r *rawBuffer) name(eventID uint16) (int, error) {
	if int(eventID) < len(r.byID) && r.byID[eventID] > 0 {
		return r.byID[eventID] - 1, nil
	}
	idx, err := r.intern(eventID)
	if err == nil && int(eventID) < len(r.byID) {
		r.byID[eventID] = 1 + idx
	}
	return idx, err
}

// intern returns the string table index of eventID's name, adding it.
func (r *rawBuffer) intern(eventID uint16) (int, error) {
	s := r.info.Names[eventID]
	if s == "" {
		s = "id_" + strconv.Itoa(int(eventID))
	}
	if idx, ok := r.stringIdx[s]; ok {
		return idx, nil
	}
	if err := validateName("event", s); err != nil {
		return 0, err
	}
	idx := len(r.strings)
	r.strings = append(r.strings, s)
	r.stringIdx[s] = idx
	return idx, nil
}

// A rawVisitor receives what [rawBuffer.walk] decodes. For each recorded
// warp segment, walk calls segment, then marker and rng for the segment's
// events in order, then lifetime at most once.
type rawVisitor struct {
	segment  func(loc Location, gridID int)
	marker   func(m Marker)
	rng      func(r Range, name string) error
	lifetime func(w WarpLifetime)
}

// An openRange is a range whose start or push walk has read and whose end
// or pop it has not.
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

// walk decodes r's warp segments for v and returns the number of events
// dropped by segments that overflowed. It reuses its per-segment state, so
// its allocations do not grow with the number of segments.
func (r *rawBuffer) walk(v rawVisitor) (uint64, error) {
	b, numSegments, maxEvents := r.b, r.numSegments, r.maxEvents
	le := binary.LittleEndian
	eventsBaseOff := iketBufferHeaderSize + numSegments*iketWarpSegmentSize
	var totalDropped uint64
	nextRangeID := 0

	// Per-segment state: open ranges by index into opens, which every
	// segment starts empty.
	var opens []openRange
	var pushStack, openOrder []int
	startEndOpen := make(map[uint16][]int)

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
		loc := Location{
			SMID:   smID,
			TPCID:  tpcID,
			GPCID:  gpcID,
			CTAID:  [3]int{ctaX, ctaY, ctaZ},
			WarpID: warpID,
		}
		v.segment(loc, gridID)

		used := min(int(usedAttempted), maxEvents)
		dropped := uint64(overflow)
		if int(usedAttempted) > used {
			if extra := uint64(int(usedAttempted) - used); extra > dropped {
				dropped = extra
			}
		}
		totalDropped += dropped

		opens, pushStack, openOrder = opens[:0], pushStack[:0], openOrder[:0]
		clear(startEndOpen)
		currentInnermost := func() *openRange {
			for len(openOrder) > 0 {
				top := &opens[openOrder[len(openOrder)-1]]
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
				if !zero(ev) {
					return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) slot %d past used=%d is not zero", s, loc.CTAID, warpID, i, used)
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
				return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d is unsealed (%#x)", s, loc.CTAID, warpID, i, sealed)
			}
			rangeType := RangeType(sealed & 0xff)

			// A range end's cycle count becomes its range's Cycles, and
			// its payload value is unused: do not format it.
			pType, pVal := PayloadCycles, Payload("")
			if pos != EventPosEnd || rawPType != PayloadCycles {
				var err error
				if pType, pVal, err = decodeRawPayload(rawPType, payloadBits); err != nil {
					return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: %w", s, loc.CTAID, warpID, i, err)
				}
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
				nameIdx, err := r.name(eventID)
				if err != nil {
					return 0, err
				}
				v.marker(Marker{
					MarkerNameIdx: nameIdx,
					Timestamp:     ts,
					Color:         0,
					PayloadType:   pType,
					PayloadVal:    pVal,
				})

			case EventPosInternal:
				active := currentInnermost()
				if active == nil {
					return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: internal event %d outside any open range", s, loc.CTAID, warpID, i, eventID)
				}
				active.internalEvents = append(active.internalEvents, InternalEvent{
					Timestamp: ts,
					EventID:   int(eventID),
				})

			case EventPosStart:
				if eventID == EventPop {
					return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: reserved pop event id %d used in range start/push", s, loc.CTAID, warpID, i, eventID)
				}
				nameIdx, err := r.name(eventID)
				if err != nil {
					return 0, err
				}
				rt := rangeType
				if rt == RangeInvalid {
					rt = RangeStartEnd
				}
				opens = append(opens, openRange{
					eventID:        eventID,
					eventIdx:       i,
					nameIdx:        nameIdx,
					rangeType:      rt,
					startTs:        ts,
					payloadType:    pType,
					payloadVal:     pVal,
					internalEvents: []InternalEvent{},
				})
				idx := len(opens) - 1
				openOrder = append(openOrder, idx)
				if rt == RangePushPop {
					pushStack = append(pushStack, idx)
				} else {
					startEndOpen[eventID] = append(startEndOpen[eventID], idx)
				}

			case EventPosEnd:
				var cycles uint64
				if rawPType == PayloadCycles {
					cycles = payloadBits
				}
				var or *openRange
				rt := RangeStartEnd
				if eventID == EventPop || rangeType == RangePushPop {
					if len(pushStack) == 0 {
						return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unbalanced range_pop with empty stack", s, loc.CTAID, warpID, i)
					}
					or = &opens[pushStack[len(pushStack)-1]]
					pushStack = pushStack[:len(pushStack)-1]
					or.closed = true
					if ts < or.startTs {
						return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_pop timestamp %d < push timestamp %d", s, loc.CTAID, warpID, i, ts, or.startTs)
					}
					rt = RangePushPop
				} else {
					q := startEndOpen[eventID]
					if len(q) == 0 {
						return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unmatched range_end for event id %d", s, loc.CTAID, warpID, i, eventID)
					}
					or = &opens[q[0]]
					if len(q) == 1 {
						delete(startEndOpen, eventID)
					} else {
						startEndOpen[eventID] = q[1:]
					}
					or.closed = true
					if rawPType != PayloadCycles && or.payloadType != pType {
						return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_end for event id %d has payloadType %d, want %d from range_start",
							s, loc.CTAID, warpID, i, eventID, pType, or.payloadType)
					}
					if ts < or.startTs {
						return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: range_end timestamp %d < start timestamp %d", s, loc.CTAID, warpID, i, ts, or.startTs)
					}
				}
				err := v.rng(Range{
					RangeID:        nextRangeID,
					RangeNameIdx:   or.nameIdx,
					RangeColor:     0,
					RangeScope:     ScopeIntraWarp,
					RangeType:      rt,
					StartTs:        or.startTs,
					EndTs:          ts,
					Cycles:         cycles,
					InternalEvents: or.internalEvents,
					PayloadType:    or.payloadType,
					PayloadVal:     or.payloadVal,
				}, r.strings[or.nameIdx])
				if err != nil {
					return 0, err
				}
				nextRangeID++

			case EventPosStartEnd:
				nameIdx, err := r.name(eventID)
				if err != nil {
					return 0, err
				}
				rt := rangeType
				if rt == RangeInvalid {
					rt = RangeStartEnd
				}
				err = v.rng(Range{
					RangeID:        nextRangeID,
					RangeNameIdx:   nameIdx,
					RangeColor:     0,
					RangeScope:     ScopeIntraWarp,
					RangeType:      rt,
					StartTs:        ts,
					EndTs:          ts,
					InternalEvents: []InternalEvent{},
					PayloadType:    pType,
					PayloadVal:     pVal,
				}, r.strings[nameIdx])
				if err != nil {
					return 0, err
				}
				nextRangeID++

			default:
				return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: invalid EventPos %d", s, loc.CTAID, warpID, i, pos)
			}
		}

		if len(pushStack) > 0 {
			top := opens[pushStack[len(pushStack)-1]]
			return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unclosed range_push for event id %d (%d open on stack)",
				s, loc.CTAID, warpID, top.eventIdx, top.eventID, len(pushStack))
		}
		if len(startEndOpen) > 0 {
			ids := make([]uint16, 0, len(startEndOpen))
			for id := range startEndOpen {
				ids = append(ids, id)
			}
			slices.Sort(ids)
			first := opens[startEndOpen[ids[0]][0]]
			return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d) event %d: unclosed range_start for event id %d",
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
			return 0, fmt.Errorf("iket: warp segment %d (cta=%v, warp=%d): warpEndTs %d < warpStartTs %d", s, loc.CTAID, warpID, wlEnd, wlStart)
		}
		if wlStart > 0 || wlEnd > 0 || hasEvTs {
			v.lifetime(WarpLifetime{StartTs: wlStart, EndTs: wlEnd})
		}
	}
	return totalDropped, nil
}

func decodeRawPayload(pt PayloadType, bits uint64) (PayloadType, Payload, error) {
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

func float16ToFloat64(h uint16) float64 {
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

func compareLocations(a, b Location) int {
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

func zero(b []byte) bool {
	for _, x := range b {
		if x != 0 {
			return false
		}
	}
	return true
}
