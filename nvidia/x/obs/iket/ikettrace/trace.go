package ikettrace

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// ErrNoEvents reports a well-formed buffer or trace that recorded no events.

// DropError reports events lost because a buffer segment or ring overflowed.

// MaxEventNameLen is the maximum length in bytes of an IKET event or
// region name, matching CUTLASS's 32-byte limit.
const MaxEventNameLen = 32

// StringTableWarnThreshold is the CUTLASS string-table threshold above
// which wider event-ID encoding is required on device.
const StringTableWarnThreshold = 30

// RangeScope identifies the hardware hierarchy scope of a [Range],
// matching CUTLASS RangeScope values.
type RangeScope int

const (
	ScopeIntraWarp    RangeScope = 0
	ScopeInterWarpCTA RangeScope = 1
	ScopeSM           RangeScope = 2
	ScopeTPC          RangeScope = 4
	ScopeGPC          RangeScope = 8
)

// RangeType identifies the recording mechanism of a [Range],
// matching CUTLASS RangeType values.
type RangeType int

const (
	RangeInvalid    RangeType = 0
	RangeStartEnd   RangeType = 1
	RangePushPop    RangeType = 2
	RangeMultiEvent RangeType = 3
)

// EventPos identifies the position of a recorded event within a range,
// matching CUTLASS EventPos bitflags.
type EventPos uint8

const (
	EventPosNone     EventPos = 0
	EventPosStart    EventPos = 1
	EventPosEnd      EventPos = 2
	EventPosStartEnd EventPos = 4
	EventPosInternal EventPos = 8
)

// LibExt carries optional extension metadata under the top-level "x-lib" key
// when non-zero, keeping the top-level CUTLASS schema keys strict when unset.
type LibExt struct {
	TimerResolutionNs uint64 `json:"timerResolutionNs,omitempty"`
	Rank              int    `json:"rank,omitempty"`
	LocationRanks     []int  `json:"locationRanks,omitempty"`
	ToleranceNs       uint64 `json:"toleranceNs,omitempty"`
	Flags             uint32 `json:"flags,omitempty"`
	PID               uint64 `json:"pid,omitempty"`
	Generation        uint64 `json:"generation,omitempty"`
	DeviceID          *int   `json:"deviceId,omitempty"`
}

// Meta holds top-level format version metadata emitted by CUTLASS run-iket.
type Meta struct {
	Version int `json:"version"`
}

// ClusterCoord holds 3D cluster coordinates in a [Launch].
type ClusterCoord struct {
	X int `json:"x"`
	Y int `json:"y"`
	Z int `json:"z"`
}

// Trace is an in-kernel event trace JSON document matching CUTLASS
// run-iket's iket_pid_<pid>.trace.json schema.
type Trace struct {
	Meta              *Meta               `json:"meta,omitempty"`
	StringTable       []string            `json:"stringTable"`
	LocationTable     []Location          `json:"locationTable"`
	Launches          []Launch            `json:"launches"`
	GraphLaunches     map[string][]Launch `json:"graphLaunches,omitempty"`
	XLib              *LibExt             `json:"x-lib,omitempty"`
	TimerResolutionNs uint64              `json:"-"`
	Flags             uint32              `json:"-"`
}

// Location identifies a hardware (SM, TPC, GPC, CTA 3D coordinate, warp)
// tuple in a [Trace] locationTable. Rank is an optional multi-GPU rank
// index persisted in [LibExt] when non-zero.
type Location struct {
	SMID   int    `json:"smId"`
	TPCID  int    `json:"tpcId"`
	GPCID  int    `json:"gpcId"`
	CTAID  [3]int `json:"ctaId"`
	WarpID int    `json:"warpId"`
	Rank   int    `json:"-"`
	BlockX int    `json:"-"`
}

// LaunchInfo configures the launch metadata used when converting a
// [*cudaprofile.Trace] or decoding a raw buffer into a [Launch].
type LaunchInfo struct {
	ContextID  int
	GridID     int
	KernelName string
	Grid       [3]int
	Block      [3]int
	Names      map[uint16]string
}

// Launch describes one traced kernel launch in a [Trace].
type Launch struct {
	ContextID           int            `json:"contextId"`
	GridID              int            `json:"gridId"`
	KernelName          string         `json:"kernelName"`
	GridDimX            int            `json:"gridDimX"`
	GridDimY            int            `json:"gridDimY"`
	GridDimZ            int            `json:"gridDimZ"`
	BlockDimX           int            `json:"blockDimX"`
	BlockDimY           int            `json:"blockDimY"`
	BlockDimZ           int            `json:"blockDimZ"`
	EnabledCluster      *ClusterCoord  `json:"enabledCluster,omitempty"`
	SingleClusterActive *int           `json:"singleClusterActive,omitempty"`
	Ranges              []Range        `json:"ranges"`
	Markers             []Marker       `json:"markers"`
	WarpLifetimes       []WarpLifetime `json:"warpLifetimes"`
}

// GridDims returns the 3D grid dimensions [GridDimX, GridDimY, GridDimZ] of l.
func (l Launch) GridDims() [3]int {
	return [3]int{l.GridDimX, l.GridDimY, l.GridDimZ}
}

// BlockDims returns the 3D block dimensions [BlockDimX, BlockDimY, BlockDimZ] of l.
func (l Launch) BlockDims() [3]int {
	return [3]int{l.BlockDimX, l.BlockDimY, l.BlockDimZ}
}

// Range is a timed span in a [Launch].
type Range struct {
	RangeID        int             `json:"rangeId"`
	RangeNameIdx   int             `json:"rangeNameIdx"`
	RangeColor     int             `json:"rangeColor"`
	RangeScope     RangeScope      `json:"rangeScope"`
	RangeType      RangeType       `json:"rangeType"`
	StartTs        uint64          `json:"startTs"`
	EndTs          uint64          `json:"endTs"`
	Cycles         uint64          `json:"cycles,omitempty"`
	InternalEvents []InternalEvent `json:"internalEvents"`
	WarpLocIdxs    []int           `json:"warpLocIdxs"`
	PayloadType    PayloadType     `json:"payloadType,omitempty"`
	PayloadVal     Payload         `json:"payloadVal,omitempty"`
	LocIdx         int             `json:"-"`
}

// PrimaryLocIdx returns the first warp location index in r.WarpLocIdxs, or
// r.LocIdx if r.WarpLocIdxs is empty.
func (r Range) PrimaryLocIdx() int {
	if len(r.WarpLocIdxs) == 0 {
		return r.LocIdx
	}
	return r.WarpLocIdxs[0]
}

// EffectivePayload returns (r.PayloadType, r.PayloadVal) when set on r, or
// falls back to the first internal event with a non-zero payload type (matching
// CUTLASS run-iket, which records range start/push payloads on
// r.InternalEvents[0]).
func (r Range) EffectivePayload() (PayloadType, Payload) {
	if r.PayloadType != PayloadNone && !r.PayloadVal.IsZero() {
		return r.PayloadType, r.PayloadVal
	}
	for _, ie := range r.InternalEvents {
		if ie.PayloadType != PayloadNone && !ie.PayloadVal.IsZero() {
			return ie.PayloadType, ie.PayloadVal
		}
	}
	return PayloadNone, ""
}

// Marker is an instant point event in a [Launch].
type Marker struct {
	MarkerNameIdx int         `json:"markerNameIdx"`
	Timestamp     uint64      `json:"timestamp"`
	Color         int         `json:"color"`
	LocIdx        int         `json:"locIdx"`
	PayloadType   PayloadType `json:"payloadType,omitempty"`
	PayloadVal    Payload     `json:"payloadVal,omitempty"`
}

// WarpLifetime records the earliest and latest timestamp observed on a
// warp in a [Launch].
type WarpLifetime struct {
	StartTs uint64 `json:"startTs"`
	EndTs   uint64 `json:"endTs"`
	LocIdx  int    `json:"locIdx"`
}

// InternalEvent is an internal tracer event in a [Range].
type InternalEvent struct {
	Timestamp   uint64      `json:"timestamp"`
	EventID     int         `json:"eventId"`
	PayloadType PayloadType `json:"payloadType,omitempty"`
	PayloadVal  Payload     `json:"payloadVal,omitempty"`
}

// ValidateName checks that s is a non-empty valid UTF-8 event or region name of
// at most [MaxEventNameLen] bytes without control characters.
func ValidateName(s string) error {
	return validateName("event", s)
}

func validateName(kind, s string) error {
	if s == "" {
		return fmt.Errorf("iket: empty %s name", kind)
	}
	if len(s) > MaxEventNameLen {
		return fmt.Errorf("iket: %s name %q is %d bytes, max %d", kind, s, len(s), MaxEventNameLen)
	}
	if !utf8.ValidString(s) {
		return fmt.Errorf("iket: %s name %q is not valid UTF-8", kind, s)
	}
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return fmt.Errorf("iket: %s name %q contains control byte %#02x", kind, s, s[i])
		}
	}
	return nil
}

// FromSpanTrace converts tr into a [Trace] with a single [Launch].
// Events with Start == End become [Marker] entries; events with End > Start
// become [Range] entries. Linear block indices are decomposed against grid.
func FromSpanTrace(tr *RingTrace, kernelName string, grid, block [3]int, names map[uint16]string) (*Trace, error) {
	return FromSpanTraceWithInfo(tr, LaunchInfo{
		ContextID:  0,
		GridID:     0,
		KernelName: kernelName,
		Grid:       grid,
		Block:      block,
		Names:      names,
	})
}

// FromSpanTraceWithInfo converts tr into a single-launch [Trace] using info.
func FromSpanTraceWithInfo(tr *RingTrace, info LaunchInfo) (*Trace, error) {
	it := &Trace{
		StringTable:   []string{},
		LocationTable: []Location{},
		Launches:      []Launch{},
	}
	if err := it.AppendSpanTraceInfo(tr, info); err != nil {
		return nil, err
	}
	return it, nil
}

// AppendSpanTrace converts tr into a [Launch], deduplicating and interning event
// names and (smId, ctaId, warpId) coordinates into it.StringTable and
// it.LocationTable, and appends the launch to it.Launches.
func (it *Trace) AppendSpanTrace(tr *RingTrace, kernelName string, grid, block [3]int, names map[uint16]string) error {
	return it.AppendSpanTraceInfo(tr, LaunchInfo{
		ContextID:  0,
		GridID:     0,
		KernelName: kernelName,
		Grid:       grid,
		Block:      block,
		Names:      names,
	})
}

// AppendSpanTraceInfo converts tr into a [Launch] using info and appends it to
// it.Launches.
func (it *Trace) AppendSpanTraceInfo(tr *RingTrace, info LaunchInfo) error {
	launch, err := it.buildLaunch(tr, info)
	if err != nil {
		return err
	}
	it.Launches = append(it.Launches, launch)
	return nil
}

// AppendGraphSpanTrace converts tr into a [Launch], interns event names and
// coordinates into it.StringTable and it.LocationTable, and appends the launch
// to it.GraphLaunches under key "graph_exec_<graphNodeID>:0".
func (it *Trace) AppendGraphSpanTrace(graphNodeID int, tr *RingTrace, kernelName string, grid, block [3]int, names map[uint16]string) error {
	if it == nil {
		return errors.New("iket: nil trace")
	}
	if graphNodeID < 0 {
		return fmt.Errorf("iket: negative graphID %d", graphNodeID)
	}
	key := fmt.Sprintf("graph_exec_%d:0", graphNodeID)
	return it.AppendGraphSpanTraceInfo(key, tr, LaunchInfo{
		ContextID:  0,
		GridID:     0,
		KernelName: kernelName,
		Grid:       grid,
		Block:      block,
		Names:      names,
	})
}

// AppendGraphSpanTraceInfo converts tr into a [Launch] using info and appends
// it to it.GraphLaunches[graphKey].
func (it *Trace) AppendGraphSpanTraceInfo(graphKey string, tr *RingTrace, info LaunchInfo) error {
	if it == nil {
		return errors.New("iket: nil trace")
	}
	if strings.TrimSpace(graphKey) == "" {
		return errors.New("iket: empty graphLaunches key")
	}
	launch, err := it.buildLaunch(tr, info)
	if err != nil {
		return err
	}
	if it.GraphLaunches == nil {
		it.GraphLaunches = make(map[string][]Launch)
	}
	it.GraphLaunches[graphKey] = append(it.GraphLaunches[graphKey], launch)
	return nil
}

func (it *Trace) buildLaunch(t *RingTrace, info LaunchInfo) (Launch, error) {
	if it == nil {
		return Launch{}, errors.New("iket: nil trace")
	}
	if t == nil {
		return Launch{}, errors.New("iket: nil span trace")
	}
	if len(t.Events) == 0 && t.Dropped == 0 {
		return Launch{}, ErrNoEvents
	}
	if info.KernelName == "" {
		return Launch{}, errors.New("iket: empty kernel name")
	}
	if info.ContextID < 0 {
		return Launch{}, fmt.Errorf("iket: negative contextId %d", info.ContextID)
	}
	if info.GridID < 0 {
		return Launch{}, fmt.Errorf("iket: negative gridId %d", info.GridID)
	}
	if info.Grid[0] <= 0 || info.Grid[1] <= 0 || info.Grid[2] <= 0 {
		return Launch{}, fmt.Errorf("iket: invalid grid dimensions %v", info.Grid)
	}
	if info.Block[0] <= 0 || info.Block[1] <= 0 || info.Block[2] <= 0 {
		return Launch{}, fmt.Errorf("iket: invalid block dimensions %v", info.Block)
	}

	stringTable := slices.Clone(it.StringTable)
	stringIdx := make(map[string]int, len(stringTable))
	for i, s := range stringTable {
		stringIdx[s] = i
	}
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

	locTable := slices.Clone(it.LocationTable)
	locIdxMap := make(map[Location]int, len(locTable))
	for i, loc := range locTable {
		locIdxMap[loc] = i
	}
	internLoc := func(sm uint32, linearBlock uint32, warp uint16) int {
		gx := uint32(info.Grid[0])
		gy := uint32(info.Grid[1])
		bx := int(linearBlock % gx)
		by := int((linearBlock / gx) % gy)
		bz := int(linearBlock / (gx * gy))
		loc := Location{
			SMID:   int(sm),
			TPCID:  0,
			GPCID:  0,
			CTAID:  [3]int{bx, by, bz},
			WarpID: int(warp),
			BlockX: bx,
		}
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
		GridDimX:      info.Grid[0],
		GridDimY:      info.Grid[1],
		GridDimZ:      info.Grid[2],
		BlockDimX:     info.Block[0],
		BlockDimY:     info.Block[1],
		BlockDimZ:     info.Block[2],
		Ranges:        []Range{},
		Markers:       []Marker{},
		WarpLifetimes: []WarpLifetime{},
	}

	type span struct {
		minStart uint64
		maxEnd   uint64
	}
	lifetimes := make(map[int]span)
	var warpLocOrder []int

	for _, e := range t.Events {
		name, ok := info.Names[e.ID]
		if !ok || name == "" {
			name = "id_" + strconv.Itoa(int(e.ID))
		}
		nameIdx, err := internString(name)
		if err != nil {
			return Launch{}, err
		}
		locIdx := internLoc(e.SM, e.Block, e.Warp)
		if cur, ok := lifetimes[locIdx]; !ok {
			lifetimes[locIdx] = span{minStart: e.Start, maxEnd: e.End}
			warpLocOrder = append(warpLocOrder, locIdx)
		} else {
			cur.minStart = min(cur.minStart, e.Start)
			cur.maxEnd = max(cur.maxEnd, e.End)
			lifetimes[locIdx] = cur
		}
		if e.IsMarker() {
			launch.Markers = append(launch.Markers, Marker{
				MarkerNameIdx: nameIdx,
				Timestamp:     e.Start,
				Color:         0,
				LocIdx:        locIdx,
			})
		} else {
			launch.Ranges = append(launch.Ranges, Range{
				RangeID:        len(launch.Ranges),
				RangeNameIdx:   nameIdx,
				RangeColor:     0,
				RangeScope:     ScopeIntraWarp,
				RangeType:      RangeStartEnd,
				StartTs:        e.Start,
				EndTs:          e.End,
				InternalEvents: []InternalEvent{},
				WarpLocIdxs:    []int{locIdx},
				LocIdx:         locIdx,
			})
		}
	}

	for _, locIdx := range warpLocOrder {
		sp := lifetimes[locIdx]
		launch.WarpLifetimes = append(launch.WarpLifetimes, WarpLifetime{
			StartTs: sp.minStart,
			EndTs:   sp.maxEnd,
			LocIdx:  locIdx,
		})
	}

	if stringTable == nil {
		stringTable = []string{}
	}
	if locTable == nil {
		locTable = []Location{}
	}
	it.StringTable = stringTable
	it.LocationTable = locTable
	return launch, nil
}

// WriteSpanTrace converts tr to a [Trace] and encodes it as IKET trace JSON to w.
func WriteSpanTrace(w io.Writer, tr *RingTrace, kernelName string, grid, block [3]int, names map[uint16]string) error {
	it, err := FromSpanTrace(tr, kernelName, grid, block, names)
	if err != nil {
		return err
	}
	return it.WriteJSON(w)
}

// WriteTrace validates it and writes it as indented IKET trace JSON to w.
func WriteTrace(w io.Writer, it *Trace) error {
	return it.WriteJSON(w)
}

func validateRangeScope(s RangeScope) error {
	switch s {
	case ScopeIntraWarp, ScopeInterWarpCTA, ScopeSM, ScopeTPC, ScopeGPC:
		return nil
	default:
		return fmt.Errorf("iket: invalid rangeScope %d", s)
	}
}

func validateRangeType(t RangeType) error {
	switch t {
	case RangeInvalid, RangeStartEnd, RangePushPop, RangeMultiEvent:
		return nil
	default:
		return fmt.Errorf("iket: invalid rangeType %d", t)
	}
}

// Validate checks internal table indices, dimensions, and timestamp invariants
// of it.
func (it *Trace) Validate() error {
	if it == nil {
		return errors.New("iket: nil trace")
	}
	for i, s := range it.StringTable {
		if err := validateName(fmt.Sprintf("stringTable[%d]", i), s); err != nil {
			return err
		}
	}
	for i, loc := range it.LocationTable {
		if loc.Rank < 0 || loc.SMID < 0 || loc.TPCID < 0 || loc.GPCID < 0 ||
			loc.CTAID[0] < 0 || loc.CTAID[1] < 0 || loc.CTAID[2] < 0 || loc.WarpID < 0 {
			return fmt.Errorf("iket: locationTable[%d] has negative coordinate %+v", i, loc)
		}
	}
	if it.XLib != nil && len(it.XLib.LocationRanks) > 0 && len(it.XLib.LocationRanks) != len(it.LocationTable) {
		return fmt.Errorf("iket: x-lib.locationRanks length %d does not match locationTable length %d",
			len(it.XLib.LocationRanks), len(it.LocationTable))
	}
	checkLaunch := func(prefix string, l Launch) error {
		if l.KernelName == "" {
			return fmt.Errorf("iket: %s has empty kernelName", prefix)
		}
		if l.ContextID < 0 {
			return fmt.Errorf("iket: %s has negative contextId %d", prefix, l.ContextID)
		}
		if l.GridID < 0 {
			return fmt.Errorf("iket: %s has negative gridId %d", prefix, l.GridID)
		}
		if l.GridDimX <= 0 || l.GridDimY <= 0 || l.GridDimZ <= 0 {
			return fmt.Errorf("iket: %s has invalid grid %v", prefix, l.GridDims())
		}
		if l.BlockDimX <= 0 || l.BlockDimY <= 0 || l.BlockDimZ <= 0 {
			return fmt.Errorf("iket: %s has invalid block %v", prefix, l.BlockDims())
		}
		for i, r := range l.Ranges {
			if r.RangeID < 0 {
				return fmt.Errorf("iket: %s ranges[%d] has negative rangeId %d", prefix, i, r.RangeID)
			}
			if err := validateRangeScope(r.RangeScope); err != nil {
				return fmt.Errorf("iket: %s ranges[%d]: %w", prefix, i, err)
			}
			if err := validateRangeType(r.RangeType); err != nil {
				return fmt.Errorf("iket: %s ranges[%d]: %w", prefix, i, err)
			}
			if len(r.WarpLocIdxs) == 0 {
				return fmt.Errorf("iket: %s ranges[%d] warpLocIdxs is empty", prefix, i)
			}
			for k, locIdx := range r.WarpLocIdxs {
				if locIdx < 0 || locIdx >= len(it.LocationTable) {
					return fmt.Errorf("iket: %s ranges[%d] warpLocIdxs[%d]=%d out of range [0, %d)", prefix, i, k, locIdx, len(it.LocationTable))
				}
			}
			if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(it.StringTable) {
				return fmt.Errorf("iket: %s ranges[%d] rangeNameIdx %d out of range [0, %d)", prefix, i, r.RangeNameIdx, len(it.StringTable))
			}
			if r.EndTs < r.StartTs {
				return fmt.Errorf("iket: %s ranges[%d] endTs %d < startTs %d", prefix, i, r.EndTs, r.StartTs)
			}
			if err := validatePayload(r.PayloadType, r.PayloadVal); err != nil {
				return fmt.Errorf("iket: %s ranges[%d]: %w", prefix, i, err)
			}
			for k, ie := range r.InternalEvents {
				if ie.EventID < 0 {
					return fmt.Errorf("iket: %s ranges[%d] internalEvents[%d] has negative eventId %d", prefix, i, k, ie.EventID)
				}
				if err := validatePayload(ie.PayloadType, ie.PayloadVal); err != nil {
					return fmt.Errorf("iket: %s ranges[%d] internalEvents[%d]: %w", prefix, i, k, err)
				}
			}
		}
		for i, m := range l.Markers {
			if m.LocIdx < 0 || m.LocIdx >= len(it.LocationTable) {
				return fmt.Errorf("iket: %s markers[%d] locIdx %d out of range [0, %d)", prefix, i, m.LocIdx, len(it.LocationTable))
			}
			if m.MarkerNameIdx < 0 || m.MarkerNameIdx >= len(it.StringTable) {
				return fmt.Errorf("iket: %s markers[%d] markerNameIdx %d out of range [0, %d)", prefix, i, m.MarkerNameIdx, len(it.StringTable))
			}
			if err := validatePayload(m.PayloadType, m.PayloadVal); err != nil {
				return fmt.Errorf("iket: %s markers[%d]: %w", prefix, i, err)
			}
		}
		for i, wl := range l.WarpLifetimes {
			if wl.LocIdx < 0 || wl.LocIdx >= len(it.LocationTable) {
				return fmt.Errorf("iket: %s warpLifetimes[%d] locIdx %d out of range [0, %d)", prefix, i, wl.LocIdx, len(it.LocationTable))
			}
			if wl.EndTs < wl.StartTs {
				return fmt.Errorf("iket: %s warpLifetimes[%d] endTs %d < startTs %d", prefix, i, wl.EndTs, wl.StartTs)
			}
		}
		return nil
	}
	for i, l := range it.Launches {
		if err := checkLaunch(fmt.Sprintf("launches[%d]", i), l); err != nil {
			return err
		}
	}
	graphKeys := make([]string, 0, len(it.GraphLaunches))
	for k := range it.GraphLaunches {
		graphKeys = append(graphKeys, k)
	}
	slices.Sort(graphKeys)
	for _, k := range graphKeys {
		if strings.TrimSpace(k) == "" {
			return errors.New("iket: graphLaunches has empty key")
		}
		gls := it.GraphLaunches[k]
		if len(gls) == 0 {
			return fmt.Errorf("iket: graphLaunches[%q] has no launches", k)
		}
		for li, l := range gls {
			if err := checkLaunch(fmt.Sprintf("graphLaunches[%q][%d]", k, li), l); err != nil {
				return err
			}
		}
	}
	return nil
}

func (it *Trace) orderedAllLaunches() []Launch {
	var all []Launch
	all = append(all, it.Launches...)
	if len(it.GraphLaunches) > 0 {
		keys := make([]string, 0, len(it.GraphLaunches))
		for k := range it.GraphLaunches {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			all = append(all, it.GraphLaunches[k]...)
		}
	}
	return all
}

// A RegionSummary aggregates timing or marker counts for one named region
// across a [Trace].
type RegionSummary struct {
	Name       string
	Ranges     int
	Markers    int
	MinDurNs   uint64
	P50DurNs   uint64
	MaxDurNs   uint64
	TotalDurNs uint64
}

// SummarizeRegions aggregates every range and marker across all launches and
// graph launches in it by region name, returning summaries sorted
// lexicographically by Name.
func (it *Trace) SummarizeRegions() ([]RegionSummary, error) {
	if err := it.Validate(); err != nil {
		return nil, err
	}
	type accum struct {
		durs    []uint64
		markers int
	}
	byName := make(map[string]*accum)
	get := func(name string) *accum {
		a, ok := byName[name]
		if !ok {
			a = &accum{}
			byName[name] = a
		}
		return a
	}
	collect := func(l Launch) {
		for _, r := range l.Ranges {
			a := get(it.StringTable[r.RangeNameIdx])
			a.durs = append(a.durs, r.EndTs-r.StartTs)
		}
		for _, m := range l.Markers {
			a := get(it.StringTable[m.MarkerNameIdx])
			a.markers++
		}
	}
	for _, l := range it.orderedAllLaunches() {
		collect(l)
	}
	out := make([]RegionSummary, 0, len(byName))
	for name, a := range byName {
		s := RegionSummary{
			Name:    name,
			Ranges:  len(a.durs),
			Markers: a.markers,
		}
		if len(a.durs) > 0 {
			slices.Sort(a.durs)
			s.MinDurNs = a.durs[0]
			s.P50DurNs = a.durs[len(a.durs)/2]
			s.MaxDurNs = a.durs[len(a.durs)-1]
			for _, d := range a.durs {
				s.TotalDurNs += d
			}
		}
		out = append(out, s)
	}
	slices.SortFunc(out, func(a, b RegionSummary) int {
		return cmp.Compare(a.Name, b.Name)
	})
	return out, nil
}

func (it *Trace) syncXLibForWrite() {
	hasRank := false
	for _, loc := range it.LocationTable {
		if loc.Rank > 0 {
			hasRank = true
			break
		}
	}
	if it.TimerResolutionNs == 0 && !hasRank {
		if it.XLib != nil {
			it.XLib.TimerResolutionNs = 0
			it.XLib.LocationRanks = nil
			if it.XLib.Rank == 0 && it.XLib.ToleranceNs == 0 {
				it.XLib = nil
			}
		}
		return
	}
	if it.XLib == nil {
		it.XLib = &LibExt{}
	}
	it.XLib.TimerResolutionNs = it.TimerResolutionNs
	if hasRank {
		ranks := make([]int, len(it.LocationTable))
		for i, loc := range it.LocationTable {
			ranks[i] = loc.Rank
		}
		it.XLib.LocationRanks = ranks
	} else {
		it.XLib.LocationRanks = nil
	}
}

func (it *Trace) syncXLibAfterParse() error {
	for i := range it.LocationTable {
		it.LocationTable[i].BlockX = it.LocationTable[i].CTAID[0]
	}
	for i := range it.Launches {
		for j := range it.Launches[i].Ranges {
			if len(it.Launches[i].Ranges[j].WarpLocIdxs) > 0 {
				it.Launches[i].Ranges[j].LocIdx = it.Launches[i].Ranges[j].WarpLocIdxs[0]
			}
		}
	}
	for k, gls := range it.GraphLaunches {
		for i := range gls {
			for j := range gls[i].Ranges {
				if len(gls[i].Ranges[j].WarpLocIdxs) > 0 {
					gls[i].Ranges[j].LocIdx = gls[i].Ranges[j].WarpLocIdxs[0]
				}
			}
		}
		it.GraphLaunches[k] = gls
	}
	if it.XLib == nil {
		return nil
	}
	if it.XLib.TimerResolutionNs > 0 && it.TimerResolutionNs == 0 {
		it.TimerResolutionNs = it.XLib.TimerResolutionNs
	}
	if len(it.XLib.LocationRanks) > 0 {
		if len(it.XLib.LocationRanks) != len(it.LocationTable) {
			return fmt.Errorf("iket: x-lib.locationRanks length %d does not match locationTable length %d",
				len(it.XLib.LocationRanks), len(it.LocationTable))
		}
		for i, rnk := range it.XLib.LocationRanks {
			it.LocationTable[i].Rank = rnk
		}
	} else if it.XLib.Rank > 0 {
		for i := range it.LocationTable {
			it.LocationTable[i].Rank = it.XLib.Rank
		}
	}
	return nil
}

func normalizeLaunchSlices(l *Launch) {
	if l.Ranges == nil {
		l.Ranges = []Range{}
	}
	for i := range l.Ranges {
		if l.Ranges[i].InternalEvents == nil {
			l.Ranges[i].InternalEvents = []InternalEvent{}
		}
		if l.Ranges[i].WarpLocIdxs == nil {
			l.Ranges[i].WarpLocIdxs = []int{}
		}
		if len(l.Ranges[i].WarpLocIdxs) > 0 {
			l.Ranges[i].LocIdx = l.Ranges[i].WarpLocIdxs[0]
		}
	}
	if l.Markers == nil {
		l.Markers = []Marker{}
	}
	if l.WarpLifetimes == nil {
		l.WarpLifetimes = []WarpLifetime{}
	}
}

// ParseTrace decodes and validates an IKET JSON trace from r.
func ParseTrace(r io.Reader) (*Trace, error) {
	if r == nil {
		return nil, errors.New("iket: nil reader")
	}
	var it Trace
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&it); err != nil {
		return nil, fmt.Errorf("iket: decode trace: %w", err)
	}
	if err := it.syncXLibAfterParse(); err != nil {
		return nil, err
	}
	if err := it.Validate(); err != nil {
		return nil, err
	}
	return &it, nil
}

// WriteJSON validates it and writes it as indented JSON to w.
func (it *Trace) WriteJSON(w io.Writer) error {
	if err := it.Validate(); err != nil {
		return err
	}
	it.syncXLibForWrite()
	if it.StringTable == nil {
		it.StringTable = []string{}
	}
	if it.LocationTable == nil {
		it.LocationTable = []Location{}
	}
	for i := range it.LocationTable {
		it.LocationTable[i].BlockX = it.LocationTable[i].CTAID[0]
	}
	if it.Launches == nil {
		it.Launches = []Launch{}
	}
	for i := range it.Launches {
		normalizeLaunchSlices(&it.Launches[i])
	}
	for k, gls := range it.GraphLaunches {
		for i := range gls {
			normalizeLaunchSlices(&gls[i])
		}
		it.GraphLaunches[k] = gls
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(it)
}

// ToSpanTrace converts a [Trace] into a [*cudaprofile.Trace] and event-ID name
// table suitable for [cudaprofile.Trace.WriteChromeTrace].
func (it *Trace) ToSpanTrace() (*RingTrace, map[uint16]string) {
	if it == nil {
		return nil, nil
	}
	names := make(map[uint16]string, len(it.StringTable))
	for i, s := range it.StringTable {
		names[uint16(i+1)] = s
	}
	var events []Event
	var maxSM uint32
	collectLaunch := func(l Launch) {
		gx := max(1, l.GridDimX)
		gy := max(1, l.GridDimY)
		blockOf := func(loc Location) uint32 {
			return uint32((loc.CTAID[2]*gy+loc.CTAID[1])*gx + loc.CTAID[0])
		}
		for _, r := range l.Ranges {
			locIdx := r.PrimaryLocIdx()
			if locIdx < 0 || locIdx >= len(it.LocationTable) {
				continue
			}
			loc := it.LocationTable[locIdx]
			blk := blockOf(loc)
			sm := uint32(max(0, loc.SMID))
			if sm > maxSM {
				maxSM = sm
			}
			events = append(events, Event{
				Start: r.StartTs,
				End:   r.EndTs,
				SM:    sm,
				Block: blk,
				Warp:  uint16(max(0, loc.WarpID)),
				ID:    uint16(r.RangeNameIdx + 1),
			})
		}
		for _, m := range l.Markers {
			if m.LocIdx < 0 || m.LocIdx >= len(it.LocationTable) {
				continue
			}
			loc := it.LocationTable[m.LocIdx]
			blk := blockOf(loc)
			sm := uint32(max(0, loc.SMID))
			if sm > maxSM {
				maxSM = sm
			}
			events = append(events, Event{
				Start: m.Timestamp,
				End:   m.Timestamp,
				SM:    sm,
				Block: blk,
				Warp:  uint16(max(0, loc.WarpID)),
				ID:    uint16(m.MarkerNameIdx + 1),
			})
		}
	}
	for _, l := range it.orderedAllLaunches() {
		collectLaunch(l)
	}
	slices.SortFunc(events, func(a, b Event) int {
		if a.SM != b.SM {
			return cmp.Compare(a.SM, b.SM)
		}
		if a.Start != b.Start {
			return cmp.Compare(a.Start, b.Start)
		}
		if a.Block != b.Block {
			return cmp.Compare(a.Block, b.Block)
		}
		if a.Warp != b.Warp {
			return cmp.Compare(a.Warp, b.Warp)
		}
		return cmp.Compare(a.ID, b.ID)
	})
	return &RingTrace{
		Config: RingConfig{Rings: int(maxSM) + 1, Capacity: max(1, len(events))},
		Events: events,
	}, names
}

// DAG is a compile-time region dependency graph (*.iket_dag.json).
type DAG struct {
	Name        string    `json:"name"`
	Regions     []string  `json:"regions"`
	Edges       []DAGEdge `json:"edges"`
	XLib        *LibExt   `json:"x-lib,omitempty"`
	ToleranceNs uint64    `json:"-"`
}

// DAGEdge is a directed dependency edge between two named IKET regions.
type DAGEdge struct {
	Source string `json:"source"`
	Target string `json:"target"`
	Label  string `json:"label,omitempty"`
	Via    string `json:"via,omitempty"`
}

// NewDAG constructs an empty compile-time region dependency graph with the
// given name.
func NewDAG(name string) (*DAG, error) {
	if err := validateName("dag", name); err != nil {
		return nil, err
	}
	return &DAG{
		Name:    name,
		Regions: []string{},
		Edges:   []DAGEdge{},
	}, nil
}

// AddEdge appends a directed dependency edge from source to target and records
// both endpoint names in d.Regions in sorted lexicographic order.
func (d *DAG) AddEdge(source, target, label, via string) error {
	if d == nil {
		return errors.New("iket: nil DAG")
	}
	if err := validateName("source region", source); err != nil {
		return err
	}
	if err := validateName("target region", target); err != nil {
		return err
	}
	if !slices.Contains(d.Regions, source) {
		d.Regions = append(d.Regions, source)
	}
	if !slices.Contains(d.Regions, target) {
		d.Regions = append(d.Regions, target)
	}
	slices.Sort(d.Regions)
	d.Edges = append(d.Edges, DAGEdge{
		Source: source,
		Target: target,
		Label:  label,
		Via:    via,
	})
	return nil
}

// Validate checks that d has a valid name, valid region names, and that every
// edge endpoint is present in d.Regions.
func (d *DAG) Validate() error {
	if d == nil {
		return errors.New("iket: nil DAG")
	}
	if err := validateName("dag", d.Name); err != nil {
		return err
	}
	seen := make(map[string]bool, len(d.Regions))
	for i, r := range d.Regions {
		if err := validateName(fmt.Sprintf("regions[%d]", i), r); err != nil {
			return err
		}
		if seen[r] {
			return fmt.Errorf("iket: duplicate region %q in DAG %q", r, d.Name)
		}
		seen[r] = true
	}
	for i, e := range d.Edges {
		if err := validateName(fmt.Sprintf("edges[%d].source", i), e.Source); err != nil {
			return err
		}
		if err := validateName(fmt.Sprintf("edges[%d].target", i), e.Target); err != nil {
			return err
		}
		if !seen[e.Source] {
			return fmt.Errorf("iket: edges[%d] source %q not in regions", i, e.Source)
		}
		if !seen[e.Target] {
			return fmt.Errorf("iket: edges[%d] target %q not in regions", i, e.Target)
		}
	}
	return nil
}

// WriteJSON validates d and writes it as indented JSON to w with Regions
// sorted lexicographically.
func (d *DAG) WriteJSON(w io.Writer) error {
	if err := d.Validate(); err != nil {
		return err
	}
	slices.Sort(d.Regions)
	if d.ToleranceNs > 0 {
		if d.XLib == nil {
			d.XLib = &LibExt{}
		}
		d.XLib.ToleranceNs = d.ToleranceNs
	} else if d.XLib != nil {
		d.XLib.ToleranceNs = 0
		if d.XLib.TimerResolutionNs == 0 && d.XLib.Rank == 0 && len(d.XLib.LocationRanks) == 0 {
			d.XLib = nil
		}
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(d)
}

// ParseDAG decodes and validates an IKET DAG JSON document from r.
func ParseDAG(r io.Reader) (*DAG, error) {
	if r == nil {
		return nil, errors.New("iket: nil reader")
	}
	var d DAG
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&d); err != nil {
		return nil, fmt.Errorf("iket: decode DAG: %w", err)
	}
	if d.XLib != nil && d.XLib.ToleranceNs > 0 && d.ToleranceNs == 0 {
		d.ToleranceNs = d.XLib.ToleranceNs
	}
	if err := d.Validate(); err != nil {
		return nil, err
	}
	return &d, nil
}

// DAGViolationKind classifies a dependency violation reported by [DAG.CheckTrace],
// [DAG.CheckTraceScoped], or [DAG.CheckTraceWithOptions].
type DAGViolationKind string

const (
	// ViolationOrdering indicates a target region started before its paired
	// source region ended (beyond ToleranceNs).
	ViolationOrdering DAGViolationKind = "ordering"
	// ViolationCountMismatch indicates a scope group had differing source and
	// target occurrence counts (including one-sided partial dropout) under
	// positional pairing.
	ViolationCountMismatch DAGViolationKind = "count_mismatch"
	// ViolationUnpairedEdge indicates an edge had zero matched pairs (Count == 0)
	// across the entire trace.
	ViolationUnpairedEdge DAGViolationKind = "unpaired_edge"
)

// A DAGViolation reports a dependency violation on a [DAG] edge: an ordering
// inversion ([ViolationOrdering]), a source/target count mismatch within a
// scope group ([ViolationCountMismatch]), or an edge with zero matched pairs
// across the trace ([ViolationUnpairedEdge]).
type DAGViolation struct {
	Kind        DAGViolationKind
	LaunchIndex int
	Location    Location
	Source      string
	Target      string
	SourceEnd   uint64
	TargetStart uint64
	SourceCount int
	TargetCount int
	PayloadVal  Payload
}

// A DAGEdgeSummary summarizes the observed handoff latency (Target.StartTs - Source.EndTs)
// across matched (Source, Target) pairs on the same location in a [Trace].
type DAGEdgeSummary struct {
	Source     string
	Target     string
	Label      string
	Via        string
	Count      int
	Violations int
	MinGapNs   int64
	MaxGapNs   int64
	TotalGapNs int64
}

// CheckTrace checks a [Trace] against the dependency edges of d at
// [ScopeWarp]. It fails closed by reporting [ViolationOrdering] when a target
// starts before its paired source ends (beyond d.ToleranceNs),
// [ViolationCountMismatch] when a warp records unequal source and target counts
// or a CTA suffers partial dropout on an intra-CTA edge, and
// [ViolationUnpairedEdge] when an edge has Count == 0 across the entire trace.
// Cross-CTA edges whose endpoints live on disjoint CTAs and carry payloads are
// automatically evaluated at [ScopeGrid] paired by payload.
func (d *DAG) CheckTrace(it *Trace) ([]DAGEdgeSummary, []DAGViolation, error) {
	return d.CheckTraceWithOptions(it, DAGCheckOptions{
		Scope:       ScopeWarp,
		ToleranceNs: d.ToleranceNs,
	})
}

// OrderedAllLaunches returns Launches and GraphLaunches in deterministic order.
func (it *Trace) OrderedAllLaunches() []Launch { return it.orderedAllLaunches() }
