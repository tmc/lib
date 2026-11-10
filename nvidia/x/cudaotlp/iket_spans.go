package cudaotlp

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

// DefaultGlobaltimerResolutionNs is the architectural resolution (32 ns) of the
// PTX %globaltimer register on Hopper and Blackwell GPUs.
const DefaultGlobaltimerResolutionNs uint64 = 32

// UnresolvedStageMultiplier is the minimum multiple of TickResolutionNs
// required for an IKET stage's duration to be considered resolved (4x = 128 ns
// at 32 ns resolution).
const UnresolvedStageMultiplier uint64 = 4

// clockCalibration is the internal representation of
// nvidia/x/cudaprofile/iket.ClockCalibration extracted by coerceClockCalibration.
type clockCalibration struct {
	Rank           int
	HostBaseNs     uint64
	DeviceBaseNs   uint64
	OffsetNs       int64
	UncertaintyNs  uint64
	Scale          float64
	TimerTickNs    uint64
	MinRoundTripNs uint64
	Samples        int
}

func (c clockCalibration) Validate() error {
	if c.Rank < 0 {
		return fmt.Errorf("cudaotlp: negative calibration rank %d", c.Rank)
	}
	if math.IsNaN(c.Scale) || math.IsInf(c.Scale, 0) || c.Scale < 0 {
		return fmt.Errorf("cudaotlp: invalid clock calibration scale %v", c.Scale)
	}
	return nil
}

func (c clockCalibration) effectiveScale() float64 {
	if c.Scale == 0 || math.IsNaN(c.Scale) || math.IsInf(c.Scale, 0) {
		return 1.0
	}
	return c.Scale
}

func (c clockCalibration) effectiveOffsetNs() int64 {
	if c.OffsetNs != 0 {
		return c.OffsetNs
	}
	return int64(c.HostBaseNs) - int64(c.DeviceBaseNs)
}

func (c clockCalibration) effectiveHostBaseNs() (uint64, int64) {
	if c.OffsetNs != 0 {
		baseSigned := int64(c.DeviceBaseNs) + c.OffsetNs
		if baseSigned < 0 {
			return 0, baseSigned
		}
		return uint64(baseSigned), baseSigned
	}
	return c.HostBaseNs, int64(c.HostBaseNs)
}

func (c clockCalibration) MapTimestamp(deviceTs uint64) uint64 {
	if c.Scale == 0 && c.HostBaseNs == 0 && c.DeviceBaseNs == 0 && c.OffsetNs == 0 {
		return deviceTs
	}
	scale := c.effectiveScale()
	hostBaseU, hostBaseSigned := c.effectiveHostBaseNs()
	if c.OffsetNs != 0 && hostBaseSigned < 0 {
		delta := float64(int64(deviceTs)-int64(c.DeviceBaseNs)) * scale
		mapped := float64(hostBaseSigned) + delta
		if mapped <= 0 {
			return 0
		}
		return uint64(math.Round(mapped))
	}
	if deviceTs >= c.DeviceBaseNs {
		diff := deviceTs - c.DeviceBaseNs
		if scale == 1.0 {
			return hostBaseU + diff
		}
		return hostBaseU + uint64(math.Round(float64(diff)*scale))
	}
	diff := c.DeviceBaseNs - deviceTs
	var scaled uint64
	if scale == 1.0 {
		scaled = diff
	} else {
		scaled = uint64(math.Round(float64(diff) * scale))
	}
	if scaled >= hostBaseU {
		return 0
	}
	return hostBaseU - scaled
}

func (c clockCalibration) applyToAttrs(dst map[string]any) {
	if dst == nil {
		return
	}
	hostBase, _ := c.effectiveHostBaseNs()
	dst["clock.rank"] = c.Rank
	dst["clock.offset_ns"] = c.effectiveOffsetNs()
	dst["clock.uncertainty_ns"] = int64(c.UncertaintyNs)
	dst["clock.scale"] = c.effectiveScale()
	dst["clock.host_base_ns"] = int64(hostBase)
	dst["clock.device_base_ns"] = int64(c.DeviceBaseNs)
	dst["offset_ns"] = c.effectiveOffsetNs()
	dst["uncertainty_ns"] = int64(c.UncertaintyNs)
	if c.TimerTickNs > 0 {
		dst["clock.timer_tick_ns"] = int64(c.TimerTickNs)
	}
	if c.MinRoundTripNs > 0 {
		dst["clock.min_rtt_ns"] = int64(c.MinRoundTripNs)
	}
	if c.Samples > 0 {
		dst["clock.samples"] = c.Samples
	}
}

// StageSpan describes a single Intra-Kernel Execution Telemetry (IKET) stage
// interval on a specific (SM, block/CTA, warp).
type StageSpan struct {
	StageName        string `json:"stage_name"`
	RegionID         int    `json:"region_id"`
	StartTick        uint64 `json:"start_tick"`
	EndTick          uint64 `json:"end_tick"`
	StartNs          uint64 `json:"start_ns"`
	EndNs            uint64 `json:"end_ns"`
	DurationNs       uint64 `json:"duration_ns"`
	Cycles           uint64 `json:"cycles,omitempty"`
	SMID             int    `json:"sm_id"`
	WarpID           int    `json:"warp_id"`
	BlockID          int    `json:"block_id"`
	Rank             int    `json:"rank"`
	TickResolutionNs uint64 `json:"tick_resolution_ns"`
	Unresolved       bool   `json:"unresolved"`
}

// StageSummary aggregates per-stage latency percentiles, warp skew, critical
// path share, and timer resolution flag across an IKET trace.
type StageSummary struct {
	StageName           string  `json:"stage_name"`
	RegionID            int     `json:"region_id"`
	Ranges              int     `json:"ranges"`
	Markers             int     `json:"markers"`
	MinDurNs            uint64  `json:"min_dur_ns"`
	P50DurNs            uint64  `json:"p50_dur_ns"`
	P99DurNs            uint64  `json:"p99_dur_ns"`
	MaxDurNs            uint64  `json:"max_dur_ns"`
	TotalDurNs          uint64  `json:"total_dur_ns"`
	CyclesP50           uint64  `json:"cycles_p50,omitempty"`
	CyclesMax           uint64  `json:"cycles_max,omitempty"`
	EffectiveSMClockGHz float64 `json:"effective_sm_clock_ghz,omitempty"`
	WarpSkewNs          uint64  `json:"warp_skew_ns"`
	CriticalPathShare   float64 `json:"critical_path_share"`
	TickResolutionNs    uint64  `json:"tick_resolution_ns"`
	Unresolved          bool    `json:"unresolved"`

	// PayloadCount, PayloadMin, PayloadP50, and PayloadMax summarize the
	// numeric payloads of the markers recorded with the stage's region ID,
	// as iket_mark(prof, id, v) records a register value inside stage id.
	// Pointer and FP4/FP8 bit-pattern payloads are not numeric.
	PayloadCount int     `json:"payload_count,omitempty"`
	PayloadMin   float64 `json:"payload_min,omitempty"`
	PayloadP50   float64 `json:"payload_p50,omitempty"`
	PayloadMax   float64 `json:"payload_max,omitempty"`
}

// IKETTrace is the canonical JSON-compatible representation of a decoded
// intra-kernel trace (nvidia/x/cudaprofile/iket.Trace). Callers may pass either
// *IKETTrace, *iket.Trace, []StageSpan, or raw JSON bytes to [IKETChildSpans],
// [AppendIKETChildSpans], and [SummarizeIKETStages].
type IKETTrace struct {
	SchemaVersion     string                `json:"schema_version"`
	Launches          map[string]IKETLaunch `json:"launches"`
	RegionTable       map[int]string        `json:"region_table"`
	LocationTable     map[int]IKETLocation  `json:"location_table"`
	TimerResolutionNs uint64                `json:"timer_resolution_ns,omitempty"`
}

// IKETLaunch holds the range, marker, and warp lifetime events recorded for a
// single kernel launch.
type IKETLaunch struct {
	LaunchID      int                `json:"launch_id"`
	GridID        int                `json:"grid_id,omitempty"`
	KernelName    string             `json:"kernel_name"`
	Ranges        []IKETRange        `json:"ranges"`
	Markers       []IKETMarker       `json:"markers"`
	WarpLifetimes []IKETWarpLifetime `json:"warp_lifetimes,omitempty"`
}

// IKETRange represents a paired start/end stage interval in an IKET trace.
type IKETRange struct {
	LocationID     int                 `json:"location_id"`
	StartTs        uint64              `json:"start_ts"`
	EndTs          uint64              `json:"end_ts"`
	DurNs          uint64              `json:"dur_ns"`
	Cycles         uint64              `json:"cycles,omitempty"`
	RegionID       int                 `json:"region_id"`
	InternalEvents []IKETInternalEvent `json:"internal_events,omitempty"`
	PayloadType    int                 `json:"payload_type,omitempty"`
	PayloadVal     string              `json:"payload_val,omitempty"`
}

// IKETInternalEvent represents an internal tracer event within an [IKETRange]
// (such as "smem_flush_start" or "smem_flush_end").
type IKETInternalEvent struct {
	Timestamp   uint64 `json:"timestamp"`
	EventID     int    `json:"event_id"`
	Name        string `json:"name,omitempty"`
	PayloadType int    `json:"payload_type,omitempty"`
	PayloadVal  string `json:"payload_val,omitempty"`
}

// IKETWarpLifetime records the earliest and latest timestamp observed on a
// warp in an [IKETLaunch] (from iket_warp_begin and iket_warp_end).
type IKETWarpLifetime struct {
	LocationID int    `json:"location_id"`
	StartTs    uint64 `json:"start_ts"`
	EndTs      uint64 `json:"end_ts"`
}

// IKETLocation identifies the hardware execution coordinates of an IKET track.
type IKETLocation struct {
	Cluster       int  `json:"cluster"`
	Block         int  `json:"block"`
	BlockY        int  `json:"block_y,omitempty"`
	BlockZ        int  `json:"block_z,omitempty"`
	Coordinates3D bool `json:"coordinates_3d,omitempty"`
	SM            int  `json:"sm"`
	Warp          int  `json:"warp"`
	Rank          int  `json:"rank,omitempty"`
}

// IKETMarker represents an instantaneous marker event in an IKET trace.
type IKETMarker struct {
	LocationID  int    `json:"location_id"`
	Timestamp   uint64 `json:"ts"`
	RegionID    int    `json:"region_id"`
	PayloadType int    `json:"payload_type,omitempty"`
	PayloadVal  string `json:"payload_val,omitempty"`
}

// IKETOptions configures OTLP child span synthesis for IKET stage spans.
type IKETOptions struct {
	// TickResolutionNs overrides the trace's timer resolution (default 32 ns).
	// Stages with P50DurNs < 4*TickResolutionNs (or individual spans with
	// duration < 4*TickResolutionNs) are marked unresolved=true.
	TickResolutionNs uint64

	// Pass sets the pass attribute on emitted IKET child spans (default "iket").
	Pass string

	// Engine sets the engine attribute on emitted IKET child spans.
	Engine string

	// Concurrency sets the concurrency attribute on emitted IKET child spans.
	Concurrency int

	// CaptureID sets the capture_id attribute on emitted IKET child spans.
	CaptureID string

	// CriticalPathMakespanNs, when > 0, overrides the denominator used for
	// CriticalPathShare calculation.
	CriticalPathMakespanNs uint64

	// CriticalPathRegions optionally weights or restricts critical-path share
	// calculation to specific stage names.
	CriticalPathRegions map[string]bool

	// Edges links each consumer stage span to its producer stage span.
	// See [IKETEdge] and [IKETDAGAttrs].
	Edges []IKETEdge
}

func (o *IKETOptions) edges() ([]IKETEdge, error) {
	if o == nil {
		return nil, nil
	}
	for _, e := range o.Edges {
		if err := e.validate(); err != nil {
			return nil, err
		}
	}
	return o.Edges, nil
}

// CoerceIKETTrace converts a decoded trace (*IKETTrace, IKETTrace, *iket.Trace,
// []StageSpan, []byte JSON, or io.Reader) into an [*IKETTrace].
// It validates every stage interval and returns [ErrInvertedStageSpan] if any
// interval has End < Start.
func CoerceIKETTrace(src any) (*IKETTrace, error) {
	if src == nil {
		return nil, fmt.Errorf("cudaotlp: nil iket trace")
	}
	switch v := src.(type) {
	case *IKETTrace:
		if v == nil {
			return nil, fmt.Errorf("cudaotlp: nil *IKETTrace")
		}
		if err := validateIKETTrace(v); err != nil {
			return nil, err
		}
		return v, nil
	case IKETTrace:
		if err := validateIKETTrace(&v); err != nil {
			return nil, err
		}
		return &v, nil
	case []StageSpan:
		return stageSpansToTrace(v)
	case []byte:
		return decodeIKETJSON(v)
	case io.Reader:
		raw, err := io.ReadAll(v)
		if err != nil {
			return nil, fmt.Errorf("cudaotlp: read iket trace: %w", err)
		}
		return decodeIKETJSON(raw)
	}

	// Reflect-inspect struct or pointer to struct (such as *iket.Trace) before
	// JSON round-trip so unexported/json:"-" fields like TimerResolutionNs,
	// Range.LocIdx, and Location.Rank are preserved and inverted ranges are
	// caught immediately.
	rv := reflect.ValueOf(src)
	if rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return nil, fmt.Errorf("cudaotlp: nil iket trace pointer")
		}
		rv = rv.Elem()
	}
	if rv.Kind() != reflect.Struct {
		return nil, fmt.Errorf("cudaotlp: unsupported iket trace type %T", src)
	}

	if t, ok, err := coerceCUTLASSTraceReflect(rv); ok || err != nil {
		return t, err
	}

	var timerRes uint64
	if f := rv.FieldByName("TimerResolutionNs"); f.IsValid() && f.CanUint() {
		timerRes = f.Uint()
	}
	ranks := make(map[int]int)
	if locField := rv.FieldByName("LocationTable"); locField.IsValid() && locField.Kind() == reflect.Map {
		iter := locField.MapRange()
		for iter.Next() {
			k := iter.Key()
			val := iter.Value()
			if k.CanInt() && val.Kind() == reflect.Struct {
				if rf := val.FieldByName("Rank"); rf.IsValid() && rf.CanInt() {
					ranks[int(k.Int())] = int(rf.Int())
				}
			}
		}
	}

	raw, err := json.Marshal(src)
	if err != nil {
		return nil, fmt.Errorf("cudaotlp: marshal iket trace %T: %w", src, err)
	}
	t, err := decodeIKETJSON(raw)
	if err != nil {
		return nil, err
	}
	if t.TimerResolutionNs == 0 && timerRes > 0 {
		t.TimerResolutionNs = timerRes
	}
	for locID, rank := range ranks {
		if loc, ok := t.LocationTable[locID]; ok {
			loc.Rank = rank
			t.LocationTable[locID] = loc
		}
	}
	if err := validateIKETTrace(t); err != nil {
		return nil, err
	}
	return t, nil
}

func decodeIKETJSON(raw []byte) (*IKETTrace, error) {
	var probe struct {
		StringTable []string `json:"stringTable"`
	}
	if err := json.Unmarshal(raw, &probe); err == nil && probe.StringTable != nil {
		type cutlassInternalEvent struct {
			Timestamp   uint64          `json:"timestamp"`
			EventID     int             `json:"eventId"`
			PayloadType int             `json:"payloadType"`
			PayloadVal  json.RawMessage `json:"payloadVal"`
		}
		type cutlassRange struct {
			RangeNameIdx   int                    `json:"rangeNameIdx"`
			StartTs        uint64                 `json:"startTs"`
			EndTs          uint64                 `json:"endTs"`
			Cycles         uint64                 `json:"cycles"`
			WarpLocIdxs    []int                  `json:"warpLocIdxs"`
			InternalEvents []cutlassInternalEvent `json:"internalEvents"`
			PayloadType    int                    `json:"payloadType"`
			PayloadVal     json.RawMessage        `json:"payloadVal"`
		}
		type cutlassMarker struct {
			MarkerNameIdx int             `json:"markerNameIdx"`
			Timestamp     uint64          `json:"timestamp"`
			LocIdx        int             `json:"locIdx"`
			PayloadType   int             `json:"payloadType"`
			PayloadVal    json.RawMessage `json:"payloadVal"`
		}
		type cutlassWarpLifetime struct {
			StartTs uint64 `json:"startTs"`
			EndTs   uint64 `json:"endTs"`
			LocIdx  int    `json:"locIdx"`
		}
		type cutlassLaunch struct {
			GridID        int                   `json:"gridId"`
			KernelName    string                `json:"kernelName"`
			Ranges        []cutlassRange        `json:"ranges"`
			Markers       []cutlassMarker       `json:"markers"`
			WarpLifetimes []cutlassWarpLifetime `json:"warpLifetimes"`
		}
		var ct struct {
			StringTable   []string `json:"stringTable"`
			LocationTable []struct {
				SMID   int     `json:"smId"`
				CTAID  *[3]int `json:"ctaId"`
				WarpID int     `json:"warpId"`
			} `json:"locationTable"`
			Launches      []cutlassLaunch            `json:"launches"`
			GraphLaunches map[string][]cutlassLaunch `json:"graphLaunches"`
			XLib          *struct {
				TimerResolutionNs uint64 `json:"timerResolutionNs"`
			} `json:"x-lib"`
		}
		if err := json.Unmarshal(raw, &ct); err != nil {
			return nil, fmt.Errorf("cudaotlp: decode cutlass iket trace json: %w", err)
		}
		t := &IKETTrace{
			SchemaVersion: "1.0.0",
			Launches:      make(map[string]IKETLaunch),
			RegionTable:   make(map[int]string, len(ct.StringTable)),
			LocationTable: make(map[int]IKETLocation, len(ct.LocationTable)),
		}
		if ct.XLib != nil && ct.XLib.TimerResolutionNs > 0 {
			t.TimerResolutionNs = ct.XLib.TimerResolutionNs
		}
		for i, s := range ct.StringTable {
			t.RegionTable[i] = s
		}
		for i, loc := range ct.LocationTable {
			t.LocationTable[i] = IKETLocation{
				Block: 0,
				SM:    loc.SMID,
				Warp:  loc.WarpID,
			}
			if loc.CTAID != nil {
				v := t.LocationTable[i]
				v.Block = loc.CTAID[0]
				v.BlockY = loc.CTAID[1]
				v.BlockZ = loc.CTAID[2]
				v.Coordinates3D = true
				t.LocationTable[i] = v
			}
		}
		rawPayloadStr := func(rm json.RawMessage) string {
			s := strings.TrimSpace(string(rm))
			if s == "" || s == "null" {
				return ""
			}
			var unquoted string
			if err := json.Unmarshal(rm, &unquoted); err == nil {
				return unquoted
			}
			return s
		}
		convertCutlassLaunch := func(key string, launchID int, l cutlassLaunch) {
			var ranges []IKETRange
			for _, r := range l.Ranges {
				locID := 0
				if len(r.WarpLocIdxs) > 0 {
					locID = r.WarpLocIdxs[0]
				}
				var dur uint64
				if r.EndTs >= r.StartTs {
					dur = r.EndTs - r.StartTs
				}
				var ies []IKETInternalEvent
				for _, ie := range r.InternalEvents {
					ies = append(ies, IKETInternalEvent{
						Timestamp:   ie.Timestamp,
						EventID:     ie.EventID,
						PayloadType: ie.PayloadType,
						PayloadVal:  rawPayloadStr(ie.PayloadVal),
					})
				}
				ranges = append(ranges, IKETRange{
					LocationID:     locID,
					StartTs:        r.StartTs,
					EndTs:          r.EndTs,
					DurNs:          dur,
					Cycles:         r.Cycles,
					RegionID:       r.RangeNameIdx,
					InternalEvents: ies,
					PayloadType:    r.PayloadType,
					PayloadVal:     rawPayloadStr(r.PayloadVal),
				})
			}
			var markers []IKETMarker
			for _, m := range l.Markers {
				markers = append(markers, IKETMarker{
					LocationID:  m.LocIdx,
					Timestamp:   m.Timestamp,
					RegionID:    m.MarkerNameIdx,
					PayloadType: m.PayloadType,
					PayloadVal:  rawPayloadStr(m.PayloadVal),
				})
			}
			var lifetimes []IKETWarpLifetime
			for _, wl := range l.WarpLifetimes {
				lifetimes = append(lifetimes, IKETWarpLifetime{
					LocationID: wl.LocIdx,
					StartTs:    wl.StartTs,
					EndTs:      wl.EndTs,
				})
			}
			t.Launches[key] = IKETLaunch{
				LaunchID:      launchID,
				GridID:        l.GridID,
				KernelName:    l.KernelName,
				Ranges:        ranges,
				Markers:       markers,
				WarpLifetimes: lifetimes,
			}
		}
		for li, l := range ct.Launches {
			convertCutlassLaunch(strconv.Itoa(li), li, l)
		}
		if len(ct.GraphLaunches) > 0 {
			gKeys := make([]string, 0, len(ct.GraphLaunches))
			for gk := range ct.GraphLaunches {
				gKeys = append(gKeys, gk)
			}
			sort.Strings(gKeys)
			for _, gk := range gKeys {
				for i, l := range ct.GraphLaunches[gk] {
					key := fmt.Sprintf("graph_%s_%d", gk, i)
					convertCutlassLaunch(key, len(t.Launches), l)
				}
			}
		}
		if err := validateIKETTrace(t); err != nil {
			return nil, err
		}
		return t, nil
	}

	var t IKETTrace
	if err := json.Unmarshal(raw, &t); err != nil {
		return nil, fmt.Errorf("cudaotlp: decode iket trace json: %w", err)
	}
	if err := validateIKETTrace(&t); err != nil {
		return nil, err
	}
	return &t, nil
}

func coerceCUTLASSTraceReflect(rv reflect.Value) (*IKETTrace, bool, error) {
	stField := rv.FieldByName("StringTable")
	ltField := rv.FieldByName("LocationTable")
	launchesField := rv.FieldByName("Launches")
	if !stField.IsValid() || !ltField.IsValid() || !launchesField.IsValid() || launchesField.Kind() != reflect.Slice {
		return nil, false, nil
	}

	t := &IKETTrace{
		SchemaVersion: "1.0.0",
		Launches:      make(map[string]IKETLaunch),
		RegionTable:   make(map[int]string, stField.Len()),
		LocationTable: make(map[int]IKETLocation, ltField.Len()),
	}
	if f := rv.FieldByName("TimerResolutionNs"); f.IsValid() && f.CanUint() {
		t.TimerResolutionNs = f.Uint()
	}
	if t.TimerResolutionNs == 0 {
		if xlib := rv.FieldByName("XLib"); xlib.IsValid() && xlib.Kind() == reflect.Pointer && !xlib.IsNil() {
			if tr := xlib.Elem().FieldByName("TimerResolutionNs"); tr.IsValid() && tr.CanUint() {
				t.TimerResolutionNs = tr.Uint()
			}
		}
	}
	for i := 0; i < stField.Len(); i++ {
		t.RegionTable[i] = stField.Index(i).String()
	}
	for i := 0; i < ltField.Len(); i++ {
		lv := ltField.Index(i)
		var loc IKETLocation
		if f := lv.FieldByName("SMID"); f.IsValid() && f.CanInt() {
			loc.SM = int(f.Int())
		}
		if f := lv.FieldByName("WarpID"); f.IsValid() && f.CanInt() {
			loc.Warp = int(f.Int())
		}
		if f := lv.FieldByName("Rank"); f.IsValid() && f.CanInt() {
			loc.Rank = int(f.Int())
		}
		if f := lv.FieldByName("CTAID"); f.IsValid() && f.Kind() == reflect.Array && f.Len() > 0 {
			loc.Block = int(f.Index(0).Int())
			if f.Len() >= 3 {
				loc.BlockY = int(f.Index(1).Int())
				loc.BlockZ = int(f.Index(2).Int())
				loc.Coordinates3D = true
			}
		}
		if f := lv.FieldByName("ClusterID"); f.IsValid() && f.Kind() == reflect.Array && f.Len() > 0 {
			loc.Cluster = int(f.Index(0).Int())
		}
		if loc.Block == 0 {
			if f := lv.FieldByName("BlockX"); f.IsValid() && f.CanInt() {
				loc.Block = int(f.Int())
			}
		}
		t.LocationTable[i] = loc
	}

	extractPayload := func(v reflect.Value) (int, string) {
		var pType int
		var pVal string
		if pt := v.FieldByName("PayloadType"); pt.IsValid() {
			if pt.CanInt() {
				pType = int(pt.Int())
			} else if pt.CanUint() {
				pType = int(pt.Uint())
			}
		}
		if pv := v.FieldByName("PayloadVal"); pv.IsValid() && pv.Kind() == reflect.String {
			pVal = pv.String()
		}
		return pType, pVal
	}

	convertLaunch := func(key string, launchID int, lv reflect.Value) {
		var kName string
		if f := lv.FieldByName("KernelName"); f.IsValid() && f.Kind() == reflect.String {
			kName = f.String()
		}
		var gridID int
		if f := lv.FieldByName("GridID"); f.IsValid() && f.CanInt() {
			gridID = int(f.Int())
		}
		var ranges []IKETRange
		if rf := lv.FieldByName("Ranges"); rf.IsValid() && rf.Kind() == reflect.Slice {
			for j := 0; j < rf.Len(); j++ {
				r := rf.Index(j)
				startTs := r.FieldByName("StartTs").Uint()
				endTs := r.FieldByName("EndTs").Uint()
				regID := int(r.FieldByName("RangeNameIdx").Int())
				locID := 0
				if w := r.FieldByName("WarpLocIdxs"); w.IsValid() && w.Kind() == reflect.Slice && w.Len() > 0 {
					locID = int(w.Index(0).Int())
				} else if li := r.FieldByName("LocIdx"); li.IsValid() && li.CanInt() {
					locID = int(li.Int())
				}
				var dur uint64
				if endTs >= startTs {
					dur = endTs - startTs
				}
				var cycles uint64
				if cf := r.FieldByName("Cycles"); cf.IsValid() && cf.CanUint() {
					cycles = cf.Uint()
				}
				var ies []IKETInternalEvent
				if ief := r.FieldByName("InternalEvents"); ief.IsValid() && ief.Kind() == reflect.Slice {
					for k := 0; k < ief.Len(); k++ {
						ie := ief.Index(k)
						iePType, iePVal := extractPayload(ie)
						ies = append(ies, IKETInternalEvent{
							Timestamp:   ie.FieldByName("Timestamp").Uint(),
							EventID:     int(ie.FieldByName("EventID").Int()),
							PayloadType: iePType,
							PayloadVal:  iePVal,
						})
					}
				}
				rPType, rPVal := extractPayload(r)
				ranges = append(ranges, IKETRange{
					LocationID:     locID,
					StartTs:        startTs,
					EndTs:          endTs,
					DurNs:          dur,
					Cycles:         cycles,
					RegionID:       regID,
					InternalEvents: ies,
					PayloadType:    rPType,
					PayloadVal:     rPVal,
				})
			}
		}
		var markers []IKETMarker
		if mf := lv.FieldByName("Markers"); mf.IsValid() && mf.Kind() == reflect.Slice {
			for j := 0; j < mf.Len(); j++ {
				m := mf.Index(j)
				mPType, mPVal := extractPayload(m)
				markers = append(markers, IKETMarker{
					LocationID:  int(m.FieldByName("LocIdx").Int()),
					Timestamp:   m.FieldByName("Timestamp").Uint(),
					RegionID:    int(m.FieldByName("MarkerNameIdx").Int()),
					PayloadType: mPType,
					PayloadVal:  mPVal,
				})
			}
		}
		var lifetimes []IKETWarpLifetime
		if wlf := lv.FieldByName("WarpLifetimes"); wlf.IsValid() && wlf.Kind() == reflect.Slice {
			for j := 0; j < wlf.Len(); j++ {
				wl := wlf.Index(j)
				lifetimes = append(lifetimes, IKETWarpLifetime{
					LocationID: int(wl.FieldByName("LocIdx").Int()),
					StartTs:    wl.FieldByName("StartTs").Uint(),
					EndTs:      wl.FieldByName("EndTs").Uint(),
				})
			}
		}
		t.Launches[key] = IKETLaunch{
			LaunchID:      launchID,
			GridID:        gridID,
			KernelName:    kName,
			Ranges:        ranges,
			Markers:       markers,
			WarpLifetimes: lifetimes,
		}
	}

	for i := 0; i < launchesField.Len(); i++ {
		convertLaunch(strconv.Itoa(i), i, launchesField.Index(i))
	}
	if gf := rv.FieldByName("GraphLaunches"); gf.IsValid() && gf.Kind() == reflect.Map {
		gKeys := make([]string, 0, gf.Len())
		iter := gf.MapRange()
		for iter.Next() {
			gKeys = append(gKeys, iter.Key().String())
		}
		sort.Strings(gKeys)
		for _, gk := range gKeys {
			sliceVal := gf.MapIndex(reflect.ValueOf(gk))
			for i := 0; i < sliceVal.Len(); i++ {
				key := fmt.Sprintf("graph_%s_%d", gk, i)
				convertLaunch(key, len(t.Launches), sliceVal.Index(i))
			}
		}
	}
	if err := validateIKETTrace(t); err != nil {
		return nil, true, err
	}
	return t, true, nil
}

func stageSpansToTrace(spans []StageSpan) (*IKETTrace, error) {
	t := &IKETTrace{
		SchemaVersion: "1.0.0",
		Launches:      make(map[string]IKETLaunch),
		RegionTable:   make(map[int]string),
		LocationTable: make(map[int]IKETLocation),
	}
	regionByName := make(map[string]int)
	nextRegionID := 1
	var ranges []IKETRange
	for i, s := range spans {
		startTick, endTick := s.StartTick, s.EndTick
		if startTick == 0 && endTick == 0 && (s.StartNs != 0 || s.EndNs != 0) {
			startTick, endTick = s.StartNs, s.EndNs
		}
		if endTick < startTick {
			return nil, fmt.Errorf("%w: stage %q tick end %d < start %d", ErrInvertedStageSpan, s.StageName, endTick, startTick)
		}
		if s.EndNs < s.StartNs {
			return nil, fmt.Errorf("%w: stage %q ns end %d < start %d", ErrInvertedStageSpan, s.StageName, s.EndNs, s.StartNs)
		}
		if t.TimerResolutionNs == 0 && s.TickResolutionNs > 0 {
			t.TimerResolutionNs = s.TickResolutionNs
		}
		regID := s.RegionID
		name := s.StageName
		if name == "" {
			name = fmt.Sprintf("region_%d", regID)
		}
		if regID == 0 {
			if id, ok := regionByName[name]; ok {
				regID = id
			} else {
				regID = nextRegionID
				nextRegionID++
				regionByName[name] = regID
			}
		}
		t.RegionTable[regID] = name
		locID := i + 1
		t.LocationTable[locID] = IKETLocation{
			Block: s.BlockID,
			SM:    s.SMID,
			Warp:  s.WarpID,
			Rank:  s.Rank,
		}
		durNs := endTick - startTick
		if durNs == 0 && s.DurationNs > 0 {
			durNs = s.DurationNs
		}
		ranges = append(ranges, IKETRange{
			LocationID: locID,
			StartTs:    startTick,
			EndTs:      endTick,
			DurNs:      durNs,
			Cycles:     s.Cycles,
			RegionID:   regID,
		})
	}
	t.Launches["0"] = IKETLaunch{
		LaunchID:   0,
		KernelName: "iket_kernel",
		Ranges:     ranges,
	}
	return t, nil
}

func validateIKETTrace(t *IKETTrace) error {
	for launchKey, launch := range t.Launches {
		for i, r := range launch.Ranges {
			if r.EndTs < r.StartTs {
				stageName := t.RegionTable[r.RegionID]
				if stageName == "" {
					stageName = fmt.Sprintf("region_%d", r.RegionID)
				}
				return fmt.Errorf("%w: launch %s range[%d] stage %q end_ts %d < start_ts %d",
					ErrInvertedStageSpan, launchKey, i, stageName, r.EndTs, r.StartTs)
			}
		}
		for i, wl := range launch.WarpLifetimes {
			if wl.EndTs > 0 && wl.EndTs < wl.StartTs {
				return fmt.Errorf("%w: launch %s warp_lifetime[%d] end_ts %d < start_ts %d",
					ErrInvertedStageSpan, launchKey, i, wl.EndTs, wl.StartTs)
			}
		}
	}
	return nil
}

func sortedIKETLaunchKeys(t *IKETTrace) []string {
	keys := make([]string, 0, len(t.Launches))
	for k := range t.Launches {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		li, lj := t.Launches[keys[i]], t.Launches[keys[j]]
		if li.LaunchID != lj.LaunchID {
			return li.LaunchID < lj.LaunchID
		}
		return keys[i] < keys[j]
	})
	return keys
}

func launchPrologueBounds(launch IKETLaunch) (minWarpStartTs uint64, minWarpLocID int, launchMinStart uint64, launchMaxEnd uint64, hasRanges bool) {
	for i, r := range launch.Ranges {
		if i == 0 || r.StartTs < launchMinStart {
			launchMinStart = r.StartTs
		}
		if i == 0 || r.EndTs > launchMaxEnd {
			launchMaxEnd = r.EndTs
		}
		hasRanges = true
	}
	for _, wl := range launch.WarpLifetimes {
		if wl.StartTs > 0 && (minWarpStartTs == 0 || wl.StartTs < minWarpStartTs) {
			minWarpStartTs = wl.StartTs
			minWarpLocID = wl.LocationID
		}
		if wl.EndTs > launchMaxEnd {
			launchMaxEnd = wl.EndTs
		}
	}
	return minWarpStartTs, minWarpLocID, launchMinStart, launchMaxEnd, hasRanges
}

func resolveInternalEventName(t *IKETTrace, ie IKETInternalEvent) string {
	if ie.Name != "" {
		return ie.Name
	}
	switch ie.EventID {
	case 1:
		if s := t.RegionTable[ie.EventID]; strings.HasPrefix(s, "smem_flush") {
			return s
		}
		return "smem_flush_start"
	case 2:
		if s := t.RegionTable[ie.EventID]; strings.HasPrefix(s, "smem_flush") {
			return s
		}
		return "smem_flush_end"
	default:
		if s := t.RegionTable[ie.EventID]; s != "" {
			return s
		}
		return fmt.Sprintf("internal_event_%d", ie.EventID)
	}
}

func coerceClockCalibration(cal any) (clockCalibration, bool, error) {
	if cal == nil {
		return clockCalibration{}, false, nil
	}
	switch v := cal.(type) {
	case clockCalibration:
		if v.Scale == 0 && v.HostBaseNs == 0 && v.DeviceBaseNs == 0 && v.OffsetNs == 0 {
			return v, false, nil
		}
		if err := v.Validate(); err != nil {
			return clockCalibration{}, false, err
		}
		return v, true, nil
	case *clockCalibration:
		if v == nil {
			return clockCalibration{}, false, nil
		}
		if v.Scale == 0 && v.HostBaseNs == 0 && v.DeviceBaseNs == 0 && v.OffsetNs == 0 {
			return *v, false, nil
		}
		if err := v.Validate(); err != nil {
			return clockCalibration{}, false, err
		}
		return *v, true, nil
	}

	rv := reflect.ValueOf(cal)
	if rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return clockCalibration{}, false, nil
		}
		rv = rv.Elem()
	}
	if rv.Kind() != reflect.Struct {
		return clockCalibration{}, false, fmt.Errorf("cudaotlp: unsupported clock calibration type %T", cal)
	}
	var out clockCalibration
	if f := rv.FieldByName("Rank"); f.IsValid() && f.CanInt() {
		out.Rank = int(f.Int())
	}
	if f := rv.FieldByName("HostBaseNs"); f.IsValid() && f.CanUint() {
		out.HostBaseNs = f.Uint()
	}
	if f := rv.FieldByName("DeviceBaseNs"); f.IsValid() && f.CanUint() {
		out.DeviceBaseNs = f.Uint()
	}
	if f := rv.FieldByName("OffsetNs"); f.IsValid() && f.CanInt() {
		out.OffsetNs = f.Int()
	}
	if f := rv.FieldByName("UncertaintyNs"); f.IsValid() && f.CanUint() {
		out.UncertaintyNs = f.Uint()
	}
	if f := rv.FieldByName("Scale"); f.IsValid() && f.CanFloat() {
		out.Scale = f.Float()
	}
	if f := rv.FieldByName("TimerTickNs"); f.IsValid() && f.CanUint() {
		out.TimerTickNs = f.Uint()
	}
	if f := rv.FieldByName("MinRoundTripNs"); f.IsValid() && f.CanUint() {
		out.MinRoundTripNs = f.Uint()
	}
	if f := rv.FieldByName("Samples"); f.IsValid() && f.CanInt() {
		out.Samples = int(f.Int())
	}
	if out.Scale == 0 && out.HostBaseNs == 0 && out.DeviceBaseNs == 0 && out.OffsetNs == 0 {
		return out, false, nil
	}
	if err := out.Validate(); err != nil {
		return clockCalibration{}, false, err
	}
	return out, true, nil
}

// SummarizeIKETStages computes per-stage latency percentiles (p50, p99), warp
// skew, critical-path share, and the <4x tick resolution unresolved flag across
// all launches in trace.
//
// It fails closed with [ErrInvertedStageSpan] if any stage interval has
// EndTs < StartTs.
func SummarizeIKETStages(trace any, opts *IKETOptions) ([]StageSummary, error) {
	t, err := CoerceIKETTrace(trace)
	if err != nil {
		return nil, err
	}
	return summarizeCoercedIKET(t, clockCalibration{}, false, opts)
}

// resolveLaunchHierarchy identifies nested sub-stage ranges within each warp
// (LocationID) of launch. A range i is parented under an enclosing range j on
// the same LocationID when [r_i.StartTs, r_i.EndTs] is contained within
// [r_j.StartTs, r_j.EndTs]. Top-level ranges have parentIdx[i] == -1 and
// depths[i] == 0; nested sub-stages have parentIdx[i] == j and depths[i] >= 1.
func resolveLaunchHierarchy(t *IKETTrace, launch IKETLaunch) (parentIdx []int, depths []int) {
	n := len(launch.Ranges)
	parentIdx = make([]int, n)
	depths = make([]int, n)
	for i := range parentIdx {
		parentIdx[i] = -1
	}
	if n <= 1 {
		return parentIdx, depths
	}

	byLoc := make(map[int][]int)
	for i, r := range launch.Ranges {
		byLoc[r.LocationID] = append(byLoc[r.LocationID], i)
	}

	stageName := func(regID int) string {
		if s := t.RegionTable[regID]; s != "" {
			return s
		}
		return fmt.Sprintf("region_%d", regID)
	}

	for _, idxs := range byLoc {
		if len(idxs) <= 1 {
			continue
		}
		for _, i := range idxs {
			ri := launch.Ranges[i]
			if ri.EndTs < ri.StartTs {
				continue
			}
			durI := ri.EndTs - ri.StartTs
			nameI := stageName(ri.RegionID)
			dotI := strings.Contains(nameI, ".")

			bestJ := -1
			var bestDur uint64
			bestDist := n * 4

			for _, j := range idxs {
				if i == j {
					continue
				}
				rj := launch.Ranges[j]
				if rj.EndTs < rj.StartTs || rj.RegionID == ri.RegionID {
					continue
				}
				if ri.StartTs < rj.StartTs || ri.EndTs > rj.EndTs {
					continue
				}
				nameJ := stageName(rj.RegionID)
				dotJ := strings.Contains(nameJ, ".")
				if dotJ && !dotI {
					continue
				}
				durJ := rj.EndTs - rj.StartTs
				if durI == durJ && !(dotI && !dotJ) {
					continue
				}
				dist := j - i
				if dist < 0 {
					dist = n + (i - j)
				}
				if bestJ == -1 || durJ < bestDur || (durJ == bestDur && dist < bestDist) {
					bestJ = j
					bestDur = durJ
					bestDist = dist
				}
			}
			parentIdx[i] = bestJ
		}
	}

	for i := range n {
		d := 0
		cur := parentIdx[i]
		for cur >= 0 && d < 8 {
			d++
			cur = parentIdx[cur]
		}
		depths[i] = d
	}
	return parentIdx, depths
}

func summarizeCoercedIKET(t *IKETTrace, cal clockCalibration, hasCal bool, opts *IKETOptions) ([]StageSummary, error) {
	tickRes := t.TimerResolutionNs
	if opts != nil && opts.TickResolutionNs > 0 {
		tickRes = opts.TickResolutionNs
	}
	if tickRes == 0 {
		tickRes = DefaultGlobaltimerResolutionNs
	}

	type accum struct {
		regionID  int
		name      string
		durs      []uint64
		cycles    []uint64
		intervals []timeInterval
		markers   int
		payloads  []float64
		total     uint64
		hasDepth0 bool
	}
	byRegion := make(map[int]*accum)
	getAccum := func(regionID int) *accum {
		if a, ok := byRegion[regionID]; ok {
			return a
		}
		name := t.RegionTable[regionID]
		if name == "" {
			name = fmt.Sprintf("region_%d", regionID)
		}
		a := &accum{regionID: regionID, name: name}
		byRegion[regionID] = a
		return a
	}

	var allIntervals []timeInterval
	launchKeys := sortedIKETLaunchKeys(t)

	for _, lk := range launchKeys {
		launch := t.Launches[lk]
		_, depths := resolveLaunchHierarchy(t, launch)
		for i, r := range launch.Ranges {
			if r.EndTs < r.StartTs {
				return nil, fmt.Errorf("%w: launch %s range[%d] end_ts %d < start_ts %d",
					ErrInvertedStageSpan, lk, i, r.EndTs, r.StartTs)
			}
			sNs, eNs := r.StartTs, r.EndTs
			if hasCal {
				sNs = cal.MapTimestamp(r.StartTs)
				eNs = cal.MapTimestamp(r.EndTs)
			}
			if eNs < sNs {
				return nil, fmt.Errorf("%w: launch %s range[%d] calibrated end %d < start %d",
					ErrInvertedStageSpan, lk, i, eNs, sNs)
			}
			dur := eNs - sNs
			if dur == 0 && r.DurNs > 0 {
				dur = r.DurNs
				if hasCal && cal.Scale > 0 && cal.Scale != 1.0 {
					dur = uint64(math.Round(float64(r.DurNs) * cal.Scale))
				}
			}
			a := getAccum(r.RegionID)
			a.durs = append(a.durs, dur)
			if r.Cycles > 0 {
				a.cycles = append(a.cycles, r.Cycles)
			}
			a.total += dur
			if depths[i] == 0 {
				a.hasDepth0 = true
			}
			if dur > 0 {
				iv := timeInterval{s: sNs, e: eNs}
				a.intervals = append(a.intervals, iv)
				if depths[i] == 0 {
					allIntervals = append(allIntervals, iv)
				}
			}
		}
		for _, m := range launch.Markers {
			a := getAccum(m.RegionID)
			a.markers++
			if v, ok := payloadValue(m.PayloadType, m.PayloadVal); ok {
				a.payloads = append(a.payloads, v)
			}
		}
	}

	stageUnion := make(map[int]uint64, len(byRegion))
	var sumDepth0Union, sumAllUnion uint64
	for regID, a := range byRegion {
		if opts != nil && len(opts.CriticalPathRegions) > 0 && !opts.CriticalPathRegions[a.name] {
			continue
		}
		u := unionDurationNs(a.intervals)
		if u == 0 && a.total > 0 {
			u = a.total
		}
		stageUnion[regID] = u
		sumAllUnion += u
		if a.hasDepth0 {
			sumDepth0Union += u
		}
	}
	denom := sumDepth0Union
	if denom == 0 {
		denom = sumAllUnion
	}
	if opts != nil && opts.CriticalPathMakespanNs > 0 {
		denom = opts.CriticalPathMakespanNs
	} else if denom == 0 {
		denom = unionDurationNs(allIntervals)
	}

	summaries := make([]StageSummary, 0, len(byRegion))
	for regID, a := range byRegion {
		s := StageSummary{
			StageName:        a.name,
			RegionID:         regID,
			Ranges:           len(a.durs),
			Markers:          a.markers,
			TotalDurNs:       a.total,
			TickResolutionNs: tickRes,
		}
		if len(a.durs) > 0 {
			sorted := make([]uint64, len(a.durs))
			copy(sorted, a.durs)
			sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
			s.MinDurNs = sorted[0]
			s.MaxDurNs = sorted[len(sorted)-1]
			s.P50DurNs = sorted[(len(sorted)-1)*50/100]
			s.P99DurNs = sorted[(len(sorted)-1)*99/100]
			s.WarpSkewNs = s.MaxDurNs - s.MinDurNs
			s.Unresolved = tickRes > 0 && s.P50DurNs < UnresolvedStageMultiplier*tickRes
			if denom > 0 {
				share := float64(stageUnion[regID]) / float64(denom)
				if share > 1.0 {
					share = 1.0
				}
				s.CriticalPathShare = share
			}
		}
		if len(a.cycles) > 0 {
			sortedCycles := make([]uint64, len(a.cycles))
			copy(sortedCycles, a.cycles)
			sort.Slice(sortedCycles, func(i, j int) bool { return sortedCycles[i] < sortedCycles[j] })
			s.CyclesP50 = sortedCycles[(len(sortedCycles)-1)*50/100]
			s.CyclesMax = sortedCycles[len(sortedCycles)-1]
			if s.P50DurNs > 0 {
				s.EffectiveSMClockGHz = float64(s.CyclesP50) / float64(s.P50DurNs)
			}
		}
		if n := len(a.payloads); n > 0 {
			sort.Float64s(a.payloads)
			s.PayloadCount = n
			s.PayloadMin = a.payloads[0]
			s.PayloadP50 = a.payloads[(n-1)*50/100]
			s.PayloadMax = a.payloads[n-1]
		}
		summaries = append(summaries, s)
	}

	sort.Slice(summaries, func(i, j int) bool {
		if summaries[i].TotalDurNs != summaries[j].TotalDurNs {
			return summaries[i].TotalDurNs > summaries[j].TotalDurNs
		}
		return summaries[i].RegionID < summaries[j].RegionID
	})
	return summaries, nil
}

// IKETChildSpans converts a decoded IKET trace (*iket.Trace, *IKETTrace, or
// []StageSpan) into OTLP child spans nested under parentKernelSpanID with
// span_kind="iket_stage", plus per-stage summaries.
//
// Any stage interval with End < Start (either in device ticks or calibrated
// nanoseconds) fails closed with [ErrInvertedStageSpan].
func IKETChildSpans(traceID, parentKernelSpanID string, trace any, cal any, opts *IKETOptions) ([]Span, []StageSummary, error) {
	if _, err := decodeID(traceID, 16); err != nil {
		return nil, nil, fmt.Errorf("cudaotlp: iket trace_id: %w", err)
	}
	if _, err := decodeID(parentKernelSpanID, 8); err != nil {
		return nil, nil, fmt.Errorf("cudaotlp: iket parent_kernel_span_id: %w", err)
	}
	edges, err := opts.edges()
	if err != nil {
		return nil, nil, err
	}
	t, err := CoerceIKETTrace(trace)
	if err != nil {
		return nil, nil, err
	}
	calibration, hasCal, err := coerceClockCalibration(cal)
	if err != nil {
		return nil, nil, err
	}
	summaries, err := summarizeCoercedIKET(t, calibration, hasCal, opts)
	if err != nil {
		return nil, nil, err
	}
	summaryByRegion := make(map[int]StageSummary, len(summaries))
	for _, s := range summaries {
		summaryByRegion[s.RegionID] = s
	}

	tickRes := t.TimerResolutionNs
	if opts != nil && opts.TickResolutionNs > 0 {
		tickRes = opts.TickResolutionNs
	}
	if tickRes == 0 {
		tickRes = DefaultGlobaltimerResolutionNs
	}
	pass := PassIKET
	engine := "unknown"
	concurrency := 1
	captureID := parentKernelSpanID
	if opts != nil {
		if opts.Pass != "" {
			pass = opts.Pass
		}
		if opts.Engine != "" {
			engine = opts.Engine
		}
		if opts.Concurrency > 0 {
			concurrency = opts.Concurrency
		}
		if opts.CaptureID != "" {
			captureID = opts.CaptureID
		}
	}

	launchKeys := sortedIKETLaunchKeys(t)

	var out []Span
	for _, lk := range launchKeys {
		launch := t.Launches[lk]
		launchSpans, _, err := buildLaunchIKETChildSpans(
			t,
			lk,
			launch,
			traceID,
			parentKernelSpanID,
			calibration,
			hasCal,
			summaryByRegion,
			tickRes,
			pass,
			engine,
			concurrency,
			captureID,
			edges,
		)
		if err != nil {
			return nil, nil, err
		}
		out = append(out, launchSpans...)
	}
	return out, summaries, nil
}

func buildLaunchIKETChildSpans(
	t *IKETTrace,
	lk string,
	launch IKETLaunch,
	traceID, parentKernelSpanID string,
	calibration clockCalibration,
	hasCal bool,
	summaryByRegion map[int]StageSummary,
	tickRes uint64,
	pass, engine string,
	concurrency int,
	captureID string,
	edges []IKETEdge,
) ([]Span, []Event, error) {
	launchCal := calibration
	minWarpStartTs, minWarpLocID, launchMinStart, _, hasRanges := launchPrologueBounds(launch)

	var prologueSpan *Span
	if minWarpStartTs > 0 && hasRanges && minWarpStartTs < launchMinStart {
		rawPrologueTicks := launchMinStart - minWarpStartTs
		prologueDurNs := rawPrologueTicks
		if hasCal && launchCal.Scale > 0 {
			prologueDurNs = uint64(math.Round(float64(rawPrologueTicks) * launchCal.Scale))
		}
		if prologueDurNs > tickRes {
			if hasCal && launchCal.HostBaseNs > 0 && (launchCal.DeviceBaseNs == 0 || launchCal.DeviceBaseNs == launchMinStart) {
				launchCal.DeviceBaseNs = minWarpStartTs
			}
			proStartNs, proEndNs := minWarpStartTs, launchMinStart
			if hasCal {
				proStartNs = launchCal.MapTimestamp(minWarpStartTs)
				proEndNs = launchCal.MapTimestamp(launchMinStart)
			}
			if proEndNs >= proStartNs {
				proDur := proEndNs - proStartNs
				proLoc := t.LocationTable[minWarpLocID]
				proAttrs := map[string]any{
					"pass":               pass,
					"span_kind":          SpanKindIKETStage,
					"engine":             engine,
					"concurrency":        concurrency,
					"capture_id":         captureID,
					"stage":              "iket_prologue",
					"stage_name":         "iket_prologue",
					"iket_depth":         0,
					"start_tick":         int64(minWarpStartTs),
					"end_tick":           int64(launchMinStart),
					"cluster_id":         proLoc.Cluster,
					"sm_id":              proLoc.SM,
					"warp_id":            proLoc.Warp,
					"block_id":           proLoc.Block,
					"cta_id":             proLoc.Block,
					"duration_ns":        int64(proDur),
					"duration_us":        float64(proDur) / 1e3,
					"prologue_ns":        int64(proDur),
					"tick_resolution_ns": int64(tickRes),
					"unresolved":         tickRes > 0 && proDur < UnresolvedStageMultiplier*tickRes,
				}
				addCTACoordinates(proAttrs, proLoc)
				if launch.KernelName != "" {
					proAttrs["kernel_name"] = launch.KernelName
				}
				if launch.GridID != 0 {
					proAttrs["grid_id"] = launch.GridID
				}
				prologueSpan = &Span{
					TraceID: strings.ToLower(traceID),
					SpanID: DeterministicSpanID(
						parentKernelSpanID,
						"iket",
						lk,
						"prologue",
						strconv.Itoa(minWarpLocID),
					),
					ParentID: strings.ToLower(parentKernelSpanID),
					Name:     "iket_prologue",
					Start:    proStartNs,
					End:      proEndNs,
					Attrs:    proAttrs,
				}
			}
		}
	}

	parentIdx, depths := resolveLaunchHierarchy(t, launch)
	spanIDs := make([]string, len(launch.Ranges))
	stageNames := make([]string, len(launch.Ranges))
	for idx, r := range launch.Ranges {
		spanIDs[idx] = DeterministicSpanID(
			parentKernelSpanID,
			"iket",
			lk,
			strconv.Itoa(idx),
			strconv.Itoa(r.LocationID),
			strconv.Itoa(r.RegionID),
		)
		sn := t.RegionTable[r.RegionID]
		if sn == "" {
			sn = fmt.Sprintf("region_%d", r.RegionID)
		}
		stageNames[idx] = sn
	}

	stageSpans := make([]Span, 0, len(launch.Ranges))
	for idx, r := range launch.Ranges {
		if r.EndTs < r.StartTs {
			return nil, nil, fmt.Errorf("%w: launch %s range[%d] end_ts %d < start_ts %d",
				ErrInvertedStageSpan, lk, idx, r.EndTs, r.StartTs)
		}
		sNs, eNs := r.StartTs, r.EndTs
		if hasCal {
			sNs = launchCal.MapTimestamp(r.StartTs)
			eNs = launchCal.MapTimestamp(r.EndTs)
		}
		if eNs < sNs {
			return nil, nil, fmt.Errorf("%w: launch %s range[%d] calibrated end %d < start %d",
				ErrInvertedStageSpan, lk, idx, eNs, sNs)
		}
		durNs := eNs - sNs
		if durNs == 0 && r.DurNs > 0 {
			durNs = r.DurNs
			if hasCal && launchCal.Scale > 0 && launchCal.Scale != 1.0 {
				durNs = uint64(math.Round(float64(r.DurNs) * launchCal.Scale))
			}
		}
		durUs := float64(durNs) / 1e3

		stageName := stageNames[idx]
		loc := t.LocationTable[r.LocationID]
		sum := summaryByRegion[r.RegionID]
		unresolved := sum.Unresolved || (tickRes > 0 && durNs < UnresolvedStageMultiplier*tickRes)
		depth := depths[idx]
		var skewFromMin int64
		if durNs >= sum.MinDurNs {
			skewFromMin = int64(durNs - sum.MinDurNs)
		}
		isStraggler := durNs == sum.MaxDurNs && sum.WarpSkewNs > 0

		attrs := map[string]any{
			"pass":                  pass,
			"span_kind":             SpanKindIKETStage,
			"engine":                engine,
			"concurrency":           concurrency,
			"capture_id":            captureID,
			"stage":                 stageName,
			"stage_name":            stageName,
			"region_id":             r.RegionID,
			"iket_depth":            depth,
			"start_tick":            int64(r.StartTs),
			"end_tick":              int64(r.EndTs),
			"cluster_id":            loc.Cluster,
			"sm_id":                 loc.SM,
			"warp_id":               loc.Warp,
			"block_id":              loc.Block,
			"cta_id":                loc.Block,
			"duration_ns":           int64(durNs),
			"duration_us":           durUs,
			"tick_resolution_ns":    int64(tickRes),
			"unresolved":            unresolved,
			"stage_min_ns":          int64(sum.MinDurNs),
			"stage_p50_ns":          int64(sum.P50DurNs),
			"stage_p99_ns":          int64(sum.P99DurNs),
			"stage_max_ns":          int64(sum.MaxDurNs),
			"stage_p50_us":          float64(sum.P50DurNs) / 1e3,
			"stage_p99_us":          float64(sum.P99DurNs) / 1e3,
			"critical_path_share":   sum.CriticalPathShare,
			"warp_skew_ns":          int64(sum.WarpSkewNs),
			"warp_skew_from_min_ns": skewFromMin,
			"is_straggler_warp":     isStraggler,
			"stage_ranges":          sum.Ranges,
		}
		addCTACoordinates(attrs, loc)
		if r.Cycles > 0 && durNs > 0 {
			cyclesP50 := sum.CyclesP50
			if cyclesP50 == 0 {
				cyclesP50 = r.Cycles
			}
			cyclesMax := sum.CyclesMax
			if cyclesMax == 0 {
				cyclesMax = r.Cycles
			}
			p50DurNs := sum.P50DurNs
			if p50DurNs == 0 {
				p50DurNs = durNs
			}
			attrs["iket.cycles_p50"] = int64(cyclesP50)
			attrs["iket.cycles_max"] = int64(cyclesMax)
			attrs["iket.effective_sm_clock_ghz"] = float64(cyclesP50) / float64(p50DurNs)
		}
		if launch.KernelName != "" {
			attrs["kernel_name"] = launch.KernelName
		}
		if hasCal {
			attrs["clock.offset_ns"] = launchCal.effectiveOffsetNs()
			attrs["clock.uncertainty_ns"] = int64(launchCal.UncertaintyNs)
			attrs["uncertainty_ns"] = int64(launchCal.UncertaintyNs)
		}
		if launch.GridID != 0 {
			attrs["grid_id"] = launch.GridID
		}
		if r.PayloadType != 0 {
			attrs["payload_type"] = r.PayloadType
		}
		if r.PayloadVal != "" {
			attrs["payload_val"] = r.PayloadVal
		}
		parentSpanID := strings.ToLower(parentKernelSpanID)
		if pIdx := parentIdx[idx]; pIdx >= 0 {
			parentSpanID = spanIDs[pIdx]
			attrs["parent_stage"] = stageNames[pIdx]
		}

		var events []Event
		for _, ie := range r.InternalEvents {
			ieNs := ie.Timestamp
			if hasCal {
				ieNs = launchCal.MapTimestamp(ie.Timestamp)
			}
			evName := resolveInternalEventName(t, ie)
			evAttrs := map[string]any{
				"event_id":       ie.EventID,
				"event_kind":     "iket_internal",
				"timestamp_tick": int64(ie.Timestamp),
			}
			if ie.PayloadType != 0 {
				evAttrs["payload_type"] = ie.PayloadType
			}
			if ie.PayloadVal != "" {
				evAttrs["payload_val"] = ie.PayloadVal
			}
			events = append(events, Event{
				Name:  evName,
				Time:  ieNs,
				Attrs: evAttrs,
			})
		}

		stageSpans = append(stageSpans, Span{
			TraceID:  strings.ToLower(traceID),
			SpanID:   spanIDs[idx],
			ParentID: parentSpanID,
			Name:     stageName,
			Start:    sNs,
			End:      eNs,
			Attrs:    attrs,
			Events:   events,
		})
	}

	linkIKETEdges(t, launch, stageNames, stageSpans, edges)
	addIKETBarrierAttrs(t, launch, parentIdx, stageNames, stageSpans, tickRes)

	var unattachedMarkers []Event
	for _, m := range launch.Markers {
		mNs := m.Timestamp
		if hasCal {
			mNs = launchCal.MapTimestamp(m.Timestamp)
		}
		mName := t.RegionTable[m.RegionID]
		if mName == "" {
			mName = "iket_mark"
		}
		mLoc := t.LocationTable[m.LocationID]
		mAttrs := map[string]any{
			"event_kind":     "iket_mark",
			"marker_name":    mName,
			"region_id":      m.RegionID,
			"timestamp_tick": int64(m.Timestamp),
			"sm_id":          mLoc.SM,
			"warp_id":        mLoc.Warp,
			"block_id":       mLoc.Block,
		}
		addCTACoordinates(mAttrs, mLoc)
		if m.PayloadType != 0 {
			mAttrs["payload_type"] = m.PayloadType
		}
		if m.PayloadVal != "" {
			mAttrs["payload_val"] = m.PayloadVal
		}
		if v, ok := payloadValue(m.PayloadType, m.PayloadVal); ok {
			mAttrs["payload_value"] = v
		}
		ev := Event{
			Name:  mName,
			Time:  mNs,
			Attrs: mAttrs,
		}

		bestIdx := -1
		bestDepth := -1
		for idx, r := range launch.Ranges {
			if r.LocationID == m.LocationID && m.Timestamp >= r.StartTs && m.Timestamp <= r.EndTs {
				if depths[idx] > bestDepth {
					bestIdx = idx
					bestDepth = depths[idx]
				}
			}
		}
		if bestIdx == -1 {
			for idx, r := range launch.Ranges {
				if m.Timestamp >= r.StartTs && m.Timestamp <= r.EndTs {
					if depths[idx] > bestDepth {
						bestIdx = idx
						bestDepth = depths[idx]
					}
				}
			}
		}
		if bestIdx >= 0 {
			stageSpans[bestIdx].Events = append(stageSpans[bestIdx].Events, ev)
		} else if prologueSpan != nil && mNs >= prologueSpan.Start && mNs <= prologueSpan.End {
			prologueSpan.Events = append(prologueSpan.Events, ev)
		} else if len(stageSpans) > 0 {
			stageSpans[0].Events = append(stageSpans[0].Events, ev)
		} else if prologueSpan != nil {
			prologueSpan.Events = append(prologueSpan.Events, ev)
		} else {
			unattachedMarkers = append(unattachedMarkers, ev)
		}
	}

	out := make([]Span, 0, len(stageSpans)+1)
	if prologueSpan != nil {
		out = append(out, *prologueSpan)
	}
	out = append(out, stageSpans...)
	addIKETWaveStageAttrs(out)
	return out, unattachedMarkers, nil
}

func kernelSpanMatchesName(s Span, name string) bool {
	if name == "" {
		return false
	}
	if s.Name == name || strings.Contains(s.Name, name) || strings.Contains(name, s.Name) {
		return true
	}
	for _, k := range []string{"kernel_name", "demangled_name", "op"} {
		if v, ok := s.Attrs[k].(string); ok && v != "" {
			if v == name || strings.Contains(v, name) || strings.Contains(name, v) {
				return true
			}
		}
	}
	return false
}

// AppendIKETChildSpans converts trace into OTLP child spans nested under
// parentKernelSpanID (or each launch's corresponding SpanKindKernel span when
// trace contains multiple launches) and appends them to spans. If a parent
// kernel span is matched in spans, its TraceID and capture/engine/concurrency
// metadata are inherited automatically.
func AppendIKETChildSpans(spans []Span, parentKernelSpanID string, trace any, cal any, opts *IKETOptions) ([]Span, []StageSummary, error) {
	var traceID string
	effOpts := IKETOptions{}
	if opts != nil {
		effOpts = *opts
	}
	var kernelIdxs []int
	matchedParentIdx := -1
	for i := range spans {
		if kind, _ := spans[i].Attrs["span_kind"].(string); kind == SpanKindKernel {
			kernelIdxs = append(kernelIdxs, i)
		}
		if parentKernelSpanID != "" && strings.EqualFold(spans[i].SpanID, parentKernelSpanID) {
			matchedParentIdx = i
			traceID = spans[i].TraceID
			if effOpts.Engine == "" {
				if v, ok := spans[i].Attrs["engine"].(string); ok {
					effOpts.Engine = v
				}
			}
			if effOpts.Concurrency == 0 {
				if v, ok := spans[i].Attrs["concurrency"].(int); ok {
					effOpts.Concurrency = v
				}
			}
			if effOpts.CaptureID == "" {
				if v, ok := spans[i].Attrs["capture_id"].(string); ok {
					effOpts.CaptureID = v
				}
			}
		}
	}
	if traceID == "" && len(spans) > 0 {
		traceID = spans[0].TraceID
		for _, ki := range kernelIdxs {
			if effOpts.Engine == "" {
				if v, ok := spans[ki].Attrs["engine"].(string); ok {
					effOpts.Engine = v
				}
			}
			if effOpts.Concurrency == 0 {
				if v, ok := spans[ki].Attrs["concurrency"].(int); ok {
					effOpts.Concurrency = v
				}
			}
			if effOpts.CaptureID == "" {
				if v, ok := spans[ki].Attrs["capture_id"].(string); ok {
					effOpts.CaptureID = v
				}
			}
			break
		}
	}
	if traceID == "" {
		return nil, nil, errors.New("cudaotlp: cannot infer trace_id from empty spans slice")
	}

	edges, err := effOpts.edges()
	if err != nil {
		return nil, nil, err
	}
	t, err := CoerceIKETTrace(trace)
	if err != nil {
		return nil, nil, err
	}
	calibration, hasCal, err := coerceClockCalibration(cal)
	if err != nil {
		return nil, nil, err
	}
	summaries, err := summarizeCoercedIKET(t, calibration, hasCal, &effOpts)
	if err != nil {
		return nil, nil, err
	}
	summaryByRegion := make(map[int]StageSummary, len(summaries))
	for _, s := range summaries {
		summaryByRegion[s.RegionID] = s
	}

	tickRes := t.TimerResolutionNs
	if effOpts.TickResolutionNs > 0 {
		tickRes = effOpts.TickResolutionNs
	}
	if tickRes == 0 {
		tickRes = DefaultGlobaltimerResolutionNs
	}
	pass := PassIKET
	if effOpts.Pass != "" {
		pass = effOpts.Pass
	}
	engine := "unknown"
	if effOpts.Engine != "" {
		engine = effOpts.Engine
	}
	concurrency := 1
	if effOpts.Concurrency > 0 {
		concurrency = effOpts.Concurrency
	}

	outSpans := make([]Span, len(spans))
	copy(outSpans, spans)
	if hasCal {
		for i := range outSpans {
			if outSpans[i].ParentID == "" || outSpans[i].Attrs["span_kind"] == SpanKindCapture {
				if outSpans[i].Attrs == nil {
					outSpans[i].Attrs = make(map[string]any)
				}
				calibration.applyToAttrs(outSpans[i].Attrs)
			}
		}
	}

	launchKeys := sortedIKETLaunchKeys(t)
	if len(launchKeys) <= 1 && matchedParentIdx >= 0 {
		children, summaries, err := IKETChildSpans(traceID, parentKernelSpanID, t, cal, &effOpts)
		if err != nil {
			return nil, nil, err
		}
		addIKETKernelAttrs(&outSpans[matchedParentIdx], children)
		return append(outSpans, children...), summaries, nil
	}

	usedKernel := make(map[int]bool, len(kernelIdxs))
	matchKernelSpan := func(ord int, launch IKETLaunch) int {
		if len(launchKeys) == 1 && matchedParentIdx >= 0 {
			return matchedParentIdx
		}
		if launch.GridID != 0 {
			for _, ki := range kernelIdxs {
				if usedKernel[ki] {
					continue
				}
				if gid, ok := attrInt(spans[ki].Attrs, "grid_id"); ok && gid == launch.GridID {
					usedKernel[ki] = true
					return ki
				}
			}
		}
		for _, ki := range kernelIdxs {
			if usedKernel[ki] {
				continue
			}
			if lid, ok := attrInt(spans[ki].Attrs, "launch_id"); ok && lid == launch.LaunchID {
				usedKernel[ki] = true
				return ki
			}
		}
		if launch.KernelName != "" {
			for _, ki := range kernelIdxs {
				if usedKernel[ki] {
					continue
				}
				if kernelSpanMatchesName(spans[ki], launch.KernelName) {
					usedKernel[ki] = true
					return ki
				}
			}
		}
		if ord < len(kernelIdxs) && !usedKernel[kernelIdxs[ord]] {
			ki := kernelIdxs[ord]
			usedKernel[ki] = true
			return ki
		}
		for _, ki := range kernelIdxs {
			if !usedKernel[ki] {
				usedKernel[ki] = true
				return ki
			}
		}
		return matchedParentIdx
	}

	var children []Span

	for ord, lk := range launchKeys {
		launch := t.Launches[lk]
		ki := matchKernelSpan(ord, launch)
		launchParentID := parentKernelSpanID
		if ki >= 0 {
			launchParentID = outSpans[ki].SpanID
		}
		if _, err := decodeID(launchParentID, 8); err != nil {
			return nil, nil, fmt.Errorf("cudaotlp: iket parent_kernel_span_id: %w", err)
		}
		captureID := launchParentID
		if effOpts.CaptureID != "" {
			captureID = effOpts.CaptureID
		} else if ki >= 0 {
			if v, ok := outSpans[ki].Attrs["capture_id"].(string); ok && v != "" {
				captureID = v
			}
		}

		launchCal := calibration
		launchHasCal := hasCal
		minWarpStartTs, _, launchMinStart, launchMaxEnd, hasRanges := launchPrologueBounds(launch)
		devBase := launchMinStart
		if minWarpStartTs > 0 && hasRanges && minWarpStartTs < launchMinStart && (launchMinStart-minWarpStartTs) > tickRes {
			devBase = minWarpStartTs
		}
		if ki >= 0 && hasRanges && outSpans[ki].Start > 0 {
			kSpan := outSpans[ki]
			sMapped, eMapped := devBase, launchMaxEnd
			if launchHasCal {
				sMapped = launchCal.MapTimestamp(devBase)
				eMapped = launchCal.MapTimestamp(launchMaxEnd)
			}
			outsideParent := sMapped < kSpan.Start || (kSpan.End > kSpan.Start && eMapped > kSpan.End)
			if outsideParent && (len(launchKeys) > 1 || !launchHasCal) {
				scale := 1.0
				if launchHasCal && launchCal.Scale > 0 {
					scale = launchCal.Scale
				}
				devSpan := launchMaxEnd - devBase
				hostSpan := uint64(0)
				if kSpan.End > kSpan.Start {
					hostSpan = kSpan.End - kSpan.Start
				}
				if devSpan > 0 && hostSpan > 0 && uint64(math.Round(float64(devSpan)*scale)) > hostSpan {
					scale = float64(hostSpan) / float64(devSpan)
				}
				launchCal = clockCalibration{
					Rank:         launchCal.Rank,
					HostBaseNs:   kSpan.Start,
					DeviceBaseNs: devBase,
					Scale:        scale,
				}
				launchHasCal = true
			}
		}

		launchSpans, unattachedMarkers, err := buildLaunchIKETChildSpans(
			t,
			lk,
			launch,
			traceID,
			launchParentID,
			launchCal,
			launchHasCal,
			summaryByRegion,
			tickRes,
			pass,
			engine,
			concurrency,
			captureID,
			edges,
		)
		if err != nil {
			return nil, nil, err
		}
		if ki >= 0 {
			outSpans[ki].Events = append(outSpans[ki].Events, unattachedMarkers...)
			addIKETKernelAttrs(&outSpans[ki], launchSpans)
		}
		children = append(children, launchSpans...)
	}

	return append(outSpans, children...), summaries, nil
}

// addIKETKernelAttrs records the IKETDAGAttrs and IKETWaveAttrs of
// children on kernel without mutating the caller's attribute map.
func addIKETKernelAttrs(kernel *Span, children []Span) {
	attrs := IKETDAGAttrs(children)
	if wave := IKETWaveAttrs(children); wave != nil {
		if attrs == nil {
			attrs = wave
		} else {
			maps.Copy(attrs, wave)
		}
	}
	if attrs == nil {
		return
	}
	merged := maps.Clone(kernel.Attrs)
	if merged == nil {
		merged = make(map[string]any, len(attrs))
	}
	maps.Copy(merged, attrs)
	kernel.Attrs = merged
}

func addCTACoordinates(attrs map[string]any, loc IKETLocation) {
	attrs["cta_x"] = loc.Block
	if loc.Coordinates3D {
		attrs["cta_y"] = loc.BlockY
		attrs["cta_z"] = loc.BlockZ
	}
}

// payloadValue returns the IKET payload val of type typ as a number. It
// reports false for an empty or non-finite payload and for types whose
// value is not a number: none, FP4 and FP8 bit patterns, and pointers.
// An FP32 or FP64 payload written as an integer at least the smallest
// normal bit pattern is an IEEE-754 bit pattern, as CUTLASS run-iket
// records it; iket.Decode never formats a float that large without an
// exponent.
func payloadValue(typ int, val string) (float64, bool) {
	const (
		i8, cycles, fp16, bf16, fp32, fp64 = 1, 8, 11, 12, 13, 14
	)
	if val == "" {
		return 0, false
	}
	var f float64
	switch {
	case typ >= i8 && typ <= cycles:
		if i, err := strconv.ParseInt(val, 0, 64); err == nil {
			f = float64(i)
		} else if u, err := strconv.ParseUint(val, 0, 64); err == nil {
			f = float64(u)
		} else {
			return 0, false
		}
	case typ == fp16 || typ == bf16 || typ == fp32 || typ == fp64:
		u, err := strconv.ParseUint(val, 10, 64)
		switch {
		case err == nil && typ == fp32 && u >= 0x00800000 && u <= math.MaxUint32:
			f = float64(math.Float32frombits(uint32(u)))
		case err == nil && typ == fp64 && u >= 0x0010000000000000:
			f = math.Float64frombits(u)
		default:
			if f, err = strconv.ParseFloat(val, 64); err != nil {
				return 0, false
			}
		}
	default:
		return 0, false
	}
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}
