package cudaotlp

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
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

// ClockCalibration maps device %globaltimer timestamps to host monotonic
// nanoseconds:
//
//	hostNs = HostBaseNs + (deviceTs - DeviceBaseNs) * Scale
//
// Its field layout matches nvidia/x/cudaprofile/iket.ClockCalibration so either
// type can be passed to [IKETChildSpans] and [AppendIKETChildSpans].
type ClockCalibration struct {
	Rank         int     `json:"rank"`
	HostBaseNs   uint64  `json:"host_base_ns"`
	DeviceBaseNs uint64  `json:"device_base_ns"`
	Scale        float64 `json:"scale"`
}

// Validate checks that c has a non-negative rank and a finite, non-negative scale.
func (c ClockCalibration) Validate() error {
	if c.Rank < 0 {
		return fmt.Errorf("cudaotlp: negative calibration rank %d", c.Rank)
	}
	if math.IsNaN(c.Scale) || math.IsInf(c.Scale, 0) || c.Scale < 0 {
		return fmt.Errorf("cudaotlp: invalid clock calibration scale %v", c.Scale)
	}
	return nil
}

// MapTimestamp converts a device timestamp into calibrated host nanoseconds.
// If c has Scale == 0 and both base timestamps are zero, deviceTs is returned
// unchanged. When Scale == 0 and a base timestamp is non-zero, Scale defaults
// to 1.0 (matching iket.ClockCalibration).
func (c ClockCalibration) MapTimestamp(deviceTs uint64) uint64 {
	if c.Scale == 0 && c.HostBaseNs == 0 && c.DeviceBaseNs == 0 {
		return deviceTs
	}
	scale := c.Scale
	if scale == 0 || math.IsNaN(scale) || math.IsInf(scale, 0) {
		scale = 1.0
	}
	if deviceTs >= c.DeviceBaseNs {
		diff := deviceTs - c.DeviceBaseNs
		if scale == 1.0 {
			return c.HostBaseNs + diff
		}
		return c.HostBaseNs + uint64(math.Round(float64(diff)*scale))
	}
	diff := c.DeviceBaseNs - deviceTs
	var scaled uint64
	if scale == 1.0 {
		scaled = diff
	} else {
		scaled = uint64(math.Round(float64(diff) * scale))
	}
	if scaled >= c.HostBaseNs {
		return 0
	}
	return c.HostBaseNs - scaled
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
	StageName         string  `json:"stage_name"`
	RegionID          int     `json:"region_id"`
	Ranges            int     `json:"ranges"`
	Markers           int     `json:"markers"`
	MinDurNs          uint64  `json:"min_dur_ns"`
	P50DurNs          uint64  `json:"p50_dur_ns"`
	P99DurNs          uint64  `json:"p99_dur_ns"`
	MaxDurNs          uint64  `json:"max_dur_ns"`
	TotalDurNs        uint64  `json:"total_dur_ns"`
	WarpSkewNs        uint64  `json:"warp_skew_ns"`
	CriticalPathShare float64 `json:"critical_path_share"`
	TickResolutionNs  uint64  `json:"tick_resolution_ns"`
	Unresolved        bool    `json:"unresolved"`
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

// IKETLaunch holds the range and marker events recorded for a single kernel launch.
type IKETLaunch struct {
	LaunchID   int          `json:"launch_id"`
	KernelName string       `json:"kernel_name"`
	Ranges     []IKETRange  `json:"ranges"`
	Markers    []IKETMarker `json:"markers"`
}

// IKETRange represents a paired start/end stage interval in an IKET trace.
type IKETRange struct {
	LocationID int    `json:"location_id"`
	StartTs    uint64 `json:"start_ts"`
	EndTs      uint64 `json:"end_ts"`
	DurNs      uint64 `json:"dur_ns"`
	RegionID   int    `json:"region_id"`
}

// IKETLocation identifies the hardware execution coordinates of an IKET track.
type IKETLocation struct {
	Cluster int `json:"cluster"`
	Block   int `json:"block"`
	SM      int `json:"sm"`
	Warp    int `json:"warp"`
	Rank    int `json:"rank,omitempty"`
}

// IKETMarker represents an instantaneous marker event in an IKET trace.
type IKETMarker struct {
	LocationID int    `json:"location_id"`
	Timestamp  uint64 `json:"ts"`
	RegionID   int    `json:"region_id"`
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
		var ct struct {
			StringTable   []string `json:"stringTable"`
			LocationTable []struct {
				SMID   int    `json:"smId"`
				CTAID  [3]int `json:"ctaId"`
				WarpID int    `json:"warpId"`
			} `json:"locationTable"`
			Launches []struct {
				KernelName string `json:"kernelName"`
				Ranges     []struct {
					RangeNameIdx int    `json:"rangeNameIdx"`
					StartTs      uint64 `json:"startTs"`
					EndTs        uint64 `json:"endTs"`
					WarpLocIdxs  []int  `json:"warpLocIdxs"`
				} `json:"ranges"`
				Markers []struct {
					MarkerNameIdx int    `json:"markerNameIdx"`
					Timestamp     uint64 `json:"timestamp"`
					LocIdx        int    `json:"locIdx"`
				} `json:"markers"`
			} `json:"launches"`
			XLib *struct {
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
				Block: loc.CTAID[0],
				SM:    loc.SMID,
				Warp:  loc.WarpID,
			}
		}
		for li, l := range ct.Launches {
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
				ranges = append(ranges, IKETRange{
					LocationID: locID,
					StartTs:    r.StartTs,
					EndTs:      r.EndTs,
					DurNs:      dur,
					RegionID:   r.RangeNameIdx,
				})
			}
			var markers []IKETMarker
			for _, m := range l.Markers {
				markers = append(markers, IKETMarker{
					LocationID: m.LocIdx,
					Timestamp:  m.Timestamp,
					RegionID:   m.MarkerNameIdx,
				})
			}
			key := strconv.Itoa(li)
			t.Launches[key] = IKETLaunch{
				LaunchID:   li,
				KernelName: l.KernelName,
				Ranges:     ranges,
				Markers:    markers,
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

	convertLaunch := func(key string, launchID int, lv reflect.Value) {
		var kName string
		if f := lv.FieldByName("KernelName"); f.IsValid() && f.Kind() == reflect.String {
			kName = f.String()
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
				ranges = append(ranges, IKETRange{
					LocationID: locID,
					StartTs:    startTs,
					EndTs:      endTs,
					DurNs:      dur,
					RegionID:   regID,
				})
			}
		}
		var markers []IKETMarker
		if mf := lv.FieldByName("Markers"); mf.IsValid() && mf.Kind() == reflect.Slice {
			for j := 0; j < mf.Len(); j++ {
				m := mf.Index(j)
				markers = append(markers, IKETMarker{
					LocationID: int(m.FieldByName("LocIdx").Int()),
					Timestamp:  m.FieldByName("Timestamp").Uint(),
					RegionID:   int(m.FieldByName("MarkerNameIdx").Int()),
				})
			}
		}
		t.Launches[key] = IKETLaunch{
			LaunchID:   launchID,
			KernelName: kName,
			Ranges:     ranges,
			Markers:    markers,
		}
	}

	for i := 0; i < launchesField.Len(); i++ {
		convertLaunch(strconv.Itoa(i), i, launchesField.Index(i))
	}
	if gf := rv.FieldByName("GraphLaunches"); gf.IsValid() && gf.Kind() == reflect.Map {
		iter := gf.MapRange()
		for iter.Next() {
			gk := iter.Key().String()
			sliceVal := iter.Value()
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
		ranges = append(ranges, IKETRange{
			LocationID: locID,
			StartTs:    startTick,
			EndTs:      endTick,
			DurNs:      endTick - startTick,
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
	}
	return nil
}

func coerceClockCalibration(cal any) (ClockCalibration, bool, error) {
	if cal == nil {
		return ClockCalibration{}, false, nil
	}
	switch v := cal.(type) {
	case ClockCalibration:
		if v.Scale == 0 && v.HostBaseNs == 0 && v.DeviceBaseNs == 0 {
			return v, false, nil
		}
		if err := v.Validate(); err != nil {
			return ClockCalibration{}, false, err
		}
		return v, true, nil
	case *ClockCalibration:
		if v == nil {
			return ClockCalibration{}, false, nil
		}
		if v.Scale == 0 && v.HostBaseNs == 0 && v.DeviceBaseNs == 0 {
			return *v, false, nil
		}
		if err := v.Validate(); err != nil {
			return ClockCalibration{}, false, err
		}
		return *v, true, nil
	}

	rv := reflect.ValueOf(cal)
	if rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return ClockCalibration{}, false, nil
		}
		rv = rv.Elem()
	}
	if rv.Kind() != reflect.Struct {
		return ClockCalibration{}, false, fmt.Errorf("cudaotlp: unsupported clock calibration type %T", cal)
	}
	var out ClockCalibration
	if f := rv.FieldByName("Rank"); f.IsValid() && f.CanInt() {
		out.Rank = int(f.Int())
	}
	if f := rv.FieldByName("HostBaseNs"); f.IsValid() && f.CanUint() {
		out.HostBaseNs = f.Uint()
	}
	if f := rv.FieldByName("DeviceBaseNs"); f.IsValid() && f.CanUint() {
		out.DeviceBaseNs = f.Uint()
	}
	if f := rv.FieldByName("Scale"); f.IsValid() && f.CanFloat() {
		out.Scale = f.Float()
	}
	if out.Scale == 0 && out.HostBaseNs == 0 && out.DeviceBaseNs == 0 {
		return out, false, nil
	}
	if err := out.Validate(); err != nil {
		return ClockCalibration{}, false, err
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
	return summarizeCoercedIKET(t, ClockCalibration{}, false, opts)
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

func summarizeCoercedIKET(t *IKETTrace, cal ClockCalibration, hasCal bool, opts *IKETOptions) ([]StageSummary, error) {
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
		intervals []timeInterval
		markers   int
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
	launchKeys := make([]string, 0, len(t.Launches))
	for k := range t.Launches {
		launchKeys = append(launchKeys, k)
	}
	sort.Strings(launchKeys)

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
			a := getAccum(r.RegionID)
			a.durs = append(a.durs, dur)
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

	launchKeys := make([]string, 0, len(t.Launches))
	for k := range t.Launches {
		launchKeys = append(launchKeys, k)
	}
	sort.Strings(launchKeys)

	var out []Span
	for _, lk := range launchKeys {
		launch := t.Launches[lk]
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

		for idx, r := range launch.Ranges {
			if r.EndTs < r.StartTs {
				return nil, nil, fmt.Errorf("%w: launch %s range[%d] end_ts %d < start_ts %d",
					ErrInvertedStageSpan, lk, idx, r.EndTs, r.StartTs)
			}
			sNs, eNs := r.StartTs, r.EndTs
			if hasCal {
				sNs = calibration.MapTimestamp(r.StartTs)
				eNs = calibration.MapTimestamp(r.EndTs)
			}
			if eNs < sNs {
				return nil, nil, fmt.Errorf("%w: launch %s range[%d] calibrated end %d < start %d",
					ErrInvertedStageSpan, lk, idx, eNs, sNs)
			}
			durNs := eNs - sNs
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
			if launch.KernelName != "" {
				attrs["kernel_name"] = launch.KernelName
			}
			parentSpanID := strings.ToLower(parentKernelSpanID)
			if pIdx := parentIdx[idx]; pIdx >= 0 {
				parentSpanID = spanIDs[pIdx]
				attrs["parent_stage"] = stageNames[pIdx]
			}

			out = append(out, Span{
				TraceID:  strings.ToLower(traceID),
				SpanID:   spanIDs[idx],
				ParentID: parentSpanID,
				Name:     stageName,
				Start:    sNs,
				End:      eNs,
				Attrs:    attrs,
			})
		}
	}
	return out, summaries, nil
}

// AppendIKETChildSpans converts trace into OTLP child spans nested under
// parentKernelSpanID and appends them to spans. If parentKernelSpanID matches a
// span in spans, its TraceID and capture/engine/concurrency metadata are
// inherited automatically.
func AppendIKETChildSpans(spans []Span, parentKernelSpanID string, trace any, cal any, opts *IKETOptions) ([]Span, []StageSummary, error) {
	var traceID string
	effOpts := IKETOptions{}
	if opts != nil {
		effOpts = *opts
	}
	for i := range spans {
		if strings.EqualFold(spans[i].SpanID, parentKernelSpanID) {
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
			break
		}
	}
	if traceID == "" && len(spans) > 0 {
		traceID = spans[0].TraceID
	}
	if traceID == "" {
		return nil, nil, errors.New("cudaotlp: cannot infer trace_id from empty spans slice")
	}
	children, summaries, err := IKETChildSpans(traceID, parentKernelSpanID, trace, cal, &effOpts)
	if err != nil {
		return nil, nil, err
	}
	return append(spans, children...), summaries, nil
}
