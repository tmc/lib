package iket

import (
	"bufio"
	"cmp"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
)

// ClockCalibration maps device %globaltimer timestamps to a reference host or
// cluster-wide nanosecond timeline:
//
//	calibratedNs = HostBaseNs + uint64(float64(deviceTs - DeviceBaseNs) * Scale)
type ClockCalibration struct {
	Rank         int
	HostBaseNs   uint64
	DeviceBaseNs uint64
	Scale        float64 // defaults to 1.0 when 0
}

// Validate checks that c has a non-negative rank and a finite, non-negative scale.
func (c ClockCalibration) Validate() error {
	if c.Rank < 0 {
		return fmt.Errorf("iket: negative calibration rank %d", c.Rank)
	}
	if math.IsNaN(c.Scale) || math.IsInf(c.Scale, 0) || c.Scale < 0 {
		return fmt.Errorf("iket: invalid calibration scale %v", c.Scale)
	}
	return nil
}

// MapTimestamp applies the affine clock calibration to deviceTs, clamping to 0
// if deviceTs < c.DeviceBaseNs and c.HostBaseNs would underflow.
func (c ClockCalibration) MapTimestamp(deviceTs uint64) uint64 {
	scale := c.Scale
	if scale == 0 {
		scale = 1.0
	}
	if deviceTs >= c.DeviceBaseNs {
		diff := deviceTs - c.DeviceBaseNs
		if scale == 1.0 {
			return c.HostBaseNs + diff
		}
		return c.HostBaseNs + uint64(float64(diff)*scale)
	}
	diff := c.DeviceBaseNs - deviceTs
	var scaled uint64
	if scale == 1.0 {
		scaled = diff
	} else {
		scaled = uint64(float64(diff) * scale)
	}
	if scaled >= c.HostBaseNs {
		return 0
	}
	return c.HostBaseNs - scaled
}

// CalibrateTrace validates trace and cal, deep-copies trace, and maps all
// range, marker, warp-lifetime, and internal-event timestamps via cal.MapTimestamp.
func CalibrateTrace(trace *Trace, cal ClockCalibration) (*Trace, error) {
	if err := trace.Validate(); err != nil {
		return nil, err
	}
	if err := cal.Validate(); err != nil {
		return nil, err
	}
	out := &Trace{
		StringTable:       slices.Clone(trace.StringTable),
		LocationTable:     slices.Clone(trace.LocationTable),
		Launches:          make([]Launch, len(trace.Launches)),
		TimerResolutionNs: trace.TimerResolutionNs,
	}
	if len(trace.GraphLaunches) > 0 {
		out.GraphLaunches = make(map[string][]Launch, len(trace.GraphLaunches))
	}
	mapLaunch := func(l Launch) Launch {
		cp := Launch{
			ContextID:     l.ContextID,
			GridID:        l.GridID,
			KernelName:    l.KernelName,
			GridDimX:      l.GridDimX,
			GridDimY:      l.GridDimY,
			GridDimZ:      l.GridDimZ,
			BlockDimX:     l.BlockDimX,
			BlockDimY:     l.BlockDimY,
			BlockDimZ:     l.BlockDimZ,
			Ranges:        slices.Clone(l.Ranges),
			Markers:       slices.Clone(l.Markers),
			WarpLifetimes: slices.Clone(l.WarpLifetimes),
		}
		for i := range cp.Ranges {
			cp.Ranges[i].StartTs = cal.MapTimestamp(cp.Ranges[i].StartTs)
			cp.Ranges[i].EndTs = cal.MapTimestamp(cp.Ranges[i].EndTs)
			cp.Ranges[i].WarpLocIdxs = slices.Clone(cp.Ranges[i].WarpLocIdxs)
			cp.Ranges[i].InternalEvents = slices.Clone(cp.Ranges[i].InternalEvents)
			for j := range cp.Ranges[i].InternalEvents {
				cp.Ranges[i].InternalEvents[j].Timestamp = cal.MapTimestamp(cp.Ranges[i].InternalEvents[j].Timestamp)
			}
		}
		for i := range cp.Markers {
			cp.Markers[i].Timestamp = cal.MapTimestamp(cp.Markers[i].Timestamp)
		}
		for i := range cp.WarpLifetimes {
			cp.WarpLifetimes[i].StartTs = cal.MapTimestamp(cp.WarpLifetimes[i].StartTs)
			cp.WarpLifetimes[i].EndTs = cal.MapTimestamp(cp.WarpLifetimes[i].EndTs)
		}
		return cp
	}
	for i, l := range trace.Launches {
		out.Launches[i] = mapLaunch(l)
	}
	for k, gls := range trace.GraphLaunches {
		mapped := make([]Launch, len(gls))
		for li, l := range gls {
			mapped[li] = mapLaunch(l)
		}
		out.GraphLaunches[k] = mapped
	}
	return out, nil
}

// MergeMultiRankTraces calibrates each rank's trace and merges them into a
// single unified [Trace] in deterministic rank order, setting each rank's
// [Location.Rank] without altering [Location.CTAID] so 3-D grid
// coordinates are preserved across ranks.
func MergeMultiRankTraces(traces map[int]*Trace, cals map[int]ClockCalibration) (*Trace, error) {
	if len(traces) == 0 {
		return nil, errors.New("iket: empty multi-rank trace map")
	}
	ranks := make([]int, 0, len(traces))
	for r := range traces {
		if r < 0 {
			return nil, fmt.Errorf("iket: negative rank %d", r)
		}
		ranks = append(ranks, r)
	}
	slices.Sort(ranks)

	out := &Trace{
		StringTable:   []string{},
		LocationTable: []Location{},
		Launches:      []Launch{},
	}
	stringIdx := make(map[string]int)
	internString := func(s string) int {
		if idx, ok := stringIdx[s]; ok {
			return idx
		}
		idx := len(out.StringTable)
		out.StringTable = append(out.StringTable, s)
		stringIdx[s] = idx
		return idx
	}
	locIdxMap := make(map[Location]int)
	internLoc := func(loc Location) int {
		if idx, ok := locIdxMap[loc]; ok {
			return idx
		}
		idx := len(out.LocationTable)
		out.LocationTable = append(out.LocationTable, loc)
		locIdxMap[loc] = idx
		return idx
	}

	for _, rank := range ranks {
		tr := traces[rank]
		if tr == nil {
			return nil, fmt.Errorf("iket: nil trace for rank %d", rank)
		}
		cal := ClockCalibration{Rank: rank, Scale: 1.0}
		if cals != nil {
			if c, ok := cals[rank]; ok {
				if c.Rank == 0 && rank != 0 {
					c.Rank = rank
				}
				cal = c
			}
		}
		calibrated, err := CalibrateTrace(tr, cal)
		if err != nil {
			return nil, fmt.Errorf("iket: rank %d: %w", rank, err)
		}

		strRemap := make([]int, len(calibrated.StringTable))
		for i, s := range calibrated.StringTable {
			strRemap[i] = internString(s)
		}
		locRemap := make([]int, len(calibrated.LocationTable))
		for i, loc := range calibrated.LocationTable {
			loc.Rank = rank
			locRemap[i] = internLoc(loc)
		}

		remapLaunch := func(l Launch) Launch {
			cp := Launch{
				ContextID:     l.ContextID,
				GridID:        l.GridID,
				KernelName:    l.KernelName,
				GridDimX:      l.GridDimX,
				GridDimY:      l.GridDimY,
				GridDimZ:      l.GridDimZ,
				BlockDimX:     l.BlockDimX,
				BlockDimY:     l.BlockDimY,
				BlockDimZ:     l.BlockDimZ,
				Ranges:        make([]Range, len(l.Ranges)),
				Markers:       make([]Marker, len(l.Markers)),
				WarpLifetimes: make([]WarpLifetime, len(l.WarpLifetimes)),
			}
			for i, r := range l.Ranges {
				r.RangeID = i
				r.RangeNameIdx = strRemap[r.RangeNameIdx]
				r.WarpLocIdxs = slices.Clone(r.WarpLocIdxs)
				for k, idx := range r.WarpLocIdxs {
					r.WarpLocIdxs[k] = locRemap[idx]
				}
				r.InternalEvents = slices.Clone(r.InternalEvents)
				cp.Ranges[i] = r
			}
			for i, m := range l.Markers {
				m.LocIdx = locRemap[m.LocIdx]
				m.MarkerNameIdx = strRemap[m.MarkerNameIdx]
				cp.Markers[i] = m
			}
			for i, wl := range l.WarpLifetimes {
				wl.LocIdx = locRemap[wl.LocIdx]
				cp.WarpLifetimes[i] = wl
			}
			return cp
		}

		for _, l := range calibrated.Launches {
			out.Launches = append(out.Launches, remapLaunch(l))
		}
		if len(calibrated.GraphLaunches) > 0 {
			if out.GraphLaunches == nil {
				out.GraphLaunches = make(map[string][]Launch)
			}
			keys := make([]string, 0, len(calibrated.GraphLaunches))
			for k := range calibrated.GraphLaunches {
				keys = append(keys, k)
			}
			slices.Sort(keys)
			for _, k := range keys {
				for _, l := range calibrated.GraphLaunches[k] {
					out.GraphLaunches[k] = append(out.GraphLaunches[k], remapLaunch(l))
				}
			}
		}
	}
	return out, nil
}

// WritePerfettoFlowJSON writes trace and optional dag causal dependency edges
// as Chrome/Perfetto Trace Event JSON to w.
//
// Range events are emitted as complete events ("ph":"X") with payload metadata
// in args, markers are emitted as thread-scoped instant events ("ph":"i","s":"t"),
// and when dag is non-nil, satisfied (Source, Target) occurrences on the same
// location are connected with Perfetto flow events ("ph":"s" at Source.EndTs
// and "ph":"f","bp":"e" at Target.StartTs) under category "iket_flow".
func WritePerfettoFlowJSON(w io.Writer, trace *Trace, dag *DAG) error {
	if w == nil {
		return errors.New("iket: nil writer")
	}
	if err := trace.Validate(); err != nil {
		return err
	}
	if dag != nil {
		if err := dag.Validate(); err != nil {
			return err
		}
	}

	allLaunches := trace.orderedAllLaunches()

	var origin uint64
	hasOrigin := false
	noteTs := func(ts uint64) {
		if !hasOrigin || ts < origin {
			origin = ts
			hasOrigin = true
		}
	}
	for _, l := range allLaunches {
		for _, r := range l.Ranges {
			noteTs(r.StartTs)
		}
		for _, m := range l.Markers {
			noteTs(m.Timestamp)
		}
	}

	bw := bufio.NewWriter(w)
	fmt.Fprintf(bw, `{"displayTimeUnit":"ns","otherData":{"clock":"globaltimer","origin_ns":"%d"},"traceEvents":[`, origin)
	sep := "\n"
	emit := func(format string, args ...any) {
		bw.WriteString(sep)
		fmt.Fprintf(bw, format, args...)
		sep = ",\n"
	}

	seenPids := make(map[int]bool)
	for locIdx, loc := range trace.LocationTable {
		pid := loc.Rank
		if !seenPids[pid] {
			seenPids[pid] = true
			emit(`{"ph":"M","name":"process_name","pid":%d,"args":{"name":"Rank %d"}}`, pid, pid)
		}
		emit(`{"ph":"M","name":"thread_name","pid":%d,"tid":%d,"args":{"name":"rank %d block (%d,%d,%d) warp %d"}}`,
			pid, locIdx, loc.Rank, loc.CTAID[0], loc.CTAID[1], loc.CTAID[2], loc.WarpID)
	}

	var nextFlowID uint64 = 1
	for _, l := range allLaunches {
		for _, r := range l.Ranges {
			locIdx := r.PrimaryLocIdx()
			loc := trace.LocationTable[locIdx]
			name := quote(trace.StringTable[r.RangeNameIdx])
			pVal := "0"
			if !r.PayloadVal.IsZero() {
				if b, err := r.PayloadVal.MarshalJSON(); err == nil {
					pVal = string(b)
				}
			}
			emit(`{"ph":"X","name":%s,"cat":"iket","pid":%d,"tid":%d,"ts":%s,"dur":%s,"args":{"locIdx":%d,"rank":%d,"payloadType":%d,"payloadVal":%s}}`,
				name, loc.Rank, locIdx, micros(r.StartTs-origin), micros(r.EndTs-r.StartTs),
				locIdx, loc.Rank, r.PayloadType, pVal)
		}
		for _, m := range l.Markers {
			loc := trace.LocationTable[m.LocIdx]
			name := quote(trace.StringTable[m.MarkerNameIdx])
			pVal := "0"
			if !m.PayloadVal.IsZero() {
				if b, err := m.PayloadVal.MarshalJSON(); err == nil {
					pVal = string(b)
				}
			}
			emit(`{"ph":"i","s":"t","name":%s,"cat":"iket","pid":%d,"tid":%d,"ts":%s,"args":{"locIdx":%d,"rank":%d,"payloadType":%d,"payloadVal":%s}}`,
				name, loc.Rank, m.LocIdx, micros(m.Timestamp-origin),
				m.LocIdx, loc.Rank, m.PayloadType, pVal)
		}

		if dag == nil {
			continue
		}

		byLocAndName := make(map[int]map[string][]Range)
		var locIdxs []int
		for _, r := range l.Ranges {
			locIdx := r.PrimaryLocIdx()
			byName, ok := byLocAndName[locIdx]
			if !ok {
				byName = make(map[string][]Range)
				byLocAndName[locIdx] = byName
				locIdxs = append(locIdxs, locIdx)
			}
			name := trace.StringTable[r.RangeNameIdx]
			byName[name] = append(byName[name], r)
		}
		slices.Sort(locIdxs)
		for _, locIdx := range locIdxs {
			byName := byLocAndName[locIdx]
			for name := range byName {
				slices.SortFunc(byName[name], func(a, b Range) int {
					if a.StartTs != b.StartTs {
						return cmp.Compare(a.StartTs, b.StartTs)
					}
					return cmp.Compare(a.EndTs, b.EndTs)
				})
			}
		}

		for _, edge := range dag.Edges {
			flowName := edge.Label
			if flowName == "" {
				flowName = edge.Source + "->" + edge.Target
			}
			quotedFlowName := quote(flowName)
			for _, locIdx := range locIdxs {
				byName := byLocAndName[locIdx]
				srcs := byName[edge.Source]
				dsts := byName[edge.Target]
				n := min(len(srcs), len(dsts))
				loc := trace.LocationTable[locIdx]
				for k := 0; k < n; k++ {
					if dsts[k].StartTs < srcs[k].EndTs {
						continue
					}
					id := nextFlowID
					nextFlowID++
					emit(`{"ph":"s","name":%s,"cat":"iket_flow","id":%d,"pid":%d,"tid":%d,"ts":%s}`,
						quotedFlowName, id, loc.Rank, locIdx, micros(srcs[k].EndTs-origin))
					emit(`{"ph":"f","bp":"e","name":%s,"cat":"iket_flow","id":%d,"pid":%d,"tid":%d,"ts":%s}`,
						quotedFlowName, id, loc.Rank, locIdx, micros(dsts[k].StartTs-origin))
				}
			}
		}
	}

	bw.WriteString("\n]}\n")
	return bw.Flush()
}
