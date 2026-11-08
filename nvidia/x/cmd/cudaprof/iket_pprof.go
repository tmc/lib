package main

import (
	"bytes"
	"cmp"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func isIKETTracePath(path string) bool {
	base := strings.ToLower(filepath.Base(path))
	if base == "iket.dag.json" || base == "iket_dag.json" ||
		strings.HasSuffix(base, ".iket_dag.json") || strings.HasSuffix(base, ".iket.dag.json") {
		return false
	}
	return base == "iket.trace.json" ||
		base == "iket_trace.json" ||
		strings.HasSuffix(base, ".iket.json") ||
		strings.HasSuffix(base, ".trace.json")
}

func readIKETTraceCapture(path string) (*cudacapture.Capture, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, iketMaxBytes))
	if err != nil {
		return nil, err
	}
	it, err := iket.ParseTrace(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	prof, err := iketTraceToProfile(it)
	if err != nil {
		return nil, err
	}
	base := filepath.Base(path)
	return &cudacapture.Capture{
		Profile: prof,
		CodeUnavailable: map[string]string{
			"cubin": "bare IKET trace",
		},
		Files: map[string][]byte{
			base: raw,
		},
	}, nil
}

// iketTraceToProfile projects an [iket.Trace] into a pprof profile.
//
// Because pprof sums sample values across the profile, nested ranges on the
// same (launch, locIdx) are emitted with self time (direct child durations
// subtracted from the enclosing parent range) and a callstack from the
// innermost range up through its enclosing parent ranges. That preserves two
// invariants simultaneously:
//   - The sum of all sample "duration" values equals the exact sum of top-level
//     range durations in the trace (nested ranges do not inflate the total).
//   - Each KernelName::Region function's cumulative duration in `cudaprof -top`
//     matches its total duration in [iket.Trace.SummarizeRegions].
func iketTraceToProfile(it *iket.Trace) (*profile.Profile, error) {
	if err := it.Validate(); err != nil {
		return nil, err
	}

	prof := &profile.Profile{
		SampleType: []*profile.ValueType{
			{Type: "ranges", Unit: "count"},
			{Type: "duration", Unit: "nanoseconds"},
		},
		DefaultSampleType: "duration",
		PeriodType:        &profile.ValueType{Type: "duration", Unit: "nanoseconds"},
		Period:            1,
	}

	funcByName := make(map[string]*profile.Function)
	locByName := make(map[string]*profile.Location)
	locFor := func(kernelName, regionName string) *profile.Location {
		fullName := kernelName + "::" + regionName
		if loc, ok := locByName[fullName]; ok {
			return loc
		}
		fn := &profile.Function{
			ID:         uint64(len(prof.Function) + 1),
			Name:       fullName,
			SystemName: fullName,
		}
		prof.Function = append(prof.Function, fn)
		funcByName[fullName] = fn

		loc := &profile.Location{
			ID:      uint64(len(prof.Location) + 1),
			Address: fn.ID,
			Line: []profile.Line{
				{Function: fn, Line: 1},
			},
		}
		prof.Location = append(prof.Location, loc)
		locByName[fullName] = loc
		return loc
	}

	var minStart, maxEnd uint64
	var haveBounds bool
	noteBounds := func(start, end uint64) {
		if start == 0 && end == 0 {
			return
		}
		if !haveBounds || start < minStart {
			minStart = start
		}
		if !haveBounds || end > maxEnd {
			maxEnd = end
		}
		haveBounds = true
	}

	type indexedRange struct {
		origIdx int
		r       iket.Range
	}

	projectLaunch := func(l iket.Launch) {
		for _, wl := range l.WarpLifetimes {
			noteBounds(wl.StartTs, wl.EndTs)
		}
		for _, m := range l.Markers {
			noteBounds(m.Timestamp, m.Timestamp)
		}
		if len(l.Ranges) == 0 {
			return
		}

		byLoc := make(map[int][]indexedRange)
		var locOrder []int
		for idx, r := range l.Ranges {
			noteBounds(r.StartTs, r.EndTs)
			locIdx := r.PrimaryLocIdx()
			if locIdx < 0 {
				continue
			}
			if _, ok := byLoc[locIdx]; !ok {
				locOrder = append(locOrder, locIdx)
			}
			byLoc[locIdx] = append(byLoc[locIdx], indexedRange{origIdx: idx, r: r})
		}
		slices.Sort(locOrder)

		for _, locIdx := range locOrder {
			nodes := byLoc[locIdx]
			slices.SortFunc(nodes, func(a, b indexedRange) int {
				if a.r.StartTs != b.r.StartTs {
					return cmp.Compare(a.r.StartTs, b.r.StartTs)
				}
				if a.r.EndTs != b.r.EndTs {
					// Longer enclosing range comes before shorter inner range.
					return cmp.Compare(b.r.EndTs, a.r.EndTs)
				}
				return cmp.Compare(a.origIdx, b.origIdx)
			})

			parent := make([]int, len(nodes))
			for i := range nodes {
				parent[i] = -1
				for j := i - 1; j >= 0; j-- {
					if nodes[j].r.StartTs <= nodes[i].r.StartTs && nodes[i].r.EndTs <= nodes[j].r.EndTs {
						parent[i] = j
						break
					}
				}
			}

			childDur := make([]uint64, len(nodes))
			for i, p := range parent {
				if p >= 0 {
					childDur[p] += nodes[i].r.EndTs - nodes[i].r.StartTs
				}
			}

			loc := it.LocationTable[locIdx]
			blockStr := fmt.Sprintf("%d,%d,%d", loc.CTAID[0], loc.CTAID[1], loc.CTAID[2])
			warpStr := strconv.Itoa(loc.WarpID)
			rankStr := strconv.Itoa(loc.Rank)

			for i, nd := range nodes {
				totalDur := nd.r.EndTs - nd.r.StartTs
				var selfDur uint64
				if totalDur > childDur[i] {
					selfDur = totalDur - childDur[i]
				}

				var stack []*profile.Location
				for cur := i; cur >= 0; cur = parent[cur] {
					regName := it.StringTable[nodes[cur].r.RangeNameIdx]
					stack = append(stack, locFor(l.KernelName, regName))
				}

				regionName := it.StringTable[nd.r.RangeNameIdx]
				prof.Sample = append(prof.Sample, &profile.Sample{
					Location: stack,
					Value:    []int64{1, int64(selfDur)},
					Label: map[string][]string{
						"region": {regionName},
						"kernel": {l.KernelName},
						"block":  {blockStr},
						"warp":   {warpStr},
						"rank":   {rankStr},
					},
					NumLabel: map[string][]int64{
						"block": {int64(loc.CTAID[0])},
						"warp":  {int64(loc.WarpID)},
						"rank":  {int64(loc.Rank)},
					},
					NumUnit: map[string][]string{
						"block": {"index"},
						"warp":  {"index"},
						"rank":  {"index"},
					},
				})
			}
		}
	}

	for _, l := range it.Launches {
		projectLaunch(l)
	}
	graphKeys := make([]string, 0, len(it.GraphLaunches))
	for k := range it.GraphLaunches {
		graphKeys = append(graphKeys, k)
	}
	slices.Sort(graphKeys)
	var graphLaunches int
	for _, k := range graphKeys {
		gls := it.GraphLaunches[k]
		graphLaunches += len(gls)
		for _, l := range gls {
			projectLaunch(l)
		}
	}

	if haveBounds && maxEnd > minStart {
		prof.DurationNanos = int64(maxEnd - minStart)
	}
	if summaries, err := it.SummarizeRegions(); err == nil {
		prof.Comments = append(prof.Comments,
			fmt.Sprintf("IKET trace: %d launch(es), %d graph launch(es), %d region(s)",
				len(it.Launches), graphLaunches, len(summaries)))
	}
	return prof, nil
}

func appendIKETProfile(p *profile.Profile, it *iket.Trace, iketName string) {
	if p == nil || it == nil {
		return
	}
	var graphLaunches int
	for _, gls := range it.GraphLaunches {
		graphLaunches += len(gls)
	}
	if summaries, err := it.SummarizeRegions(); err == nil {
		comment := fmt.Sprintf("IKET trace (%s): %d launch(es), %d graph launch(es), %d region(s)",
			iketName, len(it.Launches), graphLaunches, len(summaries))
		if !slices.Contains(p.Comments, comment) {
			p.Comments = append(p.Comments, comment)
		}
	}
	if len(p.Sample) == 0 {
		if iketProf, err := iketTraceToProfile(it); err == nil {
			p.SampleType = iketProf.SampleType
			p.DefaultSampleType = iketProf.DefaultSampleType
			p.PeriodType = iketProf.PeriodType
			p.Period = iketProf.Period
			p.Function = iketProf.Function
			p.Location = iketProf.Location
			p.Sample = iketProf.Sample
			if p.DurationNanos == 0 {
				p.DurationNanos = iketProf.DurationNanos
			}
		}
	}
}
