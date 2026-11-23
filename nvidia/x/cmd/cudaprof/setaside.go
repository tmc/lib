package main

import (
	"fmt"
	"sort"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// SetAside is what a report left out of a capture that sampled hardware
// counters. A sampled launch runs with the profiler armed: the profiler
// launches a kernel of its own under the launch's correlation id and holds
// the host for milliseconds around it, so neither the records in such an
// interval nor the time it spans is a timing of the workload. The capture's
// status lists the intervals; a report drops every device record that
// touches one and takes the intervals out of the window it measures.
//
// The intervals are taken as time on the capture's one timeline: in a
// capture of several processes, an interval of one process sets aside the
// records of all of them.
type SetAside struct {
	// Sampled is how many launches the capture sampled.
	Sampled uint64 `json:"sampled"`
	// Records counts the device records dropped, over the whole capture,
	// and KernelNanos the summed duration of the kernels among them.
	Records     int   `json:"records"`
	KernelNanos int64 `json:"kernel_ns"`
	// Intervals counts the intervals set aside and IntervalNanos the time
	// they span, over the whole capture. WindowNanos is the part of it
	// inside the measured window, which the window's time leaves out.
	Intervals     int   `json:"intervals"`
	IntervalNanos int64 `json:"interval_ns"`
	WindowNanos   int64 `json:"window_ns"`
	// Unmatched counts sampled launches the capture found no record of,
	// and Incomplete reports a list of sampled launches that was cut
	// short. Either means sampled launches may remain in the figures.
	Unmatched  uint64 `json:"unmatched,omitempty"`
	Incomplete bool   `json:"incomplete,omitempty"`

	spans []cudaprof.Pair // disjoint, by start
	// Keep only bounds of excluded timing records for empty-window diagnostics.
	removed []cudaprof.Pair
}

// dropSetAside drops from acts the records a capture's sampling set aside and
// says what it dropped. It returns acts and nil for a capture that sampled
// nothing. A capture that sampled launches and does not say where is
// refused: read as it stands, its sampled launches would count as workload.
func dropSetAside(m *captureMetrics, acts []timeline.Activity) ([]timeline.Activity, *SetAside, error) {
	if m == nil || m.Sampled == 0 && m.SetAside == nil {
		return acts, nil, nil
	}
	const remedy = "its sampled launches and the profiler's kernels cannot be told from the workload; capture again with this cudaprof, or with --metrics=off"
	if m.SetAside == nil {
		return nil, nil, fmt.Errorf("the capture sampled %d launch(es) for hardware counters and its status records no set_aside: %s", m.Sampled, remedy)
	}
	if m.SetAside.Records > 0 && len(m.SetAside.Windows) == 0 {
		return nil, nil, fmt.Errorf("the capture set %d record(s) aside for hardware counters and its status records no set_aside windows: %s", m.SetAside.Records, remedy)
	}
	out := &SetAside{Sampled: m.Sampled, Unmatched: m.SetAside.Unmatched, Incomplete: m.SetAside.Incomplete}
	for _, w := range m.SetAside.Windows {
		if w.End < w.Start {
			return nil, nil, fmt.Errorf("set_aside window [%d,%d) of process %d ends before it starts", w.Start, w.End, w.Process)
		}
		out.spans = append(out.spans, cudaprof.Pair{Start: int64(w.Start), End: int64(w.End)})
	}
	sort.Slice(out.spans, func(i, j int) bool { return out.spans[i].Start < out.spans[j].Start })
	merged := out.spans[:0]
	for _, p := range out.spans {
		if n := len(merged); n > 0 && p.Start <= merged[n-1].End {
			merged[n-1].End = max(merged[n-1].End, p.End)
			continue
		}
		merged = append(merged, p)
	}
	out.spans = merged
	out.Intervals = len(merged)
	for _, p := range merged {
		out.IntervalNanos += p.End - p.Start
	}
	if len(merged) == 0 {
		return acts, out, nil
	}
	kept := make([]timeline.Activity, 0, len(acts))
	for _, a := range acts {
		if !out.touches(a.Start, a.End) {
			kept = append(kept, a)
			continue
		}
		out.Records++
		if activityClass(a.Subtype) >= 0 && a.End >= a.Start {
			out.removed = append(out.removed, cudaprof.Pair{Start: a.Start, End: a.End})
		}
		if a.Subtype == "kernel" && a.End > a.Start {
			out.KernelNanos += a.End - a.Start
		}
	}
	return kept, out, nil
}

func (s *SetAside) removedIn(sel cudaprof.WindowSelection) bool {
	if s != nil {
		for _, p := range s.removed {
			if sel.Place(p.Start, p.End) == cudaprof.Inside {
				return true
			}
		}
	}
	return false
}

// touches reports whether the record [start, end) overlaps an interval set
// aside, or, for a record of no duration, lies in one. An interval runs
// from the start of one record to the end of another, so the records that
// bound it overlap it, and a record that only abuts it does not.
func (s *SetAside) touches(start, end int64) bool {
	if start == end {
		i := sort.Search(len(s.spans), func(i int) bool { return s.spans[i].End >= start })
		return i < len(s.spans) && s.spans[i].Start <= start
	}
	i := sort.Search(len(s.spans), func(i int) bool { return s.spans[i].End > start })
	return i < len(s.spans) && s.spans[i].Start < end
}

// within returns the parts of the intervals set aside that sel covers.
func (s *SetAside) within(sel cudaprof.WindowSelection) []timeline.Interval {
	if s == nil {
		return nil
	}
	var out []timeline.Interval
	for _, p := range s.spans {
		for _, q := range sel.Intersect(p.Start, p.End) {
			out = append(out, timeline.Interval{Start: uint64(q.Start), End: uint64(q.End)})
		}
	}
	return out
}

// notes says what was set aside, and what may not have been.
func (s *SetAside) notes() []string {
	if s == nil {
		return nil
	}
	notes := []string{fmt.Sprintf("the capture sampled %d launch(es) for hardware counters: %d device record(s) (%d ns of kernel time) in %d interval(s) spanning %d ns are set aside and are in no figure, %d ns of them inside the window, which the window's time leaves out. They are the sampled launches, the profiler's own kernels and the launches either side.",
		s.Sampled, s.Records, s.KernelNanos, s.Intervals, s.IntervalNanos, s.WindowNanos)}
	if s.Unmatched > 0 || s.Incomplete {
		why := fmt.Sprintf("%d sampled launch(es) had no record to set aside", s.Unmatched)
		if s.Incomplete {
			why += "; the capture's list of sampled launches was cut short"
		}
		notes = append(notes, "SAMPLED LAUNCHES MAY REMAIN IN THE FIGURES: "+why+". A kernel named by the profiler, and idle time around it, may be counted as workload.")
	}
	return notes
}
