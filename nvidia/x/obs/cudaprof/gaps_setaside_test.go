package cudaprof

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// TestSetAside checks a timeline with one interval set aside. Activity runs
// at [0,10), [30,40) and [100,110), and [50,90) is set aside:
//
//	10-30   idle, before a launch whose call came ahead of it
//	40-50   idle, before the interval: no launch follows to classify it
//	50-90   set aside: not in the span, active or idle
//	90-100  idle, before a launch whose call came ahead of it
func TestSetAside(t *testing.T) {
	acts := []timeline.Activity{{Start: 0, End: 10, Correlation: 1}, {Start: 30, End: 40, Correlation: 2}, {Start: 100, End: 110, Correlation: 3}}
	// Every launch call returned before the timeline began.
	apis := func(timeline.Activity) (timeline.Span, bool) { return timeline.Span{Start: -20, End: -10}, true }
	aside := []timeline.Span{{Start: 50, End: 90}}

	s := computeStats(acts, apis, "overall", gapSpans{aside: aside})
	if s.SpanNanos != 70 || s.ActiveNanos != 30 || s.IdleNanos != 40 || s.SetAsideNanos != 40 || s.GapCount != 3 {
		t.Errorf("span %d, active %d, idle %d, set aside %d, %d gaps; want 70, 30, 40, 40, 3", s.SpanNanos, s.ActiveNanos, s.IdleNanos, s.SetAsideNanos, s.GapCount)
	}
	if s.SpanNanos != s.ActiveNanos+s.IdleNanos {
		t.Errorf("span %d is not active %d plus idle %d", s.SpanNanos, s.ActiveNanos, s.IdleNanos)
	}
	if s.DutyCyclePct != 30.0/70*100 {
		t.Errorf("duty cycle %v, want %v", s.DutyCyclePct, 30.0/70*100)
	}
	classes := make(map[string]Class)
	for _, c := range s.Concurrency {
		classes[c.Name] = c
	}
	if c := classes[ClassHostAhead]; c.Count != 2 || c.IdleNanos != 30 {
		t.Errorf("host ahead: %d gaps, %d ns; want 2, 30", c.Count, c.IdleNanos)
	}
	if c := classes[ClassUnmatched]; c.Count != 1 || c.IdleNanos != 10 {
		t.Errorf("unmatched: %d gaps, %d ns; want the 10 ns before the interval", c.Count, c.IdleNanos)
	}

	// The control: with nothing set aside the 60 ns between the second and
	// third activity is one idle gap.
	c := computeStats(acts, apis, "overall", gapSpans{})
	if c.SpanNanos != 110 || c.IdleNanos != 80 || c.SetAsideNanos != 0 || c.GapCount != 2 {
		t.Errorf("nothing set aside: span %d, idle %d, set aside %d, %d gaps; want 110, 80, 0, 2", c.SpanNanos, c.IdleNanos, c.SetAsideNanos, c.GapCount)
	}

	// An interval outside the activity is outside the span already.
	o := computeStats(acts, apis, "overall", gapSpans{aside: []timeline.Span{{Start: 200, End: 300}}})
	if o.SpanNanos != 110 || o.SetAsideNanos != 0 {
		t.Errorf("interval after the last activity: span %d, set aside %d; want 110, 0", o.SpanNanos, o.SetAsideNanos)
	}
}

func TestOverlapsAny(t *testing.T) {
	spans := []timeline.Span{{Start: 50, End: 90}}
	for _, tt := range []struct {
		name       string
		start, end int64
		want       bool
	}{
		{"before", 0, 40, false},
		{"abuts the start", 40, 50, false},
		{"crosses the start", 40, 51, true},
		{"inside", 60, 70, true},
		{"crosses the end", 89, 100, true},
		{"abuts the end", 90, 100, false},
		{"no duration, at the end", 90, 90, true},
		{"no duration, past the end", 91, 91, false},
	} {
		if got := overlapsAny(spans, tt.start, tt.end); got != tt.want {
			t.Errorf("%s: overlapsAny(%d, %d) = %v, want %v", tt.name, tt.start, tt.end, got, tt.want)
		}
	}
}
