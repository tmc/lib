package main

import (
	"io"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaevidence"
	"github.com/tmc/lib/nvidia/x/cudaprof/iteration"
	"github.com/tmc/lib/nvidia/x/cudaprof/marker"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
)

// orderedSteps is n training steps on one stream as step 7's campaign B
// ran them: a "boundary" marker kernel, then work kernels, each launched
// through the runtime from its step's NVTX range when annotated. Each
// step in late has its first work kernel start late ns before its own
// marker, as block 2 C2's backward kernels did; extra adds a kernel to
// the first step listed in it.
func orderedSteps(t *testing.T, n, work int, annotated bool, late map[int]int64, extra map[int]bool) timeline.Records {
	t.Helper()
	var r timeline.Records
	add := func(name string, start int64) {
		c := uint32(len(r.Activities) + 1)
		r.Activities = append(r.Activities, timeline.Activity{Journal: "j", Subtype: "kernel", Name: name, Stream: 7, Correlation: c, Start: start, End: start + 5, Grid: [3]int{1, 1, 1}, Block: [3]int{128, 1, 1}})
		r.Calls = append(r.Calls, timeline.Call{Journal: "j", Process: 1, Thread: 2, Domain: "runtime", Correlation: c, Start: start - 3, End: start - 1})
	}
	for i := range n {
		at := int64(1000 * i)
		if annotated {
			token := i
			text, err := marker.Encode(marker.Metadata{Phase: "decode", Token: &token})
			if err != nil {
				t.Fatal(err)
			}
			r.Ranges = append(r.Ranges, timeline.Range{Journal: "j", Process: 1, Thread: 2, Name: text, Start: at - 100, End: at + 899})
		}
		add("boundary", at)
		for k := range work {
			start := at + 20 + 20*int64(k)
			if d, ok := late[i]; ok && k == 0 {
				start = at - d
				// The call stays in its step's range, after the marker's.
				add("work", start)
				r.Calls[len(r.Calls)-1].Start, r.Calls[len(r.Calls)-1].End = at+1, at+2
				continue
			}
			add("work", start)
		}
		if extra[i] {
			add("work", at+20+20*int64(work))
		}
	}
	return r
}

// TestCampaignStreamOrder: device timestamps that put a kernel ahead of
// one submitted before it on its stream, across a boundary the iteration
// gate uses, make the run INCOMPLETE, never a kernel-count FAIL and never
// COMPLETE. Inversions that cross no boundary are recorded only, a real
// kernel-count change still fails, and NVTX step ranges, where present,
// count each step's kernels by submission.
func TestCampaignStreamOrder(t *testing.T) {
	tests := []struct {
		name      string
		annotated bool
		late      map[int]int64 // base arm only
		extra     map[int]bool  // base arm only
		want      cudaevidence.Verdict
		bounds    string
		order     iteration.StreamOrder // base C1's
		reason    string
	}{
		{"in order", false, nil, nil, cudaevidence.Complete, iteration.DeviceStart, iteration.StreamOrder{}, ""},
		{"inverted across a boundary", false, map[int]int64{2: 30, 3: 34}, nil, cudaevidence.Incomplete, iteration.DeviceStart,
			iteration.StreamOrder{Inversions: 2, InvertedStreams: 1, WorstNanos: 34, Crossing: 2, WorstCrossingNanos: 34},
			"block 1 C1: iteration gate cannot be judged: device timestamps violate stream order: 2 kernels started before a kernel submitted ahead of them on the same stream (worst 34 ns, 1 streams), 2 of them across an iteration boundary (worst 34 ns)"},
		{"inverted inside steps", true, map[int]int64{2: 30, 3: 34}, nil, cudaevidence.Complete, iteration.NVTXStep,
			iteration.StreamOrder{Inversions: 2, InvertedStreams: 1, WorstNanos: 34}, ""},
		{"real kernel-count change", false, nil, map[int]bool{2: true}, cudaevidence.Fail, iteration.DeviceStart, iteration.StreamOrder{},
			"iteration gate: steady iterations launched different numbers of kernels: 3 in iteration 0-1,3; 4 in iteration 2"},
		{"real kernel-count change in steps", true, map[int]int64{3: 30}, map[int]bool{2: true}, cudaevidence.Fail, iteration.NVTXStep,
			iteration.StreamOrder{Inversions: 1, InvertedStreams: 1, WorstNanos: 30},
			"iteration gate: steady steps launched different numbers of kernels: 3 in step 0-1,3-4; 4 in step 2"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := testCampaignOptions(t)
			o.domain = "launch"
			o.marker = regexp.MustCompile("^boundary$")
			o.expect = [2]int{5, 5}
			o.measure = func(_ string, arm int) (campaignMeasurement, error) {
				r := orderedSteps(t, 5, 2, tt.annotated, nil, nil)
				if arm == 0 {
					r = orderedSteps(t, 5, 2, tt.annotated, tt.late, tt.extra)
				}
				return measureCampaign(r, o.domain, iteration.Options{Marker: o.marker, Expect: o.expect[arm], Skip: o.skip})
			}
			runCampaign(o, io.Discard, io.Discard)
			r := readCampaignReport(t, o)
			if r.Verdict == nil || r.Verdict.Verdict != tt.want {
				t.Fatalf("verdict %+v, want %s", r.Verdict, tt.want)
			}
			reasons := strings.Join(r.Verdict.Reasons, "\n")
			if !strings.Contains(reasons, tt.reason) {
				t.Errorf("reasons %q, want %q", reasons, tt.reason)
			}
			if tt.want == cudaevidence.Incomplete && strings.Contains(reasons, "launched different numbers") && !strings.Contains(reasons, "not judged") {
				t.Errorf("an indeterminate gate reported as a count failure: %q", reasons)
			}
			run := r.Blocks[0].Runs[1]
			if run.Arm != "C1" || run.Iteration == nil {
				t.Fatalf("run %s: iteration %+v", run.Arm, run.Iteration)
			}
			tt.order.Order, tt.order.Streams, tt.order.Kernels = "correlation", 1, 15
			if tt.extra != nil {
				tt.order.Kernels++
			}
			if got := run.Iteration; got.Boundaries != tt.bounds || got.StreamOrder != tt.order {
				t.Errorf("C1 iteration %+v, want boundaries %s and %+v", got, tt.bounds, tt.order)
			}
			if tt.annotated == (run.Iteration.StepFallback != "") {
				t.Errorf("step fallback %q with annotated %v", run.Iteration.StepFallback, tt.annotated)
			}
			for _, b := range r.Blocks {
				if (b.DeviceWindowEffectPct != nil) != (tt.want == cudaevidence.Complete) {
					t.Errorf("block %d effect %v with verdict %s", b.Number, b.DeviceWindowEffectPct, tt.want)
				}
			}
		})
	}
}
