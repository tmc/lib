package iteration

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"regexp"
	"strings"
	"testing"
)

// stream builds n iterations of 1000ns on one stream, each a marker kernel
// and work kernels, submitted in order. steps holds the step each was
// submitted in: the marker's iteration.
func stream(n, work int) (timeline.Records, []int) {
	var r timeline.Records
	var steps []int
	add := func(name string, start int64, step int) {
		r.Activities = append(r.Activities, timeline.Activity{Journal: "j", Subtype: "kernel", Name: name, Stream: 7, Correlation: uint32(len(r.Activities) + 1), Start: start, End: start + 5})
		steps = append(steps, step)
	}
	for i := range n {
		at := int64(1000 * i)
		add("mark", at, i)
		for k := range work {
			add("work", at+20+20*int64(k), i)
		}
	}
	return r, steps
}

// first returns the index of iteration i's first work kernel.
func first(i, work int) int { return i*(work+1) + 1 }

func TestStreamOrder(t *testing.T) {
	mark := regexp.MustCompile(`^mark$`)
	tests := []struct {
		name   string
		edit   func(r *timeline.Records, steps []int)
		steps  bool
		skip   int
		want   StreamOrder
		bounds string
		pass   bool
		fail   string // in Gate.Failures
		indet  string // in Gate.Indeterminate
	}{
		{name: "in order", edit: func(*timeline.Records, []int) {}, want: StreamOrder{Streams: 1, Kernels: 15}, bounds: DeviceStart, pass: true},
		{
			name: "inversion inside an iteration",
			edit: func(r *timeline.Records, _ []int) {
				// The second work kernel of iteration 2 starts 5ns before
				// the first, both after the marker.
				r.Activities[first(2, 2)+1].Start = r.Activities[first(2, 2)].Start - 5
			},
			want: StreamOrder{Streams: 1, Kernels: 15, Inversions: 1, InvertedStreams: 1, WorstNanos: 5}, bounds: DeviceStart, pass: true,
		},
		{
			name: "inversion across a marker",
			edit: func(r *timeline.Records, _ []int) {
				// Iteration 2's first work kernel starts before its marker,
				// so device starts count it in iteration 1.
				r.Activities[first(2, 2)].Start = 2000 - 30
			},
			want: StreamOrder{Streams: 1, Kernels: 15, Inversions: 1, InvertedStreams: 1, WorstNanos: 30, Crossing: 1, WorstCrossingNanos: 30}, bounds: DeviceStart,
			indet: "device timestamps violate stream order: 1 kernels started before a kernel submitted ahead of them on the same stream (worst 30 ns, 1 streams), 1 of them across an iteration boundary (worst 30 ns), so the launch gate cannot say which iteration they ran in; not judged: steady iterations launched different numbers of kernels: 3 in iteration 0,3; 4 in iteration 1; 2 in iteration 2",
		},
		{
			name: "several kernels behind one marker",
			edit: func(r *timeline.Records, _ []int) {
				// As in block 2 C2: iteration 2's work kernels, in order
				// among themselves, all start before its marker.
				r.Activities[first(2, 2)].Start = 2000 - 30
				r.Activities[first(2, 2)+1].Start = 2000 - 20
			},
			want: StreamOrder{Streams: 1, Kernels: 15, Inversions: 2, InvertedStreams: 1, WorstNanos: 30, Crossing: 2, WorstCrossingNanos: 30}, bounds: DeviceStart,
			indet: "2 of them across an iteration boundary",
		},
		{
			name: "marker starts before an earlier submission",
			edit: func(r *timeline.Records, _ []int) {
				// The marker of iteration 3 starts before iteration 2's
				// last work kernel, which device starts then count in 3.
				r.Activities[first(2, 2)+1].Start = 3000 + 10
			},
			want: StreamOrder{Streams: 1, Kernels: 15, Inversions: 1, InvertedStreams: 1, WorstNanos: 10, Crossing: 1, WorstCrossingNanos: 10}, bounds: DeviceStart,
			indet: "1 of them across an iteration boundary",
		},
		{
			name: "inversion across a warm-up marker",
			edit: func(r *timeline.Records, _ []int) {
				r.Activities[first(1, 2)].Start = 1000 - 30
			},
			skip: 2,
			want: StreamOrder{Streams: 1, Kernels: 15, Inversions: 1, InvertedStreams: 1, WorstNanos: 30}, bounds: DeviceStart, pass: true,
		},
		{
			name: "real kernel-count change",
			edit: func(r *timeline.Records, _ []int) {
				r.Activities = append(r.Activities, timeline.Activity{Journal: "j", Subtype: "kernel", Name: "work", Stream: 9, Correlation: 99, Start: 3900, End: 3905})
			},
			want: StreamOrder{Streams: 2, Kernels: 16}, bounds: DeviceStart,
			fail: "steady iterations launched different numbers of kernels: 3 in iteration 0-2; 4 in iteration 3",
		},
		{
			name: "graph nodes share a correlation",
			edit: func(r *timeline.Records, _ []int) {
				r.Activities[first(2, 2)+1].Correlation = r.Activities[first(2, 2)].Correlation
				r.Activities[first(2, 2)+1].Start = r.Activities[first(2, 2)].Start - 5
			},
			want: StreamOrder{Streams: 1, Kernels: 15}, bounds: DeviceStart, pass: true,
		},
		{
			name: "other streams are not ordered",
			edit: func(r *timeline.Records, _ []int) {
				r.Activities[first(2, 2)].Stream = 8
				r.Activities[first(2, 2)].Start = 2000 - 30
			},
			want: StreamOrder{Streams: 2, Kernels: 15}, bounds: DeviceStart,
			fail: "steady iterations launched different numbers",
		},
		{
			name: "steps: inversion across a marker",
			edit: func(r *timeline.Records, _ []int) {
				r.Activities[first(2, 2)].Start = 2000 - 30
			},
			steps: true,
			want:  StreamOrder{Streams: 1, Kernels: 15, Inversions: 1, InvertedStreams: 1, WorstNanos: 30}, bounds: NVTXStep, pass: true,
		},
		{
			name: "steps: inversion across the steady window's edge",
			edit: func(r *timeline.Records, _ []int) {
				r.Activities[first(4, 2)].Start = 4000 - 30
			},
			steps: true,
			want:  StreamOrder{Streams: 1, Kernels: 15, Inversions: 1, InvertedStreams: 1, WorstNanos: 30, Crossing: 1, WorstCrossingNanos: 30}, bounds: NVTXStep,
			indet: "across an edge of the steady window",
		},
		{
			name: "steps: real kernel-count change",
			edit: func(r *timeline.Records, steps []int) {
				r.Activities[first(2, 2)].Start = 2000 - 30
				steps[first(2, 2)] = 1
			},
			steps: true,
			want:  StreamOrder{Streams: 1, Kernels: 15, Inversions: 1, InvertedStreams: 1, WorstNanos: 30}, bounds: NVTXStep,
			fail: "steady steps launched different numbers of kernels: 3 in step 0,3-4; 4 in step 1; 2 in step 2",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, steps := stream(5, 2)
			tt.edit(&r, steps)
			opts := Options{Marker: mark, Expect: 5, Skip: tt.skip}
			if tt.steps {
				opts.Steps = steps[:len(r.Activities)]
			}
			rep, err := Analyze(r, opts)
			if err != nil {
				t.Fatal(err)
			}
			tt.want.Order = "correlation"
			if rep.StreamOrder != tt.want {
				t.Errorf("stream order %+v, want %+v", rep.StreamOrder, tt.want)
			}
			if rep.Boundaries != tt.bounds {
				t.Errorf("boundaries %q (fallback %q), want %q", rep.Boundaries, rep.StepFallback, tt.bounds)
			}
			g := rep.Gate
			if g.Pass != tt.pass {
				t.Errorf("pass %v, want %v: %+v", g.Pass, tt.pass, g)
			}
			if got := strings.Join(g.Failures, "\n"); tt.fail == "" && got != "" || !strings.Contains(got, tt.fail) {
				t.Errorf("failures %q, want %q", got, tt.fail)
			}
			if got := strings.Join(g.Indeterminate, "\n"); tt.indet == "" && got != "" || !strings.Contains(got, tt.indet) {
				t.Errorf("indeterminate %q, want %q", got, tt.indet)
			}
		})
	}
}

func TestStepFallback(t *testing.T) {
	mark := regexp.MustCompile(`^mark$`)
	tests := []struct {
		name string
		edit func(steps []int) []int
		want string
	}{
		{"kernel without a step", func(s []int) []int { s[first(2, 2)] = -1; return s }, "1 kernels in the steady window have no step"},
		{"steps are not iterations", func(s []int) []int {
			for i := range s {
				s[i] /= 2
			}
			return s
		}, "3 steps for 5 markers"},
		{"wrong length", func(s []int) []int { return s[:3] }, "3 steps for 15 records"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, steps := stream(5, 2)
			rep, err := Analyze(r, Options{Marker: mark, Steps: tt.edit(steps)})
			if err != nil {
				t.Fatal(err)
			}
			if rep.Boundaries != DeviceStart || rep.StepFallback != tt.want || !rep.Gate.Pass {
				t.Errorf("boundaries %q, fallback %q, gate %+v; want %s, %q, pass", rep.Boundaries, rep.StepFallback, rep.Gate, DeviceStart, tt.want)
			}
		})
	}
}
