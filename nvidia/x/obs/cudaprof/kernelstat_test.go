package cudaprof

import (
	"errors"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"reflect"
	"regexp"
	"strings"
	"testing"
)

func u32(v uint32) *uint32 { return &v }

// kernel is a kernel record of the given duration starting at start.
func kernelStatHelper(name string, start, dur int64) timeline.Activity {
	return timeline.Activity{Subtype: "kernel", Name: name, Start: start, End: start + dur}
}

func TestKernels(t *testing.T) {
	// The durations are chosen so that no two statistics of a kernel agree:
	// a mean reported as the median, or a minimum as the maximum, fails.
	acts := []timeline.Activity{
		kernelStatHelper("attn", 100, 10),
		kernelStatHelper("attn", 200, 20),
		kernelStatHelper("attn", 300, 40),
		kernelStatHelper("attn", 400, 1000), // one preempted launch
		kernelStatHelper("mlp", 500, 7),
		kernelStatHelper("mlp", 600, 5),
		kernelStatHelper("mlp", 700, 9),
		kernelStatHelper("once", 800, 3),
		{Subtype: "memcpy", Name: "attn", Start: 900, End: 999},
	}
	got, err := Kernels(acts, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		got[i].Resources = Resources{}
	}
	want := []Stat{
		{Kernel: "attn", Launches: 4, SumNanos: 1070, MedianNanos: 20, MinNanos: 10, MaxNanos: 1000},
		{Kernel: "mlp", Launches: 3, SumNanos: 21, MedianNanos: 7, MinNanos: 5, MaxNanos: 9},
		{Kernel: "once", Launches: 1, SumNanos: 3, MedianNanos: 3, MinNanos: 3, MaxNanos: 3},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Kernels =\n%+v\nwant\n%+v", got, want)
	}
	if m := got[0].MeanNanos(); m != 267.5 {
		t.Errorf("attn mean = %v, want 267.5", m)
	}
	if m := got[1].MeanNanos(); m != 7 {
		t.Errorf("mlp mean = %v, want 7", m)
	}
	if m := (Stat{}).MeanNanos(); m != 0 {
		t.Errorf("mean of no launches = %v, want 0", m)
	}

	ByLaunches(got)
	if got[0].Kernel != "attn" || got[1].Kernel != "mlp" || got[2].Kernel != "once" {
		t.Errorf("ByLaunches order = %s, %s, %s", got[0].Kernel, got[1].Kernel, got[2].Kernel)
	}

	if _, err := Kernels([]timeline.Activity{{Subtype: "kernel", Start: 5, End: 4}}, nil); err == nil {
		t.Error("inverted kernel: no error")
	}
}

func TestByLaunchesDiffersFromTime(t *testing.T) {
	acts := []timeline.Activity{kernelStatHelper("big", 0, 1000)}
	for i := int64(0); i < 5; i++ {
		acts = append(acts, kernelStatHelper("small", 2000+10*i, 2))
	}
	stats, err := Kernels(acts, nil)
	if err != nil {
		t.Fatal(err)
	}
	if stats[0].Kernel != "big" {
		t.Fatalf("by time, first = %s, want big", stats[0].Kernel)
	}
	ByLaunches(stats)
	if stats[0].Kernel != "small" {
		t.Errorf("by launches, first = %s, want small", stats[0].Kernel)
	}
}

func TestKernelsKey(t *testing.T) {
	acts := []timeline.Activity{kernelStatHelper("gemm<float>", 0, 4), kernelStatHelper("gemm<half>", 10, 6)}
	got, err := Kernels(acts, func(name string) string { return strings.SplitN(name, "<", 2)[0] })
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Kernel != "gemm" || got[0].Launches != 2 || got[0].SumNanos != 10 || got[0].MedianNanos != 4 {
		t.Errorf("Kernels = %+v, want one gemm of 2 launches, 10 ns, median 4", got)
	}
}

func TestPerStep(t *testing.T) {
	s := Stat{Launches: 12, SumNanos: 3000}
	tests := []struct {
		steps int
		want  PerStep
	}{
		{4, PerStep{Steps: 4, Launches: 3, SumNanos: 750, Whole: true}},
		{12, PerStep{Steps: 12, Launches: 1, SumNanos: 250, Whole: true}},
		{8, PerStep{Steps: 8, Launches: 1.5, SumNanos: 375, Whole: false}},
		{1, PerStep{Steps: 1, Launches: 12, SumNanos: 3000, Whole: true}},
	}
	for _, tt := range tests {
		got, err := s.PerStep(tt.steps)
		if err != nil || got != tt.want {
			t.Errorf("PerStep(%d) = %+v, %v, want %+v", tt.steps, got, err, tt.want)
		}
	}
	for _, steps := range []int{0, -1} {
		if _, err := s.PerStep(steps); err == nil {
			t.Errorf("PerStep(%d): no error", steps)
		}
	}
}

func TestCount(t *testing.T) {
	acts := []timeline.Activity{kernelStatHelper("argmax", 0, 1), kernelStatHelper("attn", 2, 1), kernelStatHelper("argmax", 4, 1), {Subtype: "memcpy", Name: "argmax"}}
	if n := CountKernelStats(acts, regexp.MustCompile("^argmax$")); n != 2 {
		t.Errorf("Count = %d, want 2", n)
	}
}

func TestResources(t *testing.T) {
	with := func(a timeline.Activity, regs, static, dynamic *uint32, block [3]int) timeline.Activity {
		a.Registers, a.StaticSharedMemory, a.SharedMemory, a.Block = regs, static, dynamic, block
		return a
	}
	acts := []timeline.Activity{
		with(kernelStatHelper("same", 0, 1), u32(32), u32(0), u32(4096), [3]int{256, 1, 1}),
		with(kernelStatHelper("same", 2, 1), u32(32), u32(0), u32(4096), [3]int{256, 1, 1}),
		with(kernelStatHelper("varies", 4, 1), u32(40), u32(64), u32(0), [3]int{128, 1, 1}),
		with(kernelStatHelper("varies", 6, 1), u32(40), u32(64), u32(8192), [3]int{16, 16, 1}),
		with(kernelStatHelper("partial", 8, 1), u32(16), u32(0), u32(0), [3]int{64, 1, 1}),
		kernelStatHelper("partial", 10, 1), // a record that carries none of them
		with(kernelStatHelper("zero", 12, 1), u32(0), u32(0), u32(0), [3]int{0, 0, 0}),
	}
	stats, err := Kernels(acts, nil)
	if err != nil {
		t.Fatal(err)
	}
	got := make(map[string]Resources)
	for _, s := range stats {
		got[s.Kernel] = s.Resources
	}
	known := func(v uint32) Resource { return Resource{Value: v, Known: true} }
	want := map[string]Resources{
		"same":    {known(32), known(0), known(4096), known(256)},
		"varies":  {known(40), known(64), Resource{Value: 8192, Known: true, Varies: true}, Resource{Value: 256, Known: true, Varies: true}},
		"partial": {},
		// A present zero is a value for shared memory and no value for
		// registers or threads.
		"zero": {Resource{}, known(0), known(0), Resource{}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("resources =\n%+v\nwant\n%+v", got, want)
	}
	for r, want := range map[Resource]string{
		{}:                                       "unknown",
		{Value: 7}:                               "unknown",
		known(0):                                 "0",
		known(48):                                "48",
		{Value: 8192, Known: true, Varies: true}: "varies (max 8192)",
	} {
		if got := r.String(); got != want {
			t.Errorf("%+v.String() = %q, want %q", r, got, want)
		}
	}
}

func kernelStatNodeHelper(graph, corr uint32, start, dur int64) timeline.Activity {
	a := kernelStatHelper("node", start, dur)
	a.GraphID, a.Correlation = graph, corr
	return a
}

func TestReplays(t *testing.T) {
	acts := []timeline.Activity{
		kernelStatHelper("eager", 0, 50),
		// Replay 7: three serial nodes with idle between them. Sum 60, span 100.
		kernelStatNodeHelper(1, 7, 1000, 20),
		kernelStatNodeHelper(1, 7, 1040, 20),
		kernelStatNodeHelper(1, 7, 1080, 20),
		// Replay 8: two dependent nodes that overlap. Sum 150, span 100, busy 100.
		kernelStatNodeHelper(1, 8, 2000, 100),
		kernelStatNodeHelper(1, 8, 2050, 50),
		// Another graph, one node.
		kernelStatNodeHelper(2, 9, 3000, 30),
	}
	envelopes := []timeline.Activity{
		{Subtype: "graph_trace", GraphID: 3, Start: 4000, End: 4500},
	}
	got, err := Replays(acts, envelopes)
	if err != nil {
		t.Fatal(err)
	}
	want := []KernelStatReplay{
		{GraphID: 1, Correlation: 7, Start: 1000, End: 1100, SpanNanos: 100, Nodes: 3, KernelSumNanos: 60, KernelBusyNanos: 60, IdleNanos: 40, Resolved: true},
		{GraphID: 1, Correlation: 8, Start: 2000, End: 2100, SpanNanos: 100, Nodes: 2, KernelSumNanos: 150, KernelBusyNanos: 100, KernelOverlapNanos: 50, Resolved: true},
		{GraphID: 2, Correlation: 9, Start: 3000, End: 3030, SpanNanos: 30, Nodes: 1, KernelSumNanos: 30, KernelBusyNanos: 30, Resolved: true},
		{GraphID: 3, Start: 4000, End: 4500, SpanNanos: 500, Envelope: true},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Replays =\n%+v\nwant\n%+v", got, want)
	}

	graphs := Graphs(got)
	wantGraphs := []KernelStatGraph{
		{GraphID: 1, Replays: 2, Resolved: 2, Nodes: 5, SpanSumNanos: 200, SpanMedianNanos: 100, ResolvedSpanSumNanos: 200, KernelSumNanos: 210, KernelSumMedianNanos: 60, KernelBusyNanos: 160, KernelOverlapNanos: 50, IdleNanos: 40},
		{GraphID: 2, Replays: 1, Resolved: 1, Nodes: 1, SpanSumNanos: 30, SpanMedianNanos: 30, ResolvedSpanSumNanos: 30, KernelSumNanos: 30, KernelSumMedianNanos: 30, KernelBusyNanos: 30},
		{GraphID: 3, Replays: 1, SpanSumNanos: 500, SpanMedianNanos: 500},
	}
	if !reflect.DeepEqual(graphs, wantGraphs) {
		t.Errorf("Graphs =\n%+v\nwant\n%+v", graphs, wantGraphs)
	}
}

func TestReplaysEnvelopeBoundsNodes(t *testing.T) {
	// An envelope that names the replay its nodes ran in gives the span;
	// the nodes still give the sum.
	acts := []timeline.Activity{kernelStatNodeHelper(1, 7, 1010, 20), kernelStatNodeHelper(1, 7, 1050, 20)}
	envelopes := []timeline.Activity{{Subtype: "graph_trace", GraphID: 1, Correlation: 7, Start: 1000, End: 1200}}
	got, err := Replays(acts, envelopes)
	if err != nil {
		t.Fatal(err)
	}
	want := []KernelStatReplay{{GraphID: 1, Correlation: 7, Start: 1000, End: 1200, SpanNanos: 200, Envelope: true, Nodes: 2, KernelSumNanos: 40, KernelBusyNanos: 40, IdleNanos: 160, Resolved: true}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Replays = %+v, want %+v", got, want)
	}
}

// TestReplayOverlap is a replay whose second node starts before the first
// ends, as a node launched with programmatic stream serialization can: the
// node durations add up to more than the device span, by the overlap.
func TestReplayOverlap(t *testing.T) {
	const us = 1000
	tests := []struct {
		name                           string
		nodes                          [][2]int64 // start, end in us
		sum, span, busy, overlap, idle int64      // in us
	}{
		{"overlap", [][2]int64{{0, 10}, {8, 20}, {20, 25}}, 27, 25, 25, 2, 0},
		{"serial", [][2]int64{{0, 10}, {10, 20}, {20, 25}}, 25, 25, 25, 0, 0},
		{"idle", [][2]int64{{0, 10}, {12, 20}, {20, 25}}, 23, 25, 23, 0, 2},
		{"overlap and idle", [][2]int64{{0, 10}, {8, 20}, {23, 25}}, 24, 25, 22, 2, 3},
		{"nested", [][2]int64{{0, 25}, {5, 10}, {5, 10}}, 35, 25, 25, 10, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var acts []timeline.Activity
			for _, n := range tt.nodes {
				acts = append(acts, kernelStatNodeHelper(9, 4, n[0]*us, (n[1]-n[0])*us))
			}
			replays, err := Replays(acts, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(replays) != 1 {
				t.Fatalf("%d replays, want 1", len(replays))
			}
			r := replays[0]
			got := [5]int64{r.KernelSumNanos, r.SpanNanos, r.KernelBusyNanos, r.KernelOverlapNanos, r.IdleNanos}
			want := [5]int64{tt.sum * us, tt.span * us, tt.busy * us, tt.overlap * us, tt.idle * us}
			if got != want {
				t.Errorf("sum, span, busy, overlap, idle = %v, want %v", got, want)
			}
			if r.KernelSumNanos != r.SpanNanos+r.KernelOverlapNanos-r.IdleNanos {
				t.Errorf("sum %d != span %d + overlap %d - idle %d", r.KernelSumNanos, r.SpanNanos, r.KernelOverlapNanos, r.IdleNanos)
			}
			g := Graphs(replays)[0]
			if g.KernelOverlapNanos != want[3] || g.IdleNanos != want[4] || g.ResolvedSpanSumNanos != want[1] {
				t.Errorf("graph overlap, idle, resolved span = %d, %d, %d; want %d, %d, %d", g.KernelOverlapNanos, g.IdleNanos, g.ResolvedSpanSumNanos, want[3], want[4], want[1])
			}
		})
	}
}

func TestReplaysUnseparated(t *testing.T) {
	_, err := Replays([]timeline.Activity{kernelStatNodeHelper(1, 0, 10, 5)}, nil)
	if !errors.Is(err, ErrUnseparated) {
		t.Errorf("error = %v, want ErrUnseparated", err)
	}
}
