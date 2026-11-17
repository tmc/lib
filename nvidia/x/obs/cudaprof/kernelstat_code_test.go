package cudaprof

import (
	"errors"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"reflect"
	"testing"
)

// testCode sizes kernels by name; "x" is of unknown size.
func testCode(a timeline.Activity) CodeSize {
	sizes := map[string]uint64{"a": 4096, "g": 1024, "k": 512}
	n, ok := sizes[a.Name]
	return CodeSize{ID: a.Name, TextBytes: n, Known: ok}
}

// launchSeq launches the named kernels one after the other.
func launchSeq(names ...string) []timeline.Activity {
	var acts []timeline.Activity
	for i, n := range names {
		acts = append(acts, timeline.Activity{Subtype: "kernel", Name: n, Start: int64(100 * i), End: int64(100*i + 50)})
	}
	return acts
}

func TestCodeFootprint(t *testing.T) {
	for _, tt := range []struct {
		name  string
		acts  []timeline.Activity
		want  Footprint
		extra *timeline.Activity
	}{
		{name: "empty"},
		{name: "each kernel once", acts: launchSeq("a", "g", "a", "a", "k", "g"), want: Footprint{Kernels: 3, TextBytes: 5632}},
		{name: "unknown size is a lower bound", acts: launchSeq("a", "x", "x"), want: Footprint{Kernels: 2, TextBytes: 4096, Unknown: 1}},
		{name: "a memcpy is not code", acts: launchSeq("g"), want: Footprint{Kernels: 1, TextBytes: 1024},
			extra: &timeline.Activity{Subtype: "memcpy", Name: "a"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			acts := tt.acts
			if tt.extra != nil {
				acts = append(acts, *tt.extra)
			}
			if got := CodeFootprint(acts, testCode); got != tt.want {
				t.Errorf("footprint = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestReuseDistances(t *testing.T) {
	for _, tt := range []struct {
		name string
		acts []timeline.Activity
		want map[string]Reuse
	}{
		{
			name: "launched once",
			acts: launchSeq("a", "g"),
			want: map[string]Reuse{"a": {ID: "a"}, "g": {ID: "g"}},
		},
		{
			name: "back to back is zero",
			acts: launchSeq("a", "a", "a"),
			want: map[string]Reuse{"a": {ID: "a", Reuses: 2}},
		},
		{
			// a g k g a g k g: between the two a are g and k, counted
			// once though g ran twice; g's three reuses pass k, a, k.
			name: "distinct code between",
			acts: launchSeq("a", "g", "k", "g", "a", "g", "k", "g"),
			want: map[string]Reuse{
				"a": {ID: "a", Reuses: 1, MedianBytes: 1536, MaxBytes: 1536, MedianLaunches: 3, MaxLaunches: 3},
				"g": {ID: "g", Reuses: 3, MedianBytes: 512, MaxBytes: 4096, MedianLaunches: 1, MaxLaunches: 1},
				"k": {ID: "k", Reuses: 1, MedianBytes: 5120, MaxBytes: 5120, MedianLaunches: 3, MaxLaunches: 3},
			},
		},
		{
			name: "unknown code between is a lower bound",
			acts: launchSeq("a", "x", "g", "a", "g"),
			want: map[string]Reuse{
				"a": {ID: "a", Reuses: 1, MedianBytes: 1024, MaxBytes: 1024, MedianLaunches: 2, MaxLaunches: 2, LowerBound: true},
				"g": {ID: "g", Reuses: 1, MedianBytes: 4096, MaxBytes: 4096, MedianLaunches: 1, MaxLaunches: 1},
				"x": {ID: "x"},
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := ReuseDistances(tt.acts, testCode); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("reuse = %+v, want %+v", got, tt.want)
			}
		})
	}
}

// TestReuseDistancesOrdersByStart gives the launches out of order: the
// distance is taken in start order, not record order.
func TestReuseDistancesOrdersByStart(t *testing.T) {
	acts := launchSeq("a", "g", "a")
	acts[1], acts[2] = acts[2], acts[1]
	if got := ReuseDistances(acts, testCode)["a"]; got.MaxBytes != 1024 {
		t.Errorf("a = %+v, want 1024 bytes between its launches", got)
	}
}

// idNode is a graph node kernel record that names its node.
func idNode(name string, graph, corr uint32, id uint64, start, end int64) timeline.Activity {
	return timeline.Activity{Subtype: "kernel", Name: name, Journal: "j", GraphID: graph, Correlation: corr, GraphNodeID: id, Start: start, End: end}
}

// twoReplays is graph 5 replayed twice, nodes a g k g. In the first replay
// g starts 10 ns before a ends, k starts 10 ns after g ends and the last g
// starts as k ends; in the second the figures are 30 early, 20 late, 5 early.
func twoReplays() []timeline.Activity {
	return []timeline.Activity{
		idNode("a", 5, 1, 11, 0, 100), idNode("g", 5, 1, 12, 90, 140), idNode("k", 5, 1, 13, 150, 170), idNode("g", 5, 1, 14, 170, 200),
		idNode("a", 5, 2, 11, 1000, 1100), idNode("g", 5, 2, 12, 1070, 1120), idNode("k", 5, 2, 13, 1140, 1160), idNode("g", 5, 2, 14, 1155, 1190),
	}
}

func TestNodes(t *testing.T) {
	acts := twoReplays()
	// A kernel outside any graph is no node, and record order is not start order.
	acts = append(acts, timeline.Activity{Subtype: "kernel", Name: "x", Start: 500, End: 600})
	acts[0], acts[1] = acts[1], acts[0]
	got, err := Nodes(acts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Correlation != 1 || got[1].Correlation != 2 || got[0].GraphID != 5 {
		t.Fatalf("replays = %+v, want correlations 1 and 2 of graph 5", got)
	}
	for _, r := range got {
		var names string
		for _, n := range r.Nodes {
			names += n.Name
		}
		if names != "agkg" {
			t.Errorf("replay %d nodes = %s, want agkg", r.Correlation, names)
		}
	}
	acts[2].Correlation = 0
	if _, err := Nodes(acts); !errors.Is(err, ErrUnseparated) {
		t.Errorf("node without a correlation: err = %v, want ErrUnseparated", err)
	}
}

func TestEdges(t *testing.T) {
	replays, err := Nodes(twoReplays())
	if err != nil {
		t.Fatal(err)
	}
	got, err := Edges(replays)
	if err != nil {
		t.Fatal(err)
	}
	want := []KernelStatEdge{
		{Journal: "j", GraphID: 5, Position: 0, From: 11, To: 12, FromKernel: "a", ToKernel: "g", Replays: 2, Overlapped: 2, OverlapMedianNanos: 10, OverlapMaxNanos: 30},
		{Journal: "j", GraphID: 5, Position: 1, From: 12, To: 13, FromKernel: "g", ToKernel: "k", Replays: 2, GapMedianNanos: 10},
		{Journal: "j", GraphID: 5, Position: 2, From: 13, To: 14, FromKernel: "k", ToKernel: "g", Replays: 2, Overlapped: 1, OverlapMaxNanos: 5},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("edges =\n%+v\nwant\n%+v", got, want)
	}
}

func TestEdgesUnordered(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func([]timeline.Activity)
	}{
		{"no node id", func(a []timeline.Activity) { a[2].GraphNodeID = 0 }},
		{"node twice in a replay", func(a []timeline.Activity) { a[3].GraphNodeID = 12 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			acts := twoReplays()
			tt.edit(acts)
			replays, err := Nodes(acts)
			if err != nil {
				t.Fatal(err)
			}
			if got, err := Edges(replays); !errors.Is(err, ErrUnordered) {
				t.Errorf("Edges = %+v, %v; want ErrUnordered", got, err)
			}
		})
	}
}
