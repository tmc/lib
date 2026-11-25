package timeline

import (
	"fmt"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestCorrelations(t *testing.T) {
	for _, tt := range []struct {
		name      string
		edit      func(*Records)
		api, span string
	}{
		{"nested", func(r *Records) {}, "matched", "matched"},
		{"other generation", func(r *Records) { r.Calls[0].Journal = "other" }, "missing", "missing"},
		{"reused ID", func(r *Records) { r.Calls = append(r.Calls, r.Calls[0]) }, "ambiguous", "unsupported"},
		{"zero ID", func(r *Records) { r.Activities[0].Correlation = 0 }, "missing", "missing"},
		{"missing identity", func(r *Records) { r.Activities[0].Journal = "" }, "missing", "missing"},
		{"graph", func(r *Records) { r.Activities[0].GraphID = 1 }, "unsupported", "unsupported"},
		{"missing thread", func(r *Records) { r.Calls[0].Thread = 0; r.Ranges[0].Thread = 0; r.Ranges[1].Thread = 0 }, "matched", "unsupported"},
		{"missing process", func(r *Records) { r.Calls[0].Process = 0; r.Ranges[0].Process = 0; r.Ranges[1].Process = 0 }, "matched", "unsupported"},
		{"partial crossing", func(r *Records) { r.Ranges[0].Start = 26; r.Ranges[0].End = 40 }, "matched", "ambiguous"},
		{"other thread", func(r *Records) { r.Calls[0].Thread = 9 }, "matched", "missing"},
		{"other process", func(r *Records) { r.Calls[0].Process = 9 }, "matched", "missing"},
		{"crossing ranges", func(r *Records) { r.Ranges[0].Start = 15; r.Ranges[0].End = 40; r.Ranges[1].Start = 10 }, "matched", "ambiguous"},
		{"equal ranges", func(r *Records) { r.Ranges[1] = r.Ranges[0] }, "matched", "ambiguous"},
		{"async execution", func(r *Records) { r.Activities[0].Start = 100; r.Activities[0].End = 200 }, "matched", "matched"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := Records{Activities: []Activity{{Journal: "j", Correlation: 7, Subtype: "kernel"}}, Calls: []Call{{Journal: "j", Domain: "driver", Process: 1, Thread: 2, Correlation: 7, Start: 20, End: 25}}, Ranges: []Range{{Journal: "j", Process: 1, Thread: 2, Start: 0, End: 50}, {Journal: "j", Process: 1, Thread: 2, Start: 10, End: 30}}}
			tt.edit(&r)
			got := Correlations(r, "driver")[0]
			if got.APIStatus != tt.api || got.RangeStatus != tt.span {
				t.Fatalf("got %+v, want %s/%s", got, tt.api, tt.span)
			}
			if tt.name == "nested" && got.Range != 1 {
				t.Fatalf("range=%d", got.Range)
			}
		})
	}
}

func ExampleCorrelations() {
	r := Records{Activities: []Activity{{Journal: "capture.journal", Correlation: 7}}, Calls: []Call{{Journal: "capture.journal", Process: 1, Thread: 2, Domain: "driver", Correlation: 7}}}
	m := Correlations(r, "driver")[0]
	fmt.Println(m.APIStatus, m.Call, m.RangeStatus)
	// Output: matched 0 missing
}

func TestCorrelationMetadataConflict(t *testing.T) {
	r := Records{
		Activities: []Activity{{Journal: "j", Correlation: 7}},
		Calls:      []Call{{Journal: "j", Process: 1, Thread: 2, Domain: "driver", Correlation: 7, Start: 20, End: 25}},
		Ranges: []Range{
			{Journal: "j", Process: 1, Thread: 2, Name: `cudaprof:v1 {"phase":"decode","token":1}`, Start: 1, End: 50},
			{Journal: "j", Process: 1, Thread: 2, Name: `cudaprof:v1 {"phase":"decode","token":2}`, Start: 10, End: 30},
		},
	}
	got := Correlations(r, "driver")[0]
	if got.MetadataStatus != "ambiguous" || got.Metadata != nil {
		t.Fatalf("conflicting metadata: %+v", got)
	}
	r.Ranges[1].Name = `cudaprof:v1 {"phase":"decode","operation":"gemv"}`
	got = Correlations(r, "driver")[0]
	if got.MetadataStatus != "matched" || got.Metadata.Token != nil {
		t.Fatalf("metadata inherited optional token: %+v", got)
	}
}

func TestMetadataLargeIntegerConflict(t *testing.T) {
	a, b := int64(1<<53), int64(1<<53)+1
	x, y := int(a), int(b)
	if int64(x) != a || int64(y) != b {
		t.Skip("requires 64-bit ints")
	}
	if !conflictingMetadata(obsprofcore.Metadata{Token: &x}, obsprofcore.Metadata{Token: &y}) {
		t.Fatal("lost integer precision")
	}
}

func TestCorrelationCrossingAncestor(t *testing.T) {
	name := `cudaprof:v1 {"phase":"decode","token":0}`
	r := Records{
		Activities: []Activity{{Journal: "j", Correlation: 1}},
		Calls:      []Call{{Journal: "j", Domain: "driver", Process: 1, Thread: 2, Correlation: 1, Start: 21, End: 29}},
		Ranges: []Range{
			{Journal: "j", Process: 1, Thread: 2, Name: name, Start: 20, End: 30},
			{Journal: "j", Process: 1, Thread: 2, Name: name, Start: 10, End: 40},
			{Journal: "j", Process: 1, Thread: 2, Name: name, Start: 30, End: 60},
		},
	}
	got := Correlations(r, "driver")[0]
	if got.APIStatus != "matched" || got.RangeStatus != "ambiguous" || got.MetadataStatus != "ambiguous" || got.Range != -1 || got.Metadata != nil {
		t.Fatalf("crossing ancestor qualified nested context: %+v", got)
	}
}

func TestGraphReplayCorrelation(t *testing.T) {
	for _, tt := range []struct {
		name, domain       string
		callback           uint32
		duplicate          bool
		correlation        uint32
		status, provenance string
	}{
		{"driver replay", "driver", 514, false, 7, "matched", "graph_replay"},
		{"runtime replay", "runtime", 311, false, 7, "matched", "graph_replay"},
		{"construction", "driver", 502, false, 7, "unsupported", "graph_construction"},
		{"absent launch", "driver", 514, false, 9, "missing", "unresolved"},
		{"reused launch correlation", "driver", 514, true, 7, "ambiguous", "unresolved"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := Records{
				Activities: []Activity{{Journal: "j", Subtype: "kernel", GraphID: 1, GraphNodeID: 1<<54 + 1, Context: 2, Correlation: tt.correlation, Start: 100, End: 200}},
				Calls:      []Call{{Journal: "j", Domain: tt.domain, CallbackID: tt.callback, Process: 1, Thread: 2, Correlation: 7, Start: 20, End: 25}},
				Ranges:     []Range{{Journal: "j", Process: 1, Thread: 2, Start: 10, End: 30, Name: `cudaprof:v1 {"phase":"decode","token":3,"operation":"gemv","dtype":"bf16","cache_length":128}`}},
				Graphs:     []Activity{{Journal: "j", Subtype: "graph_trace", GraphID: 1, Context: 2, Correlation: 7, Start: 90, End: 210}},
			}
			if tt.duplicate {
				r.Calls = append(r.Calls, r.Calls[0])
			}
			got := Correlations(r, tt.domain)[0]
			if got.APIStatus != tt.status || got.Provenance != tt.provenance {
				t.Fatalf("got %+v", got)
			}
			if tt.status == "matched" && (got.MetadataStatus != "matched" || *got.Metadata.Token != 3) {
				t.Fatalf("replay context missing: %+v", got)
			}
		})
	}
}

func TestDecodeGraphIdentity(t *testing.T) {
	const node = uint64(1<<54 + 1)
	b := obsjournaltest.New().Append(wire.KindActivity, map[string]any{"subtype": "kernel", "valid": true, "start": 10, "end": 20, "graph_id": 5, "graph_node_id": node, "context": 3, "runtime_correlation": 9}).Finalize()
	r, err := Decode(map[string][]byte{"j": b}, MaxRecords, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	a := r.Activities[0]
	if a.GraphID != 5 || a.GraphNodeID != node || a.Context != 3 || a.RuntimeCorrelation != 9 {
		t.Fatalf("lost graph identity: %+v", a)
	}
}

func TestRequestMetadataConflict(t *testing.T) {
	for _, tt := range []struct {
		name string
		a, b obsprofcore.Metadata
	}{
		{"request", obsprofcore.Metadata{RequestID: "a"}, obsprofcore.Metadata{RequestID: "b"}},
		{"role", obsprofcore.Metadata{Role: "warmup"}, obsprofcore.Metadata{Role: "measured"}},
		{"boundary", obsprofcore.Metadata{Boundary: "completion"}, obsprofcore.Metadata{Boundary: "consumer_delivery"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if !conflictingMetadata(tt.a, tt.b) {
				t.Fatal("conflict ignored")
			}
		})
	}
}

func TestCorrelationsGraphLifecycleLinearScale(t *testing.T) {
	const n = 5000
	ok := true
	activities := make([]Activity, n)
	calls := make([]Call, n)
	events := make([]GraphEvent, 0, n+3)
	events = append(events,
		GraphEvent{Journal: "j", Domain: "driver", Kind: "create", Graph: 10, Success: &ok},
		GraphEvent{Journal: "j", Domain: "driver", Kind: "instantiate", Graph: 10, Executable: 20, Success: &ok},
	)
	for i := range n {
		corr := uint32(i + 1)
		activities[i] = Activity{
			Journal:     "j",
			Subtype:     "kernel",
			GraphID:     1,
			Context:     1,
			Correlation: corr,
			Start:       int64(i * 100),
			End:         int64(i*100 + 50),
		}
		calls[i] = Call{
			Journal:     "j",
			Domain:      "driver",
			CallbackID:  514, // cuGraphLaunch
			Process:     1,
			Thread:      1,
			Correlation: corr,
			Start:       int64(i * 100),
			End:         int64(i*100 + 10),
		}
		events = append(events, GraphEvent{
			Journal:     "j",
			Domain:      "driver",
			Kind:        "replay",
			Executable:  20,
			Correlation: corr,
			Success:     &ok,
		})
	}
	// Duplicate correlation 1 to verify ambiguous detection is preserved.
	events = append(events, events[2])
	// Remove correlation 2's replay event to verify missing detection is preserved.
	events[3].Correlation = 999999

	start := time.Now()
	got := Correlations(Records{
		Activities:     activities,
		Calls:          calls,
		GraphLifecycle: events,
	}, "driver")
	elapsed := time.Since(start)
	if elapsed > time.Second {
		t.Fatalf("Correlations(%d activities x %d lifecycle events) took %v, want < 1s", n, len(events), elapsed)
	}
	if len(got) != n {
		t.Fatalf("len(got) = %d, want %d", len(got), n)
	}
	if got[0].LifecycleStatus != "ambiguous" {
		t.Errorf("got[0].LifecycleStatus = %q, want ambiguous", got[0].LifecycleStatus)
	}
	if got[1].LifecycleStatus != "missing" {
		t.Errorf("got[1].LifecycleStatus = %q, want missing", got[1].LifecycleStatus)
	}
	for i := 2; i < n; i++ {
		if got[i].LifecycleStatus != "matched" || got[i].Lifecycle == nil {
			t.Fatalf("got[%d] lifecycle not matched: status=%q lifecycle=%+v", i, got[i].LifecycleStatus, got[i].Lifecycle)
		}
	}
}
