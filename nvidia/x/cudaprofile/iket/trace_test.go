package iket

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
)

type chromeDoc struct {
	DisplayTimeUnit string         `json:"displayTimeUnit"`
	OtherData       map[string]any `json:"otherData"`
	TraceEvents     []chromeEvent  `json:"traceEvents"`
}

type chromeEvent struct {
	Ph   string         `json:"ph"`
	S    string         `json:"s,omitempty"`
	Name string         `json:"name"`
	Pid  *int64         `json:"pid"`
	Tid  *int64         `json:"tid"`
	Ts   *float64       `json:"ts"`
	Dur  *float64       `json:"dur"`
	Args map[string]any `json:"args"`
}

func sampleSpanTrace() *cudaprofile.Trace {
	return &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 3, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1500, End: 2200, SM: 0, Block: 0, Warp: 0, ID: 2},
			{Start: 1050, End: 3000, SM: 3, Block: 2, Warp: 0, ID: 1},
			{Start: 1100, End: 1600, SM: 4, Block: 1, Warp: 1, ID: 1},
			{Start: 1600, End: 1600, SM: 4, Block: 1, Warp: 1, ID: 2},
		},
	}
}

func TestTraceRoundTrip(t *testing.T) {
	tr := sampleSpanTrace()
	names := map[uint16]string{
		1: "tma_load",
		2: "mma_ready",
	}
	grid := [3]int{2, 2, 1}
	block := [3]int{64, 1, 1}

	var buf bytes.Buffer
	if err := WriteSpanTrace(&buf, tr, "gemm_iket_kernel", grid, block, names); err != nil {
		t.Fatal(err)
	}
	it, err := ParseTrace(&buf)
	if err != nil {
		t.Fatalf("ParseTrace: %v", err)
	}
	if len(it.Launches) != 1 {
		t.Fatalf("len(Launches) = %d, want 1", len(it.Launches))
	}
	l := it.Launches[0]
	if l.KernelName != "gemm_iket_kernel" || l.GridDims() != grid || l.BlockDims() != block {
		t.Fatalf("launch metadata = %+v", l)
	}
	// sample has 5 events: 4 with End > Start and 1 with Start == End == 1600.
	if len(l.Ranges) != 4 || len(l.Markers) != 1 {
		t.Fatalf("ranges=%d markers=%d, want 4 ranges and 1 marker", len(l.Ranges), len(l.Markers))
	}
	if l.Markers[0].Timestamp != 1600 || it.StringTable[l.Markers[0].MarkerNameIdx] != "mma_ready" {
		t.Errorf("marker[0] = %+v, want timestamp 1600 and name mma_ready", l.Markers[0])
	}
	if len(l.WarpLifetimes) != 3 {
		t.Errorf("warpLifetimes=%d, want 3", len(l.WarpLifetimes))
	}

	backTr, backNames := it.ToSpanTrace()
	if backTr == nil {
		t.Fatal("ToSpanTrace returned nil")
	}
	if len(backTr.Events) != 5 {
		t.Fatalf("backTr events = %d, want 5", len(backTr.Events))
	}
	markers := 0
	for _, ev := range backTr.Events {
		if ev.IsMarker() {
			markers++
		}
		if backNames[ev.ID] == "" {
			t.Errorf("missing name for event ID %d", ev.ID)
		}
	}
	if markers != 1 {
		t.Errorf("markers after ToSpanTrace = %d, want 1", markers)
	}
}

func TestTraceRejects(t *testing.T) {
	tr := sampleSpanTrace()
	var nilTr *cudaprofile.Trace
	if _, err := FromSpanTrace(nilTr, "k", [3]int{1, 1, 1}, [3]int{32, 1, 1}, nil); err == nil {
		t.Error("nil trace accepted")
	}
	emptyTr := &cudaprofile.Trace{Config: cudaprofile.Config{Rings: 1, Capacity: 1}}
	if _, err := FromSpanTrace(emptyTr, "k", [3]int{1, 1, 1}, [3]int{32, 1, 1}, nil); !errors.Is(err, cudaprofile.ErrNoEvents) {
		t.Errorf("empty trace err = %v, want ErrNoEvents", err)
	}
	if _, err := FromSpanTrace(tr, "", [3]int{1, 1, 1}, [3]int{32, 1, 1}, nil); err == nil {
		t.Error("empty kernelName accepted")
	}
	if _, err := FromSpanTrace(tr, "k", [3]int{0, 1, 1}, [3]int{32, 1, 1}, nil); err == nil {
		t.Error("zero grid dimension accepted")
	}
	if _, err := FromSpanTrace(tr, "k", [3]int{1, 1, 1}, [3]int{0, 1, 1}, nil); err == nil {
		t.Error("zero block dimension accepted")
	}
	longName := strings.Repeat("a", MaxEventNameLen+1)
	if _, err := FromSpanTrace(tr, "k", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: longName}); err == nil {
		t.Error("33-byte event name accepted")
	}
	if _, err := FromSpanTrace(tr, "k", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: "bad\x80name"}); err == nil {
		t.Error("invalid UTF-8 event name accepted")
	}

	if _, err := ParseTrace(nil); err == nil {
		t.Error("ParseTrace(nil) accepted")
	}

	validBase := func() *Trace {
		it, err := FromSpanTrace(tr, "k", [3]int{2, 2, 1}, [3]int{64, 1, 1}, map[uint16]string{1: "load", 2: "mma"})
		if err != nil {
			t.Fatal(err)
		}
		return it
	}

	for _, tt := range []struct {
		name   string
		mutate func(*Trace)
		want   string
	}{
		{"empty stringTable entry", func(it *Trace) { it.StringTable[0] = "" }, "empty"},
		{"negative location", func(it *Trace) { it.LocationTable[0].WarpID = -1 }, "negative coordinate"},
		{"empty kernelName", func(it *Trace) { it.Launches[0].KernelName = "" }, "empty kernelName"},
		{"bad grid", func(it *Trace) { it.Launches[0].GridDimY = 0 }, "invalid grid"},
		{"bad block", func(it *Trace) { it.Launches[0].BlockDimX = -1 }, "invalid block"},
		{"empty range warpLocIdxs", func(it *Trace) { it.Launches[0].Ranges[0].WarpLocIdxs = nil }, "warpLocIdxs"},
		{"bad range warpLocIdx", func(it *Trace) { it.Launches[0].Ranges[0].WarpLocIdxs[0] = 99 }, "warpLocIdxs"},
		{"bad range nameIdx", func(it *Trace) { it.Launches[0].Ranges[0].RangeNameIdx = 99 }, "rangeNameIdx"},
		{"inverted range", func(it *Trace) { it.Launches[0].Ranges[0].EndTs = 1 }, "endTs"},
		{"bad marker locIdx", func(it *Trace) { it.Launches[0].Markers[0].LocIdx = -1 }, "locIdx"},
		{"bad marker nameIdx", func(it *Trace) { it.Launches[0].Markers[0].MarkerNameIdx = 99 }, "markerNameIdx"},
		{"bad lifetime locIdx", func(it *Trace) { it.Launches[0].WarpLifetimes[0].LocIdx = 99 }, "locIdx"},
		{"inverted lifetime", func(it *Trace) { it.Launches[0].WarpLifetimes[0].EndTs = 1 }, "endTs"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			it := validBase()
			tt.mutate(it)
			if err := it.Validate(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Validate() = %v, want substring %q", err, tt.want)
			}
		})
	}
}

func TestDAGRoundTripAndRejects(t *testing.T) {
	d, err := NewDAG("gemm_pipeline")
	if err != nil {
		t.Fatal(err)
	}
	if err := d.AddEdge("load_a", "mma", "smem_a", "tma_mbar"); err != nil {
		t.Fatal(err)
	}
	if err := d.AddEdge("load_b", "mma", "smem_b", "tma_mbar"); err != nil {
		t.Fatal(err)
	}
	if err := d.AddEdge("mma", "epilogue", "accum", "tcgen05_fence"); err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	if err := d.WriteJSON(&buf); err != nil {
		t.Fatal(err)
	}
	got, err := ParseDAG(&buf)
	if err != nil {
		t.Fatalf("ParseDAG: %v", err)
	}
	if got.Name != "gemm_pipeline" || len(got.Regions) != 4 || len(got.Edges) != 3 {
		t.Fatalf("ParseDAG = %+v", got)
	}

	if _, err := NewDAG(""); err == nil {
		t.Error("NewDAG empty name accepted")
	}
	if _, err := NewDAG(strings.Repeat("x", MaxEventNameLen+1)); err == nil {
		t.Error("NewDAG overlong name accepted")
	}
	var nilDAG *DAG
	if err := nilDAG.AddEdge("a", "b", "", ""); err == nil {
		t.Error("nil DAG AddEdge accepted")
	}
	if err := nilDAG.Validate(); err == nil {
		t.Error("nil DAG Validate accepted")
	}
	if _, err := ParseDAG(nil); err == nil {
		t.Error("ParseDAG(nil) accepted")
	}

	badDup := &DAG{Name: "dup", Regions: []string{"a", "a"}}
	if err := badDup.Validate(); err == nil || !strings.Contains(err.Error(), "duplicate region") {
		t.Errorf("duplicate region err = %v", err)
	}
	badEdge := &DAG{Name: "missing", Regions: []string{"a"}, Edges: []DAGEdge{{Source: "a", Target: "b"}}}
	if err := badEdge.Validate(); err == nil || !strings.Contains(err.Error(), "not in regions") {
		t.Errorf("missing target region err = %v", err)
	}
}

func TestWriteChromeTraceMarkers(t *testing.T) {
	for _, tt := range []struct {
		name       string
		events     []cudaprofile.Event
		wantPhases []string
		wantScopes []string
		wantHasDur []bool
	}{
		{
			name: "span only",
			events: []cudaprofile.Event{
				{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1},
			},
			wantPhases: []string{"X"},
			wantScopes: []string{""},
			wantHasDur: []bool{true},
		},
		{
			name: "marker only",
			events: []cudaprofile.Event{
				{Start: 1000, End: 1000, SM: 0, Block: 0, Warp: 0, ID: 1},
			},
			wantPhases: []string{"i"},
			wantScopes: []string{"t"},
			wantHasDur: []bool{false},
		},
		{
			name: "interleaved markers and spans",
			events: []cudaprofile.Event{
				{Start: 1000, End: 1000, SM: 0, Block: 1, Warp: 2, ID: 1},
				{Start: 1000, End: 1400, SM: 0, Block: 1, Warp: 2, ID: 2},
				{Start: 1400, End: 1400, SM: 0, Block: 1, Warp: 2, ID: 3},
			},
			wantPhases: []string{"i", "X", "i"},
			wantScopes: []string{"t", "", "t"},
			wantHasDur: []bool{false, true, false},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tr := &cudaprofile.Trace{
				Config: cudaprofile.Config{Rings: 1, Capacity: len(tt.events)},
				Events: tt.events,
			}
			var out bytes.Buffer
			if err := tr.WriteChromeTrace(&out, map[uint16]string{1: "mark_a", 2: "span_b", 3: "mark_c"}); err != nil {
				t.Fatal(err)
			}
			var doc chromeDoc
			dec := json.NewDecoder(&out)
			dec.DisallowUnknownFields()
			if err := dec.Decode(&doc); err != nil {
				t.Fatalf("Decode chrome JSON: %v\n%s", err, out.String())
			}
			var gotPh, gotS []string
			var gotHasDur []bool
			for _, e := range doc.TraceEvents {
				if e.Ph == "M" {
					continue
				}
				gotPh = append(gotPh, e.Ph)
				gotS = append(gotS, e.S)
				gotHasDur = append(gotHasDur, e.Dur != nil)
			}
			if !reflect.DeepEqual(gotPh, tt.wantPhases) || !reflect.DeepEqual(gotS, tt.wantScopes) || !reflect.DeepEqual(gotHasDur, tt.wantHasDur) {
				t.Errorf("ph=%v s=%v hasDur=%v, want ph=%v s=%v hasDur=%v",
					gotPh, gotS, gotHasDur, tt.wantPhases, tt.wantScopes, tt.wantHasDur)
			}
		})
	}
}

func TestTraceAppendAndGraphLaunches(t *testing.T) {
	tr1 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1000, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	tr2 := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 2000, End: 2600, SM: 0, Block: 0, Warp: 0, ID: 2},
			{Start: 2600, End: 3000, SM: 0, Block: 1, Warp: 1, ID: 3},
		},
	}
	trGraph := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 4000, End: 4500, SM: 0, Block: 1, Warp: 1, ID: 3},
		},
	}

	names := map[uint16]string{1: "arrive", 2: "load", 3: "mma"}
	grid := [3]int{2, 1, 1}
	block := [3]int{64, 1, 1}

	it, err := FromSpanTrace(tr1, "k_prefill", grid, block, names)
	if err != nil {
		t.Fatal(err)
	}
	if err := it.AppendSpanTrace(tr2, "k_decode", grid, block, names); err != nil {
		t.Fatal(err)
	}
	if err := it.AppendGraphSpanTrace(7, trGraph, "k_graph_step1", grid, block, names); err != nil {
		t.Fatal(err)
	}
	if err := it.AppendGraphSpanTrace(7, tr1, "k_graph_step2", grid, block, names); err != nil {
		t.Fatal(err)
	}

	// Verify string table and location table deduplication across all 4 launches.
	wantStrings := []string{"arrive", "load", "mma"}
	if !reflect.DeepEqual(it.StringTable, wantStrings) {
		t.Errorf("StringTable = %v, want %v", it.StringTable, wantStrings)
	}
	wantLocs := []Location{
		{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
		{SMID: 0, CTAID: [3]int{1, 0, 0}, WarpID: 1, BlockX: 1},
	}
	if !reflect.DeepEqual(it.LocationTable, wantLocs) {
		t.Errorf("LocationTable = %v, want %v", it.LocationTable, wantLocs)
	}
	if len(it.Launches) != 2 {
		t.Fatalf("len(Launches) = %d, want 2", len(it.Launches))
	}
	if len(it.GraphLaunches) != 1 || len(it.GraphLaunches["graph_exec_7:0"]) != 2 {
		t.Fatalf("GraphLaunches = %+v, want 1 graph (graph_exec_7:0) with 2 launches", it.GraphLaunches)
	}

	if err := it.AppendGraphSpanTrace(-1, tr1, "bad", grid, block, names); err == nil {
		t.Error("AppendGraphSpanTrace accepted negative graphID")
	}
	var nilIT *Trace
	if err := nilIT.AppendSpanTrace(tr1, "k", grid, block, names); err == nil {
		t.Error("nil Trace.AppendSpanTrace accepted")
	}

	var buf bytes.Buffer
	if err := it.WriteJSON(&buf); err != nil {
		t.Fatal(err)
	}
	parsed, err := ParseTrace(&buf)
	if err != nil {
		t.Fatal(err)
	}
	roundTr, roundNames := parsed.ToSpanTrace()
	if roundTr == nil {
		t.Fatal("ToSpanTrace returned nil")
	}
	if len(roundTr.Events) != 7 {
		t.Fatalf("round-trip events = %d, want 7", len(roundTr.Events))
	}
	if len(roundNames) != 3 {
		t.Errorf("round-trip names = %v, want 3 entries", roundNames)
	}
}

func TestTraceSummarizeRegions(t *testing.T) {
	for _, tt := range []struct {
		name   string
		events []cudaprofile.Event
		names  map[uint16]string
		want   []RegionSummary
	}{
		{
			name: "markers and multiple ranges per region",
			events: []cudaprofile.Event{
				{Start: 1000, End: 1000, Block: 0, Warp: 0, ID: 1},
				{Start: 2000, End: 2000, Block: 0, Warp: 1, ID: 1},
				{Start: 1000, End: 1100, Block: 0, Warp: 0, ID: 2}, // 100
				{Start: 1200, End: 1500, Block: 0, Warp: 0, ID: 2}, // 300
				{Start: 1600, End: 2200, Block: 0, Warp: 1, ID: 2}, // 600
				{Start: 2200, End: 2450, Block: 0, Warp: 0, ID: 3}, // 250
			},
			names: map[uint16]string{1: "arrive", 2: "mma_loop", 3: "epilogue"},
			want: []RegionSummary{
				{Name: "arrive", Ranges: 0, Markers: 2},
				{Name: "epilogue", Ranges: 1, Markers: 0, MinDurNs: 250, P50DurNs: 250, MaxDurNs: 250, TotalDurNs: 250},
				{Name: "mma_loop", Ranges: 3, Markers: 0, MinDurNs: 100, P50DurNs: 300, MaxDurNs: 600, TotalDurNs: 1000},
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tr := &cudaprofile.Trace{
				Config: cudaprofile.Config{Rings: 1, Capacity: len(tt.events)},
				Events: tt.events,
			}
			it, err := FromSpanTrace(tr, "k", [3]int{1, 1, 1}, [3]int{64, 1, 1}, tt.names)
			if err != nil {
				t.Fatal(err)
			}
			got, err := it.SummarizeRegions()
			if err != nil {
				t.Fatalf("SummarizeRegions: %v", err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("SummarizeRegions:\n got %+v\nwant %+v", got, tt.want)
			}
		})
	}
}

func TestDAGCheckTrace(t *testing.T) {
	dag, err := NewDAG("gemm_pipe")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("load", "mma", "smem", "mbar"); err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("mma", "epilogue", "tmem", "fence"); err != nil {
		t.Fatal(err)
	}

	for _, tt := range []struct {
		name           string
		events         []cudaprofile.Event
		wantSummaries  []DAGEdgeSummary
		wantViolations []DAGViolation
	}{
		{
			name: "compliant trace across two iterations",
			events: []cudaprofile.Event{
				{Start: 1000, End: 1200, Block: 0, Warp: 0, ID: 1}, // load #0
				{Start: 1250, End: 1600, Block: 0, Warp: 0, ID: 2}, // mma #0 (gap +50)
				{Start: 1620, End: 1700, Block: 0, Warp: 0, ID: 3}, // epilogue #0 (gap +20 vs mma #0 end 1600)
				{Start: 1600, End: 1800, Block: 0, Warp: 0, ID: 1}, // load #1
				{Start: 1900, End: 2300, Block: 0, Warp: 0, ID: 2}, // mma #1 (gap +100)
				{Start: 2340, End: 2450, Block: 0, Warp: 0, ID: 3}, // epilogue #1 (gap +40 vs mma #1 end 2300)
			},
			wantSummaries: []DAGEdgeSummary{
				{Source: "load", Target: "mma", Label: "smem", Via: "mbar", Count: 2, Violations: 0, MinGapNs: 50, MaxGapNs: 100, TotalGapNs: 150},
				{Source: "mma", Target: "epilogue", Label: "tmem", Via: "fence", Count: 2, Violations: 0, MinGapNs: 20, MaxGapNs: 40, TotalGapNs: 60},
			},
			wantViolations: nil,
		},
		{
			name: "planted causal inversion on load->mma",
			events: []cudaprofile.Event{
				{Start: 1000, End: 1300, Block: 1, Warp: 1, ID: 1}, // load #0 ends at 1300
				{Start: 1200, End: 1500, Block: 1, Warp: 1, ID: 2}, // mma #0 starts at 1200 (gap -100, violation)
				{Start: 1550, End: 1700, Block: 1, Warp: 1, ID: 3}, // epilogue #0 starts at 1550 (gap +50)
			},
			wantSummaries: []DAGEdgeSummary{
				{Source: "load", Target: "mma", Label: "smem", Via: "mbar", Count: 1, Violations: 1, MinGapNs: -100, MaxGapNs: -100, TotalGapNs: -100},
				{Source: "mma", Target: "epilogue", Label: "tmem", Via: "fence", Count: 1, Violations: 0, MinGapNs: 50, MaxGapNs: 50, TotalGapNs: 50},
			},
			wantViolations: []DAGViolation{
				{
					Kind:        ViolationOrdering,
					LaunchIndex: 0,
					Location:    Location{SMID: 0, CTAID: [3]int{1, 0, 0}, WarpID: 1, BlockX: 1},
					Source:      "load",
					Target:      "mma",
					SourceEnd:   1300,
					TargetStart: 1200,
				},
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tr := &cudaprofile.Trace{
				Config: cudaprofile.Config{Rings: 1, Capacity: len(tt.events)},
				Events: tt.events,
			}
			it, err := FromSpanTrace(tr, "k", [3]int{2, 1, 1}, [3]int{64, 1, 1}, map[uint16]string{
				1: "load",
				2: "mma",
				3: "epilogue",
			})
			if err != nil {
				t.Fatal(err)
			}
			sums, viols, err := dag.CheckTrace(it)
			if err != nil {
				t.Fatalf("CheckTrace: %v", err)
			}
			if !reflect.DeepEqual(sums, tt.wantSummaries) {
				t.Errorf("summaries:\n got %+v\nwant %+v", sums, tt.wantSummaries)
			}
			if !reflect.DeepEqual(viols, tt.wantViolations) {
				t.Errorf("violations:\n got %+v\nwant %+v", viols, tt.wantViolations)
			}
		})
	}
}

func TestParseTraceCUTLASSDoc(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "cutlass_doc_example.trace.json"))
	if err != nil {
		t.Fatal(err)
	}
	it, err := ParseTrace(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseTrace(cutlass_doc_example.trace.json): %v", err)
	}
	if len(it.StringTable) != 2 || len(it.LocationTable) != 1 || len(it.Launches) != 1 || len(it.GraphLaunches["graph_exec_1:0"]) != 1 {
		t.Fatalf("unexpected doc trace shape: %+v", it)
	}
	// Verify round-trip preserves structure.
	var buf bytes.Buffer
	if err := it.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	it2, err := ParseTrace(&buf)
	if err != nil {
		t.Fatalf("round-trip ParseTrace: %v", err)
	}
	if !reflect.DeepEqual(it, it2) {
		t.Fatalf("round-trip mismatch:\n got %+v\nwant %+v", it2, it)
	}
}

func TestParseTraceCUTLASSGB10(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "cutlass_gb10.trace.json"))
	if err != nil {
		t.Fatal(err)
	}
	it, err := ParseTrace(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseTrace(cutlass_gb10.trace.json): %v", err)
	}
	if it.Meta == nil || it.Meta.Version != 1 {
		t.Fatalf("Meta = %+v, want version 1", it.Meta)
	}
	if len(it.StringTable) != 9 || len(it.LocationTable) != 2 || len(it.Launches) != 1 || len(it.GraphLaunches["graph_exec_2:0"]) != 1 {
		t.Fatalf("unexpected GB10 trace shape: strings=%d locs=%d launches=%d graphLaunches=%d",
			len(it.StringTable), len(it.LocationTable), len(it.Launches), len(it.GraphLaunches["graph_exec_2:0"]))
	}
	l := it.Launches[0]
	if l.EnabledCluster == nil || *l.EnabledCluster != (ClusterCoord{X: 1, Y: 0, Z: 0}) {
		t.Fatalf("EnabledCluster = %+v, want {1, 0, 0}", l.EnabledCluster)
	}
	if l.SingleClusterActive == nil || *l.SingleClusterActive != 1 {
		t.Fatalf("SingleClusterActive = %v, want 1", l.SingleClusterActive)
	}
	if len(l.Ranges) != 6 || len(l.Markers) != 8 || len(l.WarpLifetimes) != 2 {
		t.Fatalf("Launches[0]: ranges=%d markers=%d warpLifetimes=%d, want 6, 8, 2",
			len(l.Ranges), len(l.Markers), len(l.WarpLifetimes))
	}
	// Verify IEEE-754 integer bit-pattern decoding on real run-iket FP32 (3.5) and FP64 (6.25) markers.
	if fv, err := l.Markers[1].PayloadVal.FloatForType(l.Markers[1].PayloadType); err != nil || fv != 3.5 {
		t.Fatalf("Markers[1] (FP32) = (%v, %v), want 3.5", fv, err)
	}
	if iv, err := l.Markers[2].PayloadVal.Int(); err != nil || iv != 4294967296 {
		t.Fatalf("Markers[2] (I64) = (%v, %v), want 4294967296", iv, err)
	}
	if fv, err := l.Markers[3].PayloadVal.FloatForType(l.Markers[3].PayloadType); err != nil || fv != 6.25 {
		t.Fatalf("Markers[3] (FP64) = (%v, %v), want 6.25", fv, err)
	}
	// Verify range payload fallback from r.InternalEvents[0].
	pType, pVal := l.Ranges[0].EffectivePayload()
	if pType != PayloadI32 || pVal != "1" {
		t.Fatalf("Ranges[0].EffectivePayload() = (%v, %q), want (PayloadI32, \"1\")", pType, pVal)
	}

	var buf bytes.Buffer
	if err := it.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	it2, err := ParseTrace(&buf)
	if err != nil {
		t.Fatalf("round-trip ParseTrace: %v", err)
	}
	if !reflect.DeepEqual(it, it2) {
		t.Fatalf("round-trip mismatch:\n got %+v\nwant %+v", it2, it)
	}
}

func TestParsePayloadTypes(t *testing.T) {
	raw := `{
  "stringTable": ["checkpoint", "tile_range"],
  "locationTable": [{"smId": 0, "tpcId": 0, "gpcId": 0, "ctaId": [0, 0, 0], "warpId": 0}],
  "launches": [{
    "contextId": 1, "gridId": 1, "kernelName": "k",
    "gridDimX": 1, "gridDimY": 1, "gridDimZ": 1,
    "blockDimX": 32, "blockDimY": 1, "blockDimZ": 1,
    "ranges": [
      {"rangeId": 0, "rangeNameIdx": 1, "rangeColor": 0, "rangeScope": 0, "rangeType": 1, "startTs": 0, "endTs": 100, "internalEvents": [], "warpLocIdxs": [0], "payloadType": 1, "payloadVal": -7},
      {"rangeId": 1, "rangeNameIdx": 1, "rangeColor": 0, "rangeScope": 0, "rangeType": 1, "startTs": 100, "endTs": 200, "internalEvents": [], "warpLocIdxs": [0], "payloadType": 6, "payloadVal": 0},
      {"rangeId": 2, "rangeNameIdx": 1, "rangeColor": 0, "rangeScope": 0, "rangeType": 1, "startTs": 200, "endTs": 300, "internalEvents": [], "warpLocIdxs": [0], "payloadType": 7, "payloadVal": -9000000000},
      {"rangeId": 3, "rangeNameIdx": 1, "rangeColor": 0, "rangeScope": 0, "rangeType": 1, "startTs": 300, "endTs": 400, "internalEvents": [], "warpLocIdxs": [0], "payloadType": 14, "payloadVal": 2.75},
      {"rangeId": 4, "rangeNameIdx": 1, "rangeColor": 0, "rangeScope": 0, "rangeType": 1, "startTs": 400, "endTs": 500, "internalEvents": [], "warpLocIdxs": [0], "payloadType": 15, "payloadVal": "0xdeadbeef"}
    ],
    "markers": [
      {"markerNameIdx": 0, "timestamp": 100, "color": -1, "locIdx": 0, "payloadType": 13, "payloadVal": 3.5}
    ],
    "warpLifetimes": [{"startTs": 0, "endTs": 500, "locIdx": 0}]
  }]
}`
	it, err := ParseTrace(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("ParseTrace(payload types): %v", err)
	}
	if fv, err := it.Launches[0].Markers[0].PayloadVal.Float(); err != nil || fv != 3.5 {
		t.Fatalf("Markers[0].PayloadVal.Float() = (%v, %v), want 3.5", fv, err)
	}
	if iv, err := it.Launches[0].Ranges[0].PayloadVal.Int(); err != nil || iv != -7 {
		t.Fatalf("Ranges[0].PayloadVal.Int() = (%v, %v), want -7", iv, err)
	}
	if uv, err := it.Launches[0].Ranges[1].PayloadVal.Uint(); err != nil || uv != 0 {
		t.Fatalf("Ranges[1].PayloadVal.Uint() = (%v, %v), want 0", uv, err)
	}
	var rtBuf bytes.Buffer
	if err := it.WriteJSON(&rtBuf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	// Verify zero payloadVal on payloadType 6 is preserved in JSON.
	if !strings.Contains(rtBuf.String(), `"payloadType": 6`) || !strings.Contains(rtBuf.String(), `"payloadVal": 0`) {
		t.Fatalf("zero payloadVal omitted from JSON:\n%s", rtBuf.String())
	}
	var chromeBuf bytes.Buffer
	if err := it.WriteChromeTraceWithPayloads(&chromeBuf); err != nil {
		t.Fatalf("WriteChromeTraceWithPayloads: %v", err)
	}
	for _, wantSub := range []string{`"payload_type":"fp32","payload":3.5`, `"payload_type":"fp64","payload":2.75`, `"payload_type":"pointer","payload":"0xdeadbeef"`} {
		if !strings.Contains(chromeBuf.String(), wantSub) {
			t.Errorf("WriteChromeTraceWithPayloads missing %s:\n%s", wantSub, chromeBuf.String())
		}
	}
	// Invalid payloadType 8 (cutlass skips 8) must fail closed.
	badPayload := strings.Replace(raw, `"payloadType": 13`, `"payloadType": 8`, 1)
	if _, err := ParseTrace(strings.NewReader(badPayload)); err == nil {
		t.Fatal("ParseTrace accepted invalid payloadType 8")
	}
}

func TestWriteSpanTraceDocKeys(t *testing.T) {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1},
		},
	}
	var buf bytes.Buffer
	if err := WriteSpanTrace(&buf, tr, "k", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{1: "mainloop"}); err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(buf.Bytes(), &doc); err != nil {
		t.Fatal(err)
	}
	var topKeys []string
	for k := range doc {
		topKeys = append(topKeys, k)
	}
	slices.Sort(topKeys)
	wantTopKeys := []string{"launches", "locationTable", "stringTable"}
	if !reflect.DeepEqual(topKeys, wantTopKeys) {
		t.Fatalf("top-level keys = %v, want %v", topKeys, wantTopKeys)
	}
	launches := doc["launches"].([]any)
	l0 := launches[0].(map[string]any)
	var keys []string
	for k := range l0 {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	wantKeys := []string{"blockDimX", "blockDimY", "blockDimZ", "contextId", "gridDimX", "gridDimY", "gridDimZ", "gridId", "kernelName", "markers", "ranges", "warpLifetimes"}
	if !reflect.DeepEqual(keys, wantKeys) {
		t.Fatalf("launches[0] keys = %v, want %v", keys, wantKeys)
	}
}

func TestDAGWriteJSONMatchesCUTLASS(t *testing.T) {
	want, err := os.ReadFile(filepath.Join("testdata", "cutlass_dag.iket_dag.json"))
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewDAG("gemm")
	if err != nil {
		t.Fatal(err)
	}
	if err := d.AddEdge("tma_load", "mma_main", "smem", "mbarrier"); err != nil {
		t.Fatal(err)
	}
	if err := d.AddEdge("mma_main", "epilogue", "", ""); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := d.WriteJSON(&buf); err != nil {
		t.Fatal(err)
	}
	got := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	if !bytes.Equal(got, bytes.TrimSuffix(want, []byte("\n"))) {
		t.Fatalf("DAG.WriteJSON mismatch:\ngot:\n%s\nwant:\n%s", got, want)
	}
}

func TestValidateNameUTF8(t *testing.T) {
	if err := validateName("region", "φάση"); err != nil {
		t.Fatalf("validateName(\"φάση\") = %v, want nil", err)
	}
	// 16 two-byte UTF-8 runes = 32 bytes (allowed).
	name32 := strings.Repeat("φ", 16)
	if err := validateName("region", name32); err != nil {
		t.Fatalf("validateName(32-byte UTF-8) = %v, want nil", err)
	}
	// 17 two-byte UTF-8 runes = 34 bytes (> 32 bytes, rejected).
	name34 := strings.Repeat("φ", 17)
	if err := validateName("region", name34); err == nil {
		t.Fatal("validateName(34-byte UTF-8) = nil, want error")
	}
	// Control characters and invalid UTF-8 rejected.
	if err := validateName("region", "bad\x00name"); err == nil {
		t.Fatal("validateName(NUL) = nil, want error")
	}
	if err := validateName("region", "bad\xffname"); err == nil {
		t.Fatal("validateName(invalid UTF-8) = nil, want error")
	}
}

func FuzzParseTrace(f *testing.F) {
	tr := sampleSpanTrace()
	var valid bytes.Buffer
	if err := WriteSpanTrace(&valid, tr, "fuzz_kernel", [3]int{2, 2, 1}, [3]int{64, 1, 1}, map[uint16]string{1: "load", 2: "mma"}); err == nil {
		f.Add(valid.Bytes())
	}
	f.Add([]byte(`{}`))
	f.Add([]byte(`{"stringTable":[],"locationTable":[],"launches":[]}`))
	f.Add([]byte(`{"stringTable":[""],"locationTable":[],"launches":[]}`))

	f.Fuzz(func(t *testing.T, data []byte) {
		it, err := ParseTrace(bytes.NewReader(data))
		if err != nil {
			if it != nil {
				t.Fatalf("ParseTrace returned non-nil trace with error %v", err)
			}
			return
		}
		if err := it.Validate(); err != nil {
			t.Fatalf("ParseTrace returned trace failing Validate: %v", err)
		}
		var out bytes.Buffer
		if err := it.WriteJSON(&out); err != nil {
			t.Fatalf("WriteJSON on validated trace failed: %v", err)
		}
	})
}

func FuzzParseDAG(f *testing.F) {
	d, err := NewDAG("fuzz_dag")
	if err == nil {
		_ = d.AddEdge("load", "mma", "smem", "mbar")
		var buf bytes.Buffer
		if err := d.WriteJSON(&buf); err == nil {
			f.Add(buf.Bytes())
		}
	}
	f.Add([]byte(`{"name":"empty","regions":[],"edges":[]}`))
	f.Add([]byte(`{"name":"","regions":[],"edges":[]}`))

	f.Fuzz(func(t *testing.T, data []byte) {
		dag, err := ParseDAG(bytes.NewReader(data))
		if err != nil {
			if dag != nil {
				t.Fatalf("ParseDAG returned non-nil DAG with error %v", err)
			}
			return
		}
		if err := dag.Validate(); err != nil {
			t.Fatalf("ParseDAG returned DAG failing Validate: %v", err)
		}
	})
}

func benchmarkIKETFixture(b *testing.B) (*Trace, *DAG) {
	b.Helper()
	const (
		ctas  = 16
		steps = 64
	)
	events := make([]cudaprofile.Event, 0, ctas*steps*3)
	for cta := uint32(0); cta < ctas; cta++ {
		ts := uint64(10_000 + cta*100)
		for step := 0; step < steps; step++ {
			events = append(events,
				cudaprofile.Event{Start: ts, End: ts + 200, SM: cta % 8, Block: cta, Warp: 0, ID: 1},
				cudaprofile.Event{Start: ts + 220, End: ts + 620, SM: cta % 8, Block: cta, Warp: 1, ID: 2},
				cudaprofile.Event{Start: ts + 640, End: ts + 780, SM: cta % 8, Block: cta, Warp: 2, ID: 3},
			)
			ts += 800
		}
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 8, Capacity: len(events)},
		Events: events,
	}
	it, err := FromSpanTrace(tr, "bench_ws_gemm", [3]int{ctas, 1, 1}, [3]int{128, 1, 1}, map[uint16]string{
		1: "tma_load",
		2: "tcgen05_mma",
		3: "tmem_epilogue",
	})
	if err != nil {
		b.Fatal(err)
	}
	dag, err := NewDAG("ws_gemm_pipe")
	if err != nil {
		b.Fatal(err)
	}
	if err := dag.AddEdge("tma_load", "tcgen05_mma", "smem_stage", "mbarrier"); err != nil {
		b.Fatal(err)
	}
	if err := dag.AddEdge("tcgen05_mma", "tmem_epilogue", "tmem_accum", "tcgen05_fence"); err != nil {
		b.Fatal(err)
	}
	return it, dag
}

func BenchmarkCheckTraceScoped(b *testing.B) {
	it, dag := benchmarkIKETFixture(b)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		sums, viols, err := dag.CheckTraceScoped(it, ScopeBlock)
		if err != nil || len(sums) != 2 || len(viols) != 0 {
			b.Fatalf("CheckTraceScoped: sums=%d viols=%d err=%v", len(sums), len(viols), err)
		}
	}
}

func BenchmarkCriticalPath(b *testing.B) {
	it, dag := benchmarkIKETFixture(b)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		rep, err := dag.CriticalPath(it)
		if err != nil || rep.MakespanNs == 0 {
			b.Fatalf("CriticalPath: rep=%+v err=%v", rep, err)
		}
	}
}

func BenchmarkWritePerfettoFlowJSON(b *testing.B) {
	it, dag := benchmarkIKETFixture(b)
	var buf bytes.Buffer
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		buf.Reset()
		if err := WritePerfettoFlowJSON(&buf, it, dag); err != nil {
			b.Fatal(err)
		}
	}
	b.SetBytes(int64(buf.Len()))
}
