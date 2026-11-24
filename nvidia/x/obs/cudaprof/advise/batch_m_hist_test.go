package advise

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestParseStepTokenCount(t *testing.T) {
	tests := []struct {
		name   string
		marker string
		wantM  int
		wantOK bool
	}{
		{
			name:   "sglang decode prefers num_tokens",
			marker: "sglang:tp_worker.forward_batch_generation mode=decode bs=16 num_tokens=16 cuda_graph=true",
			wantM:  16,
			wantOK: true,
		},
		{
			name:   "sglang extend prefers num_tokens over bs",
			marker: "sglang:scheduler.run_batch mode=extend bs=2 num_tokens=128 cuda_graph=false",
			wantM:  128,
			wantOK: true,
		},
		{
			name:   "sglang unknown zero values",
			marker: "sglang:scheduler.run_batch mode=unknown bs=0 num_tokens=0 cuda_graph=unknown",
			wantM:  0,
			wantOK: false,
		},
		{
			name:   "generic tokens key",
			marker: "decode_step_4 tokens=32",
			wantM:  32,
			wantOK: true,
		},
		{
			name:   "generic batch key",
			marker: "step_7 batch=8",
			wantM:  8,
			wantOK: true,
		},
		{
			name:   "generic bs key",
			marker: "decode bs=4",
			wantM:  4,
			wantOK: true,
		},
		{
			name:   "cudaprof v1 json num_tokens",
			marker: `cudaprof:v1 {"phase":"decode","num_tokens":64,"batch":8}`,
			wantM:  64,
			wantOK: true,
		},
		{
			name:   "cudaprof v1 json batch fallback",
			marker: `cudaprof:v1 {"phase":"decode","batch":12}`,
			wantM:  12,
			wantOK: true,
		},
		{
			name:   "cudaprof v1 json singular token index is not token count",
			marker: `cudaprof:v1 {"phase":"decode","token":5,"layer":0,"operation":"gemv"}`,
			wantM:  0,
			wantOK: false,
		},
		{
			name:   "plain step without metadata",
			marker: "decode_step_12",
			wantM:  0,
			wantOK: false,
		},
		{
			name:   "empty marker",
			marker: "",
			wantM:  0,
			wantOK: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotM, gotOK := ParseStepTokenCount(tt.marker)
			if gotM != tt.wantM || gotOK != tt.wantOK {
				t.Errorf("ParseStepTokenCount(%q) = (%d, %v), want (%d, %v)", tt.marker, gotM, gotOK, tt.wantM, tt.wantOK)
			}
		})
	}
}

func TestBuildBatchMHistogramGraphReplaysAndWindow(t *testing.T) {
	// 5 graph replays:
	// - step 0 [100..200] warmup (filtered out by Keep) -> M=128
	// - step 1 [1000..1100] -> M=16 (nested tp_worker inside scheduler)
	// - step 2 [2000..2100] -> M=16
	// - step 3 [3000..3100] -> M=64
	// - step 4 [4000..4100] -> no token metadata (unknown)
	records := timeline.Records{
		Graphs: []timeline.Activity{
			{Journal: "j0", Start: 100, End: 200, GraphID: 1, Correlation: 1},
			{Journal: "j0", Start: 1000, End: 1100, GraphID: 2, Correlation: 2},
			{Journal: "j0", Start: 2000, End: 2100, GraphID: 2, Correlation: 3},
			{Journal: "j0", Start: 3000, End: 3100, GraphID: 3, Correlation: 4},
			{Journal: "j0", Start: 4000, End: 4100, GraphID: 4, Correlation: 5},
		},
		APIs: map[uint32]timeline.Span{
			1: {Start: 90, End: 95, Thread: 7},
			2: {Start: 990, End: 995, Thread: 7},
			3: {Start: 1990, End: 1995, Thread: 7},
			4: {Start: 2990, End: 2995, Thread: 7},
			5: {Start: 3990, End: 3995, Thread: 7},
		},
		Ranges: []timeline.Range{
			{Journal: "j0", Thread: 7, Start: 80, End: 210, Name: "sglang:tp_worker.forward_batch_generation mode=extend bs=1 num_tokens=128 cuda_graph=false"},
			// Outer scheduler range has bs=4 num_tokens=32; inner tp_worker has num_tokens=16 -> innermost wins.
			{Journal: "j0", Thread: 7, Start: 950, End: 1150, Name: "sglang:scheduler.run_batch mode=decode bs=4 num_tokens=32 cuda_graph=true"},
			{Journal: "j0", Thread: 7, Start: 980, End: 1120, Name: "sglang:tp_worker.forward_batch_generation mode=decode bs=16 num_tokens=16 cuda_graph=true"},
			{Journal: "j0", Thread: 7, Start: 1980, End: 2120, Name: "decode_step tokens=16"},
			{Journal: "j0", Thread: 7, Start: 2980, End: 3120, Name: `cudaprof:v1 {"phase":"decode","num_tokens":64}`},
			// Step 4 has only an unannotated range.
			{Journal: "j0", Thread: 7, Start: 3980, End: 4120, Name: "decode_step_4"},
		},
	}

	hist := BuildBatchMHistogram(records, BatchMOptions{
		Window: "steady",
		Keep:   func(start, end int64) bool { return start >= 500 },
	})

	if hist.Window != "steady" {
		t.Errorf("Window = %q, want steady", hist.Window)
	}
	if hist.Boundary != StepBoundaryGraphReplay {
		t.Errorf("Boundary = %q, want %q", hist.Boundary, StepBoundaryGraphReplay)
	}
	if hist.TotalSteps != 4 || hist.KnownSteps != 3 || hist.UnknownSteps != 1 {
		t.Fatalf("steps = (total=%d, known=%d, unknown=%d), want (4, 3, 1)", hist.TotalSteps, hist.KnownSteps, hist.UnknownSteps)
	}
	if math.Abs(hist.UnknownSharePct-25.0) > 1e-6 {
		t.Errorf("UnknownSharePct = %.2f, want 25.0", hist.UnknownSharePct)
	}
	if !slices.Equal(hist.UniqueM, []int{16, 64}) {
		t.Errorf("UniqueM = %v, want [16 64]", hist.UniqueM)
	}
	if hist.P50M != 16 || hist.P95M != 64 || hist.MaxM != 64 {
		t.Errorf("percentiles = (p50=%d, p95=%d, max=%d), want (16, 64, 64)", hist.P50M, hist.P95M, hist.MaxM)
	}
	if len(hist.Buckets) != 2 {
		t.Fatalf("len(Buckets) = %d, want 2", len(hist.Buckets))
	}
	if hist.Buckets[0].M != 16 || hist.Buckets[0].Steps != 2 || math.Abs(hist.Buckets[0].SharePct-50.0) > 1e-6 {
		t.Errorf("Buckets[0] = %+v, want {M:16 Steps:2 SharePct:50}", hist.Buckets[0])
	}
	if hist.Buckets[1].M != 64 || hist.Buckets[1].Steps != 1 || math.Abs(hist.Buckets[1].SharePct-25.0) > 1e-6 {
		t.Errorf("Buckets[1] = %+v, want {M:64 Steps:1 SharePct:25}", hist.Buckets[1])
	}

	raw, err := json.Marshal(hist)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	for _, forbidden := range []string{`"top_k"`, `"num_experts"`, `"moe_e"`, `"moe_n"`, `"moe_k"`} {
		if strings.Contains(string(raw), forbidden) {
			t.Errorf("JSON must not fabricate MoE scalar field %s: %s", forbidden, raw)
		}
	}

	table := hist.Table()
	for _, want := range []string{"[window: steady]", "unique_m: [16, 64]", "p50=16 p95=64 max=64", "unknown", "25.00%"} {
		if !strings.Contains(table, want) {
			t.Errorf("table missing %q:\n%s", want, table)
		}
	}
}

func TestBuildBatchMHistogramNVTXOnlyNoDoubleCount(t *testing.T) {
	// Eager execution without graph replays: nested scheduler.run_batch and
	// tp_worker.forward_batch_generation must count 3 steps, not 6.
	records := timeline.Records{
		Ranges: []timeline.Range{
			{Journal: "j0", Thread: 1, Start: 100, End: 200, Name: "sglang:scheduler.run_batch mode=decode bs=8 num_tokens=8 cuda_graph=false"},
			{Journal: "j0", Thread: 1, Start: 110, End: 190, Name: "sglang:tp_worker.forward_batch_generation mode=decode bs=8 num_tokens=8 cuda_graph=false"},
			{Journal: "j0", Thread: 1, Start: 300, End: 400, Name: "sglang:scheduler.run_batch mode=decode bs=32 num_tokens=32 cuda_graph=false"},
			{Journal: "j0", Thread: 1, Start: 310, End: 390, Name: "sglang:tp_worker.forward_batch_generation mode=decode bs=32 num_tokens=32 cuda_graph=false"},
			{Journal: "j0", Thread: 1, Start: 500, End: 600, Name: "sglang:scheduler.run_batch mode=unknown bs=0 num_tokens=0 cuda_graph=unknown"},
			{Journal: "j0", Thread: 1, Start: 510, End: 590, Name: "sglang:tp_worker.forward_batch_generation mode=unknown bs=0 num_tokens=0 cuda_graph=unknown"},
		},
	}

	hist := BuildBatchMHistogram(records, BatchMOptions{})
	if hist.Boundary != StepBoundaryNVTX {
		t.Errorf("Boundary = %q, want %q", hist.Boundary, StepBoundaryNVTX)
	}
	if hist.TotalSteps != 3 || hist.KnownSteps != 2 || hist.UnknownSteps != 1 {
		t.Fatalf("steps = (total=%d, known=%d, unknown=%d), want (3, 2, 1)", hist.TotalSteps, hist.KnownSteps, hist.UnknownSteps)
	}
	if !slices.Equal(hist.UniqueM, []int{8, 32}) {
		t.Errorf("UniqueM = %v, want [8 32]", hist.UniqueM)
	}
}

func TestExtractBatchMHistogramFromJournalCapture(t *testing.T) {
	b := obsjournaltest.NewProcess(101, 1)
	steps := []struct {
		start uint64
		name  string
	}{
		{1_000_000, "sglang:tp_worker.forward_batch_generation mode=decode bs=4 num_tokens=4 cuda_graph=true"},
		{2_000_000, "sglang:tp_worker.forward_batch_generation mode=decode bs=16 num_tokens=16 cuda_graph=true"},
		{3_000_000, "sglang:tp_worker.forward_batch_generation mode=decode bs=16 num_tokens=16 cuda_graph=true"},
	}
	for i, st := range steps {
		corr := uint32(i + 1)
		b.Marker(st.name, uint32(i+1), timeline.MarkerStart, st.start-500)
		b.Call("driver", uint32(cupti.DriverCBIDCuGraphLaunch), 1, st.start-100, st.start-50, corr)
		b.GraphTrace(0, st.start, st.start+50_000, 1, corr)
		b.Append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_bf16_tn", "start": st.start + 1_000, "end": st.start + 40_000,
			"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		b.Marker(st.name, uint32(i+1), timeline.MarkerEnd, st.start+500)
	}
	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())

	hist, err := ExtractBatchMHistogram(cap, BatchMOptions{Window: "decode"})
	if err != nil {
		t.Fatalf("ExtractBatchMHistogram: %v", err)
	}
	if hist.TotalSteps != 3 || hist.KnownSteps != 3 || hist.UnknownSteps != 0 {
		t.Fatalf("got steps (%d/%d/%d), want (3/3/0)", hist.TotalSteps, hist.KnownSteps, hist.UnknownSteps)
	}
	if !slices.Equal(hist.UniqueM, []int{4, 16}) {
		t.Errorf("UniqueM = %v, want [4 16]", hist.UniqueM)
	}
	if hist.P50M != 16 || hist.P95M != 16 || hist.MaxM != 16 {
		t.Errorf("percentiles = (%d, %d, %d), want (16, 16, 16)", hist.P50M, hist.P95M, hist.MaxM)
	}
}
