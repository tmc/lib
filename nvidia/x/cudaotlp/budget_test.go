package cudaotlp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

func budgetFixture() []Span {
	trace := DeterministicTraceID("budget")
	kernel := Span{TraceID: trace, SpanID: DeterministicSpanID("kernel"), Start: 100, End: 900, Attrs: map[string]any{"span_kind": SpanKindKernel}}
	out := []Span{kernel}
	for i, duration := range []int64{10, 20, 30, 100} {
		out = append(out, Span{TraceID: trace, SpanID: DeterministicSpanID(fmt.Sprint(i)), ParentID: kernel.SpanID, Start: 100, End: 100 + uint64(duration)*2, Attrs: map[string]any{"span_kind": SpanKindIKETStage, "stage_name": "load", "duration_ns": duration, "warp_id": i, "sm_id": i / 2, "block_id": 0}})
	}
	return out
}

func TestPrepareExport(t *testing.T) {
	input := budgetFixture()
	before, _ := json.Marshal(input)
	out, stats, err := PrepareExport(input, ExportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || stats.Spans != 1 || stats.Events != 1 || stats.ByKind[SpanKindKernel] != 1 {
		t.Fatalf("out=%v stats=%+v", out, stats)
	}
	attrs := out[0].Events[0].Attrs
	for key, want := range map[string]any{"iket.stage.count": 4, "iket.stage.total_ns": uint64(160), "iket.stage.min_ns": uint64(10), "iket.stage.p50_ns": uint64(20), "iket.stage.p99_ns": uint64(100), "iket.stage.max_ns": uint64(100), "iket.stage.skew_ns": uint64(90), "iket.stage.straggler_warp": 3, "iket.stage.straggler_sm": 1} {
		if attrs[key] != want {
			t.Errorf("%s=%v want %v", key, attrs[key], want)
		}
	}
	after, _ := json.Marshal(input)
	if !bytes.Equal(before, after) {
		t.Fatal("input changed")
	}
	full, _, err := PrepareExport(input, ExportOptions{FullDetail: true})
	if err != nil || !reflect.DeepEqual(input, full) {
		t.Fatalf("full detail: %v", err)
	}
	out[0].Attrs["kernel_name"] = "changed"
	if input[0].Attrs["kernel_name"] != nil {
		t.Fatal("aliased attributes")
	}
}

func TestExportRejectsMutants(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func([]Span)
		opts   ExportOptions
	}{
		{"unknown attribute", func(s []Span) { s[1].Attrs["iket.bogus"] = true }, ExportOptions{}},
		{"unknown kind", func(s []Span) { s[1].Attrs["span_kind"] = "bogus" }, ExportOptions{}},
		{"orphan", func(s []Span) { s[1].ParentID = "missing" }, ExportOptions{}},
		{"cycle", func(s []Span) { s[1].ParentID = s[1].SpanID }, ExportOptions{}},
		{"duplicate", func(s []Span) { s[1].SpanID = s[0].SpanID }, ExportOptions{}},
		{"negative duration", func(s []Span) { s[1].Attrs["duration_ns"] = int64(-1) }, ExportOptions{}},
		{"inverted", func(s []Span) { s[1].End = 0 }, ExportOptions{}},
		{"span budget", func(s []Span) {}, ExportOptions{FullDetail: true, MaxSpans: 4}},
		{"cardinality", func(s []Span) {}, ExportOptions{FullDetail: true, MaxCardinality: map[string]int{"warp_id": 3}}},
		{"event key", func(s []Span) { s[1].Events = []Event{{Attrs: map[string]any{"iket.bogus": 1}}} }, ExportOptions{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := budgetFixture()
			tc.mutate(s)
			out, _, err := PrepareExport(s, tc.opts)
			if err == nil || out != nil {
				t.Fatalf("accepted mutant: %v", err)
			}
		})
	}
}

func TestExportMetadata(t *testing.T) {
	spans := budgetFixture()
	for _, encode := range []func([]Span, *EncodeOptions) ([]byte, error){MarshalTraces, MarshalTracesJSON} {
		data, err := encode(spans, &EncodeOptions{ResourceAttrs: map[string]any{"cudaotlp.schema_version": "bogus"}})
		if err != nil {
			t.Fatal(err)
		}
		for _, key := range []string{"cudaotlp.schema_version", spanschema.Version, "cudaotlp.span_counts", "cudaotlp.spans_emitted"} {
			if !bytes.Contains(data, []byte(key)) {
				t.Errorf("missing %s", key)
			}
		}
	}
	var buf bytes.Buffer
	if err := WriteSpansJSONL(&buf, spans); err != nil {
		t.Fatal(err)
	}
	read, err := ReadSpansJSONL(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if read[0].Attrs["cudaotlp.schema_version"] != spanschema.Version {
		t.Fatal("missing JSONL metadata")
	}
	if spans[0].Attrs["cudaotlp.schema_version"] != nil {
		t.Fatal("writer mutated input")
	}
}

func TestAggregateNestedStages(t *testing.T) {
	spans := budgetFixture()
	spans[2].ParentID = spans[1].SpanID
	spans[2].Attrs["stage_name"] = "copy"
	spans[2].Events = []Event{{Time: 110, Name: "marker", Attrs: map[string]any{"event_id": 1}}}
	out, _, err := PrepareExport(spans, ExportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || len(out[0].Events) != 2 {
		t.Fatalf("unexpected nested summary: %+v", out)
	}
	got := map[string]uint64{}
	for _, event := range out[0].Events {
		stage := event.Attrs["iket.stage.name"].(string)
		got[stage] = event.Attrs["iket.stage.total_ns"].(uint64)
		if stage == "copy" && event.Attrs["iket.events_omitted"] != 1 {
			t.Fatal("missing omitted-event count")
		}
	}
	if got["load"] != 140 || got["copy"] != 20 {
		t.Fatalf("nested totals: %v", got)
	}
}

func TestAggregateTraceIsolation(t *testing.T) {
	a := budgetFixture()
	b := budgetFixture()
	for i := range b {
		b[i].TraceID = DeterministicTraceID("other")
	}
	out, _, err := PrepareExport(append(a, b...), ExportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 2 || len(out[0].Events) != 1 || len(out[1].Events) != 1 {
		t.Fatalf("mixed traces: %+v", out)
	}
}
