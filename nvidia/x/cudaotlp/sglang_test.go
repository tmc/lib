package cudaotlp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func sglangFixture() []Span {
	return []Span{
		{TraceID: "00112233445566778899aabbccddeeff", SpanID: "0011223344556677", Name: "step", Start: 100, End: 6_000_100, Attrs: map[string]any{"engine": "sglang", "span_kind": "step", "step_id": "100", "SampleRate": 1, "injected_sleep_ms": 5}},
		{TraceID: "00112233445566778899aabbccddeeff", SpanID: "8899aabbccddeeff", Name: "request", Start: 50, End: 7_000_100, Attrs: map[string]any{"engine": "sglang", "span_kind": "request", "request_id": "r1", "SampleRate": 1}, Events: []Event{
			{Name: "token", Time: 500, Attrs: map[string]any{"step_id": 100, "token_index": 0, "SampleRate": 1}},
			{Name: "token", Time: 6_000_500, Attrs: map[string]any{"step_id": "100", "token_index": 1, "SampleRate": 1, "tail": true}},
		}},
	}
}

func TestSGLangAttribution(t *testing.T) {
	spans := sglangFixture()
	// Request-before-step file ordering must not create missing joins.
	spans[0], spans[1] = spans[1], spans[0]
	var b bytes.Buffer
	if err := WriteSpansJSONL(&b, spans); err != nil {
		t.Fatal(err)
	}
	gotSpans, err := ReadSGLangSpans(&b)
	if err != nil {
		t.Fatal(err)
	}
	got, err := AttributeSGLang(gotSpans)
	if err != nil {
		t.Fatal(err)
	}
	if got.Tokens != 2 || got.JoinedTokens != 2 || got.UnjoinedTokens != 0 || got.JoinFraction != 1 || got.WeightedTokens != 2 {
		t.Fatalf("joins %+v", got)
	}
	last := got.Samples[1]
	if last.Cause != "injected_sleep" || last.StepID != "100" || last.InjectedSleepMS != 5 || last.ITLMS == nil || *last.ITLMS != 6 {
		t.Fatalf("positive-control attribution %+v", last)
	}
	if last.GPUDurationMS != nil {
		t.Fatal("missing device time became measurement")
	}
}

func TestSGLangJoinCoverage(t *testing.T) {
	spans := sglangFixture()
	spans[1].Events = make([]Event, 100)
	for i := range spans[1].Events {
		spans[1].Events[i] = Event{Name: "token", Time: uint64(100 + i), Attrs: map[string]any{"step_id": "100", "token_index": i, "SampleRate": 1}}
	}
	delete(spans[1].Events[99].Attrs, "step_id")
	got, err := AttributeSGLang(spans)
	if err != nil {
		t.Fatal(err)
	}
	if got.Tokens != 100 || got.JoinedTokens != 99 || got.UnjoinedTokens != 1 || got.JoinFraction != .99 {
		t.Fatalf("coverage %+v", got)
	}
	spans[1].Events[98].Attrs["step_id"] = "unknown"
	got, err = AttributeSGLang(spans)
	if err != nil {
		t.Fatal(err)
	}
	if got.JoinFraction >= .99 || got.UnjoinedTokens != 2 {
		t.Fatalf("lost join passed 99 percent: %+v", got)
	}
}

func TestSGLangInvalid(t *testing.T) {
	for _, tt := range []struct {
		name, want string
		mutate     func([]Span) []Span
	}{
		{"span stamp", "SampleRate", func(s []Span) []Span { delete(s[0].Attrs, "SampleRate"); return s }},
		{"event stamp", "SampleRate", func(s []Span) []Span { delete(s[1].Events[0].Attrs, "SampleRate"); return s }},
		{"zero stamp", "SampleRate", func(s []Span) []Span { s[0].Attrs["SampleRate"] = 0; return s }},
		{"fractional stamp", "SampleRate", func(s []Span) []Span { s[0].Attrs["SampleRate"] = json.Number("1.5"); return s }},
		{"tail token sampled", "tail token", func(s []Span) []Span { s[1].Events[1].Attrs["SampleRate"] = 2; return s }},
		{"tail step sampled", "producer step", func(s []Span) []Span { s[0].Attrs["SampleRate"] = 2; return s }},
		{"duplicate step", "duplicate step_id", func(s []Span) []Span { return append(s, s[0]) }},
		{"duplicate token", "duplicate token_index", func(s []Span) []Span { s[1].Events[1].Attrs["token_index"] = 0; return s }},
		{"unknown key", "unregistered attribute", func(s []Span) []Span { s[0].Attrs["iket.bogus"] = true; return s }},
		{"wrong engine", "engine", func(s []Span) []Span { s[0].Attrs["engine"] = "other"; return s }},
		{"missing step id", "step_id", func(s []Span) []Span { delete(s[0].Attrs, "step_id"); return s }},
		{"inverted step", "ends before", func(s []Span) []Span { s[0].End = 0; return s }},
		{"out of order", "timestamps", func(s []Span) []Span { s[1].Events[1].Time = 10; return s }},
		{"no tokens", "no token", func(s []Span) []Span { s[1].Events = nil; return s }},
		{"bad span id", "span_id", func(s []Span) []Span { s[1].SpanID = "8899aabbccddeeff0"; return s }},
		{"bad trace id", "trace_id", func(s []Span) []Span { s[0].TraceID = "0011223344556677"; return s }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := AttributeSGLang(tt.mutate(sglangFixture()))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error=%v, want %s", err, tt.want)
			}
		})
	}
}

// A one-in-ten synthetic request trace represents 100 unsampled tokens. Dropping
// either span or event stamps is rejected, not treated as an implicit rate 1.
func TestSGLangWeightedSampleCount(t *testing.T) {
	spans := sglangFixture()
	spans[1].Attrs["SampleRate"] = 10
	spans[1].Events = make([]Event, 10)
	for i := range spans[1].Events {
		spans[1].Events[i] = Event{Name: "token", Time: uint64(100 + i), Attrs: map[string]any{"step_id": "100", "token_index": i, "SampleRate": 10}}
	}
	got, err := AttributeSGLang(spans)
	if err != nil {
		t.Fatal(err)
	}
	if got.WeightedTokens != 100 || got.Tokens != 10 {
		t.Fatalf("sample weights %+v", got)
	}
	for i := range spans[1].Events {
		delete(spans[1].Events[i].Attrs, "SampleRate")
	}
	if _, err := AttributeSGLang(spans); err == nil {
		t.Fatal("dropping SampleRate stamps was accepted")
	}
}

func ExampleAttributeSGLang() {
	spans := sglangFixture()
	report, err := AttributeSGLang(spans)
	fmt.Printf("joined=%d/%d control=%s err=%v\n", report.JoinedTokens, report.Tokens, report.Samples[1].Cause, err)
	// Output: joined=2/2 control=injected_sleep err=<nil>
}

func ExampleReadSGLangSpans() {
	var b bytes.Buffer
	_ = WriteSpansJSONL(&b, sglangFixture())
	spans, err := ReadSGLangSpans(&b)
	fmt.Println(len(spans), err)
	// Output: 2 <nil>
}

func ExampleSGLangAttributeKeys() {
	keys := SGLangAttributeKeys()
	fmt.Println(keys[0], keys[1])
	// Output: engine span_kind
}

func TestSGLangTraceScopedJoin(t *testing.T) {
	first, second := sglangFixture(), sglangFixture()
	for i := range second {
		second[i].TraceID = "ffeeddccbbaa99887766554433221100"
	}
	// Same numeric step ID is legitimate across independent scheduler traces.
	spans := append(first, second...)
	got, err := AttributeSGLang(spans)
	if err != nil {
		t.Fatal(err)
	}
	if got.Steps != 2 || got.Tokens != 4 || got.JoinedTokens != 4 {
		t.Fatalf("scoped joins %+v", got)
	}
	// A request in another trace must not join to first trace's same-named step.
	got, err = AttributeSGLang(append(first, second[1]))
	if err != nil {
		t.Fatal(err)
	}
	if got.JoinedTokens != 2 || got.UnjoinedTokens != 2 {
		t.Fatalf("cross-trace join %+v", got)
	}
}

func TestSGLangAbortedRequest(t *testing.T) {
	spans := sglangFixture()
	abort := spans[1]
	abort.SpanID = "1122334455667788"
	abort.Attrs = map[string]any{"engine": "sglang", "span_kind": "request", "request_id": "aborted", "SampleRate": 1}
	abort.Events = nil
	got, err := AttributeSGLang(append(spans, abort))
	if err != nil {
		t.Fatal(err)
	}
	if got.Requests != 2 || got.Tokens != 2 {
		t.Fatalf("aborted request lost %+v", got)
	}
	var b bytes.Buffer
	if err := WriteSpansJSONL(&b, []Span{abort}); err != nil {
		t.Fatal(err)
	}
	read, err := ReadSGLangSpans(&b)
	if err != nil || len(read) != 1 {
		t.Fatalf("aborted spans=%v err=%v", read, err)
	}
	if _, err := AttributeSGLang(read); err == nil {
		t.Fatal("undefined empty join coverage accepted")
	}
}
