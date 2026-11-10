package cudaotlp

import (
	"bytes"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestReadTracesJSONRoundTrip(t *testing.T) {
	want := []Span{
		{TraceID: "00112233445566778899aabbccddeeff", SpanID: "0011223344556677", Name: "root", Start: 100, End: 900,
			Attrs:  map[string]any{"span_kind": "request", "ttft_ms": 1.5, "request.steps": int64(3), "tail": true},
			Events: []Event{{Time: 200, Name: "token", Attrs: map[string]any{"token_index": int64(0)}}},
			Status: 2, Message: "boom"},
		{TraceID: "00112233445566778899aabbccddeeff", SpanID: "8899aabbccddeeff", ParentID: "0011223344556677", Name: "child", Start: 150, End: 300,
			Attrs: map[string]any{"span_kind": "host"},
			Links: []SpanLink{{TraceID: "ffeeddccbbaa99887766554433221100", SpanID: "1122334455667788", TraceState: "k=v"}}},
	}
	var b bytes.Buffer
	if err := WriteTracesJSON(&b, want, nil); err != nil {
		t.Fatal(err)
	}
	got, err := ReadTracesJSON(&b)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("round trip:\n got %+v\nwant %+v", got, want)
	}
}

// A collector file exporter writes one request per line; integers may be
// bare numbers and status codes may be enum names.
func TestReadTracesJSONCollectorLines(t *testing.T) {
	in := `{"resourceSpans":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"vllm"}}]},"scopeSpans":[{"spans":[{"traceId":"00112233445566778899AABBCCDDEEFF","spanId":"0011223344556677","name":"a","startTimeUnixNano":"1","endTimeUnixNano":2,"attributes":[{"key":"n","value":{"intValue":7}},{"key":"s","value":{"doubleValue":0.25}}],"status":{"code":"STATUS_CODE_ERROR"}}]}]}]}
{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":"00112233445566778899aabbccddeeff","spanId":"8899aabbccddeeff","name":"b","startTimeUnixNano":"3","endTimeUnixNano":"4"}]}]}]}
`
	got, err := ReadTracesJSON(strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Name != "a" || got[1].Name != "b" {
		t.Fatalf("spans %+v", got)
	}
	a := got[0]
	if a.TraceID != "00112233445566778899aabbccddeeff" || a.Attrs["n"] != int64(7) || a.Attrs["s"] != 0.25 || a.Status != 2 || a.End != 2 {
		t.Fatalf("span a %+v", a)
	}
	if _, ok := a.Attrs["service.name"]; ok {
		t.Fatal("resource attribute copied onto span")
	}
}

func TestReadTracesJSONInvalid(t *testing.T) {
	span := func(extra string) string {
		return `{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":"00112233445566778899aabbccddeeff","spanId":"0011223344556677","name":"a","startTimeUnixNano":"1","endTimeUnixNano":"2"` + extra + `}]}]}]}`
	}
	for _, tt := range []struct{ name, in, want string }{
		{"array", span(`,"attributes":[{"key":"a","value":{"arrayValue":{"values":[]}}}]`), "unsupported"},
		{"empty value", span(`,"attributes":[{"key":"a","value":{}}]`), "empty value"},
		{"nan", span(`,"attributes":[{"key":"a","value":{"doubleValue":"NaN"}}]`), "double"},
		{"bad int", span(`,"attributes":[{"key":"a","value":{"intValue":"1.5"}}]`), "attribute a"},
		{"inverted", strings.Replace(span(""), `"endTimeUnixNano":"2"`, `"endTimeUnixNano":"0"`, 1), "end 0 < start 1"},
		{"short trace", strings.Replace(span(""), "00112233445566778899aabbccddeeff", "0011", 1), "trace_id"},
		{"bad parent", span(`,"parentSpanId":"zz"`), "parent_id"},
		{"bad status", span(`,"status":{"code":"STATUS_CODE_MAYBE"}`), "status"},
		{"syntax", `{"resourceSpans":`, "document 1"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ReadTracesJSON(strings.NewReader(tt.in))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
	if _, err := ReadTracesJSON(strings.NewReader(`{"resourceSpans":[]}`)); !errors.Is(err, ErrEmptyOTLPBatch) {
		t.Fatalf("empty: err = %v", err)
	}
}

func ExampleReadTracesJSON() {
	var b bytes.Buffer
	_ = WriteTracesJSON(&b, []Span{{TraceID: "00112233445566778899aabbccddeeff", SpanID: "0011223344556677", Name: "llm_request", Start: 1, End: 2,
		Attrs: map[string]any{"gen_ai.latency.e2e": 0.5}}}, nil)
	spans, err := ReadTracesJSON(&b)
	fmt.Println(spans[0].Name, spans[0].Attrs["gen_ai.latency.e2e"], err)
	// Output: llm_request 0.5 <nil>
}
