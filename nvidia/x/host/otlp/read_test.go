package otlp

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

const (
	tid  = "0102030405060708090a0b0c0d0e0f10"
	sid1 = "1111111111111111"
	sid2 = "2222222222222222"
	sid3 = "3333333333333333"
)

// doc wraps span objects in an ExportTraceServiceRequest.
func doc(spans ...string) string {
	return `{"resourceSpans":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"svc"}}]},` +
		`"scopeSpans":[{"scope":{"name":"scope"},"spans":[` + strings.Join(spans, ",") + `]}]}]}` + "\n"
}

// span returns a span object with the given extra fields.
func span(id, parent, extra string) string {
	s := `{"traceId":"` + tid + `","spanId":"` + id + `","name":"s` + id[:1] + `","startTimeUnixNano":"100","endTimeUnixNano":"200"`
	if parent != "" {
		s += `,"parentSpanId":"` + parent + `"`
	}
	if extra != "" {
		s += "," + extra
	}
	return s + "}"
}

func TestReadTraces(t *testing.T) {
	for _, tt := range []struct {
		name    string
		in      string
		want    []RecordedSpan // compared field by field when non-nil
		wantErr string
	}{
		{name: "empty", in: ""},
		{
			name: "root and child",
			in:   doc(span(sid1, "", ""), span(sid2, sid1, `"kind":1,"status":{"code":2,"message":"boom"}`)),
			want: []RecordedSpan{
				{TraceID: tid, SpanID: sid1, Name: "s1", Start: 100, End: 200, Scope: "scope", Resource: map[string]any{"service.name": "svc"}},
				{TraceID: tid, SpanID: sid2, ParentID: sid1, Name: "s2", Kind: 1, Start: 100, End: 200, Status: 2, Message: "boom", Scope: "scope", Resource: map[string]any{"service.name": "svc"}},
			},
		},
		{
			name: "two documents",
			in:   doc(span(sid1, "", "")) + doc(span(sid2, sid1, "")),
			want: []RecordedSpan{
				{TraceID: tid, SpanID: sid1, Name: "s1", Start: 100, End: 200, Scope: "scope", Resource: map[string]any{"service.name": "svc"}},
				{TraceID: tid, SpanID: sid2, ParentID: sid1, Name: "s2", Start: 100, End: 200, Scope: "scope", Resource: map[string]any{"service.name": "svc"}},
			},
		},
		{
			name: "enum names and numeric times",
			in:   doc(`{"traceId":"` + tid + `","spanId":"` + sid1 + `","name":"x","kind":"SPAN_KIND_SERVER","startTimeUnixNano":5,"endTimeUnixNano":6,"status":{"code":"STATUS_CODE_ERROR"}}`),
			want: []RecordedSpan{{TraceID: tid, SpanID: sid1, Name: "x", Kind: 2, Start: 5, End: 6, Status: 2, Scope: "scope", Resource: map[string]any{"service.name": "svc"}}},
		},
		{name: "unknown span field", in: doc(span(sid1, "", `"color":"red"`)), wantErr: `unknown field "color"`},
		{name: "unknown request field", in: `{"resourceSpans":[],"extra":1}`, wantErr: `unknown field "extra"`},
		{name: "zero trace ID", in: doc(strings.Replace(span(sid1, "", ""), tid, strings.Repeat("0", 32), 1)), wantErr: "trace ID is all zeros"},
		{name: "zero span ID", in: doc(span(strings.Repeat("0", 16), "", "")), wantErr: "span ID is all zeros"},
		{name: "upper-case ID", in: doc(span("ABCDEF0123456789", "", "")), wantErr: "not 16 lowercase hex digits"},
		{name: "short ID", in: doc(span("1234", "", "")), wantErr: "not 16 lowercase hex digits"},
		{name: "base64 ID", in: doc(span("ERERERERERE=", "", "")), wantErr: "not 16 lowercase hex digits"},
		{name: "end before start", in: doc(strings.Replace(span(sid1, "", ""), `"endTimeUnixNano":"200"`, `"endTimeUnixNano":"99"`, 1)), wantErr: "before it starts"},
		{name: "missing start", in: doc(`{"traceId":"` + tid + `","spanId":"` + sid1 + `","endTimeUnixNano":"1"}`), wantErr: "missing start time"},
		{name: "bad kind", in: doc(span(sid1, "", `"kind":9`)), wantErr: "invalid kind"},
		{name: "value with two fields", in: doc(span(sid1, "", `"attributes":[{"key":"k","value":{"stringValue":"a","intValue":"1"}}]`)), wantErr: "value has 2 fields"},
		{name: "empty value", in: doc(span(sid1, "", `"attributes":[{"key":"k","value":{}}]`)), wantErr: "value has 0 fields"},
		{name: "duplicate attribute", in: doc(span(sid1, "", `"attributes":[{"key":"k","value":{"boolValue":true}},{"key":"k","value":{"boolValue":true}}]`)), wantErr: `attribute "k" appears twice`},
		{name: "unknown value field", in: doc(span(sid1, "", `"attributes":[{"key":"k","value":{"floatValue":1}}]`)), wantErr: `unknown field "floatValue"`},
		{name: "fractional int", in: doc(span(sid1, "", `"attributes":[{"key":"k","value":{"intValue":"1.5"}}]`)), wantErr: "invalid intValue"},
		{name: "truncated", in: `{"resourceSpans":[`, wantErr: "document 1"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ReadTraces(strings.NewReader(tt.in))
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("ReadTraces err = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("ReadTraces =\n%#v\nwant\n%#v", got, tt.want)
			}
		})
	}
}

func TestReadTracesValues(t *testing.T) {
	in := doc(span(sid1, "", `"attributes":[`+
		`{"key":"s","value":{"stringValue":"x"}},`+
		`{"key":"b","value":{"boolValue":false}},`+
		`{"key":"i","value":{"intValue":"-9007199254740993"}},`+
		`{"key":"n","value":{"intValue":7}},`+
		`{"key":"d","value":{"doubleValue":1.5}},`+
		`{"key":"whole","value":{"doubleValue":2}},`+
		`{"key":"inf","value":{"doubleValue":"-Infinity"}},`+
		`{"key":"a","value":{"arrayValue":{"values":[{"intValue":"1"},{"stringValue":"y"}]}}},`+
		`{"key":"kv","value":{"kvlistValue":{"values":[{"key":"in","value":{"boolValue":true}}]}}},`+
		`{"key":"raw","value":{"bytesValue":"aGk="}}],`+
		`"events":[{"timeUnixNano":"150","name":"e","attributes":[{"key":"k","value":{"stringValue":"v"}}]}],`+
		`"links":[{"traceId":"`+tid+`","spanId":"`+sid2+`"}]`))
	spans, err := ReadTraces(strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	s := spans[0]
	want := map[string]any{
		"s": "x", "b": false, "i": int64(-9007199254740993), "n": int64(7),
		"d": 1.5, "whole": float64(2), "inf": math.Inf(-1),
		"a":   []any{int64(1), "y"},
		"kv":  map[string]any{"in": true},
		"raw": []byte("hi"),
	}
	if !reflect.DeepEqual(s.Attrs, want) {
		t.Errorf("Attrs = %#v, want %#v", s.Attrs, want)
	}
	if want := []RecordedEvent{{Time: 150, Name: "e", Attrs: map[string]any{"k": "v"}}}; !reflect.DeepEqual(s.Events, want) {
		t.Errorf("Events = %#v, want %#v", s.Events, want)
	}
	if want := []RecordedLink{{TraceID: tid, SpanID: sid2}}; !reflect.DeepEqual(s.Links, want) {
		t.Errorf("Links = %#v, want %#v", s.Links, want)
	}
}

func TestCheckTraces(t *testing.T) {
	sp := func(id, parent string) RecordedSpan {
		return RecordedSpan{TraceID: tid, SpanID: id, ParentID: parent, Name: "s" + id[:1], Start: 1, End: 2}
	}
	other := sp(sid2, sid1)
	other.TraceID = "ffffffffffffffffffffffffffffffff"
	inverted := sp(sid1, "")
	inverted.End = 0
	for _, tt := range []struct {
		name    string
		spans   []RecordedSpan
		remote  []string
		wantErr string
	}{
		{name: "no spans", wantErr: "no spans"},
		{name: "tree", spans: []RecordedSpan{sp(sid1, ""), sp(sid2, sid1), sp(sid3, sid2)}},
		{name: "child before parent", spans: []RecordedSpan{sp(sid3, sid2), sp(sid2, sid1), sp(sid1, "")}},
		{name: "missing parent", spans: []RecordedSpan{sp(sid1, ""), sp(sid2, sid3)}, wantErr: "parent 3333333333333333 not in trace"},
		{name: "remote parent", spans: []RecordedSpan{sp(sid1, sid3), sp(sid2, sid1)}, remote: []string{sid3}},
		{name: "parent in other trace", spans: []RecordedSpan{sp(sid1, ""), other}, wantErr: "not in trace ffff"},
		{name: "duplicate ID", spans: []RecordedSpan{sp(sid1, ""), sp(sid1, "")}, wantErr: "appears twice"},
		{name: "cycle", spans: []RecordedSpan{sp(sid1, sid2), sp(sid2, sid1)}, wantErr: "its own ancestor"},
		{name: "self parent", spans: []RecordedSpan{sp(sid1, sid1)}, wantErr: "its own ancestor"},
		{name: "inverted", spans: []RecordedSpan{inverted}, wantErr: "ends before it starts"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckTraces(tt.spans, tt.remote...)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("Check err = %v, want %q", err, tt.wantErr)
			}
		})
	}
}

func TestFind(t *testing.T) {
	spans := []RecordedSpan{{Name: "a", SpanID: sid1}, {Name: "b"}, {Name: "a", SpanID: sid2}}
	got := Find(spans, "a")
	if len(got) != 2 || got[0].SpanID != sid1 || got[1].SpanID != sid2 {
		t.Fatalf("Find = %v", got)
	}
	if got := Find(spans, "c"); got != nil {
		t.Fatalf("Find(c) = %v, want nil", got)
	}
}
