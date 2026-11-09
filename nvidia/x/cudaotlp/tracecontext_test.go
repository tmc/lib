package cudaotlp

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

const testTraceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

func TestParseTraceparent(t *testing.T) {
	for _, tc := range []struct {
		name, h        string
		valid, sampled bool
	}{
		{"sampled", testTraceparent, true, true},
		{"not_sampled", strings.TrimSuffix(testTraceparent, "01") + "00", true, false},
		{"unsampled_other_flag", strings.TrimSuffix(testTraceparent, "01") + "02", true, false},
		{"other_flags", strings.TrimSuffix(testTraceparent, "01") + "03", true, true},
		{"unknown_version", "01" + testTraceparent[2:] + "-opaque", true, true},
		{"v00_extension", testTraceparent + "-opaque", false, false},
		{"upper", strings.ToUpper(testTraceparent), false, false},
		{"zero_trace", "00-" + strings.Repeat("0", 32) + testTraceparent[35:], false, false},
		{"zero_span", testTraceparent[:36] + strings.Repeat("0", 16) + "-01", false, false},
		{"ff", "ff" + testTraceparent[2:], false, false},
		{"short", testTraceparent[:54], false, false},
		{"malformed_separator", testTraceparent[:35] + "x" + testTraceparent[36:], false, false},
		{"future_boundary", "01" + testTraceparent[2:] + "x", false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			trace, span, sampled, err := ParseTraceparent(tc.h)
			if (err == nil) != tc.valid || sampled != tc.sampled {
				t.Fatalf("got %q %q %t %v", trace, span, sampled, err)
			}
			if tc.valid {
				if got := FormatTraceparent(trace, span, sampled); got[:53] != testTraceparent[:53] {
					t.Fatal(got)
				}
			} else if trace != "" || span != "" {
				t.Fatal("invalid context retained")
			}
		})
	}
	if got := FormatTraceparent("bad", "bad", false); got != "" {
		t.Fatal(got)
	}
}
func TestTraceStateValue(t *testing.T) {
	for _, tc := range []struct {
		state, want string
		bad         bool
	}{
		{"vendor=opaque,iket=exemplar;layers:0-3", "exemplar;layers:0-3", false},
		{", ,iket=kernel,", "kernel", false},
		{"0tenant@system=x,iket=step", "step", false},
		{"", "", false},
		{"other=x", "", false},
		{"iket=level=kernel", "", true},
		{"iket=a,iket=b", "", true},
		{"Bad=x", "", true},
		{"iket=bad\nvalue", "", true},
		{"iket=" + strings.Repeat("x", 257), "", true},
	} {
		v, err := TraceStateValue(tc.state, "iket")
		if (err != nil) != tc.bad || v != tc.want {
			t.Fatalf("%q got %q %v", tc.state, v, err)
		}
	}
}
func TestSpanLinksWireAndJSON(t *testing.T) {
	s := Span{TraceID: DeterministicTraceID("batch"), SpanID: DeterministicSpanID("step"), Name: "step", Start: 100, End: 200, Attrs: map[string]any{"span_kind": "step"},
		Events: []Event{{Time: 150, Name: "event"}}, Links: []SpanLink{{TraceID: "4bf92f3577b34da6a3ce929d0e0e4736", SpanID: "00f067aa0ba902b7", TraceState: "vendor=opaque", Attrs: map[string]any{"engine": "test"}}}}
	wire, err := MarshalTraces([]Span{s}, nil)
	if err != nil {
		t.Fatal(err)
	}
	events, links := 0, 0
	// Raw protobuf field numbers deliberately come from trace.proto, independent
	// of the encoder constants: Span.events=11, Span.links=13.
	err = walkProto(wire, func(f int, _ uint64, rs []byte) error {
		if f != 1 {
			return nil
		}
		return walkProto(rs, func(f int, _ uint64, scope []byte) error {
			if f != 2 {
				return nil
			}
			return walkProto(scope, func(f int, _ uint64, span []byte) error {
				if f != 2 {
					return nil
				}
				return walkProto(span, func(f int, _ uint64, payload []byte) error {
					if f == 11 {
						events++
					}
					if f == 13 {
						links++
						return walkProto(payload, func(f int, _ uint64, v []byte) error {
							switch f {
							case 1:
								if hex.EncodeToString(v) != s.Links[0].TraceID {
									t.Fatal("link trace id lost")
								}
							case 2:
								if hex.EncodeToString(v) != s.Links[0].SpanID {
									t.Fatal("link span id lost")
								}
							case 3:
								if string(v) != s.Links[0].TraceState {
									t.Fatal("link state lost")
								}
							}
							return nil
						})
					}
					return nil
				})
			})
		})
	})
	if err != nil {
		t.Fatal(err)
	}
	if events != 1 || links != 1 {
		t.Fatalf("events=%d links=%d", events, links)
	}
	data, err := MarshalTracesJSON([]Span{s}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err = json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	js := doc["resourceSpans"].([]any)[0].(map[string]any)["scopeSpans"].([]any)[0].(map[string]any)["spans"].([]any)[0].(map[string]any)
	if len(js["links"].([]any)) != 1 || len(js["events"].([]any)) != 1 {
		t.Fatal("JSON links/events lost")
	}
	var b bytes.Buffer
	if err = WriteSpansJSONL(&b, []Span{s}); err != nil {
		t.Fatal(err)
	}
	got, err := ReadSpansJSONL(&b)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got[0].Links, s.Links) {
		t.Fatalf("JSONL links changed %+v", got[0].Links)
	}
	if _, err = InspectExport([]Span{s}); err != nil {
		t.Fatal(err)
	}
}
func TestInvalidLinksRejected(t *testing.T) {
	valid := SpanLink{TraceID: DeterministicTraceID("request"), SpanID: DeterministicSpanID("request")}
	for _, mutate := range []func(*SpanLink){func(l *SpanLink) { l.TraceID = "bad" }, func(l *SpanLink) { l.SpanID = strings.Repeat("0", 16) }, func(l *SpanLink) { l.TraceState = "key=bad=value" }, func(l *SpanLink) { l.Attrs = map[string]any{"bytes": math.NaN()} }} {
		l := valid
		mutate(&l)
		s := Span{TraceID: valid.TraceID, SpanID: valid.SpanID, Name: "step", Start: 1, End: 2, Links: []SpanLink{l}}
		if _, err := MarshalTraces([]Span{s}, nil); err == nil {
			t.Fatal("invalid link admitted by protobuf")
		}
		if _, err := MarshalTracesJSON([]Span{s}, nil); err == nil {
			t.Fatal("invalid link admitted by OTLP JSON")
		}
		var b bytes.Buffer
		if err := WriteSpansJSONL(&b, []Span{s}); err == nil {
			t.Fatal("invalid link admitted by JSONL")
		}
	}
}

func TestLinkedExportLimitsAndCopy(t *testing.T) {
	s := budgetFixture()[:1]
	s[0].Links = []SpanLink{{TraceID: DeterministicTraceID("request1"), SpanID: DeterministicSpanID("request1"), Attrs: map[string]any{"engine": "one"}}, {TraceID: DeterministicTraceID("request2"), SpanID: DeterministicSpanID("request2"), Attrs: map[string]any{"engine": "two"}}}
	if _, _, err := PrepareExport(s, ExportOptions{FullDetail: true, MaxCardinality: map[string]int{"engine": 1}}); err == nil {
		t.Fatal("link attributes bypassed cardinality budget")
	}
	out, _, err := PrepareExport(s, ExportOptions{FullDetail: true})
	if err != nil {
		t.Fatal(err)
	}
	out[0].Links[0].Attrs["engine"] = "changed"
	out[0].Links[0].SpanID = DeterministicSpanID("changed")
	if s[0].Links[0].Attrs["engine"] != "one" || s[0].Links[0].SpanID == out[0].Links[0].SpanID {
		t.Fatal("link fields aliased input")
	}
	s[0].Links[0].Attrs["unregistered.link.key"] = true
	if _, err := InspectExport(s); err == nil {
		t.Fatal("link attributes bypassed registry")
	}
}

func TestTraceStateBoundaries(t *testing.T) {
	for _, n := range []int{32, 33} {
		members := make([]string, n)
		for i := range members {
			members[i] = fmt.Sprintf("vendor%d=value", i)
		}
		_, err := TraceStateValue(strings.Join(members, ","), "")
		if (err != nil) != (n > 32) {
			t.Fatalf("%d members: %v", n, err)
		}
	}
	for _, n := range []int{14, 15} {
		_, err := TraceStateValue("tenant@"+strings.Repeat("s", n)+"=value", "")
		if (err != nil) != (n > 14) {
			t.Fatalf("system ID length%d: %v", n, err)
		}
	}
}
