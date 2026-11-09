package cudaotlp

import (
	"bytes"
	"encoding/json"
	"testing"
)

func TestRequestLatencyRemainsDoubleAfterJSONL(t *testing.T) {
	for _, tc := range []struct {
		name string
		want float64
	}{{"zero", 0}, {"whole", 12}, {"fractional", 12.25}} {
		t.Run(tc.name, func(t *testing.T) {
			attrs := func(integerKey string) map[string]any {
				return map[string]any{"ttft_ms": tc.want, "itl_ms": tc.want, integerKey: 7}
			}
			spanAttrs := attrs("request.steps")
			spanAttrs["span_kind"] = SpanKindRequest
			input := []Span{{TraceID: DeterministicTraceID("request-latency"), SpanID: DeterministicSpanID(tc.name), Name: "request", Start: 100, End: 200, Attrs: spanAttrs, Events: []Event{{Time: 150, Name: "token", Attrs: attrs("token_id")}}}}
			var jsonl bytes.Buffer
			if err := WriteSpansJSONL(&jsonl, input); err != nil {
				t.Fatal(err)
			}
			spans, err := ReadSpansJSONL(&jsonl)
			if err != nil {
				t.Fatal(err)
			}
			if len(spans) != 1 || len(spans[0].Events) != 1 {
				t.Fatal("JSONL round trip lost the request or its token event")
			}

			t.Run("protobuf", func(t *testing.T) {
				var wire encoder
				if err := encodeSpan(&wire, &spans[0]); err != nil {
					t.Fatal(err)
				}
				decoded := decodeSpanWire(t, wire.buf)
				checkRequestLatencyWireValues(t, decoded.attrs, "request.steps", tc.want)
				events := 0
				if err := walk(wire.buf, func(field, _ int, value []byte, _ uint64) error {
					if field != fieldSpanEvents {
						return nil
					}
					events++
					got := make(map[string]any)
					if err := walk(value, func(field, _ int, value []byte, _ uint64) error {
						if field == fieldEventAttrs {
							key, val := decodeKV(t, value)
							got[key] = val
						}
						return nil
					}); err != nil {
						return err
					}
					checkRequestLatencyWireValues(t, got, "token_id", tc.want)
					return nil
				}); err != nil {
					t.Fatal(err)
				}
				if events != 1 {
					t.Fatalf("protobuf has %d events, want 1", events)
				}
			})

			t.Run("OTLP_JSON", func(t *testing.T) {
				raw, err := MarshalTracesJSON(spans, nil)
				if err != nil {
					t.Fatal(err)
				}
				var doc struct {
					ResourceSpans []struct {
						ScopeSpans []struct {
							Spans []struct {
								Attrs  []requestLatencyJSONAttr `json:"attributes"`
								Events []struct {
									Attrs []requestLatencyJSONAttr `json:"attributes"`
								} `json:"events"`
							} `json:"spans"`
						} `json:"scopeSpans"`
					} `json:"resourceSpans"`
				}
				if err := json.Unmarshal(raw, &doc); err != nil {
					t.Fatal(err)
				}
				if len(doc.ResourceSpans) != 1 || len(doc.ResourceSpans[0].ScopeSpans) != 1 || len(doc.ResourceSpans[0].ScopeSpans[0].Spans) != 1 {
					t.Fatalf("OTLP JSON lost the request: %s", raw)
				}
				got := doc.ResourceSpans[0].ScopeSpans[0].Spans[0]
				checkRequestLatencyJSONValues(t, got.Attrs, "request.steps", tc.want)
				if len(got.Events) != 1 {
					t.Fatalf("OTLP JSON has %d events, want 1", len(got.Events))
				}
				checkRequestLatencyJSONValues(t, got.Events[0].Attrs, "token_id", tc.want)
			})
		})
	}
}

func checkRequestLatencyWireValues(t *testing.T, attrs map[string]any, integerKey string, want float64) {
	t.Helper()
	for _, key := range []string{"ttft_ms", "itl_ms"} {
		got, ok := attrs[key].(float64)
		if !ok || got != want {
			t.Errorf("%s = %T(%v), want doubleValue %v", key, attrs[key], attrs[key], want)
		}
	}
	if got, ok := attrs[integerKey].(int64); !ok || got != 7 {
		t.Errorf("%s = %T(%v), want intValue 7", integerKey, attrs[integerKey], attrs[integerKey])
	}
}

type requestLatencyJSONAttr struct {
	Key   string `json:"key"`
	Value struct {
		Double *float64 `json:"doubleValue"`
		Int    *string  `json:"intValue"`
	} `json:"value"`
}

func checkRequestLatencyJSONValues(t *testing.T, attrs []requestLatencyJSONAttr, integerKey string, want float64) {
	t.Helper()
	byKey := make(map[string]requestLatencyJSONAttr, len(attrs))
	for _, attr := range attrs {
		byKey[attr.Key] = attr
	}
	for _, key := range []string{"ttft_ms", "itl_ms"} {
		value := byKey[key].Value
		if value.Double == nil || *value.Double != want || value.Int != nil {
			t.Errorf("%s = %+v, want only doubleValue %v", key, value, want)
		}
	}
	value := byKey[integerKey].Value
	if value.Int == nil || *value.Int != "7" || value.Double != nil {
		t.Errorf("%s = %+v, want only intValue 7", integerKey, value)
	}
}
