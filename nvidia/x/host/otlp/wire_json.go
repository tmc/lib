package otlp

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

// ReadTracesJSON reads OTLP/JSON ExportTraceServiceRequest documents from r,
// such as the output of [WriteTracesJSON] or an OpenTelemetry Collector file
// exporter (one document per line), and returns their spans in input order.
//
// Resource and scope attributes are not copied onto the spans. String, bool,
// integer and double attribute values are supported; array, key-value list
// and bytes values are an error, since [Span] cannot hold them. An input with
// no spans returns [ErrEmptyOTLPBatch].
func ReadTracesJSON(r io.Reader) ([]Span, error) {
	if r == nil {
		return nil, ErrEmptyOTLPBatch
	}
	dec := json.NewDecoder(r)
	dec.UseNumber()
	var spans []Span
	for doc := 1; ; doc++ {
		var req otlpJSONRequest
		err := dec.Decode(&req)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("cudaotlp: read otlp json document %d: %w", doc, err)
		}
		for _, rs := range req.ResourceSpans {
			for _, ss := range rs.ScopeSpans {
				for _, js := range ss.Spans {
					s, err := js.span()
					if err != nil {
						return nil, fmt.Errorf("cudaotlp: otlp json document %d span %q: %w", doc, js.Name, err)
					}
					spans = append(spans, s)
				}
			}
		}
	}
	if len(spans) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	return spans, nil
}

type otlpJSONRequest struct {
	ResourceSpans []struct {
		ScopeSpans []struct {
			Spans []otlpJSONSpan `json:"spans"`
		} `json:"scopeSpans"`
	} `json:"resourceSpans"`
}

type otlpJSONSpan struct {
	TraceID      string         `json:"traceId"`
	SpanID       string         `json:"spanId"`
	ParentSpanID string         `json:"parentSpanId"`
	Name         string         `json:"name"`
	Start        json.Number    `json:"startTimeUnixNano"`
	End          json.Number    `json:"endTimeUnixNano"`
	Attributes   []otlpJSONAttr `json:"attributes"`
	Events       []struct {
		Time       json.Number    `json:"timeUnixNano"`
		Name       string         `json:"name"`
		Attributes []otlpJSONAttr `json:"attributes"`
	} `json:"events"`
	Links []struct {
		TraceID    string         `json:"traceId"`
		SpanID     string         `json:"spanId"`
		TraceState string         `json:"traceState"`
		Attributes []otlpJSONAttr `json:"attributes"`
	} `json:"links"`
	Status struct {
		Code    json.RawMessage `json:"code"`
		Message string          `json:"message"`
	} `json:"status"`
}

type otlpJSONAttr struct {
	Key   string           `json:"key"`
	Value otlpJSONAnyValue `json:"value"`
}

type otlpJSONAnyValue struct {
	StringValue *string         `json:"stringValue"`
	BoolValue   *bool           `json:"boolValue"`
	IntValue    json.RawMessage `json:"intValue"`
	DoubleValue json.RawMessage `json:"doubleValue"`
	ArrayValue  json.RawMessage `json:"arrayValue"`
	KvlistValue json.RawMessage `json:"kvlistValue"`
	BytesValue  json.RawMessage `json:"bytesValue"`
}

func (js *otlpJSONSpan) span() (Span, error) {
	s := Span{
		TraceID:  strings.ToLower(js.TraceID),
		SpanID:   strings.ToLower(js.SpanID),
		ParentID: strings.ToLower(js.ParentSpanID),
		Name:     js.Name,
		Message:  js.Status.Message,
	}
	if _, err := decodeWireID(s.TraceID, 16); err != nil {
		return s, fmt.Errorf("trace_id: %w", err)
	}
	if _, err := decodeWireID(s.SpanID, 8); err != nil {
		return s, fmt.Errorf("span_id: %w", err)
	}
	if s.ParentID != "" {
		if _, err := decodeWireID(s.ParentID, 8); err != nil {
			return s, fmt.Errorf("parent_id: %w", err)
		}
	}
	var err error
	if s.Start, err = unixNano(js.Start); err != nil {
		return s, fmt.Errorf("start: %w", err)
	}
	if s.End, err = unixNano(js.End); err != nil {
		return s, fmt.Errorf("end: %w", err)
	}
	if s.End < s.Start {
		return s, fmt.Errorf("%w: end %d < start %d", ErrInvertedStageSpan, s.End, s.Start)
	}
	if s.Attrs, err = otlpJSONAttrs(js.Attributes); err != nil {
		return s, err
	}
	for _, e := range js.Events {
		t, err := unixNano(e.Time)
		if err != nil {
			return s, fmt.Errorf("event %q time: %w", e.Name, err)
		}
		attrs, err := otlpJSONAttrs(e.Attributes)
		if err != nil {
			return s, fmt.Errorf("event %q: %w", e.Name, err)
		}
		s.Events = append(s.Events, Event{Time: t, Name: e.Name, Attrs: attrs})
	}
	for _, l := range js.Links {
		attrs, err := otlpJSONAttrs(l.Attributes)
		if err != nil {
			return s, fmt.Errorf("link: %w", err)
		}
		s.Links = append(s.Links, SpanLink{TraceID: strings.ToLower(l.TraceID), SpanID: strings.ToLower(l.SpanID), TraceState: l.TraceState, Attrs: attrs})
	}
	if err := validateLinks(s.Links); err != nil {
		return s, err
	}
	if s.Status, err = statusCode(js.Status.Code); err != nil {
		return s, err
	}
	return s, nil
}

// unixNano parses an OTLP/JSON fixed64 timestamp, which may be a string or a
// number. A missing timestamp is zero.
func unixNano(n json.Number) (uint64, error) {
	if n == "" {
		return 0, nil
	}
	return strconv.ParseUint(string(n), 10, 64)
}

// statusCode accepts the numeric code and the protojson enum names.
func statusCode(raw json.RawMessage) (int, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return 0, nil
	}
	var name string
	if json.Unmarshal(raw, &name) == nil {
		switch name {
		case "STATUS_CODE_UNSET", "":
			return 0, nil
		case "STATUS_CODE_OK":
			return 1, nil
		case "STATUS_CODE_ERROR":
			return 2, nil
		}
		return 0, fmt.Errorf("unknown status code %q", name)
	}
	var code int
	if err := json.Unmarshal(raw, &code); err != nil || code < 0 || code > 2 {
		return 0, fmt.Errorf("invalid status code %s", raw)
	}
	return code, nil
}

func otlpJSONAttrs(kvs []otlpJSONAttr) (map[string]any, error) {
	if len(kvs) == 0 {
		return nil, nil
	}
	m := make(map[string]any, len(kvs))
	for _, kv := range kvs {
		v, err := otlpJSONValue(kv.Value)
		if err != nil {
			return nil, fmt.Errorf("attribute %s: %w", kv.Key, err)
		}
		m[kv.Key] = v
	}
	return m, nil
}

func otlpJSONValue(v otlpJSONAnyValue) (any, error) {
	switch {
	case v.StringValue != nil:
		return *v.StringValue, nil
	case v.BoolValue != nil:
		return *v.BoolValue, nil
	case v.IntValue != nil:
		// protojson writes int64 as a string; accept a bare number too.
		return strconv.ParseInt(strings.Trim(string(v.IntValue), `"`), 10, 64)
	case v.DoubleValue != nil:
		var f float64
		if err := json.Unmarshal(v.DoubleValue, &f); err != nil {
			return nil, fmt.Errorf("double value %s: %w", v.DoubleValue, err)
		}
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("non-finite double %s", v.DoubleValue)
		}
		return f, nil
	case v.ArrayValue != nil, v.KvlistValue != nil, v.BytesValue != nil:
		return nil, errors.New("unsupported array, kvlist or bytes value")
	}
	return nil, errors.New("empty value")
}
