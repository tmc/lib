package otlp

import (
	"bytes"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

// A Span is one span read by [ReadTraces].
type RecordedSpan struct {
	TraceID  string // 32 lowercase hex digits
	SpanID   string // 16 lowercase hex digits
	ParentID string // 16 lowercase hex digits, or "" for a root
	Name     string
	Kind     int
	Start    uint64 // Unix nanoseconds
	End      uint64 // Unix nanoseconds
	Attrs    map[string]any
	Events   []RecordedEvent
	Links    []RecordedLink
	Status   int // 0 unset, 1 ok, 2 error
	Message  string

	Scope    string         // instrumentation scope name
	Resource map[string]any // resource attributes
}

// An Event is a timestamped annotation on a [Span].
type RecordedEvent struct {
	Time  uint64
	Name  string
	Attrs map[string]any
}

// A Link points from a [Span] to another span, possibly in another trace.
type RecordedLink struct {
	TraceID string
	SpanID  string
	Attrs   map[string]any
}

// ReadTraces reads OTLP/JSON ExportTraceServiceRequest documents from r,
// one after another as an OpenTelemetry Collector file exporter writes
// them, and returns their spans in input order.
//
// ReadTraces shares no code with any producer's decoder, so it can serve
// as an independent oracle for one. It is strict: a field the OTLP/JSON
// encoding does not define, a trace or span ID that is not lowercase hex
// of the right length or is all zeros, and a span that ends before it
// starts are errors.
//
// Attribute values are string, bool, int64, float64, []byte, []any (an
// array value) or map[string]any (a key-value list).
func ReadTraces(r io.Reader) ([]RecordedSpan, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var spans []RecordedSpan
	for doc := 1; ; doc++ {
		var req jsonRequest
		err := dec.Decode(&req)
		if err == io.EOF {
			return spans, nil
		}
		if err != nil {
			return nil, fmt.Errorf("otlptest: read traces document %d: %w", doc, err)
		}
		for _, rs := range req.ResourceSpans {
			res, err := attrs(rs.Resource.Attributes)
			if err != nil {
				return nil, fmt.Errorf("otlptest: read traces document %d resource: %w", doc, err)
			}
			for _, ss := range rs.ScopeSpans {
				for i, js := range ss.Spans {
					s, err := js.span()
					if err != nil {
						return nil, fmt.Errorf("otlptest: read traces document %d span %d %q: %w", doc, i, js.Name, err)
					}
					s.Scope = ss.Scope.Name
					s.Resource = res
					spans = append(spans, s)
				}
			}
		}
	}
}

// ReadTracesFile is like [ReadTraces] but reads the named file.
func ReadTracesFile(path string) ([]RecordedSpan, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("otlptest: %w", err)
	}
	defer f.Close()
	spans, err := ReadTraces(f)
	if err != nil {
		return nil, fmt.Errorf("%w (in %s)", err, path)
	}
	return spans, nil
}

// Check reports whether spans form well-linked traces: there is at least
// one span, no span ID appears twice in a trace, every parent is a span
// of the same trace or one of the remote span IDs, no span is its own
// ancestor, and no span ends before it starts.
func CheckTraces(spans []RecordedSpan, remote ...string) error {
	if len(spans) == 0 {
		return errors.New("otlptest: check: no spans")
	}
	type key struct{ trace, span string }
	byID := make(map[key]*RecordedSpan, len(spans))
	for i := range spans {
		s := &spans[i]
		k := key{s.TraceID, s.SpanID}
		if _, dup := byID[k]; dup {
			return fmt.Errorf("otlptest: check: span %q: span ID %s appears twice in trace %s", s.Name, s.SpanID, s.TraceID)
		}
		byID[k] = s
		if s.End < s.Start {
			return fmt.Errorf("otlptest: check: span %q ends before it starts", s.Name)
		}
	}
	isRemote := func(id string) bool {
		for _, r := range remote {
			if r == id {
				return true
			}
		}
		return false
	}
	for i := range spans {
		s := &spans[i]
		// Walk to the root; a walk longer than the span count is a cycle.
		p := s
		for n := 0; p.ParentID != ""; n++ {
			if n > len(spans) {
				return fmt.Errorf("otlptest: check: span %q is its own ancestor", s.Name)
			}
			next, ok := byID[key{p.TraceID, p.ParentID}]
			if !ok {
				if isRemote(p.ParentID) {
					break
				}
				return fmt.Errorf("otlptest: check: span %q: parent %s not in trace %s", p.Name, p.ParentID, p.TraceID)
			}
			p = next
		}
	}
	return nil
}

// Find returns the spans named name, in order.
func Find(spans []RecordedSpan, name string) []RecordedSpan {
	var out []RecordedSpan
	for _, s := range spans {
		if s.Name == name {
			out = append(out, s)
		}
	}
	return out
}

// The types below hold exactly the fields of the OTLP/JSON encoding of
// ExportTraceServiceRequest, so that DisallowUnknownFields rejects any
// other.

type jsonRequest struct {
	ResourceSpans []struct {
		Resource struct {
			Attributes             []jsonKeyValue `json:"attributes"`
			DroppedAttributesCount uint32         `json:"droppedAttributesCount"`
		} `json:"resource"`
		ScopeSpans []struct {
			Scope struct {
				Name                   string         `json:"name"`
				Version                string         `json:"version"`
				Attributes             []jsonKeyValue `json:"attributes"`
				DroppedAttributesCount uint32         `json:"droppedAttributesCount"`
			} `json:"scope"`
			Spans     []jsonSpan `json:"spans"`
			SchemaURL string     `json:"schemaUrl"`
		} `json:"scopeSpans"`
		SchemaURL string `json:"schemaUrl"`
	} `json:"resourceSpans"`
}

type jsonSpan struct {
	TraceID                string         `json:"traceId"`
	SpanID                 string         `json:"spanId"`
	TraceState             string         `json:"traceState"`
	ParentSpanID           string         `json:"parentSpanId"`
	Flags                  uint32         `json:"flags"`
	Name                   string         `json:"name"`
	Kind                   scalar         `json:"kind"`
	StartTimeUnixNano      scalar         `json:"startTimeUnixNano"`
	EndTimeUnixNano        scalar         `json:"endTimeUnixNano"`
	Attributes             []jsonKeyValue `json:"attributes"`
	DroppedAttributesCount uint32         `json:"droppedAttributesCount"`
	Events                 []struct {
		TimeUnixNano           scalar         `json:"timeUnixNano"`
		Name                   string         `json:"name"`
		Attributes             []jsonKeyValue `json:"attributes"`
		DroppedAttributesCount uint32         `json:"droppedAttributesCount"`
	} `json:"events"`
	DroppedEventsCount uint32 `json:"droppedEventsCount"`
	Links              []struct {
		TraceID                string         `json:"traceId"`
		SpanID                 string         `json:"spanId"`
		TraceState             string         `json:"traceState"`
		Attributes             []jsonKeyValue `json:"attributes"`
		DroppedAttributesCount uint32         `json:"droppedAttributesCount"`
		Flags                  uint32         `json:"flags"`
	} `json:"links"`
	DroppedLinksCount uint32 `json:"droppedLinksCount"`
	Status            struct {
		Message string `json:"message"`
		Code    scalar `json:"code"`
	} `json:"status"`
}

type jsonKeyValue struct {
	Key   string    `json:"key"`
	Value jsonValue `json:"value"`
}

type jsonValue struct {
	StringValue *string `json:"stringValue"`
	BoolValue   *bool   `json:"boolValue"`
	IntValue    *scalar `json:"intValue"`
	DoubleValue *scalar `json:"doubleValue"`
	ArrayValue  *struct {
		Values []jsonValue `json:"values"`
	} `json:"arrayValue"`
	KvlistValue *struct {
		Values []jsonKeyValue `json:"values"`
	} `json:"kvlistValue"`
	BytesValue *string `json:"bytesValue"`
}

// A scalar is a JSON number or string, kept as its text. OTLP/JSON
// carries 64-bit integers as strings, enums as numbers or names, and
// special doubles as "NaN" or "Infinity".
type scalar string

func (s *scalar) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		var str string
		if err := json.Unmarshal(b, &str); err != nil {
			return err
		}
		*s = scalar(str)
		return nil
	}
	if len(b) == 0 || !(b[0] == '-' || b[0] >= '0' && b[0] <= '9') {
		return fmt.Errorf("want number or string, have %s", b)
	}
	*s = scalar(b)
	return nil
}

func (js *jsonSpan) span() (RecordedSpan, error) {
	s := RecordedSpan{Name: js.Name, Message: js.Status.Message}
	var err error
	if s.TraceID, err = id("trace ID", js.TraceID, 16); err != nil {
		return s, err
	}
	if s.SpanID, err = id("span ID", js.SpanID, 8); err != nil {
		return s, err
	}
	if js.ParentSpanID != "" {
		if s.ParentID, err = id("parent span ID", js.ParentSpanID, 8); err != nil {
			return s, err
		}
	}
	if s.Kind, err = enum("kind", js.Kind, spanKinds); err != nil {
		return s, err
	}
	if s.Status, err = enum("status code", js.Status.Code, statusCodes); err != nil {
		return s, err
	}
	if s.Start, err = nanos("start time", js.StartTimeUnixNano); err != nil {
		return s, err
	}
	if s.End, err = nanos("end time", js.EndTimeUnixNano); err != nil {
		return s, err
	}
	if s.End < s.Start {
		return s, fmt.Errorf("ends at %d, before it starts at %d", s.End, s.Start)
	}
	if s.Attrs, err = attrs(js.Attributes); err != nil {
		return s, err
	}
	for _, je := range js.Events {
		e := RecordedEvent{Name: je.Name}
		if e.Time, err = nanos("event time", je.TimeUnixNano); err != nil {
			return s, err
		}
		if e.Attrs, err = attrs(je.Attributes); err != nil {
			return s, fmt.Errorf("event %q: %w", je.Name, err)
		}
		s.Events = append(s.Events, e)
	}
	for _, jl := range js.Links {
		var l RecordedLink
		if l.TraceID, err = id("link trace ID", jl.TraceID, 16); err != nil {
			return s, err
		}
		if l.SpanID, err = id("link span ID", jl.SpanID, 8); err != nil {
			return s, err
		}
		if l.Attrs, err = attrs(jl.Attributes); err != nil {
			return s, fmt.Errorf("link: %w", err)
		}
		s.Links = append(s.Links, l)
	}
	return s, nil
}

var (
	spanKinds   = []string{"SPAN_KIND_UNSPECIFIED", "SPAN_KIND_INTERNAL", "SPAN_KIND_SERVER", "SPAN_KIND_CLIENT", "SPAN_KIND_PRODUCER", "SPAN_KIND_CONSUMER"}
	statusCodes = []string{"STATUS_CODE_UNSET", "STATUS_CODE_OK", "STATUS_CODE_ERROR"}
)

// id checks that s is n bytes of lowercase hex, not all zero.
func id(what, s string, n int) (string, error) {
	b, err := hex.DecodeString(s)
	if err != nil || len(b) != n || s != strings.ToLower(s) {
		return "", fmt.Errorf("%s %q is not %d lowercase hex digits", what, s, 2*n)
	}
	if bytes.Equal(b, make([]byte, n)) {
		return "", fmt.Errorf("%s is all zeros", what)
	}
	return s, nil
}

// enum decodes an enum given as a number or by name.
func enum(what string, v scalar, names []string) (int, error) {
	if v == "" {
		return 0, nil
	}
	for i, name := range names {
		if string(v) == name {
			return i, nil
		}
	}
	i, err := strconv.Atoi(string(v))
	if err != nil || i < 0 || i >= len(names) {
		return 0, fmt.Errorf("invalid %s %q", what, v)
	}
	return i, nil
}

func nanos(what string, v scalar) (uint64, error) {
	if v == "" {
		return 0, fmt.Errorf("missing %s", what)
	}
	n, err := strconv.ParseUint(string(v), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid %s %q", what, v)
	}
	return n, nil
}

func attrs(kvs []jsonKeyValue) (map[string]any, error) {
	if len(kvs) == 0 {
		return nil, nil
	}
	m := make(map[string]any, len(kvs))
	for _, kv := range kvs {
		if _, dup := m[kv.Key]; dup {
			return nil, fmt.Errorf("attribute %q appears twice", kv.Key)
		}
		v, err := kv.Value.value()
		if err != nil {
			return nil, fmt.Errorf("attribute %q: %w", kv.Key, err)
		}
		m[kv.Key] = v
	}
	return m, nil
}

func (v *jsonValue) value() (any, error) {
	var out any
	n := 0
	if v.StringValue != nil {
		out, n = *v.StringValue, n+1
	}
	if v.BoolValue != nil {
		out, n = *v.BoolValue, n+1
	}
	if v.IntValue != nil {
		i, err := strconv.ParseInt(string(*v.IntValue), 10, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid intValue %q", *v.IntValue)
		}
		out, n = i, n+1
	}
	if v.DoubleValue != nil {
		f, err := parseDouble(string(*v.DoubleValue))
		if err != nil {
			return nil, err
		}
		out, n = f, n+1
	}
	if v.ArrayValue != nil {
		a := make([]any, 0, len(v.ArrayValue.Values))
		for i := range v.ArrayValue.Values {
			e, err := v.ArrayValue.Values[i].value()
			if err != nil {
				return nil, fmt.Errorf("array element %d: %w", i, err)
			}
			a = append(a, e)
		}
		out, n = a, n+1
	}
	if v.KvlistValue != nil {
		m, err := attrs(v.KvlistValue.Values)
		if err != nil {
			return nil, err
		}
		if m == nil {
			m = map[string]any{}
		}
		out, n = m, n+1
	}
	if v.BytesValue != nil {
		b, err := base64.StdEncoding.DecodeString(*v.BytesValue)
		if err != nil {
			return nil, fmt.Errorf("invalid bytesValue: %w", err)
		}
		out, n = b, n+1
	}
	if n != 1 {
		return nil, fmt.Errorf("value has %d fields, want 1", n)
	}
	return out, nil
}

// parseDouble accepts a JSON number or the strings "NaN", "Infinity" and
// "-Infinity" that the protobuf JSON mapping uses for special values.
func parseDouble(s string) (float64, error) {
	switch s {
	case "NaN":
		return math.NaN(), nil
	case "Infinity":
		return math.Inf(1), nil
	case "-Infinity":
		return math.Inf(-1), nil
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid doubleValue %q", s)
	}
	return f, nil
}
