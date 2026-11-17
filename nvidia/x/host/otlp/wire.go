package otlp

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

// ResourceAttributer supplies hardware or environment resource attributes
// keyed by service name (for example [github.com/tmc/lib/nvidia/x/obs/cudaprof.SystemInfo]).
type ResourceAttributer interface {
	ResourceAttrs(serviceName string) map[string]any
}

// EncodeOptions configures [MarshalTraces] and [MarshalTracesJSON].
type EncodeOptions struct {
	// ServiceName sets the "service.name" resource attribute. Empty defaults to
	// DefaultServiceName ("lib-nvidia").
	ServiceName string

	// ScopeName sets the OTLP InstrumentationScope.name. Empty defaults to
	// DefaultScopeName ("github.com/tmc/lib/nvidia/x/cudaotlp").
	ScopeName string

	// ResourceAttrs holds additional resource attributes merged with SystemInfo.
	ResourceAttrs map[string]any

	// SystemInfo, when non-nil, populates hardware/toolchain resource attributes.
	SystemInfo ResourceAttributer
}

func isNilAttributer(a ResourceAttributer) bool {
	if a == nil {
		return true
	}
	rv := reflect.ValueOf(a)
	return rv.Kind() == reflect.Pointer && rv.IsNil()
}

var (
	// ErrInvertedStageSpan reports that an IKET stage range or OTLP span has an
	// end timestamp earlier than its start timestamp.
	ErrInvertedStageSpan = errors.New("cudaotlp: stage span ends before it starts")

	// ErrEmptyOTLPBatch reports that an OTLP trace export was invoked with zero spans.
	ErrEmptyOTLPBatch = errors.New("cudaotlp: empty OTLP span batch")
)

// Span kinds used in the "span_kind" attribute across the lib-why-slower /
// lib-nvidia OTLP schema.
const (
	SpanKindCapture   = "capture"
	SpanKindStep      = "step"
	SpanKindPrefill   = "prefill"
	SpanKindLayer     = "layer"
	SpanKindKernel    = "kernel"
	SpanKindIKETStage = "iket_stage"
	SpanKindIKETDiff  = "iket_diff"
	SpanKindGPU       = "gpu"
	SpanKindCandidate = "candidate"
	SpanKindNVTX      = "nvtx"
	SpanKindRequest   = "request"
)

// Pass values used in the "pass" attribute across the schema.
const (
	PassTimeline   = "timeline"
	PassTiming     = "timing"
	PassPCSampling = "pcsampling"
	PassCounters   = "counters"
	PassTelemetry  = "telemetry"
	PassIKET       = "iket"
	PassLineage    = "lineage"
)

// DefaultServiceName and DefaultScopeName are used when EncodeOptions omits them.
const (
	DefaultServiceName = "lib-nvidia"
	DefaultScopeName   = "github.com/tmc/lib/nvidia/x/cudaotlp"
	WhySlowerService   = "lib-why-slower"
	WhySlowerScope     = "why-slower/otlpsend"
)

// Span is one OpenTelemetry trace span matching why-slower's JSONL and
// OTLP/HTTP export representation.
type Span struct {
	TraceID  string         `json:"trace_id"`
	SpanID   string         `json:"span_id"`
	ParentID string         `json:"parent_id"`
	Name     string         `json:"name"`
	Start    uint64         `json:"start_ns"`
	End      uint64         `json:"end_ns"`
	Attrs    map[string]any `json:"attrs"`
	Events   []Event        `json:"events"`
	Links    []SpanLink     `json:"links,omitempty"`
	Status   int            `json:"status,omitempty"`
	Message  string         `json:"message,omitempty"`
}

// Event is a timestamped annotation attached to a [Span] (such as "sass_hot"
// or "gpu_sample").
type Event struct {
	Time  uint64         `json:"time_ns"`
	Name  string         `json:"name"`
	Attrs map[string]any `json:"attrs"`
}

// DeterministicTraceID derives a non-zero 32-hex-character (16-byte) OTLP
// trace_id from parts, matching why-slower's sid(..., n=16).
func DeterministicTraceID(parts ...string) string {
	sum := sha256.Sum256([]byte(strings.Join(parts, "/")))
	if bytes.Equal(sum[:16], make([]byte, 16)) {
		sum[15] = 1
	}
	return hex.EncodeToString(sum[:16])
}

// DeterministicSpanID derives a non-zero 16-hex-character (8-byte) OTLP
// span_id from parts, matching why-slower's sid(..., n=8).
func DeterministicSpanID(parts ...string) string {
	sum := sha256.Sum256([]byte(strings.Join(parts, "/")))
	if bytes.Equal(sum[:8], make([]byte, 8)) {
		sum[7] = 1
	}
	return hex.EncodeToString(sum[:8])
}

// ReadSpansJSONL reads newline-delimited JSON spans from r. An empty input
// returns [ErrEmptyOTLPBatch].
func ReadSpansJSONL(r io.Reader) ([]Span, error) {
	return ReadSpansJSONLLimit(r, 0)
}

// ReadSpansJSONLLimit reads newline-delimited JSON spans from r. If limit > 0,
// at most limit spans are read. An empty input returns [ErrEmptyOTLPBatch].
func ReadSpansJSONLLimit(r io.Reader, limit int) ([]Span, error) {
	if r == nil {
		return nil, ErrEmptyOTLPBatch
	}
	var spans []Span
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for n := 1; sc.Scan(); n++ {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		if limit > 0 && len(spans) == limit {
			break
		}
		dec := json.NewDecoder(bytes.NewReader(line))
		dec.UseNumber()
		var s Span
		if err := dec.Decode(&s); err != nil {
			return nil, fmt.Errorf("cudaotlp: line %d: %w", n, err)
		}
		if s.End < s.Start {
			return nil, fmt.Errorf("%w: span %q (line %d) end %d < start %d", ErrInvertedStageSpan, s.Name, n, s.End, s.Start)
		}
		if err := validateLinks(s.Links); err != nil {
			return nil, fmt.Errorf("line %d: %w", n, err)
		}
		spans = append(spans, s)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("cudaotlp: scan jsonl: %w", err)
	}
	if len(spans) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	return spans, nil
}

// ReadSpansFile reads newline-delimited JSON spans from path.
func ReadSpansFile(path string, limit int) ([]Span, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ReadSpansJSONLLimit(f, limit)
}

// WriteSpansJSONL writes spans as newline-delimited JSON to w after validating
// that the batch is non-empty and no span is inverted. The first span carries
// cudaotlp schema and per-kind batch counts; the input is not modified.
func WriteSpansJSONL(w io.Writer, spans []Span) error {
	if w == nil {
		return errors.New("cudaotlp: nil writer")
	}
	if len(spans) == 0 {
		return ErrEmptyOTLPBatch
	}
	bw := bufio.NewWriter(w)
	enc := json.NewEncoder(bw)
	enc.SetEscapeHTML(false)
	for i := range spans {
		if spans[i].End < spans[i].Start {
			return fmt.Errorf("%w: span %q end %d < start %d", ErrInvertedStageSpan, spans[i].Name, spans[i].End, spans[i].Start)
		}
		if err := validateLinks(spans[i].Links); err != nil {
			return err
		}
		span := spans[i]
		if i == 0 {
			span.Attrs = make(map[string]any, len(spans[i].Attrs)+3)
			for key, value := range spans[i].Attrs {
				span.Attrs[key] = value
			}
			for key, value := range exportMetadata(spans) {
				span.Attrs[key] = value
			}
		}
		if err := enc.Encode(span); err != nil {
			return fmt.Errorf("cudaotlp: encode span %q: %w", spans[i].Name, err)
		}
	}
	return bw.Flush()
}

const (
	fieldResourceSpans = 1 // ExportTraceServiceRequest
	fieldRSResource    = 1 // ResourceSpans
	fieldRSScope       = 2
	fieldResourceAttrs = 1 // Resource
	fieldSSScope       = 1 // ScopeSpans
	fieldSSSpans       = 2
	fieldScopeName     = 1 // InstrumentationScope

	fieldSpanTraceID  = 1 // Span
	fieldSpanSpanID   = 2
	fieldSpanParentID = 4
	fieldSpanName     = 5
	fieldSpanKind     = 6
	fieldSpanStart    = 7
	fieldSpanEnd      = 8
	fieldSpanAttrs    = 9
	fieldSpanEvents   = 11
	fieldSpanLinks    = 13
	fieldSpanStatus   = 15

	fieldEventTime  = 1 // Span.Event
	fieldEventName  = 2
	fieldEventAttrs = 3

	fieldStatusMessage = 2 // Status
	fieldStatusCode    = 3

	fieldKVKey   = 1 // KeyValue
	fieldKVValue = 2

	fieldAnyString = 1 // AnyValue
	fieldAnyBool   = 2
	fieldAnyInt    = 3
	fieldAnyDouble = 4

	spanKindInternal = 1
)

// EncodeRequest encodes spans as a binary OTLP/HTTP ExportTraceServiceRequest
// with service.name=service and scope="why-slower/otlpsend", producing
// byte-for-byte identical output to why-slower/otlpsend.
func EncodeRequest(service string, spans []Span) ([]byte, error) {
	if service == "" {
		service = DefaultServiceName
	}
	return MarshalTraces(spans, &EncodeOptions{
		ServiceName: service,
		ScopeName:   WhySlowerScope,
	})
}

// MarshalTraces encodes spans as a binary OTLP/HTTP ExportTraceServiceRequest.
// It fails closed with [ErrEmptyOTLPBatch] when spans is empty and with
// [ErrInvertedStageSpan] when any span has End < Start.
func MarshalTraces(spans []Span, opts *EncodeOptions) ([]byte, error) {
	if len(spans) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	resAttrs, scopeName, err := resolveEncodeOptions(opts)
	if err != nil {
		return nil, err
	}
	for key, value := range exportMetadata(spans) {
		resAttrs[key] = value
	}
	var e wireEncoder
	var encErr error
	e.message(fieldResourceSpans, func(e *wireEncoder) {
		e.message(fieldRSResource, func(e *wireEncoder) {
			encodeAttrs(e, fieldResourceAttrs, resAttrs)
		})
		e.message(fieldRSScope, func(e *wireEncoder) {
			e.message(fieldSSScope, func(e *wireEncoder) { e.string(fieldScopeName, scopeName) })
			for i := range spans {
				if encErr != nil {
					return
				}
				e.message(fieldSSSpans, func(e *wireEncoder) { encErr = encodeSpan(e, &spans[i]) })
			}
		})
	})
	if encErr != nil {
		return nil, encErr
	}
	return e.buf, nil
}

// MarshalTracesJSON encodes spans in the OTLP/JSON ExportTraceServiceRequest
// representation.
func MarshalTracesJSON(spans []Span, opts *EncodeOptions) ([]byte, error) {
	if len(spans) == 0 {
		return nil, ErrEmptyOTLPBatch
	}
	resAttrs, scopeName, err := resolveEncodeOptions(opts)
	if err != nil {
		return nil, err
	}
	for key, value := range exportMetadata(spans) {
		resAttrs[key] = value
	}
	jSpans := make([]map[string]any, len(spans))
	for i := range spans {
		s := &spans[i]
		if _, err := decodeWireID(s.TraceID, 16); err != nil {
			return nil, fmt.Errorf("cudaotlp: span %q trace_id: %w", s.Name, err)
		}
		if _, err := decodeWireID(s.SpanID, 8); err != nil {
			return nil, fmt.Errorf("cudaotlp: span %q span_id: %w", s.Name, err)
		}
		if s.ParentID != "" {
			if _, err := decodeWireID(s.ParentID, 8); err != nil {
				return nil, fmt.Errorf("cudaotlp: span %q parent_id: %w", s.Name, err)
			}
		}
		if s.End < s.Start {
			return nil, fmt.Errorf("%w: span %q end %d < start %d", ErrInvertedStageSpan, s.Name, s.End, s.Start)
		}
		if err := checkWireAttrs(s.Attrs); err != nil {
			return nil, fmt.Errorf("cudaotlp: span %q: %w", s.Name, err)
		}
		m := map[string]any{
			"traceId":           strings.ToLower(s.TraceID),
			"spanId":            strings.ToLower(s.SpanID),
			"name":              s.Name,
			"kind":              spanKindInternal,
			"startTimeUnixNano": strconv.FormatUint(s.Start, 10),
			"endTimeUnixNano":   strconv.FormatUint(s.End, 10),
			"attributes":        jsonAttrs(s.Attrs),
		}
		if s.ParentID != "" {
			m["parentSpanId"] = strings.ToLower(s.ParentID)
		}
		if err := validateLinks(s.Links); err != nil {
			return nil, err
		}
		if len(s.Links) > 0 {
			links := make([]map[string]any, len(s.Links))
			for j, l := range s.Links {
				links[j] = map[string]any{"traceId": strings.ToLower(l.TraceID), "spanId": strings.ToLower(l.SpanID), "attributes": jsonAttrs(l.Attrs)}
				if l.TraceState != "" {
					links[j]["traceState"] = l.TraceState
				}
			}
			m["links"] = links
		}
		if len(s.Events) > 0 {
			evs := make([]map[string]any, len(s.Events))
			for j := range s.Events {
				ev := &s.Events[j]
				if err := checkWireAttrs(ev.Attrs); err != nil {
					return nil, fmt.Errorf("cudaotlp: span %q event %q: %w", s.Name, ev.Name, err)
				}
				evs[j] = map[string]any{
					"timeUnixNano": strconv.FormatUint(ev.Time, 10),
					"name":         ev.Name,
					"attributes":   jsonAttrs(ev.Attrs),
				}
			}
			m["events"] = evs
		}
		if s.Status != 0 {
			st := map[string]any{"code": s.Status}
			if s.Message != "" {
				st["message"] = s.Message
			}
			m["status"] = st
		}
		jSpans[i] = m
	}

	req := map[string]any{
		"resourceSpans": []any{map[string]any{
			"resource": map[string]any{"attributes": jsonAttrs(resAttrs)},
			"scopeSpans": []any{map[string]any{
				"scope": map[string]any{"name": scopeName},
				"spans": jSpans,
			}},
		}},
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(req); err != nil {
		return nil, fmt.Errorf("cudaotlp: encode json: %w", err)
	}
	return buf.Bytes(), nil
}

// WriteTraces encodes spans as a binary OTLP/HTTP ExportTraceServiceRequest
// and writes the protobuf payload to w.
func WriteTraces(w io.Writer, spans []Span, opts *EncodeOptions) error {
	if w == nil {
		return errors.New("cudaotlp: nil writer")
	}
	wire, err := MarshalTraces(spans, opts)
	if err != nil {
		return err
	}
	_, err = w.Write(wire)
	return err
}

// WriteTracesJSON encodes spans in the OTLP/JSON ExportTraceServiceRequest
// representation and writes the JSON payload to w.
func WriteTracesJSON(w io.Writer, spans []Span, opts *EncodeOptions) error {
	if w == nil {
		return errors.New("cudaotlp: nil writer")
	}
	wire, err := MarshalTracesJSON(spans, opts)
	if err != nil {
		return err
	}
	_, err = w.Write(wire)
	return err
}

// DecodeExportResponse parses an OTLP ExportTraceServiceResponse protobuf:
//
//	message ExportTraceServiceResponse { ExportTracePartialSuccess partial_success = 1; }
//	message ExportTracePartialSuccess  { int64 rejected_spans = 1; string error_message = 2; }
func DecodeExportResponse(b []byte) (rejected int, msg string, err error) {
	err = walkProto(b, func(field int, _ uint64, data []byte) error {
		if field != 1 {
			return nil
		}
		return walkProto(data, func(field int, v uint64, sub []byte) error {
			switch field {
			case 1:
				rejected = int(int64(v))
			case 2:
				msg = string(sub)
			}
			return nil
		})
	})
	return rejected, msg, err
}

func walkProto(b []byte, fn func(field int, v uint64, data []byte) error) error {
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		if n <= 0 {
			return errors.New("bad tag")
		}
		b = b[n:]
		field, wire := int(tag>>3), int(tag&7)
		switch wire {
		case 0:
			v, n := binary.Uvarint(b)
			if n <= 0 {
				return errors.New("bad varint")
			}
			b = b[n:]
			if err := fn(field, v, nil); err != nil {
				return err
			}
		case 1:
			if len(b) < 8 {
				return errors.New("short fixed64")
			}
			v := binary.LittleEndian.Uint64(b[:8])
			b = b[8:]
			if err := fn(field, v, nil); err != nil {
				return err
			}
		case 2:
			l, n := binary.Uvarint(b)
			if n <= 0 || uint64(len(b)-n) < l {
				return errors.New("bad length")
			}
			data := b[n : n+int(l)]
			b = b[n+int(l):]
			if err := fn(field, 0, data); err != nil {
				return err
			}
		case 5:
			if len(b) < 4 {
				return errors.New("short fixed32")
			}
			b = b[4:]
		default:
			return fmt.Errorf("wire type %d", wire)
		}
	}
	return nil
}

func resolveEncodeOptions(opts *EncodeOptions) (map[string]any, string, error) {
	service := DefaultServiceName
	scope := DefaultScopeName
	res := make(map[string]any)
	if opts != nil {
		if opts.ServiceName != "" {
			service = opts.ServiceName
		}
		if opts.ScopeName != "" {
			scope = opts.ScopeName
		}
		if !isNilAttributer(opts.SystemInfo) {
			for k, v := range opts.SystemInfo.ResourceAttrs(service) {
				res[k] = v
			}
		}
		for k, v := range opts.ResourceAttrs {
			res[k] = v
		}
	}
	if _, ok := res["service.name"]; !ok {
		res["service.name"] = service
	}
	// Reserved resource fields describe this encoder and this batch; callers
	// cannot override them through ResourceAttrs.
	res["cudaotlp.schema_version"] = Version
	if err := checkWireAttrs(res); err != nil {
		return nil, "", fmt.Errorf("cudaotlp: resource: %w", err)
	}
	return res, scope, nil
}

func encodeSpan(e *wireEncoder, s *Span) error {
	tid, err := decodeWireID(s.TraceID, 16)
	if err != nil {
		return fmt.Errorf("span %q trace_id: %w", s.Name, err)
	}
	sid, err := decodeWireID(s.SpanID, 8)
	if err != nil {
		return fmt.Errorf("span %q span_id: %w", s.Name, err)
	}
	if s.End < s.Start {
		return fmt.Errorf("%w: span %q ends before it starts (%d < %d)", ErrInvertedStageSpan, s.Name, s.End, s.Start)
	}
	e.bytes(fieldSpanTraceID, tid)
	e.bytes(fieldSpanSpanID, sid)
	if s.ParentID != "" {
		pid, err := decodeWireID(s.ParentID, 8)
		if err != nil {
			return fmt.Errorf("span %q parent_id: %w", s.Name, err)
		}
		e.bytes(fieldSpanParentID, pid)
	}
	e.string(fieldSpanName, s.Name)
	e.varint(fieldSpanKind, spanKindInternal)
	e.fixed64(fieldSpanStart, s.Start)
	e.fixed64(fieldSpanEnd, s.End)
	if err := checkWireAttrs(s.Attrs); err != nil {
		return fmt.Errorf("span %q: %w", s.Name, err)
	}
	if err := validateLinks(s.Links); err != nil {
		return err
	}
	encodeAttrs(e, fieldSpanAttrs, s.Attrs)
	for _, l := range s.Links {
		tid, _ := decodeWireID(l.TraceID, 16)
		sid, _ := decodeWireID(l.SpanID, 8)
		e.message(fieldSpanLinks, func(e *wireEncoder) {
			e.bytes(1, tid)
			e.bytes(2, sid)
			if l.TraceState != "" {
				e.string(3, l.TraceState)
			}
			encodeAttrs(e, 4, l.Attrs)
		})
	}
	for i := range s.Events {
		ev := &s.Events[i]
		if err := checkWireAttrs(ev.Attrs); err != nil {
			return fmt.Errorf("span %q event %q: %w", s.Name, ev.Name, err)
		}
		e.message(fieldSpanEvents, func(e *wireEncoder) {
			e.fixed64(fieldEventTime, ev.Time)
			e.string(fieldEventName, ev.Name)
			encodeAttrs(e, fieldEventAttrs, ev.Attrs)
		})
	}
	if s.Status != 0 {
		e.message(fieldSpanStatus, func(e *wireEncoder) {
			if s.Message != "" {
				e.string(fieldStatusMessage, s.Message)
			}
			e.varint(fieldStatusCode, uint64(s.Status))
		})
	}
	return nil
}

func decodeWireID(s string, n int) ([]byte, error) {
	b, err := hex.DecodeString(s)
	if err != nil {
		return nil, err
	}
	if len(b) != n || bytes.Equal(b, make([]byte, n)) {
		return nil, fmt.Errorf("want %d nonzero bytes, have %q", n, s)
	}
	return b, nil
}

func checkWireAttrs(m map[string]any) error {
	for k, v := range m {
		if v == nil {
			continue
		}
		switch v := v.(type) {
		case string, bool, int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
		case float32:
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return fmt.Errorf("attribute %s: non-finite float %v", k, v)
			}
		case float64:
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("attribute %s: non-finite float %v", k, v)
			}
		case json.Number:
			f, err := v.Float64()
			if err != nil {
				return fmt.Errorf("attribute %s: %w", k, err)
			}
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return fmt.Errorf("attribute %s: non-finite number %v", k, v)
			}
		default:
			return fmt.Errorf("attribute %s: unsupported value %T", k, v)
		}
	}
	return nil
}

func intAttrValue(v any) (i int64, u uint64, signed bool) {
	switch v := v.(type) {
	case int:
		return int64(v), 0, true
	case int8:
		return int64(v), 0, true
	case int16:
		return int64(v), 0, true
	case int32:
		return int64(v), 0, true
	case int64:
		return v, 0, true
	case uint:
		return 0, uint64(v), false
	case uint8:
		return 0, uint64(v), false
	case uint16:
		return 0, uint64(v), false
	case uint32:
		return 0, uint64(v), false
	case uint64:
		return 0, v, false
	default:
		return 0, 0, false
	}
}

// encodeAttrs writes m in sorted key order, so equal inputs give equal bytes.
func encodeAttrs(e *wireEncoder, field int, m map[string]any) {
	keys := make([]string, 0, len(m))
	for k, v := range m {
		if v != nil {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	for _, k := range keys {
		v := m[k]
		forceFloat := IsFloat(k)
		e.message(field, func(e *wireEncoder) {
			e.string(fieldKVKey, k)
			e.message(fieldKVValue, func(e *wireEncoder) {
				switch v := v.(type) {
				case string:
					e.string(fieldAnyString, v)
				case bool:
					var u uint64
					if v {
						u = 1
					}
					e.varint(fieldAnyBool, u)
				case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
					i, u, signed := intAttrValue(v)
					if forceFloat {
						if signed {
							e.double(fieldAnyDouble, float64(i))
						} else {
							e.double(fieldAnyDouble, float64(u))
						}
					} else if signed {
						e.varint(fieldAnyInt, uint64(i))
					} else {
						e.varint(fieldAnyInt, u)
					}
				case float32:
					e.double(fieldAnyDouble, float64(v))
				case float64:
					e.double(fieldAnyDouble, v)
				case json.Number:
					if !forceFloat {
						if i, err := v.Int64(); err == nil && !strings.ContainsAny(string(v), ".eE") {
							e.varint(fieldAnyInt, uint64(i))
							return
						}
					}
					f, _ := v.Float64()
					e.double(fieldAnyDouble, f)
				}
			})
		})
	}
}

func jsonAttrs(m map[string]any) []map[string]any {
	keys := make([]string, 0, len(m))
	for k, v := range m {
		if v != nil {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	out := make([]map[string]any, 0, len(keys))
	for _, k := range keys {
		forceFloat := IsFloat(k)
		var val map[string]any
		switch v := m[k].(type) {
		case string:
			val = map[string]any{"stringValue": v}
		case bool:
			val = map[string]any{"boolValue": v}
		case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
			i, u, signed := intAttrValue(v)
			if forceFloat {
				if signed {
					val = map[string]any{"doubleValue": float64(i)}
				} else {
					val = map[string]any{"doubleValue": float64(u)}
				}
			} else if signed {
				val = map[string]any{"intValue": strconv.FormatInt(i, 10)}
			} else {
				val = map[string]any{"intValue": strconv.FormatUint(u, 10)}
			}
		case float32:
			val = map[string]any{"doubleValue": float64(v)}
		case float64:
			val = map[string]any{"doubleValue": v}
		case json.Number:
			if !forceFloat {
				if i, err := v.Int64(); err == nil && !strings.ContainsAny(string(v), ".eE") {
					val = map[string]any{"intValue": strconv.FormatInt(i, 10)}
					break
				}
			}
			f, _ := v.Float64()
			val = map[string]any{"doubleValue": f}
		}
		out = append(out, map[string]any{"key": k, "value": val})
	}
	return out
}

// encoder builds a protobuf message incrementally, matching
// why-slower/otlpsend/main.go and nvidia/x/cudatrial/otel.go.
type wireEncoder struct{ buf []byte }

func (e *wireEncoder) tag(field, wire int) { e.uvarint(uint64(field)<<3 | uint64(wire)) }

func (e *wireEncoder) uvarint(v uint64) { e.buf = binary.AppendUvarint(e.buf, v) }

func (e *wireEncoder) varint(field int, v uint64) {
	e.tag(field, 0)
	e.uvarint(v)
}

func (e *wireEncoder) fixed64(field int, v uint64) {
	e.tag(field, 1)
	e.buf = binary.LittleEndian.AppendUint64(e.buf, v)
}

func (e *wireEncoder) double(field int, v float64) { e.fixed64(field, math.Float64bits(v)) }

func (e *wireEncoder) string(field int, s string) {
	e.tag(field, 2)
	e.uvarint(uint64(len(s)))
	e.buf = append(e.buf, s...)
}

func (e *wireEncoder) bytes(field int, b []byte) {
	e.tag(field, 2)
	e.uvarint(uint64(len(b)))
	e.buf = append(e.buf, b...)
}

// message writes an embedded message whose body fn writes, then splices the
// length prefix in front of the body.
func (e *wireEncoder) message(field int, fn func(*wireEncoder)) {
	e.tag(field, 2)
	start := len(e.buf)
	fn(e)
	size := len(e.buf) - start
	var lenBuf [binary.MaxVarintLen64]byte
	n := binary.PutUvarint(lenBuf[:], uint64(size))
	e.buf = append(e.buf, lenBuf[:n]...)
	copy(e.buf[start+n:], e.buf[start:start+size])
	copy(e.buf[start:], lenBuf[:n])
}

// ExportStats describes spans and distinct attribute values in one export.
// Event attributes are included in Cardinality. Counts never stand for drops.
type ExportStats struct {
	Spans       int
	Events      int
	ByKind      map[string]int
	Cardinality map[string]int
}

// InspectExport inventories spans and validates the registered vocabulary.
// It rejects missing or unknown span kinds and unregistered span/event keys.
// Custom attributes can still be encoded by the general OTLP writers.
func InspectExport(spans []Span) (ExportStats, error) {
	stats := ExportStats{Spans: len(spans), ByKind: make(map[string]int), Cardinality: make(map[string]int)}
	values := make(map[string]map[string]bool)
	visit := func(attrs map[string]any) error {
		if err := checkWireAttrs(attrs); err != nil {
			return err
		}
		for key, value := range attrs {
			if !Valid(key) {
				return fmt.Errorf("cudaotlp: unregistered attribute %q", key)
			}
			data, err := json.Marshal(value)
			if err != nil {
				return fmt.Errorf("cudaotlp: attribute %q: %w", key, err)
			}
			if values[key] == nil {
				values[key] = make(map[string]bool)
			}
			values[key][string(data)] = true
		}
		return nil
	}
	kinds := Kinds()
	for _, span := range spans {
		if _, err := decodeWireID(span.TraceID, 16); err != nil {
			return stats, fmt.Errorf("cudaotlp: span %q trace_id: %w", span.Name, err)
		}
		if _, err := decodeWireID(span.SpanID, 8); err != nil {
			return stats, fmt.Errorf("cudaotlp: span %q span_id: %w", span.Name, err)
		}
		if span.ParentID != "" {
			if _, err := decodeWireID(span.ParentID, 8); err != nil {
				return stats, fmt.Errorf("cudaotlp: span %q parent_id: %w", span.Name, err)
			}
		}
		kind, _ := span.Attrs["span_kind"].(string)
		i := sort.SearchStrings(kinds, kind)
		if i == len(kinds) || kinds[i] != kind {
			return stats, fmt.Errorf("cudaotlp: unregistered span kind %q", kind)
		}
		if span.End < span.Start {
			return stats, ErrInvertedStageSpan
		}
		stats.ByKind[kind]++
		if err := visit(span.Attrs); err != nil {
			return stats, err
		}
		if err := validateLinks(span.Links); err != nil {
			return stats, err
		}
		for _, link := range span.Links {
			if err := visit(link.Attrs); err != nil {
				return stats, err
			}
		}
		for _, event := range span.Events {
			stats.Events++
			if err := visit(event.Attrs); err != nil {
				return stats, err
			}
		}
	}
	for key, distinct := range values {
		stats.Cardinality[key] = len(distinct)
	}
	return stats, nil
}

// General writers also accept spans from other producers.
func exportMetadata(spans []Span) map[string]any {
	counts := make(map[string]int)
	for _, span := range spans {
		kind, _ := span.Attrs["span_kind"].(string)
		if kind == "" {
			kind = "<missing>"
		}
		counts[kind]++
	}
	data, _ := json.Marshal(counts)
	return map[string]any{"cudaotlp.schema_version": Version, "cudaotlp.spans_emitted": len(spans), "cudaotlp.span_counts": string(data)}
}
