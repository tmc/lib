package timing

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"sort"
	"strconv"
	"time"
)

// This file exports receipts as OpenTelemetry (OTLP) traces and metrics, in
// both the binary protobuf encoding (an OTLP TracesData or MetricsData
// message, the body of an OTLP/HTTP export request) and the OTLP/JSON
// encoding. It hand-encodes the subset of the schema it needs, following
// github.com/tmc/otel, so the package takes no dependency. Field numbers
// come from opentelemetry/proto/{common,resource,trace,metrics}/v1.

// otlpScope is the instrumentation scope name of every exported span and metric.
const otlpScope = "github.com/tmc/lib/nvidia/x/cudatrial"

// OTLPOptions configures MarshalOTLPTraces, MarshalOTLPMetrics, and their
// JSON forms. The zero value is usable.
type OTLPOptions struct {
	// Resource holds the resource attributes, such as service.name.
	Resource []slog.Attr

	// Name names the root span covering all rounds; empty means "cudatrial.trials".
	Name string

	// RoundAttrs, if non-nil, adds attributes to the span of each round.
	RoundAttrs func(round int) []slog.Attr

	// ReceiptAttrs, if non-nil, adds attributes to the span of each receipt.
	ReceiptAttrs func(Receipt) []slog.Attr

	// ArmAttrs, if non-nil, adds attributes to every metric data point of an arm.
	ArmAttrs func(arm string) []slog.Attr

	// Measures lists the per-receipt values MarshalOTLPMetrics summarizes per
	// arm. Nil means LatencyMeasures().
	Measures []Measure
}

// A Measure is a per-receipt value that MarshalOTLPMetrics aggregates per arm.
//
// By default a measure is exported as an OTLP Summary named Name, with the
// count, sum, and the 0, 0.5, and 1 quantiles (minimum, median, maximum) of
// the arm's values, together with a Gauge named Name+".round" holding each
// receipt's value. If Mean is set, it is exported instead as a single Gauge
// named Name holding the mean of the arm's values.
type Measure struct {
	Name        string
	Unit        string
	Description string
	Mean        bool

	// Value reports the receipt's value, or false if it was not measured.
	Value func(Receipt) (float64, bool)
}

// LatencyMeasures returns the receipt's latency channels as measures in
// nanoseconds: cudatrial.wall.duration, cudatrial.device.duration,
// cudatrial.queue.duration, and cudatrial.gpu_interval_union.duration.
// Unmeasured channels are skipped.
func LatencyMeasures() []Measure {
	channel := func(name, desc string, f func(LatencyDecomposition) int64) Measure {
		return Measure{
			Name:        name,
			Unit:        "ns",
			Description: desc,
			Value: func(r Receipt) (float64, bool) {
				v := f(r.LatencyDecomposition())
				return float64(v), v != Unmeasured
			},
		}
	}
	return []Measure{
		channel("cudatrial.wall.duration", "host wall time from submission to synchronization",
			func(d LatencyDecomposition) int64 { return d.WallNs }),
		channel("cudatrial.device.duration", "device execution time",
			func(d LatencyDecomposition) int64 { return d.DeviceNs }),
		channel("cudatrial.queue.duration", "host enqueue and queue wait time",
			func(d LatencyDecomposition) int64 { return d.QueueNs }),
		channel("cudatrial.gpu_interval_union.duration", "union of device busy intervals across streams",
			func(d LatencyDecomposition) int64 { return d.GpuIntervalUnionNs }),
	}
}

// MarshalOTLPTraces encodes receipts as a binary OTLP TracesData message.
//
// The trace has one root span covering all receipts, one child span per round,
// and under each round one span per receipt, named by the receipt's arm, from
// Started to Finished. A receipt with an error or that did not complete has
// status ERROR; any other has status OK. Receipt spans carry the arm, round,
// digest, completion, and each measured latency channel, timing, condition,
// and provenance entry as attributes; unmeasured values are omitted, not
// zero. A receipt whose digest disagrees with the first completed receipt of
// its arm (see SameArmDisagreements) carries a cudatrial.disagreement event.
//
// Trace and span IDs are derived from the receipts, so equal input encodes
// to equal output. Every receipt must have a Started time.
func MarshalOTLPTraces(receipts []Receipt, opts *OTLPOptions) ([]byte, error) {
	t, err := buildTrace(receipts, opts)
	if err != nil {
		return nil, err
	}
	var e encoder
	e.message(fieldResourceSpans, func(e *encoder) {
		e.message(fieldRSResource, func(e *encoder) { encodeAttrs(e, fieldResourceAttributes, t.resource) })
		e.message(fieldRSScope, func(e *encoder) {
			e.message(fieldSSScope, func(e *encoder) { e.string(fieldScopeName, otlpScope) })
			for i := range t.spans {
				e.message(fieldSSSpans, func(e *encoder) { encodeSpan(e, &t.spans[i]) })
			}
		})
	})
	return e.buf, nil
}

// MarshalOTLPTracesJSON is like MarshalOTLPTraces but returns the OTLP/JSON
// encoding of an ExportTraceServiceRequest.
func MarshalOTLPTracesJSON(receipts []Receipt, opts *OTLPOptions) ([]byte, error) {
	t, err := buildTrace(receipts, opts)
	if err != nil {
		return nil, err
	}
	spans := make([]jsonSpan, len(t.spans))
	for i := range t.spans {
		spans[i] = jsonSpanOf(&t.spans[i])
	}
	return marshalJSON(map[string]any{
		"resourceSpans": []any{map[string]any{
			"resource": map[string]any{"attributes": jsonAttrs(t.resource)},
			"scopeSpans": []any{map[string]any{
				"scope": map[string]any{"name": otlpScope},
				"spans": spans,
			}},
		}},
	})
}

// MarshalOTLPMetrics encodes the per-arm aggregates of opts.Measures over
// receipts as a binary OTLP MetricsData message. Each data point carries the
// trial.arm attribute and those of opts.ArmAttrs, and spans the arm's
// earliest Started to its latest Finished. Arms appear in order of first
// receipt.
func MarshalOTLPMetrics(receipts []Receipt, opts *OTLPOptions) ([]byte, error) {
	resource, metrics, err := buildMetrics(receipts, opts)
	if err != nil {
		return nil, err
	}
	var e encoder
	e.message(fieldResourceMetrics, func(e *encoder) {
		e.message(fieldRMResource, func(e *encoder) { encodeAttrs(e, fieldResourceAttributes, resource) })
		e.message(fieldRMScopeMetrics, func(e *encoder) {
			e.message(fieldSMScope, func(e *encoder) { e.string(fieldScopeName, otlpScope) })
			for i := range metrics {
				e.message(fieldSMMetrics, func(e *encoder) { encodeMetric(e, &metrics[i]) })
			}
		})
	})
	return e.buf, nil
}

// MarshalOTLPMetricsJSON is like MarshalOTLPMetrics but returns the OTLP/JSON
// encoding of an ExportMetricsServiceRequest.
func MarshalOTLPMetricsJSON(receipts []Receipt, opts *OTLPOptions) ([]byte, error) {
	resource, metrics, err := buildMetrics(receipts, opts)
	if err != nil {
		return nil, err
	}
	ms := make([]any, len(metrics))
	for i := range metrics {
		ms[i] = jsonMetricOf(&metrics[i])
	}
	return marshalJSON(map[string]any{
		"resourceMetrics": []any{map[string]any{
			"resource": map[string]any{"attributes": jsonAttrs(resource)},
			"scopeMetrics": []any{map[string]any{
				"scope":   map[string]any{"name": otlpScope},
				"metrics": ms,
			}},
		}},
	})
}

// OTLP status codes.
const (
	statusOK    = 1
	statusError = 2
)

// spanKindInternal is the OTLP SpanKind enum value SPAN_KIND_INTERNAL.
const spanKindInternal = 1

type span struct {
	traceID  [16]byte
	spanID   [8]byte
	parentID [8]byte // zero for the root
	name     string
	start    uint64
	end      uint64
	attrs    []keyValue
	events   []spanEvent
	status   int // 0 unset
	message  string
}

type spanEvent struct {
	time  uint64
	name  string
	attrs []keyValue
}

type trace struct {
	resource []keyValue
	spans    []span
}

func buildTrace(receipts []Receipt, opts *OTLPOptions) (*trace, error) {
	if opts == nil {
		opts = new(OTLPOptions)
	}
	if len(receipts) == 0 {
		return nil, errors.New("cudatrial: no receipts to export")
	}
	times := make([][2]uint64, len(receipts))
	for i, r := range receipts {
		s, f, err := receiptTimes(r)
		if err != nil {
			return nil, err
		}
		times[i] = [2]uint64{s, f}
	}

	h := sha256.New()
	for i, r := range receipts {
		fmt.Fprintf(h, "%q %d %d\n", r.Name, r.Round, times[i][0])
	}
	var tid [16]byte
	copy(tid[:], h.Sum(nil))
	sid := func(label string) [8]byte {
		sum := sha256.Sum256(append(tid[:], label...))
		var id [8]byte
		copy(id[:], sum[:])
		if id == ([8]byte{}) {
			id[7] = 1
		}
		return id
	}

	name := opts.Name
	if name == "" {
		name = "cudatrial.trials"
	}
	t := &trace{resource: appendAttrs(nil, "", opts.Resource)}
	t.spans = append(t.spans, span{traceID: tid, spanID: sid("root"), name: name, attrs: []keyValue{
		{Key: "trial.receipts", Value: anyValue{Kind: valueInt, Int: int64(len(receipts))}},
	}})

	// Rounds in order of first appearance.
	roundSpan := make(map[int]int)
	for _, r := range receipts {
		if _, ok := roundSpan[r.Round]; ok {
			continue
		}
		roundSpan[r.Round] = len(t.spans)
		attrs := []keyValue{{Key: "trial.round", Value: anyValue{Kind: valueInt, Int: int64(r.Round)}}}
		if opts.RoundAttrs != nil {
			attrs = appendAttrs(attrs, "", opts.RoundAttrs(r.Round))
		}
		t.spans = append(t.spans, span{
			traceID:  tid,
			spanID:   sid("round:" + strconv.Itoa(r.Round)),
			parentID: t.spans[0].spanID,
			name:     "cudatrial.round",
			attrs:    attrs,
		})
	}

	disagree := make(map[[2]any]Disagreement)
	for _, d := range SameArmDisagreements(receipts, 0) {
		disagree[[2]any{d.Arm, d.Rounds[1]}] = d
	}

	for i, r := range receipts {
		parent := &t.spans[roundSpan[r.Round]]
		s := span{
			traceID:  tid,
			spanID:   sid("receipt:" + strconv.Itoa(i)),
			parentID: parent.spanID,
			name:     r.Name,
			start:    times[i][0],
			end:      times[i][1],
			attrs:    receiptAttrs(r),
			status:   statusOK,
		}
		switch {
		case r.Err != nil:
			s.status, s.message = statusError, r.Err.Error()
		case !r.Complete:
			s.status, s.message = statusError, "incomplete"
		}
		if d, ok := disagree[[2]any{r.Name, r.Round}]; ok {
			s.attrs = append(s.attrs, keyValue{Key: "trial.digest.disagrees", Value: anyValue{Kind: valueBool, Bool: true}})
			s.events = append(s.events, spanEvent{time: s.end, name: "cudatrial.disagreement", attrs: []keyValue{
				{Key: "trial.disagreement.rounds", Value: anyValue{Kind: valueArray, Array: []anyValue{
					{Kind: valueInt, Int: int64(d.Rounds[0])}, {Kind: valueInt, Int: int64(d.Rounds[1])}}}},
				{Key: "trial.disagreement.digests", Value: anyValue{Kind: valueArray, Array: []anyValue{
					{Kind: valueString, Str: d.Digests[0]}, {Kind: valueString, Str: d.Digests[1]}}}},
				{Key: "trial.disagreement.confounded", Value: anyValue{Kind: valueBool, Bool: d.Confounded()}},
				{Key: "trial.disagreement.detail", Value: anyValue{Kind: valueString, Str: d.String()}},
			}})
		}
		if opts.ReceiptAttrs != nil {
			s.attrs = appendAttrs(s.attrs, "", opts.ReceiptAttrs(r))
		}
		widen(parent, s.start, s.end)
		widen(&t.spans[0], s.start, s.end)
		t.spans = append(t.spans, s)
	}
	return t, nil
}

// widen extends s to cover [start, end].
func widen(s *span, start, end uint64) {
	if s.start == 0 || start < s.start {
		s.start = start
	}
	if end > s.end {
		s.end = end
	}
}

// receiptTimes returns the receipt's start and end in Unix nanoseconds. A
// missing or early Finished is replaced by Started plus Duration.
func receiptTimes(r Receipt) (start, end uint64, err error) {
	if r.Started.IsZero() || r.Started.UnixNano() <= 0 {
		return 0, 0, fmt.Errorf("cudatrial: receipt %q round %d has no start time", r.Name, r.Round)
	}
	fin := r.Finished
	if fin.Before(r.Started) {
		fin = r.Started.Add(r.Duration())
	}
	return uint64(r.Started.UnixNano()), uint64(fin.UnixNano()), nil
}

func receiptAttrs(r Receipt) []keyValue {
	str := func(k, v string) keyValue { return keyValue{Key: k, Value: anyValue{Kind: valueString, Str: v}} }
	num := func(k string, v int64) keyValue { return keyValue{Key: k, Value: anyValue{Kind: valueInt, Int: v}} }
	kvs := []keyValue{
		str("trial.arm", r.Name),
		num("trial.round", int64(r.Round)),
		{Key: "trial.complete", Value: anyValue{Kind: valueBool, Bool: r.Complete}},
	}
	if r.Digest != "" {
		kvs = append(kvs, str("trial.digest", r.Digest))
	}
	if r.TimingKind != TimingUnspecified {
		kvs = append(kvs, str("trial.timing_kind", string(r.TimingKind)))
	}
	ld := r.LatencyDecomposition()
	for _, c := range []struct {
		key string
		v   int64
	}{
		{"trial.wall_ns", ld.WallNs},
		{"trial.device_ns", ld.DeviceNs},
		{"trial.queue_ns", ld.QueueNs},
		{"trial.gpu_interval_union_ns", ld.GpuIntervalUnionNs},
	} {
		if c.v != Unmeasured {
			kvs = append(kvs, num(c.key, c.v))
		}
	}
	kinds := make([]string, 0, len(r.Timings))
	for k := range r.Timings {
		kinds = append(kinds, string(k))
	}
	sort.Strings(kinds)
	for _, k := range kinds {
		kvs = append(kvs, num("trial.timing."+k+"_ns", r.Timings[TimingKind(k)].Nanoseconds()))
	}
	for _, side := range []struct {
		prefix string
		c      Conditions
	}{{"trial.before.", r.Before}, {"trial.after.", r.After}} {
		if side.c.Device != "" {
			kvs = append(kvs, str(side.prefix+"device", side.c.Device))
		}
		for _, k := range side.c.Kinds() {
			kvs = append(kvs, num(side.prefix+string(k), side.c.Values[k]))
		}
	}
	keys := make([]string, 0, len(r.Provenance))
	for k := range r.Provenance {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		kvs = append(kvs, str("trial.provenance."+k, r.Provenance[k]))
	}
	return kvs
}

type metric struct {
	name, unit, desc string
	summary          []summaryPoint // exactly one of summary and gauge is set
	gauge            []numberPoint
}

type summaryPoint struct {
	attrs       []keyValue
	start, time uint64
	count       uint64
	sum         float64
	quantiles   [][2]float64 // quantile, value
}

type numberPoint struct {
	attrs       []keyValue
	start, time uint64
	value       float64
}

func buildMetrics(receipts []Receipt, opts *OTLPOptions) ([]keyValue, []metric, error) {
	if opts == nil {
		opts = new(OTLPOptions)
	}
	if len(receipts) == 0 {
		return nil, nil, errors.New("cudatrial: no receipts to export")
	}
	measures := opts.Measures
	if measures == nil {
		measures = LatencyMeasures()
	}
	var arms []string
	byArm := make(map[string][]int)
	times := make([][2]uint64, len(receipts))
	for i, r := range receipts {
		s, f, err := receiptTimes(r)
		if err != nil {
			return nil, nil, err
		}
		times[i] = [2]uint64{s, f}
		if _, ok := byArm[r.Name]; !ok {
			arms = append(arms, r.Name)
		}
		byArm[r.Name] = append(byArm[r.Name], i)
	}
	armAttrs := func(arm string) []keyValue {
		kvs := []keyValue{{Key: "trial.arm", Value: anyValue{Kind: valueString, Str: arm}}}
		if opts.ArmAttrs != nil {
			kvs = appendAttrs(kvs, "", opts.ArmAttrs(arm))
		}
		return kvs
	}

	var out []metric
	for _, m := range measures {
		if m.Name == "" || m.Value == nil {
			return nil, nil, errors.New("cudatrial: measure needs a name and a value function")
		}
		agg := metric{name: m.Name, unit: m.Unit, desc: m.Description}
		samples := metric{name: m.Name + ".round", unit: m.Unit, desc: m.Description}
		for _, arm := range arms {
			var vs []float64
			var start, end uint64
			for _, i := range byArm[arm] {
				v, ok := m.Value(receipts[i])
				if !ok {
					continue
				}
				if math.IsNaN(v) || math.IsInf(v, 0) {
					return nil, nil, fmt.Errorf("cudatrial: measure %s of arm %q round %d is %v", m.Name, arm, receipts[i].Round, v)
				}
				vs = append(vs, v)
				if start == 0 || times[i][0] < start {
					start = times[i][0]
				}
				end = max(end, times[i][1])
				if !m.Mean {
					attrs := append(armAttrs(arm), keyValue{Key: "trial.round", Value: anyValue{Kind: valueInt, Int: int64(receipts[i].Round)}})
					samples.gauge = append(samples.gauge, numberPoint{attrs: attrs, start: times[i][0], time: times[i][1], value: v})
				}
			}
			if len(vs) == 0 {
				continue
			}
			sum := 0.0
			for _, v := range vs {
				sum += v
			}
			if m.Mean {
				agg.gauge = append(agg.gauge, numberPoint{attrs: armAttrs(arm), start: start, time: end, value: sum / float64(len(vs))})
				continue
			}
			sort.Float64s(vs)
			agg.summary = append(agg.summary, summaryPoint{
				attrs: armAttrs(arm), start: start, time: end,
				count: uint64(len(vs)), sum: sum,
				quantiles: [][2]float64{{0, vs[0]}, {0.5, otelMedian(vs)}, {1, vs[len(vs)-1]}},
			})
		}
		if len(agg.summary) == 0 && len(agg.gauge) == 0 {
			continue
		}
		out = append(out, agg)
		if !m.Mean {
			out = append(out, samples)
		}
	}
	return appendAttrs(nil, "", opts.Resource), out, nil
}

// median returns the median of sorted, non-empty vs.
func otelMedian(vs []float64) float64 {
	n := len(vs)
	if n%2 == 1 {
		return vs[n/2]
	}
	return (vs[n/2-1] + vs[n/2]) / 2
}

// Protobuf encoding.

const (
	wireVarint  = 0
	wireFixed64 = 1
	wireBytes   = 2

	// TracesData, MetricsData
	fieldResourceSpans   = 1
	fieldResourceMetrics = 1

	// ResourceSpans, ResourceMetrics
	fieldRSResource     = 1
	fieldRSScope        = 2
	fieldRMResource     = 1
	fieldRMScopeMetrics = 2

	// Resource
	fieldResourceAttributes = 1

	// ScopeSpans, ScopeMetrics
	fieldSSScope   = 1
	fieldSSSpans   = 2
	fieldSMScope   = 1
	fieldSMMetrics = 2

	// InstrumentationScope
	fieldScopeName = 1

	// Span
	fieldSpanTraceID      = 1
	fieldSpanSpanID       = 2
	fieldSpanParentSpanID = 4
	fieldSpanName         = 5
	fieldSpanKind         = 6
	fieldSpanStartNano    = 7
	fieldSpanEndNano      = 8
	fieldSpanAttributes   = 9
	fieldSpanEvents       = 11
	fieldSpanStatus       = 15

	// Span.Event
	fieldEventTimeNano   = 1
	fieldEventName       = 2
	fieldEventAttributes = 3

	// Status
	fieldStatusMessage = 2
	fieldStatusCode    = 3

	// KeyValue
	fieldKVKey   = 1
	fieldKVValue = 2

	// AnyValue
	fieldAnyString = 1
	fieldAnyBool   = 2
	fieldAnyInt    = 3
	fieldAnyDouble = 4
	fieldAnyArray  = 5

	// ArrayValue
	fieldArrayValues = 1

	// Metric
	fieldMetricName        = 1
	fieldMetricDescription = 2
	fieldMetricUnit        = 3
	fieldMetricGauge       = 5
	fieldMetricSummary     = 11

	// Gauge, Summary
	fieldGaugeDataPoints   = 1
	fieldSummaryDataPoints = 1

	// NumberDataPoint
	fieldNDPStartNano  = 2
	fieldNDPTimeNano   = 3
	fieldNDPAsDouble   = 4
	fieldNDPAttributes = 7

	// SummaryDataPoint
	fieldSDPStartNano = 2
	fieldSDPTimeNano  = 3
	fieldSDPCount     = 4
	fieldSDPSum       = 5
	fieldSDPQuantiles = 6
	fieldSDPAttrs     = 7

	// SummaryDataPoint.ValueAtQuantile
	fieldVAQQuantile = 1
	fieldVAQValue    = 2
)

// encoder builds a protobuf message incrementally.
type encoder struct{ buf []byte }

func (e *encoder) tag(field, wireType int) { e.uvarint(uint64(field)<<3 | uint64(wireType)) }

func (e *encoder) uvarint(v uint64) { e.buf = binary.AppendUvarint(e.buf, v) }

func (e *encoder) varint(field int, v uint64) {
	e.tag(field, wireVarint)
	e.uvarint(v)
}

func (e *encoder) fixed64(field int, v uint64) {
	e.tag(field, wireFixed64)
	e.buf = binary.LittleEndian.AppendUint64(e.buf, v)
}

func (e *encoder) double(field int, v float64) { e.fixed64(field, math.Float64bits(v)) }

func (e *encoder) string(field int, s string) {
	e.tag(field, wireBytes)
	e.uvarint(uint64(len(s)))
	e.buf = append(e.buf, s...)
}

func (e *encoder) bytes(field int, b []byte) {
	e.tag(field, wireBytes)
	e.uvarint(uint64(len(b)))
	e.buf = append(e.buf, b...)
}

// message writes an embedded message whose body fn writes, then splices the
// length prefix in front of the body.
func (e *encoder) message(field int, fn func(*encoder)) {
	e.tag(field, wireBytes)
	start := len(e.buf)
	fn(e)
	size := len(e.buf) - start
	var lenBuf [binary.MaxVarintLen64]byte
	n := binary.PutUvarint(lenBuf[:], uint64(size))
	e.buf = append(e.buf, lenBuf[:n]...)
	copy(e.buf[start+n:], e.buf[start:start+size])
	copy(e.buf[start:], lenBuf[:n])
}

func encodeAttrs(e *encoder, field int, kvs []keyValue) {
	for _, kv := range kvs {
		e.message(field, func(e *encoder) {
			e.string(fieldKVKey, kv.Key)
			e.message(fieldKVValue, func(e *encoder) { encodeAnyValue(e, kv.Value) })
		})
	}
}

func encodeAnyValue(e *encoder, v anyValue) {
	switch v.Kind {
	case valueString:
		e.string(fieldAnyString, v.Str)
	case valueBool:
		var u uint64
		if v.Bool {
			u = 1
		}
		e.varint(fieldAnyBool, u)
	case valueInt:
		e.varint(fieldAnyInt, uint64(v.Int))
	case valueDouble:
		e.double(fieldAnyDouble, v.Double)
	case valueArray:
		e.message(fieldAnyArray, func(e *encoder) {
			for _, el := range v.Array {
				e.message(fieldArrayValues, func(e *encoder) { encodeAnyValue(e, el) })
			}
		})
	}
}

func encodeSpan(e *encoder, s *span) {
	e.bytes(fieldSpanTraceID, s.traceID[:])
	e.bytes(fieldSpanSpanID, s.spanID[:])
	if s.parentID != ([8]byte{}) {
		e.bytes(fieldSpanParentSpanID, s.parentID[:])
	}
	e.string(fieldSpanName, s.name)
	e.varint(fieldSpanKind, spanKindInternal)
	e.fixed64(fieldSpanStartNano, s.start)
	e.fixed64(fieldSpanEndNano, s.end)
	encodeAttrs(e, fieldSpanAttributes, s.attrs)
	for i := range s.events {
		ev := &s.events[i]
		e.message(fieldSpanEvents, func(e *encoder) {
			e.fixed64(fieldEventTimeNano, ev.time)
			e.string(fieldEventName, ev.name)
			encodeAttrs(e, fieldEventAttributes, ev.attrs)
		})
	}
	if s.status != 0 {
		e.message(fieldSpanStatus, func(e *encoder) {
			if s.message != "" {
				e.string(fieldStatusMessage, s.message)
			}
			e.varint(fieldStatusCode, uint64(s.status))
		})
	}
}

func encodeMetric(e *encoder, m *metric) {
	e.string(fieldMetricName, m.name)
	if m.desc != "" {
		e.string(fieldMetricDescription, m.desc)
	}
	if m.unit != "" {
		e.string(fieldMetricUnit, m.unit)
	}
	if m.summary != nil {
		e.message(fieldMetricSummary, func(e *encoder) {
			for i := range m.summary {
				p := &m.summary[i]
				e.message(fieldSummaryDataPoints, func(e *encoder) {
					e.fixed64(fieldSDPStartNano, p.start)
					e.fixed64(fieldSDPTimeNano, p.time)
					e.fixed64(fieldSDPCount, p.count)
					e.double(fieldSDPSum, p.sum)
					for _, q := range p.quantiles {
						e.message(fieldSDPQuantiles, func(e *encoder) {
							e.double(fieldVAQQuantile, q[0])
							e.double(fieldVAQValue, q[1])
						})
					}
					encodeAttrs(e, fieldSDPAttrs, p.attrs)
				})
			}
		})
		return
	}
	e.message(fieldMetricGauge, func(e *encoder) {
		for i := range m.gauge {
			p := &m.gauge[i]
			e.message(fieldGaugeDataPoints, func(e *encoder) {
				encodeAttrs(e, fieldNDPAttributes, p.attrs)
				e.fixed64(fieldNDPStartNano, p.start)
				e.fixed64(fieldNDPTimeNano, p.time)
				e.double(fieldNDPAsDouble, p.value)
			})
		}
	})
}

// OTLP/JSON encoding: the proto3 JSON mapping with the OTLP exceptions that
// trace and span IDs are lowercase hex and enums are integers. 64-bit
// integers, including timestamps, are decimal strings.

type jsonSpan struct {
	TraceID           string      `json:"traceId"`
	SpanID            string      `json:"spanId"`
	ParentSpanID      string      `json:"parentSpanId,omitempty"`
	Name              string      `json:"name"`
	Kind              int         `json:"kind"`
	StartTimeUnixNano string      `json:"startTimeUnixNano"`
	EndTimeUnixNano   string      `json:"endTimeUnixNano"`
	Attributes        []jsonKV    `json:"attributes,omitempty"`
	Events            []jsonEvent `json:"events,omitempty"`
	Status            *jsonStatus `json:"status,omitempty"`
}

type jsonEvent struct {
	TimeUnixNano string   `json:"timeUnixNano"`
	Name         string   `json:"name"`
	Attributes   []jsonKV `json:"attributes,omitempty"`
}

type jsonStatus struct {
	Message string `json:"message,omitempty"`
	Code    int    `json:"code"`
}

type jsonKV struct {
	Key   string    `json:"key"`
	Value jsonValue `json:"value"`
}

type jsonValue struct {
	StringValue *string     `json:"stringValue,omitempty"`
	BoolValue   *bool       `json:"boolValue,omitempty"`
	IntValue    string      `json:"intValue,omitempty"`
	DoubleValue *jsonDouble `json:"doubleValue,omitempty"`
	ArrayValue  *jsonArray  `json:"arrayValue,omitempty"`
}

type jsonArray struct {
	Values []jsonValue `json:"values"`
}

// jsonDouble encodes a double as a JSON number, or as the proto3 JSON strings
// "NaN", "Infinity", and "-Infinity".
type jsonDouble float64

func (d jsonDouble) MarshalJSON() ([]byte, error) {
	f := float64(d)
	switch {
	case math.IsNaN(f):
		return []byte(`"NaN"`), nil
	case math.IsInf(f, 1):
		return []byte(`"Infinity"`), nil
	case math.IsInf(f, -1):
		return []byte(`"-Infinity"`), nil
	}
	return strconv.AppendFloat(nil, f, 'g', -1, 64), nil
}

func u64(v uint64) string { return strconv.FormatUint(v, 10) }

func jsonValueOf(v anyValue) jsonValue {
	switch v.Kind {
	case valueString:
		return jsonValue{StringValue: &v.Str}
	case valueBool:
		return jsonValue{BoolValue: &v.Bool}
	case valueInt:
		return jsonValue{IntValue: strconv.FormatInt(v.Int, 10)}
	case valueDouble:
		d := jsonDouble(v.Double)
		return jsonValue{DoubleValue: &d}
	case valueArray:
		a := &jsonArray{Values: make([]jsonValue, len(v.Array))}
		for i, el := range v.Array {
			a.Values[i] = jsonValueOf(el)
		}
		return jsonValue{ArrayValue: a}
	}
	return jsonValue{}
}

func jsonAttrs(kvs []keyValue) []jsonKV {
	out := make([]jsonKV, len(kvs))
	for i, kv := range kvs {
		out[i] = jsonKV{Key: kv.Key, Value: jsonValueOf(kv.Value)}
	}
	return out
}

func jsonSpanOf(s *span) jsonSpan {
	js := jsonSpan{
		TraceID:           hex.EncodeToString(s.traceID[:]),
		SpanID:            hex.EncodeToString(s.spanID[:]),
		Name:              s.name,
		Kind:              spanKindInternal,
		StartTimeUnixNano: u64(s.start),
		EndTimeUnixNano:   u64(s.end),
		Attributes:        jsonAttrs(s.attrs),
	}
	if s.parentID != ([8]byte{}) {
		js.ParentSpanID = hex.EncodeToString(s.parentID[:])
	}
	for _, ev := range s.events {
		js.Events = append(js.Events, jsonEvent{TimeUnixNano: u64(ev.time), Name: ev.name, Attributes: jsonAttrs(ev.attrs)})
	}
	if s.status != 0 {
		js.Status = &jsonStatus{Message: s.message, Code: s.status}
	}
	return js
}

func jsonMetricOf(m *metric) map[string]any {
	out := map[string]any{"name": m.name}
	if m.desc != "" {
		out["description"] = m.desc
	}
	if m.unit != "" {
		out["unit"] = m.unit
	}
	if m.summary != nil {
		pts := make([]any, len(m.summary))
		for i, p := range m.summary {
			qs := make([]any, len(p.quantiles))
			for j, q := range p.quantiles {
				qs[j] = map[string]any{"quantile": jsonDouble(q[0]), "value": jsonDouble(q[1])}
			}
			pts[i] = map[string]any{
				"attributes":        jsonAttrs(p.attrs),
				"startTimeUnixNano": u64(p.start),
				"timeUnixNano":      u64(p.time),
				"count":             u64(p.count),
				"sum":               jsonDouble(p.sum),
				"quantileValues":    qs,
			}
		}
		out["summary"] = map[string]any{"dataPoints": pts}
		return out
	}
	pts := make([]any, len(m.gauge))
	for i, p := range m.gauge {
		pts[i] = map[string]any{
			"attributes":        jsonAttrs(p.attrs),
			"startTimeUnixNano": u64(p.start),
			"timeUnixNano":      u64(p.time),
			"asDouble":          jsonDouble(p.value),
		}
	}
	out["gauge"] = map[string]any{"dataPoints": pts}
	return out
}

func marshalJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return nil, fmt.Errorf("cudatrial: encode otlp json: %w", err)
	}
	return buf.Bytes(), nil
}

// Attributes, resolved from slog as in github.com/tmc/otel.

type keyValue struct {
	Key   string
	Value anyValue
}

type anyValue struct {
	Kind   valueKind
	Str    string
	Bool   bool
	Int    int64
	Double float64
	Array  []anyValue
}

type valueKind int

const (
	valueEmpty valueKind = iota
	valueString
	valueBool
	valueInt
	valueDouble
	valueArray
)

// appendAttrs resolves attrs into dst, flattening groups to dotted keys.
func appendAttrs(dst []keyValue, prefix string, attrs []slog.Attr) []keyValue {
	for _, a := range attrs {
		v := a.Value.Resolve()
		if v.Kind() == slog.KindGroup {
			p := prefix
			if a.Key != "" {
				p = prefix + a.Key + "."
			}
			dst = appendAttrs(dst, p, v.Group())
			continue
		}
		if a.Key == "" {
			continue
		}
		dst = append(dst, keyValue{Key: prefix + a.Key, Value: convert(v)})
	}
	return dst
}

func convert(v slog.Value) anyValue {
	switch v.Kind() {
	case slog.KindString:
		return anyValue{Kind: valueString, Str: v.String()}
	case slog.KindInt64:
		return anyValue{Kind: valueInt, Int: v.Int64()}
	case slog.KindUint64:
		u := v.Uint64()
		if u > math.MaxInt64 {
			return anyValue{Kind: valueString, Str: strconv.FormatUint(u, 10)}
		}
		return anyValue{Kind: valueInt, Int: int64(u)}
	case slog.KindFloat64:
		return anyValue{Kind: valueDouble, Double: v.Float64()}
	case slog.KindBool:
		return anyValue{Kind: valueBool, Bool: v.Bool()}
	case slog.KindDuration:
		return anyValue{Kind: valueInt, Int: int64(v.Duration())}
	case slog.KindTime:
		return anyValue{Kind: valueString, Str: v.Time().Format(time.RFC3339Nano)}
	case slog.KindAny:
		return convertAny(v.Any())
	}
	return anyValue{Kind: valueString, Str: v.String()}
}

func convertAny(a any) anyValue {
	array := func(n int, f func(int) anyValue) anyValue {
		arr := make([]anyValue, n)
		for i := range arr {
			arr[i] = f(i)
		}
		return anyValue{Kind: valueArray, Array: arr}
	}
	switch s := a.(type) {
	case nil:
		return anyValue{}
	case []string:
		return array(len(s), func(i int) anyValue { return anyValue{Kind: valueString, Str: s[i]} })
	case []bool:
		return array(len(s), func(i int) anyValue { return anyValue{Kind: valueBool, Bool: s[i]} })
	case []int:
		return array(len(s), func(i int) anyValue { return anyValue{Kind: valueInt, Int: int64(s[i])} })
	case []int64:
		return array(len(s), func(i int) anyValue { return anyValue{Kind: valueInt, Int: s[i]} })
	case []float64:
		return array(len(s), func(i int) anyValue { return anyValue{Kind: valueDouble, Double: s[i]} })
	case error:
		return anyValue{Kind: valueString, Str: s.Error()}
	}
	return anyValue{Kind: valueString, Str: slog.AnyValue(a).String()}
}
