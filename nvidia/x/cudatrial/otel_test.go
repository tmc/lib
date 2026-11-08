package cudatrial

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"strconv"
	"strings"
	"testing"
	"time"
)

// pbField is one decoded protobuf field. The decoder is independent of the
// encoder under test.
type pbField struct {
	num  int
	wire int
	u    uint64 // varint or fixed64
	b    []byte // length-delimited
}

func decodePB(t *testing.T, b []byte) []pbField {
	t.Helper()
	var out []pbField
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		if n <= 0 {
			t.Fatal("bad tag")
		}
		b = b[n:]
		f := pbField{num: int(tag >> 3), wire: int(tag & 7)}
		switch f.wire {
		case wireVarint:
			v, m := binary.Uvarint(b)
			if m <= 0 {
				t.Fatal("bad varint")
			}
			f.u, b = v, b[m:]
		case wireFixed64:
			if len(b) < 8 {
				t.Fatal("short fixed64")
			}
			f.u, b = binary.LittleEndian.Uint64(b), b[8:]
		case wireBytes:
			l, m := binary.Uvarint(b)
			if m <= 0 || uint64(len(b)-m) < l {
				t.Fatal("bad length")
			}
			f.b, b = b[m:m+int(l)], b[m+int(l):]
		default:
			t.Fatalf("unexpected wire type %d", f.wire)
		}
		out = append(out, f)
	}
	return out
}

func pbAll(fs []pbField, num int) []pbField {
	var out []pbField
	for _, f := range fs {
		if f.num == num {
			out = append(out, f)
		}
	}
	return out
}

func pbOne(t *testing.T, fs []pbField, num int) pbField {
	t.Helper()
	all := pbAll(fs, num)
	if len(all) != 1 {
		t.Fatalf("field %d: got %d occurrences, want 1", num, len(all))
	}
	return all[0]
}

// pbAttrs decodes repeated KeyValue fields into key -> AnyValue fields.
func pbAttrs(t *testing.T, fs []pbField, num int) map[string][]pbField {
	t.Helper()
	m := make(map[string][]pbField)
	for _, kv := range pbAll(fs, num) {
		kvf := decodePB(t, kv.b)
		m[string(pbOne(t, kvf, fieldKVKey).b)] = decodePB(t, pbOne(t, kvf, fieldKVValue).b)
	}
	return m
}

var t0 = time.Date(2026, 11, 4, 15, 0, 0, 0, time.UTC)

func testReceipts() []Receipt {
	mk := func(name string, round int, at time.Duration, digest string) Receipt {
		r := Receipt{
			Name:     name,
			Round:    round,
			Complete: true,
			Digest:   digest,
			Started:  t0.Add(at),
			Finished: t0.Add(at + time.Millisecond),
			DeviceNs: int64(900_000 + 1000*round),
			QueueNs:  2_000,
		}
		return r
	}
	a0 := mk("a", 0, 0, "d1")
	a0.Provenance = map[string]string{"gpu": "GB10"}
	a0.Before = Conditions{Device: "cuda:0", Values: map[ConditionKind]int64{ConditionKind("device_free"): 100}}
	b0 := mk("b", 0, 2*time.Millisecond, "x1")
	b0.Err = errors.New("negative control: expected exact-check failure")
	a1 := mk("a", 1, 4*time.Millisecond, "d1")
	b1 := mk("b", 1, 6*time.Millisecond, "x2")
	b1.Err = b0.Err
	return []Receipt{a0, b0, a1, b1}
}

func testOptions() *OTLPOptions {
	return &OTLPOptions{
		Resource: []slog.Attr{slog.String("service.name", "test"), slog.Group("gpu", slog.Int("sm_count", 48))},
		Name:     "campaign",
		RoundAttrs: func(round int) []slog.Attr {
			return []slog.Attr{slog.String("round.direction", map[bool]string{false: "forward", true: "reverse"}[round%2 == 1])}
		},
		ReceiptAttrs: func(r Receipt) []slog.Attr {
			return []slog.Attr{slog.Bool("trial.is_negative_control", r.Name == "b")}
		},
	}
}

func TestMarshalOTLPTracesStructure(t *testing.T) {
	pb, err := MarshalOTLPTraces(testReceipts(), testOptions())
	if err != nil {
		t.Fatal(err)
	}
	rs := decodePB(t, pbOne(t, decodePB(t, pb), fieldResourceSpans).b)
	res := pbAttrs(t, decodePB(t, pbOne(t, rs, fieldRSResource).b), fieldResourceAttributes)
	if got := string(pbOne(t, res["service.name"], fieldAnyString).b); got != "test" {
		t.Errorf("service.name = %q, want test", got)
	}
	if got := pbOne(t, res["gpu.sm_count"], fieldAnyInt).u; got != 48 {
		t.Errorf("gpu.sm_count = %d, want 48", got)
	}
	ss := decodePB(t, pbOne(t, rs, fieldRSScope).b)
	scope := decodePB(t, pbOne(t, ss, fieldSSScope).b)
	if got := string(pbOne(t, scope, fieldScopeName).b); got != otlpScope {
		t.Errorf("scope = %q", got)
	}
	spans := pbAll(ss, fieldSSSpans)
	if len(spans) != 1+2+4 {
		t.Fatalf("got %d spans, want 7", len(spans))
	}

	ids := make(map[string]string) // span ID -> name
	parents := make(map[string]string)
	var traceID string
	for i, s := range spans {
		f := decodePB(t, s.b)
		name := string(pbOne(t, f, fieldSpanName).b)
		tid := hex.EncodeToString(pbOne(t, f, fieldSpanTraceID).b)
		sid := hex.EncodeToString(pbOne(t, f, fieldSpanSpanID).b)
		if len(tid) != 32 || len(sid) != 16 {
			t.Fatalf("span %q: trace ID %q, span ID %q", name, tid, sid)
		}
		if traceID == "" {
			traceID = tid
		} else if tid != traceID {
			t.Errorf("span %q: trace ID %s differs from %s", name, tid, traceID)
		}
		if _, dup := ids[sid]; dup {
			t.Errorf("duplicate span ID %s", sid)
		}
		ids[sid] = name
		if p := pbAll(f, fieldSpanParentSpanID); len(p) == 1 {
			parents[name+"#"+strconv.Itoa(i)] = hex.EncodeToString(p[0].b)
		} else if i != 0 {
			t.Errorf("span %d %q has no parent", i, name)
		}
		start, end := pbOne(t, f, fieldSpanStartNano), pbOne(t, f, fieldSpanEndNano)
		if start.wire != wireFixed64 || end.wire != wireFixed64 || start.u > end.u {
			t.Errorf("span %q: start %d end %d", name, start.u, end.u)
		}
		if i == 0 && (start.u != uint64(t0.UnixNano()) || end.u != uint64(t0.Add(7*time.Millisecond).UnixNano())) {
			t.Errorf("root covers %d..%d, want the receipts' extent", start.u, end.u)
		}
		if i < 3 {
			continue
		}
		st := decodePB(t, pbOne(t, f, fieldSpanStatus).b)
		code := pbOne(t, st, fieldStatusCode).u
		attrs := pbAttrs(t, f, fieldSpanAttributes)
		switch name {
		case "a":
			if code != statusOK {
				t.Errorf("arm a status %d, want OK", code)
			}
			if got := pbOne(t, attrs["trial.device_ns"], fieldAnyInt).u; got < 900_000 {
				t.Errorf("trial.device_ns = %d", got)
			}
		case "b":
			if code != statusError {
				t.Errorf("arm b status %d, want ERROR", code)
			}
			if msg := string(pbOne(t, st, fieldStatusMessage).b); !strings.HasPrefix(msg, "negative control") {
				t.Errorf("arm b status message %q", msg)
			}
			if pbOne(t, attrs["trial.is_negative_control"], fieldAnyBool).u != 1 {
				t.Error("trial.is_negative_control not true")
			}
		}
	}
	for child, p := range parents {
		if _, ok := ids[p]; !ok {
			t.Errorf("span %s: parent %s is not in the trace", child, p)
		}
	}
}

// jsonTrace is the subset of an OTLP/JSON trace request the tests read.
type jsonTrace struct {
	ResourceSpans []struct {
		Resource struct {
			Attributes []jsonKV `json:"attributes"`
		} `json:"resource"`
		ScopeSpans []struct {
			Spans []struct {
				TraceID           string      `json:"traceId"`
				SpanID            string      `json:"spanId"`
				ParentSpanID      string      `json:"parentSpanId"`
				Name              string      `json:"name"`
				Kind              int         `json:"kind"`
				StartTimeUnixNano string      `json:"startTimeUnixNano"`
				EndTimeUnixNano   string      `json:"endTimeUnixNano"`
				Attributes        []jsonKV    `json:"attributes"`
				Events            []jsonEvent `json:"events"`
				Status            *jsonStatus `json:"status"`
			} `json:"spans"`
		} `json:"scopeSpans"`
	} `json:"resourceSpans"`
}

func TestMarshalOTLPTracesJSON(t *testing.T) {
	receipts, opts := testReceipts(), testOptions()
	js, err := MarshalOTLPTracesJSON(receipts, opts)
	if err != nil {
		t.Fatal(err)
	}
	var tr jsonTrace
	if err := json.Unmarshal(js, &tr); err != nil {
		t.Fatal(err)
	}
	spans := tr.ResourceSpans[0].ScopeSpans[0].Spans
	if len(spans) != 7 {
		t.Fatalf("got %d spans, want 7", len(spans))
	}

	// The JSON and protobuf encodings describe the same spans.
	pb, err := MarshalOTLPTraces(receipts, opts)
	if err != nil {
		t.Fatal(err)
	}
	rs := decodePB(t, pbOne(t, decodePB(t, pb), fieldResourceSpans).b)
	pbSpans := pbAll(decodePB(t, pbOne(t, rs, fieldRSScope).b), fieldSSSpans)
	for i, s := range spans {
		f := decodePB(t, pbSpans[i].b)
		if want := hex.EncodeToString(pbOne(t, f, fieldSpanSpanID).b); s.SpanID != want {
			t.Errorf("span %d: JSON spanId %s, protobuf %s", i, s.SpanID, want)
		}
		if want := strconv.FormatUint(pbOne(t, f, fieldSpanStartNano).u, 10); s.StartTimeUnixNano != want {
			t.Errorf("span %d: JSON start %s, protobuf %s", i, s.StartTimeUnixNano, want)
		}
		if s.Kind != spanKindInternal {
			t.Errorf("span %d: kind %d", i, s.Kind)
		}
	}

	var sawEvent bool
	for _, s := range spans[3:] {
		if s.Status == nil {
			t.Fatalf("span %q has no status", s.Name)
		}
		for _, kv := range s.Attributes {
			if kv.Key == "trial.round" && kv.Value.IntValue == "" {
				t.Errorf("trial.round is not an intValue string: %+v", kv.Value)
			}
		}
		for _, ev := range s.Events {
			if ev.Name == "cudatrial.disagreement" {
				sawEvent = true
				if s.Name != "b" {
					t.Errorf("disagreement event on arm %q", s.Name)
				}
			}
		}
	}
	if !sawEvent {
		t.Error("no cudatrial.disagreement event for arm b's differing digests")
	}
	// Round spans carry RoundAttrs.
	var dirs []string
	for _, s := range spans[1:3] {
		for _, kv := range s.Attributes {
			if kv.Key == "round.direction" {
				dirs = append(dirs, *kv.Value.StringValue)
			}
		}
	}
	if fmt.Sprint(dirs) != "[forward reverse]" {
		t.Errorf("round directions = %v", dirs)
	}
}

func TestMarshalOTLPMetrics(t *testing.T) {
	receipts := testReceipts()
	opts := testOptions()
	opts.ArmAttrs = func(arm string) []slog.Attr { return []slog.Attr{slog.Int("cuda.grid.ctas", 96)} }
	opts.Measures = []Measure{
		{Name: "step.duration", Unit: "ns", Value: func(r Receipt) (float64, bool) { return float64(r.DeviceNs) / 1000, true }},
		{Name: "pass.ratio", Unit: "1", Mean: true, Value: func(r Receipt) (float64, bool) {
			if r.Err != nil {
				return 0, true
			}
			return 1, true
		}},
		{Name: "never", Value: func(Receipt) (float64, bool) { return 0, false }},
	}
	js, err := MarshalOTLPMetricsJSON(receipts, opts)
	if err != nil {
		t.Fatal(err)
	}
	var mr struct {
		ResourceMetrics []struct {
			ScopeMetrics []struct {
				Metrics []map[string]json.RawMessage `json:"metrics"`
			} `json:"scopeMetrics"`
		} `json:"resourceMetrics"`
	}
	if err := json.Unmarshal(js, &mr); err != nil {
		t.Fatal(err)
	}
	ms := mr.ResourceMetrics[0].ScopeMetrics[0].Metrics
	var names []string
	for _, m := range ms {
		var n string
		json.Unmarshal(m["name"], &n)
		names = append(names, n)
	}
	if got, want := strings.Join(names, " "), "step.duration step.duration.round pass.ratio"; got != want {
		t.Fatalf("metrics = %q, want %q", got, want)
	}

	var summary struct {
		DataPoints []struct {
			Attributes     []jsonKV `json:"attributes"`
			Count          string   `json:"count"`
			Sum            float64  `json:"sum"`
			QuantileValues []struct {
				Quantile float64 `json:"quantile"`
				Value    float64 `json:"value"`
			} `json:"quantileValues"`
		} `json:"dataPoints"`
	}
	if err := json.Unmarshal(ms[0]["summary"], &summary); err != nil {
		t.Fatal(err)
	}
	a := summary.DataPoints[0]
	if a.Count != "2" || a.Sum != 1801 || len(a.QuantileValues) != 3 ||
		a.QuantileValues[0].Value != 900 || a.QuantileValues[1].Value != 900.5 || a.QuantileValues[2].Value != 901 {
		t.Errorf("arm a summary = %+v", a)
	}
	if len(a.Attributes) != 2 || a.Attributes[0].Key != "trial.arm" || a.Attributes[1].Key != "cuda.grid.ctas" {
		t.Errorf("arm a attributes = %+v", a.Attributes)
	}

	var gauge struct {
		DataPoints []struct {
			AsDouble float64 `json:"asDouble"`
		} `json:"dataPoints"`
	}
	if err := json.Unmarshal(ms[1]["gauge"], &gauge); err != nil || len(gauge.DataPoints) != 4 {
		t.Errorf("step.duration.round: %v, %d points, want 4", err, len(gauge.DataPoints))
	}
	if err := json.Unmarshal(ms[2]["gauge"], &gauge); err != nil {
		t.Fatal(err)
	}
	if len(gauge.DataPoints) != 2 || gauge.DataPoints[0].AsDouble != 1 || gauge.DataPoints[1].AsDouble != 0 {
		t.Errorf("pass.ratio = %+v, want 1 for a and 0 for b", gauge.DataPoints)
	}

	// The protobuf summary agrees.
	pb, err := MarshalOTLPMetrics(receipts, opts)
	if err != nil {
		t.Fatal(err)
	}
	rm := decodePB(t, pbOne(t, decodePB(t, pb), fieldResourceMetrics).b)
	sm := decodePB(t, pbOne(t, rm, fieldRMScopeMetrics).b)
	m0 := decodePB(t, pbAll(sm, fieldSMMetrics)[0].b)
	dp := decodePB(t, pbAll(decodePB(t, pbOne(t, m0, fieldMetricSummary).b), fieldSummaryDataPoints)[0].b)
	if c := pbOne(t, dp, fieldSDPCount); c.wire != wireFixed64 || c.u != 2 {
		t.Errorf("protobuf count = %+v, want fixed64 2", c)
	}
	if s := math.Float64frombits(pbOne(t, dp, fieldSDPSum).u); s != 1801 {
		t.Errorf("protobuf sum = %v, want 1801", s)
	}
}

func TestLatencyMeasures(t *testing.T) {
	js, err := MarshalOTLPMetricsJSON(testReceipts(), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"cudatrial.wall.duration", "cudatrial.device.duration", "cudatrial.queue.duration"} {
		if !bytes.Contains(js, []byte(`"name": "`+name+`"`)) {
			t.Errorf("default metrics lack %s", name)
		}
	}
	// No receipt measured the interval union, so it is omitted, not zero.
	if bytes.Contains(js, []byte("gpu_interval_union")) {
		t.Error("unmeasured gpu_interval_union exported")
	}
}

func TestMarshalOTLPErrors(t *testing.T) {
	nan := []Measure{{Name: "nan", Value: func(Receipt) (float64, bool) { return math.NaN(), true }}}
	tests := []struct {
		name     string
		receipts []Receipt
		measures []Measure
		want     string
	}{
		{"empty", nil, nil, "no receipts"},
		{"no start", []Receipt{{Name: "a"}}, nil, "no start time"},
		{"nan measure", testReceipts(), nan, "is NaN"},
		{"unnamed measure", testReceipts(), []Measure{{Value: nan[0].Value}}, "needs a name"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := MarshalOTLPMetricsJSON(tt.receipts, &OTLPOptions{Measures: tt.measures})
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("metrics error = %v, want %q", err, tt.want)
			}
			if tt.measures != nil {
				return
			}
			if _, err := MarshalOTLPTraces(tt.receipts, nil); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("traces error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestMarshalOTLPDeterministic(t *testing.T) {
	for _, f := range []func([]Receipt, *OTLPOptions) ([]byte, error){
		MarshalOTLPTraces, MarshalOTLPTracesJSON, MarshalOTLPMetrics, MarshalOTLPMetricsJSON,
	} {
		a, err := f(testReceipts(), testOptions())
		if err != nil {
			t.Fatal(err)
		}
		b, _ := f(testReceipts(), testOptions())
		if !bytes.Equal(a, b) {
			t.Error("equal input encoded differently")
		}
	}
}

func TestOTLPJSONSpecialDoubles(t *testing.T) {
	opts := &OTLPOptions{Resource: []slog.Attr{
		slog.Float64("nan", math.NaN()),
		slog.Float64("inf", math.Inf(-1)),
		slog.Any("list", []int{1, 2}),
	}}
	js, err := MarshalOTLPTracesJSON(testReceipts(), opts)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"doubleValue": "NaN"`, `"doubleValue": "-Infinity"`, `"intValue": "2"`} {
		if !bytes.Contains(js, []byte(want)) {
			t.Errorf("JSON lacks %s", want)
		}
	}
}

func ExampleMarshalOTLPTracesJSON() {
	start := time.Date(2026, 11, 4, 15, 0, 0, 0, time.UTC)
	receipts := []Receipt{
		{Name: "baseline", Round: 0, Complete: true, Digest: "d", Started: start, Finished: start.Add(time.Millisecond)},
		{Name: "candidate", Round: 0, Complete: true, Digest: "d", Started: start.Add(2 * time.Millisecond), Finished: start.Add(3 * time.Millisecond)},
	}
	js, err := MarshalOTLPTracesJSON(receipts, &OTLPOptions{
		Resource: []slog.Attr{slog.String("service.name", "example")},
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	var req struct {
		ResourceSpans []struct {
			ScopeSpans []struct {
				Spans []struct {
					Name              string `json:"name"`
					StartTimeUnixNano string `json:"startTimeUnixNano"`
					Status            *struct {
						Code int `json:"code"`
					} `json:"status"`
				} `json:"spans"`
			} `json:"scopeSpans"`
		} `json:"resourceSpans"`
	}
	json.Unmarshal(js, &req)
	for _, s := range req.ResourceSpans[0].ScopeSpans[0].Spans {
		code := 0
		if s.Status != nil {
			code = s.Status.Code
		}
		fmt.Println(s.Name, s.StartTimeUnixNano, code)
	}
	// Output:
	// cudatrial.trials 1793804400000000000 0
	// cudatrial.round 1793804400000000000 0
	// baseline 1793804400000000000 1
	// candidate 1793804400002000000 1
}
