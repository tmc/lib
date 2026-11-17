package otlp

import (
	"bytes"
	"strings"
	"testing"
)

type stubSysInfo struct {
	gpu string
}

func (s stubSysInfo) ResourceAttrs(serviceName string) map[string]any {
	m := map[string]any{}
	if serviceName != "" {
		m["service.name"] = serviceName
	}
	if s.gpu != "" {
		m["gpu_name"] = s.gpu
	}
	return m
}

func TestWireRoundTripAndResourceAttributer(t *testing.T) {
	tid := DeterministicTraceID("host-otlp-test")
	sid := DeterministicSpanID("root")
	cid := DeterministicSpanID("child")

	spans := []Span{
		{
			TraceID: tid,
			SpanID:  sid,
			Name:    "capture.root",
			Start:   1000,
			End:     5000,
			Attrs:   map[string]any{"span_kind": SpanKindCapture, "wall_ms": 4.0},
		},
		{
			TraceID:  tid,
			SpanID:   cid,
			ParentID: sid,
			Name:     "matmul",
			Start:    2000,
			End:      4000,
			Attrs:    map[string]any{"span_kind": SpanKindKernel, "kernel_name": "matmul"},
			Events: []Event{
				{Time: 2500, Name: "sass_hot", Attrs: map[string]any{"stall_wait_pct": 12.5}},
			},
		},
	}

	stats, err := InspectExport(spans)
	if err != nil {
		t.Fatalf("InspectExport: %v", err)
	}
	if stats.Spans != 2 || stats.Events != 1 || stats.ByKind[SpanKindKernel] != 1 {
		t.Fatalf("unexpected stats: %+v", stats)
	}

	si := stubSysInfo{gpu: "NVIDIA GB10"}
	js, err := MarshalTracesJSON(spans, &EncodeOptions{
		ServiceName: "test-svc",
		SystemInfo:  &si,
	})
	if err != nil {
		t.Fatalf("MarshalTracesJSON: %v", err)
	}
	if !bytes.Contains(js, []byte("NVIDIA GB10")) {
		t.Fatalf("expected SystemInfo gpu_name in OTLP JSON:\n%s", js)
	}

	// Typed nil ResourceAttributer must not panic.
	var nilSI *stubSysInfo
	if _, err := MarshalTraces(spans, &EncodeOptions{SystemInfo: nilSI}); err != nil {
		t.Fatalf("MarshalTraces with typed-nil SystemInfo: %v", err)
	}

	got, err := ReadTracesJSON(bytes.NewReader(js))
	if err != nil {
		t.Fatalf("ReadTracesJSON: %v", err)
	}
	if len(got) != 2 || got[1].ParentID != sid {
		t.Fatalf("ReadTracesJSON got %+v", got)
	}

	var jsonl bytes.Buffer
	if err := WriteSpansJSONL(&jsonl, spans); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	gotJSONL, err := ReadSpansJSONL(&jsonl)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	if len(gotJSONL) != 2 {
		t.Fatalf("ReadSpansJSONL count = %d, want 2", len(gotJSONL))
	}

	tp := FormatTraceparent(tid, sid, true)
	pTid, pSid, sampled, err := ParseTraceparent(tp)
	if err != nil || pTid != tid || pSid != sid || !sampled {
		t.Fatalf("ParseTraceparent(%q) = (%q, %q, %v, %v)", tp, pTid, pSid, sampled, err)
	}
	if v, err := TraceStateValue("vendor=ok,other=1", "vendor"); err != nil || v != "ok" {
		t.Fatalf("TraceStateValue = (%q, %v)", v, err)
	}
	if _, err := ReadTracesJSON(strings.NewReader("")); err != ErrEmptyOTLPBatch {
		t.Fatalf("ReadTracesJSON empty err = %v, want ErrEmptyOTLPBatch", err)
	}
}
