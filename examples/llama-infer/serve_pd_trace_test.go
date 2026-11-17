//go:build !tpu

package main

import (
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestServePDStatsSpans(t *testing.T) {
	var s servePDStats
	base := time.Unix(100, 0)
	s.addTransfer(servePDTransfer{RequestID: "a", Src: 0, Dst: 1, Positions: 300, Bytes: 300 << 15, Start: base, End: base.Add(2 * time.Millisecond)})
	s.addTransfer(servePDTransfer{RequestID: "b", Src: 0, Dst: 1, Positions: 10, Bytes: 10 << 15, Start: base, End: base.Add(time.Millisecond)})
	s.addChange(servePDRoleChange{From: servePDMixed, To: servePDPrefill, Start: base, End: base.Add(time.Second), Drained: 3})
	trace := cudaprof.DeterministicTraceID("test")
	spans, err := s.spans(trace)
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != 3 {
		t.Fatalf("%d spans, want 2 transfers and 1 role change", len(spans))
	}
	if spans[0].SpanID == spans[1].SpanID {
		t.Fatal("two hand-offs at the same instant share a span id")
	}
	for i, want := range []struct {
		id    string
		bytes uint64
		dur   uint64
	}{{"a", 300 << 15, 2e6}, {"b", 10 << 15, 1e6}} {
		sp := spans[i]
		if sp.Name != "transfer/put" || sp.Attrs["request.id"] != want.id || sp.Attrs["bytes"] != want.bytes || sp.End-sp.Start != want.dur ||
			sp.Attrs["transfer.source_device"] != 0 || sp.Attrs["transfer.destination_device"] != 1 || sp.Attrs["transfer.backend"] != "peer" {
			t.Errorf("transfer span %d: %s %v [%d, %d]", i, sp.Name, sp.Attrs, sp.Start, sp.End)
		}
	}
	rc := spans[2]
	if rc.Name != "pd/role" || rc.Attrs["span_kind"] != "pd_role" || rc.Attrs["pd.from"] != "mixed" || rc.Attrs["pd.to"] != "prefill" || rc.Attrs["pd.drained"] != 3 || rc.End-rc.Start != 1e9 {
		t.Errorf("role span: %s %v [%d, %d]", rc.Name, rc.Attrs, rc.Start, rc.End)
	}
	s.addTransfer(servePDTransfer{RequestID: "c", Bytes: 1, Start: base, End: base})
	if _, err := s.spans(trace); err == nil {
		t.Error("a zero-length hand-off made a span; transfer spans need increasing timestamps")
	}
}

// TestServePDSpansRegistered checks that the hand-off and role-change
// spans use only the registered cudaotlp vocabulary.
func TestServePDSpansRegistered(t *testing.T) {
	var s servePDStats
	base := time.Unix(100, 0)
	s.addTransfer(servePDTransfer{RequestID: "a", Src: 0, Dst: 1, Bytes: 1 << 15, Start: base, End: base.Add(time.Millisecond)})
	s.addChange(servePDRoleChange{From: servePDPrefill, To: servePDMixed, Start: base, End: base.Add(time.Second), Drained: 1})
	spans, err := s.spans(cudaprof.DeterministicTraceID("test"))
	if err != nil {
		t.Fatal(err)
	}
	stats, err := cudaprof.InspectExport(spans)
	if err != nil {
		t.Fatal(err)
	}
	if stats.ByKind["transfer"] != 1 || stats.ByKind["pd_role"] != 1 {
		t.Fatalf("kinds %v, want one transfer and one pd_role", stats.ByKind)
	}
}
