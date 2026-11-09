package main

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

func TestSummarizeGraphReplayAttributionControls(t *testing.T) {
	t.Run("off reports zero counts and off completeness", func(t *testing.T) {
		got := summarizeGraphReplayAttribution(nil, nil, nil)
		if got.Mode != "off" || got.AttributionSource != "none" || got.Completeness != "off" {
			t.Fatalf("got %+v, want mode=off source=none completeness=off", got)
		}
		if got.GraphLaunchesSeen != 0 || got.GraphLaunchesTimed != 0 || got.KernelNodesSeen != 0 || got.KernelNodesTimed != 0 {
			t.Fatalf("got non-zero counts when off: %+v", got)
		}
	})

	t.Run("node mode with zero launches never reports complete", func(t *testing.T) {
		capJSON := json.RawMessage(`{"graph_trace_mode":"node","graph_traces":false}`)
		got := summarizeGraphReplayAttribution(capJSON, []captureActivity{
			{Subtype: "kernel", Name: "eager_k", Valid: true, Start: 100, End: 200},
		}, nil)
		if got.Mode != "node" || got.AttributionSource != "none" {
			t.Fatalf("got mode=%q source=%q, want node/none", got.Mode, got.AttributionSource)
		}
		if got.GraphLaunchesSeen != 0 || got.GraphLaunchesTimed != 0 {
			t.Fatalf("got seen=%d timed=%d, want 0/0", got.GraphLaunchesSeen, got.GraphLaunchesTimed)
		}
		if got.Completeness == "complete" || got.Completeness != "unrecorded" {
			t.Fatalf("completeness=%q, want unrecorded (must never report complete when nothing was recorded)", got.Completeness)
		}
	})

	t.Run("launches seen in API without activity timing report unrecorded", func(t *testing.T) {
		capJSON := json.RawMessage(`{"graph_trace_mode":"node","graph_traces":false}`)
		apis := []captureAPI{
			{Domain: "driver", CallbackID: 514, Correlation: 10, ProcessID: 1234, ReturnValue: 0},
			{Domain: "runtime", CallbackID: 311, Correlation: 10, ProcessID: 1234, ReturnValue: 0},
			{Domain: "driver", CallbackID: 514, Correlation: 11, ProcessID: 1234, ReturnValue: 0},
		}
		got := summarizeGraphReplayAttribution(capJSON, nil, apis)
		if got.GraphLaunchesSeen != 2 || got.GraphLaunchesTimed != 0 {
			t.Fatalf("got seen=%d timed=%d, want 2/0", got.GraphLaunchesSeen, got.GraphLaunchesTimed)
		}
		if got.Completeness != "unrecorded" {
			t.Fatalf("completeness=%q, want unrecorded", got.Completeness)
		}
	})

	t.Run("node mode attributes per-graph and per-node durations from kernel records", func(t *testing.T) {
		capJSON := json.RawMessage(`{"graph_trace_mode":"node","graph_traces":false}`)
		apis := []captureAPI{
			{Domain: "driver", CallbackID: 514, Correlation: 101, ProcessID: 1234},
			{Domain: "driver", CallbackID: 514, Correlation: 102, ProcessID: 1234},
		}
		activities := []captureActivity{
			{Subtype: "kernel", Name: "rmsnorm", Valid: true, Start: 1000, End: 1040, Correlation: 101, GraphID: 7, GraphNodeID: 1, ModuleID: 21, Process: 1234},
			{Subtype: "kernel", Name: "gemm", Valid: true, Start: 1050, End: 1150, Correlation: 101, GraphID: 7, GraphNodeID: 2, ModuleID: 22, Process: 1234},
			{Subtype: "kernel", Name: "rmsnorm", Valid: true, Start: 2000, End: 2050, Correlation: 102, GraphID: 7, GraphNodeID: 1, ModuleID: 21, Process: 1234},
			{Subtype: "kernel", Name: "gemm", Valid: true, Start: 2060, End: 2180, Correlation: 102, GraphID: 7, GraphNodeID: 2, ModuleID: 22, Process: 1234},
		}
		got := summarizeGraphReplayAttribution(capJSON, activities, apis)
		if got.Mode != "node" || got.AttributionSource != "kernel" || got.Completeness != "complete" {
			t.Fatalf("got %+v, want mode=node source=kernel completeness=complete", got)
		}
		if got.GraphLaunchesSeen != 2 || got.GraphLaunchesTimed != 2 || got.KernelNodesSeen != 4 || got.KernelNodesTimed != 4 {
			t.Fatalf("coverage=%+v, want 2/2 launches and 4/4 nodes", got)
		}
		if len(got.Graphs) != 1 || got.Graphs[0].GraphID != 7 || got.Graphs[0].Source != "kernel" || got.Graphs[0].TotalDurationNanos != 150+180 {
			t.Fatalf("graphs=%+v, want graph 7 with total_duration_nanos=330", got.Graphs)
		}
		if len(got.Nodes) != 2 {
			t.Fatalf("len(nodes)=%d, want 2", len(got.Nodes))
		}
		if got.Nodes[0].GraphNodeID != 1 || got.Nodes[0].ModuleID != 21 || got.Nodes[0].TotalDurationNanos != 90 || got.Nodes[0].ExecutionsTimed != 2 {
			t.Fatalf("node 1 = %+v, want module 21 total 90ns across 2 executions", got.Nodes[0])
		}
		if got.Nodes[1].GraphNodeID != 2 || got.Nodes[1].ModuleID != 22 || got.Nodes[1].TotalDurationNanos != 220 || got.Nodes[1].ExecutionsTimed != 2 {
			t.Fatalf("node 2 = %+v, want module 22 total 220ns across 2 executions", got.Nodes[1])
		}
	})

	t.Run("graph mode attributes per-graph durations from graph_trace envelopes", func(t *testing.T) {
		capJSON := json.RawMessage(`{"graph_trace_mode":"graph","graph_traces":true}`)
		activities := []captureActivity{
			{Subtype: "graph_trace", Valid: true, Start: 5000, End: 5300, Correlation: 201, GraphID: 9, Device: 0, Process: 1234},
			{Subtype: "graph_trace", Valid: true, Start: 6000, End: 6350, Correlation: 202, GraphID: 9, Device: 0, Process: 1234},
		}
		got := summarizeGraphReplayAttribution(capJSON, activities, nil)
		if got.Mode != "graph" || got.AttributionSource != "graph_trace" || got.Completeness != "complete" {
			t.Fatalf("got %+v, want mode=graph source=graph_trace completeness=complete", got)
		}
		if got.GraphLaunchesSeen != 2 || got.GraphLaunchesTimed != 2 {
			t.Fatalf("launches=%d/%d, want 2/2", got.GraphLaunchesTimed, got.GraphLaunchesSeen)
		}
		if len(got.Graphs) != 1 || got.Graphs[0].GraphID != 9 || got.Graphs[0].Source != "graph_trace" || got.Graphs[0].TotalDurationNanos != 650 {
			t.Fatalf("graphs=%+v, want graph 9 total_duration_nanos=650", got.Graphs)
		}
	})

	t.Run("zero timestamp records downgrade completeness to partial", func(t *testing.T) {
		capJSON := json.RawMessage(`{"graph_trace_mode":"node","graph_traces":false}`)
		activities := []captureActivity{
			{Subtype: "kernel", Name: "node_ok", Valid: true, Start: 1000, End: 1080, Correlation: 301, GraphID: 5, GraphNodeID: 1, Process: 1234},
			{Subtype: "kernel", Name: "node_zero", Valid: false, Start: 0, End: 0, Correlation: 302, GraphID: 5, GraphNodeID: 1, Process: 1234},
		}
		got := summarizeGraphReplayAttribution(capJSON, activities, nil)
		if got.GraphLaunchesSeen != 2 || got.GraphLaunchesTimed != 1 {
			t.Fatalf("launches=%d/%d, want 1/2", got.GraphLaunchesTimed, got.GraphLaunchesSeen)
		}
		if got.ZeroTimestampRecords != 1 || got.Completeness != "partial" {
			t.Fatalf("got zero_ts=%d completeness=%q, want 1 and partial", got.ZeroTimestampRecords, got.Completeness)
		}
	})
}

func TestObserveCaptureSessionGraphReplayAttributionInCompactStatus(t *testing.T) {
	dir := t.TempDir()
	const sessionHex = "00112233445566778899aabbccddeeff"
	raw, err := hex.DecodeString(sessionHex)
	if err != nil {
		t.Fatal(err)
	}
	var sid [16]byte
	copy(sid[:], raw)

	const pid = 4321
	const gen = 99
	handshake := captureHandshake{
		Protocol:       captureProtocolVersion,
		Session:        sessionHex,
		Process:        pid,
		Generation:     gen,
		TransportReady: true,
	}
	hBytes, err := json.Marshal(handshake)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "handshake.json"), hBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	journalPath := filepath.Join(dir, "capture.journal")
	appendRecords(t, journalPath, sid, pid, gen, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","graph_trace_mode":"node","graph_traces":false}`)},
		{Kind: wire.KindAPI, Payload: []byte(`{"kind":"api","domain":"driver","callback_id":514,"start":90,"end":95,"process_id":4321,"thread_id":1,"correlation":55,"return_value":0}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"graph_k1","valid":true,"start":100,"end":180,"device":0,"context":1,"stream":7,"correlation":55,"graph_id":3,"graph_node_id":10,"module_id":21}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"graph_k2","valid":true,"start":190,"end":290,"device":0,"context":1,"stream":7,"correlation":55,"graph_id":3,"graph_node_id":11,"module_id":22}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":2}`)},
	})

	res := observeCaptureSession(captureResult{
		Protocol:  captureProtocolVersion,
		Session:   sessionHex,
		TargetPID: pid,
	}, dir, sessionHex, observeOptions{injectionRequested: true})
	status := compactCaptureStatus(res)
	if status.GraphReplayAttribution == nil {
		t.Fatal("compactCaptureStatus dropped GraphReplayAttribution")
	}
	ga := status.GraphReplayAttribution
	if ga.Mode != "node" || ga.AttributionSource != "kernel" || ga.Completeness != "complete" {
		t.Fatalf("GraphReplayAttribution = %+v, want mode=node source=kernel completeness=complete", ga)
	}
	if ga.GraphLaunchesSeen != 1 || ga.GraphLaunchesTimed != 1 || ga.KernelNodesSeen != 2 || ga.KernelNodesTimed != 2 {
		t.Fatalf("coverage = %+v, want 1/1 launches and 2/2 nodes", ga)
	}
	if len(ga.Nodes) != 2 || ga.Nodes[0].ModuleID != 21 || ga.Nodes[1].ModuleID != 22 {
		t.Fatalf("nodes = %+v, want 2 nodes with module IDs 21 and 22", ga.Nodes)
	}
}
