package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestCaptureFlagsMemoryTimeline(t *testing.T) {
	opts, err := parseCaptureArgs([]string{"--memory-timeline", "--", "true"})
	if err != nil {
		t.Fatalf("parseCaptureArgs: %v", err)
	}
	if !opts.MemoryTimeline {
		t.Fatal("expected MemoryTimeline=true")
	}
	pins := captureSwitchPins(opts)
	if got := pins["CUDAPROF_MEMORY_TIMELINE"]; got != "1" {
		t.Fatalf("CUDAPROF_MEMORY_TIMELINE = %q, want 1", got)
	}

	optsOff, err := parseCaptureArgs([]string{"--", "true"})
	if err != nil {
		t.Fatalf("parseCaptureArgs default: %v", err)
	}
	if optsOff.MemoryTimeline {
		t.Fatal("expected MemoryTimeline=false by default")
	}
	if got := captureSwitchPins(optsOff)["CUDAPROF_MEMORY_TIMELINE"]; got != "0" {
		t.Fatalf("default CUDAPROF_MEMORY_TIMELINE = %q, want 0", got)
	}
}

func TestShareReportMemoryTimelineSection(t *testing.T) {
	const giB = uint64(1 << 30)
	var buf bytes.Buffer
	id := wire.Identity{Session: [16]byte{7}, Process: 1, Generation: 1}
	records := []struct {
		kind uint16
		body map[string]any
	}{
		{
			kind: wire.KindActivity,
			body: map[string]any{
				"kind": "activity", "subtype": "kernel", "name": "prefill_attn",
				"start": 1000, "end": 5000, "device": 0, "stream": 1, "valid": true,
			},
		},
		{
			kind: wire.KindAPI,
			body: map[string]any{
				"kind": "memory_timeline", "op": "alloc", "api": "cuMemAlloc_v2", "alloc_kind": "sync",
				"start": 100, "end": 100, "bytes": 12 * giB, "address": 0x1000,
				"nvtx_range": "load_weights", "result": 0, "result_known": true,
			},
		},
		{
			kind: wire.KindAPI,
			body: map[string]any{
				"kind": "memory_timeline", "op": "alloc", "api": "cuMemAllocFromPoolAsync", "alloc_kind": "pool",
				"start": 200, "end": 200, "bytes": 4 * giB, "address": 0x2000, "pool": 0x10, "stream_handle": 1,
				"graph_capture": true, "graph_id": 1, "nvtx_range": "prefill_b=1024", "result": 0, "result_known": true,
			},
		},
		{
			kind: wire.KindAPI,
			body: map[string]any{
				"kind": "memory_timeline", "op": "alloc", "api": "cuMemAllocFromPoolAsync", "alloc_kind": "pool",
				"start": 300, "end": 300, "bytes": 2 * giB, "address": 0x3000, "pool": 0x10, "stream_handle": 1,
				"graph_capture": true, "graph_id": 2, "nvtx_range": "prefill_b=512", "result": 0, "result_known": true,
			},
		},
		{
			kind: wire.KindFinalized,
			body: map[string]any{"kind": "finalized"},
		},
	}
	for i, r := range records {
		payload, err := json.Marshal(r.body)
		if err != nil {
			t.Fatal(err)
		}
		if err := wire.Write(&buf, wire.Record{
			Kind:      r.kind,
			Identity:  id,
			Sequence:  uint64(i + 1),
			Timestamp: uint64((i + 1) * 100),
			Payload:   payload,
		}, wire.Limits{}); err != nil {
			t.Fatal(err)
		}
	}

	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"capture.journal": buf.Bytes(),
		},
	}
	rep, err := buildShareReport(shareReportInput{
		Ranks: []shareRankInput{{Name: "rank0", Capture: cap}},
	})
	if err != nil {
		t.Fatalf("buildShareReport: %v", err)
	}
	var html bytes.Buffer
	if err := writeShareReportHTML(&html, rep); err != nil {
		t.Fatalf("writeShareReportHTML: %v", err)
	}
	out := html.String()
	for _, want := range []string{
		"GPU memory timeline",
		"GiB freed by dropping N prefill graph buckets",
		"prefill_b=1024",
		"prefill_b=512",
		"weights",
		"graph_pools",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("share report HTML missing %q", want)
		}
	}
}
