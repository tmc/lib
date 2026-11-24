package advise

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const giB = uint64(1 << 30)

func TestAnalyzeMemoryTimelineCategoriesAndPrefillSavings(t *testing.T) {
	events := []timeline.MemoryEvent{
		// 1. Weights: 16 GiB persistent allocation under weight-load NVTX range.
		{Time: 100, Op: "alloc", API: "cuMemAlloc_v2", AllocKind: "sync", Bytes: 16 * giB, Address: 0x1000, NVTXRange: "load_weights", ResultKnown: true},

		// 2. KV Cache: 24 GiB VMM physical + mapped + 2 GiB unmapped VA reservation overhead.
		{Time: 200, Op: "reserve", API: "cuMemAddressReserve", AllocKind: "vmm", Bytes: 26 * giB, Address: 0x2000, NVTXRange: "kv_cache_init", ResultKnown: true},
		{Time: 210, Op: "alloc", API: "cuMemCreate", AllocKind: "vmm", Bytes: 24 * giB, Handle: 0xA1, NVTXRange: "kv_cache_init", ResultKnown: true},
		{Time: 220, Op: "map", API: "cuMemMap", AllocKind: "vmm", Bytes: 24 * giB, Address: 0x2000, Handle: 0xA1, NVTXRange: "kv_cache_init", ResultKnown: true},

		// 3. CUDA Graph private pools: 3 prefill buckets + 1 decode bucket.
		{Time: 300, Op: "pool_create", API: "cuMemPoolCreate", AllocKind: "pool", Pool: 0x101, ResultKnown: true},
		{Time: 310, Op: "alloc", API: "cuMemAllocFromPoolAsync", AllocKind: "pool", Bytes: 2 * giB, Address: 0x3100, Pool: 0x101, Stream: 1, GraphCapture: true, GraphID: 101, NVTXRange: "prefill_b=512", ResultKnown: true},
		{Time: 320, Op: "alloc", API: "cuMemAllocFromPoolAsync", AllocKind: "pool", Bytes: 5 * giB, Address: 0x3200, Pool: 0x101, Stream: 1, GraphCapture: true, GraphID: 102, NVTXRange: "prefill_b=1024", ResultKnown: true},
		{Time: 330, Op: "alloc", API: "cuMemAllocFromPoolAsync", AllocKind: "pool", Bytes: 3 * giB, Address: 0x3300, Pool: 0x101, Stream: 1, GraphCapture: true, GraphID: 103, NVTXRange: "prefill_b=2048", ResultKnown: true},
		{Time: 340, Op: "alloc", API: "cuMemAllocFromPoolAsync", AllocKind: "pool", Bytes: 1 * giB, Address: 0x3400, Pool: 0x101, Stream: 1, GraphCapture: true, GraphID: 104, NVTXRange: "decode_b=8", ResultKnown: true},

		// 4. Scratch pool: allocate 4 GiB transient, then free 3 GiB without trimming -> 3 GiB pool fragmentation.
		{Time: 400, Op: "pool_create", API: "cudaMemPoolCreate", AllocKind: "pool", Pool: 0x102, ResultKnown: true},
		{Time: 410, Op: "alloc", API: "cudaMallocFromPoolAsync", AllocKind: "pool", Bytes: 3 * giB, Address: 0x4100, Pool: 0x102, Stream: 2, NVTXRange: "forward_scratch", ResultKnown: true},
		{Time: 420, Op: "alloc", API: "cudaMallocFromPoolAsync", AllocKind: "pool", Bytes: 1 * giB, Address: 0x4200, Pool: 0x102, Stream: 2, NVTXRange: "forward_scratch", ResultKnown: true},
		{Time: 430, Op: "free", API: "cudaFreeAsync", AllocKind: "async", Address: 0x4100, Pool: 0x102, Stream: 2, NVTXRange: "forward_scratch", ResultKnown: true},
	}

	s := AnalyzeMemoryTimeline(events, nil)
	if s == nil {
		t.Fatal("AnalyzeMemoryTimeline returned nil")
	}

	// Verify all 5 categories exist with expected peaks.
	byCat := make(map[MemoryCategory]MemoryCategorySummary)
	for _, c := range s.Categories {
		byCat[c.Category] = c
	}
	wantPeaks := map[MemoryCategory]uint64{
		MemCategoryWeights:       16 * giB,
		MemCategoryKVCache:       24 * giB,
		MemCategoryGraphPools:    11 * giB, // 2 + 5 + 3 + 1
		MemCategoryScratch:       4 * giB,
		MemCategoryFragmentation: 5 * giB, // 2 GiB VMM unmapped + 3 GiB untrimmed pool
	}
	for cat, wantBytes := range wantPeaks {
		got, ok := byCat[cat]
		if !ok {
			t.Errorf("missing category %q", cat)
			continue
		}
		if got.PeakBytes != wantBytes {
			t.Errorf("category %q: peak = %d GiB, want %d GiB", cat, got.PeakBytes/giB, wantBytes/giB)
		}
	}

	// Verify exact "GiB freed by dropping N prefill graph buckets" (largest-first: 5 GiB, 3 GiB, 2 GiB).
	if len(s.DropPrefillBuckets) != 3 {
		t.Fatalf("DropPrefillBuckets len = %d, want 3", len(s.DropPrefillBuckets))
	}
	wantDrops := []struct {
		n         int
		freedGiB  float64
		remainGiB float64
		names     []string
	}{
		{1, 5.0, 6.0, []string{"prefill_b=1024"}},
		{2, 8.0, 3.0, []string{"prefill_b=1024", "prefill_b=2048"}},
		{3, 10.0, 1.0, []string{"prefill_b=1024", "prefill_b=2048", "prefill_b=512"}},
	}
	for i, w := range wantDrops {
		got := s.DropPrefillBuckets[i]
		if got.DropCount != w.n {
			t.Errorf("drop[%d].DropCount = %d, want %d", i, got.DropCount, w.n)
		}
		if math.Abs(got.FreedGiB-w.freedGiB) > 1e-6 {
			t.Errorf("drop[%d].FreedGiB = %.3f, want %.3f", i, got.FreedGiB, w.freedGiB)
		}
		if math.Abs(got.RemainingGraphGiB-w.remainGiB) > 1e-6 {
			t.Errorf("drop[%d].RemainingGraphGiB = %.3f, want %.3f", i, got.RemainingGraphGiB, w.remainGiB)
		}
		if strings.Join(got.DroppedBuckets, ",") != strings.Join(w.names, ",") {
			t.Errorf("drop[%d].DroppedBuckets = %v, want %v", i, got.DroppedBuckets, w.names)
		}
		via := s.PrefillGraphSavings(w.n)
		if via.FreedBytes != got.FreedBytes {
			t.Errorf("PrefillGraphSavings(%d) = %d, want %d", w.n, via.FreedBytes, got.FreedBytes)
		}
	}

	md := s.FormatMarkdown()
	if !strings.Contains(md, "GiB freed by dropping N prefill graph buckets") {
		t.Errorf("FormatMarkdown missing prefill bucket savings heading:\n%s", md)
	}
	if !strings.Contains(md, "prefill_b=1024") {
		t.Errorf("FormatMarkdown missing prefill bucket name:\n%s", md)
	}
}

func TestMemoryTimelinePoolTrimReducesFragmentation(t *testing.T) {
	events := []timeline.MemoryEvent{
		{Time: 10, Op: "pool_create", API: "cuMemPoolCreate", AllocKind: "pool", Pool: 0x99, ResultKnown: true},
		{Time: 20, Op: "alloc", API: "cuMemAllocFromPoolAsync", AllocKind: "pool", Bytes: 4 * giB, Address: 0x5000, Pool: 0x99, Stream: 1, NVTXRange: "scratch", ResultKnown: true},
		{Time: 30, Op: "free", API: "cuMemFreeAsync", AllocKind: "async", Address: 0x5000, Pool: 0x99, Stream: 1, NVTXRange: "scratch", ResultKnown: true},
		{Time: 40, Op: "pool_trim", API: "cuMemPoolTrimTo", AllocKind: "pool", Bytes: 1 * giB, Pool: 0x99, ResultKnown: true},
	}
	s := AnalyzeMemoryTimeline(events, nil)
	if s.PeakFragmentBytes != 4*giB {
		t.Errorf("PeakFragmentBytes = %d GiB, want 4 GiB", s.PeakFragmentBytes/giB)
	}
	if s.FinalFragmentBytes != 1*giB {
		t.Errorf("FinalFragmentBytes = %d GiB, want 1 GiB after trim", s.FinalFragmentBytes/giB)
	}
}

func TestAuditMemoryTimelineEmitsFindingAndReportField(t *testing.T) {
	var buf bytes.Buffer
	id := wire.Identity{Session: [16]byte{1}, Process: 1, Generation: 1}
	recs := []struct {
		kind uint16
		body map[string]any
	}{
		{
			kind: wire.KindActivity,
			body: map[string]any{"kind": "activity", "subtype": "kernel", "name": "prefill_attn", "start": 1000, "end": 2000, "device": 0, "stream": 1, "valid": true},
		},
		{
			kind: wire.KindAPI,
			body: map[string]any{"kind": "memory_timeline", "op": "alloc", "api": "cuMemAlloc_v2", "alloc_kind": "sync", "start": 100, "end": 100, "bytes": 8 * giB, "address": 0x1000, "nvtx_range": "load_weights", "result": 0, "result_known": true},
		},
		{
			kind: wire.KindAPI,
			body: map[string]any{"kind": "memory_timeline", "op": "alloc", "api": "cuMemAllocFromPoolAsync", "alloc_kind": "pool", "start": 200, "end": 200, "bytes": 4 * giB, "address": 0x2000, "pool": 0x10, "stream_handle": 1, "graph_capture": true, "graph_id": 7, "nvtx_range": "prefill_b=1024", "result": 0, "result_known": true},
		},
	}
	for i, r := range recs {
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
	if err := wire.Write(&buf, wire.Record{
		Kind:      wire.KindFinalized,
		Identity:  id,
		Sequence:  uint64(len(recs) + 1),
		Timestamp: uint64((len(recs) + 1) * 100),
		Payload:   []byte(`{"kind":"finalized"}`),
	}, wire.Limits{}); err != nil {
		t.Fatal(err)
	}

	cap := &obsprofcore.Capture{
		Files: map[string][]byte{
			"capture.journal": buf.Bytes(),
		},
	}
	js, err := timeline.Journals(cap)
	if err != nil {
		t.Fatalf("timeline.Journals: %v", err)
	}
	dec, err := timeline.Decode(js, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil {
		t.Fatalf("timeline.Decode: %v", err)
	}
	if len(dec.MemoryTimeline) != 2 {
		t.Fatalf("decoded MemoryTimeline = %d, want 2", len(dec.MemoryTimeline))
	}
	rep, err := Analyze(cap)
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if rep.MemoryTimeline == nil {
		t.Fatal("expected Report.MemoryTimeline to be populated")
	}
	foundRule := false
	for _, item := range rep.Items {
		if item.Rule == "gpu-memory-breakdown" {
			foundRule = true
			if !strings.Contains(item.Finding, "GiB") {
				t.Errorf("gpu-memory-breakdown finding missing GiB: %q", item.Finding)
			}
		}
	}
	if !foundRule {
		t.Errorf("missing gpu-memory-breakdown finding in %+v", rep.Items)
	}
	md := rep.Markdown()
	if !strings.Contains(md, "GPU Memory Timeline") || !strings.Contains(md, "GiB freed by dropping N prefill graph buckets") {
		t.Errorf("Markdown missing memory timeline section:\n%s", md)
	}
}
