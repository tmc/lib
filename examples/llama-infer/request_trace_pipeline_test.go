//go:build !tpu

package main

import (
	"bytes"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// This exercises the actual serving span builder with a synthetic trace; it
// does not claim that the ranges were captured from a device.
func TestRequestTraceServingSpanPipeline(t *testing.T) {
	step := &serveStep{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}
	sh := serveShape{rows: 1, outputs: 1, singles: 1}
	tr := &iket.Trace{LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}}}
	var ranges []iket.Range
	for i, op := range step.expectedStepOps(sh) {
		if op.isGEMM {
			continue
		}
		idx := len(tr.StringTable)
		tr.StringTable = append(tr.StringTable, op.coarseStage)
		start := uint64(1000 + i*1000)
		ranges = append(ranges, iket.Range{RangeID: i, RangeNameIdx: idx, WarpLocIdxs: []int{0}, StartTs: start, EndTs: start + 100, RangeType: iket.RangePushPop})
	}
	tr.Launches = []iket.Launch{{KernelName: "llama_serve_step", Ranges: ranges}}
	tid, parent := cudaotlp.DeterministicTraceID("request"), cudaotlp.DeterministicSpanID("request")
	spans, _, err := step.stepHierarchyToOTLP(sh, tr, &ServeStepOTLPOptions{TraceID: tid, SessionSpanID: parent, BatchRows: 1, Phase: "decode"})
	if err != nil {
		t.Fatal(err)
	}
	rows := []traceRowBinding{{Row: 0, Slot: 2, Pos: 7, RequestID: "request", TraceID: tid, SpanID: parent}}
	tagWarpRows(spans, 1, []int{0}, stepTraceMember{trace: &requestTrace{RequestID: "request"}, firstRow: 0, rows: 1})
	for i := range spans {
		if spans[i].Attrs["span_kind"] == "step" {
			spans[i].Links = requestRowLinks(rows)
		}
	}
	filtered, err := filterRequestTrace(spans, IKETTraceOptions{Level: "exemplar"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err = cudaotlp.InspectExport(filtered); err != nil {
		t.Fatal(err)
	}
	attributed := 0
	linked := 0
	for _, s := range filtered {
		if s.Attrs["request.id"] == "request" {
			attributed++
		}
		linked += len(s.Links)
	}
	if attributed == 0 || linked != 1 {
		t.Fatalf("attributed=%d links=%d", attributed, linked)
	}
}

func TestRequestTracePinnedSettings(t *testing.T) {
	step := &serveStep{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}
	pinned := *defaultServeSettingsSnapshot()
	pinned.Generation = 17
	live := pinned
	live.Generation = 99
	live.Tracing.BaselineSampleOneInN = 1000000
	step.runtimeSnapshot = &live
	opts := IKETTraceOptions{Level: IKETLevelFull}
	export := &ServeStepOTLPOptions{requestOwned: true, requestSnapshot: &pinned, TraceOpts: &opts, StepIndex: 3}
	tr := &iket.Trace{LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}}}
	for i, op := range step.expectedStepOps(serveShape{rows: 1, outputs: 1, singles: 1}) {
		if op.isGEMM {
			continue
		}
		idx := len(tr.StringTable)
		tr.StringTable = append(tr.StringTable, op.coarseStage)
		if len(tr.Launches) == 0 {
			tr.Launches = []iket.Launch{{KernelName: "llama_serve_step"}}
		}
		tr.Launches[0].Ranges = append(tr.Launches[0].Ranges, iket.Range{RangeID: i, RangeNameIdx: idx, WarpLocIdxs: []int{0}, StartTs: uint64(1000 + i*1000), EndTs: uint64(1100 + i*1000), RangeType: iket.RangePushPop})
	}
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 1000; i++ {
			step.runtimeSnapshot = &live
			step.traceSelectionValid = false
			step.traceSampleRate = i
		}
	}()
	defer wg.Wait()
	for i := 0; i < 20; i++ {
		spans, _, err := step.stepHierarchyToOTLP(serveShape{rows: 1, outputs: 1, singles: 1}, tr, export)
		if err != nil {
			t.Fatal(err)
		}
		if len(spans) == 0 {
			t.Fatal("explicit request was globally sampled")
		}
		for _, span := range spans {
			if span.Attrs["settings.generation"] != pinned.Generation || span.Attrs["SampleRate"] != 1 {
				t.Fatalf("unpinned metadata: %v", span.Attrs)
			}
		}
	}
}

// TestRequestTraceStepExportShared exports one traced decode step of 16
// requests, as the export goroutine does. It must build the step's span
// hierarchy once, not once per request, and give each request a complete
// copy in its own trace: its trace ID, span IDs no other trace uses, its
// request span as the step span's parent, its row on the step span, and
// request.id on the warp spans of its row only. IKET records CTAs 0-3, so
// only the first four requests have warp spans of their own.
func TestRequestTraceStepExportShared(t *testing.T) {
	const c = 16
	step := &serveStep{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}
	sh := serveShape{rows: c, outputs: c, singles: c}
	tr := &iket.Trace{}
	for cta := range 4 {
		tr.LocationTable = append(tr.LocationTable, iket.Location{SMID: cta, CTAID: [3]int{cta, 0, 0}})
	}
	var ranges []iket.Range
	for i, op := range step.expectedStepOps(sh) {
		if op.isGEMM {
			continue
		}
		idx := len(tr.StringTable)
		tr.StringTable = append(tr.StringTable, op.coarseStage)
		start := uint64(1000 + i*1000)
		for loc := range tr.LocationTable {
			ranges = append(ranges, iket.Range{RangeID: len(ranges), RangeNameIdx: idx, RangeScope: iket.ScopeIntraWarp, WarpLocIdxs: []int{loc}, StartTs: start, EndTs: start + 100, RangeType: iket.RangePushPop})
		}
	}
	tr.Launches = []iket.Launch{{KernelName: "llama_serve_step", GridDimX: 4, GridDimY: 2, GridDimZ: 1, BlockDimX: 1024, BlockDimY: 1, BlockDimZ: 1, Ranges: ranges}}

	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxConcurrent: c, Dir: t.TempDir()}, true)
	traces := make([]*requestTrace, c)
	for i := range traces {
		traces[i], _ = tracer.admit(traceHeaders(traceHeader, "iket"), fmt.Sprintf("req-%d", i), true)
		if traces[i] == nil {
			t.Fatalf("request %d was not traced", i)
		}
	}
	plan := newServeStepTrace(c, traces)
	for i := range c {
		plan.outputs = append(plan.outputs, i)
	}
	slot, members := planTracedStep(9, plan.members, newTraceRing(1), time.Now())
	if slot < 0 {
		t.Fatal("step was not traced")
	}
	rt := &serveRequestTrace{step: step, cfg: defaultServeIKETDeepConfig()}
	job := &serveTraceJob{id: 9, slot: slot, sh: sh, plan: plan, members: members, hostStartNs: 1_000_000_000}
	rt.finishJob(&decodedTraceJob{job: job, tr: tr, decodeNs: 5})
	if n := rt.stepExports.Load(); n != 1 {
		t.Errorf("finishJob built %d span hierarchies for %d requests, want 1", n, c)
	}

	owner := map[string]string{} // span ID -> trace ID
	for i, rtr := range traces {
		rtr.finish()
		waitDone(t, rtr)
		if rtr.err != nil {
			t.Fatal(rtr.err)
		}
		data, err := os.ReadFile(rtr.path)
		if err != nil {
			t.Fatal(err)
		}
		spans, err := cudaotlp.ReadSpansJSONL(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		inspectTrace(t, spans)
		steps, tagged := 0, 0
		for _, s := range spans {
			if s.TraceID != rtr.TraceID {
				t.Fatalf("trace %d holds span %s of trace %s", i, s.Name, s.TraceID)
			}
			if prev, ok := owner[s.SpanID]; ok {
				t.Fatalf("trace %d span %s reuses span ID %s of trace %s", i, s.Name, s.SpanID, prev)
			}
			owner[s.SpanID] = rtr.TraceID
			switch fmt.Sprint(s.Attrs["span_kind"]) {
			case cudaotlp.SpanKindStep:
				steps++
				if s.ParentID != rtr.SpanID {
					t.Errorf("trace %d: step span parent %s, want request span %s", i, s.ParentID, rtr.SpanID)
				}
				for k, want := range map[string]string{"batch.row": fmt.Sprint(i), "request.id": rtr.RequestID, "request.rows": "1", "request.phase": "decode", "serve.traced_requests": fmt.Sprint(c)} {
					if got := fmt.Sprint(s.Attrs[k]); got != want {
						t.Errorf("trace %d: step span %s = %s, want %s", i, k, got, want)
					}
				}
			case cudaotlp.SpanKindIKETStage:
				id, ok := s.Attrs["request.id"]
				if !ok {
					continue
				}
				if id != rtr.RequestID || fmt.Sprint(s.Attrs["batch.row"]) != fmt.Sprint(i) {
					t.Errorf("trace %d: warp span on row %v has request.id %v", i, s.Attrs["batch.row"], id)
				}
				tagged++
			}
		}
		if steps != 1 {
			t.Errorf("trace %d has %d step spans, want 1", i, steps)
		}
		if (tagged > 0) != (i < 4) {
			t.Errorf("trace %d has %d warp spans with its request.id", i, tagged)
		}
	}
}
