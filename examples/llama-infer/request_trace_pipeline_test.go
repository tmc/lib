//go:build !tpu

package main

import (
	"bytes"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// This exercises the actual serving span builder with a synthetic trace; it
// does not claim that the ranges were captured from a device.
func TestRequestTraceServingSpanPipeline(t *testing.T) {
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}}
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
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}}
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

// syntheticDecodeStep returns a serving step of one layer, the shape of a
// decode step of the given rows, and a decoded IKET trace of it in which
// every non-GEMM stage ran in CTAs 0-3, one warp each.
func syntheticDecodeStep(rows int) (*serveStep, serveShape, *iket.Trace) {
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}}
	sh := serveShape{rows: rows, outputs: rows, singles: rows}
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
	return step, sh, tr
}

// TestRequestTraceStepExportShared exports one traced decode step of 16
// requests, as the export goroutine does. It must build the step's span
// hierarchy once, not once per request, and give each request a complete
// copy in its own trace: its trace ID, span IDs no other trace uses, its
// request span as the step span's parent, its row on the step span, and
// request.id on the warp spans of its row only, and capture_id naming a
// span of its own trace. IKET records CTAs 0-3, so only the first four
// requests have warp spans of their own. The last request asks for the
// same level with a layer range that holds no layer, so the step must be
// built twice, once per set of options, and the last request's copy hold
// only its step span.
func TestRequestTraceStepExportShared(t *testing.T) {
	const c = 16
	step, sh, tr := syntheticDecodeStep(c)

	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxConcurrent: c, Dir: t.TempDir()}, true)
	traces := make([]*requestTrace, c)
	for i := range traces {
		h := "iket"
		if i == c-1 {
			h = "iket;layers=5-5"
		}
		traces[i], _ = tracer.admit(traceHeaders(traceHeader, h), fmt.Sprintf("req-%d", i), true)
		if traces[i] == nil {
			t.Fatalf("request %d was not traced", i)
		}
	}
	if a, b := traces[0].opts, traces[c-1].opts; a.Level != b.Level || a == b {
		t.Fatalf("test setup: options %+v and %+v must differ beyond Level", a, b)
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
	if n := rt.stepExports.Load(); n != 2 {
		t.Errorf("finishJob built %d span hierarchies for %d requests with 2 sets of options, want 2", n, c)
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
		own := map[string]bool{}
		for _, s := range spans {
			own[s.SpanID] = true
		}
		steps, tagged, layers := 0, 0, 0
		for _, s := range spans {
			if id, ok := s.Attrs["capture_id"].(string); ok && !own[id] {
				t.Fatalf("trace %d span %s has capture_id %s, which is not in its trace", i, s.Name, id)
			}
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
			case cudaotlp.SpanKindLayer:
				layers++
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
		if (layers == 0) != (i == c-1) {
			t.Errorf("trace %d (%s) has %d layer spans", i, rtr.opts.headerValue(), layers)
		}
	}
}

// TestRequestTraceExportQueueBound decodes ten times more traced steps of
// one request than the export queue holds, with nothing exporting them. The
// queue must never hold more than requestTraceExportQueue steps, refuse the
// rest without blocking, and count each refusal; once exported, the trace
// must be well-formed, hold the steps the queue kept and record the ones it
// refused.
func TestRequestTraceExportQueueBound(t *testing.T) {
	const steps = 10 * requestTraceExportQueue
	step, sh, tr := syntheticDecodeStep(1)
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir(), MaxStepsPerSecond: steps}, true)
	rtr, why := tracer.admit(traceHeaders(traceHeader, "iket"), "req", true)
	if rtr == nil {
		t.Fatal(why)
	}
	rt := newServeRequestTrace(step, defaultServeIKETDeepConfig(), 1)
	ring := rt.ring
	for id := range steps {
		plan := newServeStepTrace(1, []*requestTrace{rtr})
		plan.outputs = []int{0}
		slot, members := planTracedStep(int64(id), plan.members, ring, time.Now())
		if slot < 0 {
			t.Fatalf("step %d was not traced: %+v", id, tracer.metrics())
		}
		ring.release(slot)
		rt.enqueueDecoded(&decodedTraceJob{job: &serveTraceJob{id: int64(id), slot: slot, sh: sh, plan: plan, members: members, hostStartNs: 1_000_000_000}, tr: tr})
		if n := len(rt.queue.q); n > requestTraceExportQueue {
			t.Fatalf("after step %d the export queue holds %d steps, want at most %d", id, n, requestTraceExportQueue)
		}
	}
	const dropped = steps - requestTraceExportQueue
	if n := tracer.metrics().Suppressed[traceSuppressExportQueue]; n != dropped {
		t.Errorf("/debug/traces counts %d %s suppressions, want %d", n, traceSuppressExportQueue, dropped)
	}
	go rt.exportLoop()
	rt.queue.close()
	<-rt.done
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
	stepSpans := 0
	for _, s := range spans {
		if s.Attrs["span_kind"] == cudaotlp.SpanKindStep {
			if got := fmt.Sprint(s.Attrs["step.index"]); got != fmt.Sprint(stepSpans) {
				t.Errorf("step span %d has step.index %s; the queue must keep the oldest steps", stepSpans, got)
			}
			stepSpans++
		}
	}
	root := spans[0].Attrs
	for k, want := range map[string]int{
		"request.steps":                         steps,
		"request.traced_steps":                  requestTraceExportQueue,
		"request.suppressed_steps.export_queue": dropped,
	} {
		if got := fmt.Sprint(root[k]); got != fmt.Sprint(want) {
			t.Errorf("request span %s = %s, want %d", k, got, want)
		}
	}
	if stepSpans != requestTraceExportQueue {
		t.Errorf("trace holds %d step spans, want %d", stepSpans, requestTraceExportQueue)
	}
}

// TestRequestTraceRingFreedBeforeDecode stalls the decoder and runs traced
// steps of one request against a ring of 2 buffers, as the serving loop
// does: plan, then submit once the step has synchronized. A step's ring
// slot must come free once its buffer is copied out, not once it is
// decoded, so every step is traced while fewer than
// requestTraceDecodeBacklog copies await decode. Only then do the copies and
// the ring fill, and the next step goes untraced with ring_full rather than
// blocking. Once the decoder resumes, the trace must hold every traced step.
func TestRequestTraceRingFreedBeforeDecode(t *testing.T) {
	const ring = 2
	traced := requestTraceDecodeBacklog + ring // the copies, then the ring
	step, sh, tr := syntheticDecodeStep(1)
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir(), MaxStepsPerSecond: 1000}, true)
	rtr, why := tracer.admit(traceHeaders(traceHeader, "iket"), "req", true)
	if rtr == nil {
		t.Fatal(why)
	}
	rt := newServeRequestTrace(step, defaultServeIKETDeepConfig(), ring)
	rt.hosts = make([]cudamem.HostAllocation[byte], ring)
	resume := make(chan struct{})
	rt.decodeRaw = func([]byte) (*iket.Trace, error) {
		<-resume
		return tr, nil
	}
	go rt.decodeLoop()
	go rt.exportLoop()

	// waitFree waits up to d for decodeLoop to free the slots it has taken:
	// both while a copy is free, then the one not held by the step waiting
	// for a copy, and then none: the last step must find the ring still full
	// after decodeLoop has had time to free a slot.
	waitFree := func(want int, d time.Duration) {
		for deadline := time.Now().Add(d); time.Now().Before(deadline); time.Sleep(time.Millisecond) {
			rt.ring.mu.Lock()
			n := len(rt.ring.free)
			rt.ring.mu.Unlock()
			if n >= want {
				return
			}
		}
	}
	for id := range traced + 1 {
		switch {
		case id <= requestTraceDecodeBacklog:
			waitFree(ring, 2*time.Second)
		case id < traced:
			waitFree(1, 2*time.Second)
		default:
			waitFree(1, 200*time.Millisecond)
		}
		plan := newServeStepTrace(1, []*requestTrace{rtr})
		plan.outputs = []int{0}
		job := rt.plan(uint64(id), sh, plan)
		if id == traced {
			if job != nil {
				t.Errorf("step %d was traced with %d copies awaiting decode and the ring full", id, requestTraceDecodeBacklog)
				rt.submit(job, nil)
			}
			break
		}
		if job == nil {
			t.Fatalf("step %d went untraced with the decoder %d steps behind: %+v", id, id, tracer.metrics())
		}
		rt.submit(job, nil)
	}
	close(resume)
	close(rt.jobs)
	<-rt.done
	rtr.finish()
	waitDone(t, rtr)
	if rtr.err != nil {
		t.Fatal(rtr.err)
	}
	m := tracer.metrics()
	if m.TracedSteps != uint64(traced) || m.Suppressed[traceSuppressRingFull] != 1 {
		t.Errorf("metrics %+v, want %d traced steps and 1 %s suppression", m, traced, traceSuppressRingFull)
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
	steps := 0
	for _, s := range spans {
		if s.Attrs["span_kind"] == cudaotlp.SpanKindStep {
			steps++
		}
	}
	if steps != traced {
		t.Errorf("trace holds %d step spans, want %d", steps, traced)
	}
}
