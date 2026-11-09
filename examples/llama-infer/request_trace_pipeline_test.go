//go:build !tpu

package main

import (
	"sync"
	"testing"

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
