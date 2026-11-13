//go:build darwin && !tpu

package main

import (
	"bytes"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// syntheticStepTrace returns a decoded IKET trace of one decode step in
// which every stage ran in CTAs 0, 1 and 2, one warp each.
func syntheticStepTrace() *iket.Trace {
	stages := []string{"embed_lookup", "rmsnorm", "rope_kv_store", "decode_attention", "decode_attn_combine", "swiglu", "argmax_reduce"}
	schedule := []struct {
		stage      int
		start, end uint64
	}{
		{0, 1000, 1200}, {1, 1300, 1500}, {2, 2600, 2800}, {3, 2900, 3400}, {4, 3500, 3700},
		{1, 4800, 5000}, {5, 6500, 6800}, {1, 8000, 8200}, {6, 9500, 9800},
	}
	var ranges []iket.Range
	for _, sc := range schedule {
		for loc := range 3 {
			ranges = append(ranges, iket.Range{
				RangeNameIdx: sc.stage,
				RangeScope:   iket.ScopeIntraWarp,
				RangeType:    iket.RangePushPop,
				StartTs:      sc.start,
				EndTs:        sc.end,
				WarpLocIdxs:  []int{loc},
			})
		}
	}
	return &iket.Trace{
		StringTable:   stages,
		LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}}, {SMID: 1, CTAID: [3]int{1, 0, 0}}, {SMID: 2, CTAID: [3]int{2, 0, 0}}},
		Launches: []iket.Launch{{
			KernelName: "llama_serve_step",
			GridDimX:   4, GridDimY: 2, GridDimZ: 1,
			BlockDimX: 1024, BlockDimY: 1, BlockDimZ: 1,
			Ranges: ranges,
		}},
	}
}

// TestRequestTraceStepSpans builds a traced decode step's spans the way
// the export goroutine does, for a request in row 1 of 3, and checks the
// written trace: it passes cudaotlp.InspectExport, the step span describes
// the batch and the request's row, and the warp spans of row-parallel
// kernels carry batch.row, with request.id only on row 1.
func TestRequestTraceStepSpans(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxConcurrent: 2, Dir: t.TempDir()}, true)
	h := traceHeaders(traceHeader, "iket")
	tr, _ := tracer.admit(h, "req-traced", true)
	step := &serveStep{
		serveShared: serveShared{
			cfg:    ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256},
			layers: make([]serveLayer, 1),
		},
	}
	rt := &serveRequestTrace{step: step, cfg: defaultServeIKETDeepConfig()}
	plan := newServeStepTrace(3, []*requestTrace{nil, tr, nil})
	plan.outputs = []int{0, 1, 2}
	slot, members := planTracedStep(9, plan.members, newTraceRing(1), time.Now())
	if slot < 0 {
		t.Fatal("step was not traced")
	}
	job := &serveTraceJob{id: 9, slot: slot, sh: serveShape{rows: 3, outputs: 3, singles: 3}, plan: plan, members: members, hostStartNs: 1_000_000_000}
	rt.finishJob(&decodedTraceJob{job: job, tr: syntheticStepTrace(), decodeNs: 5})
	tr.finish()
	waitDone(t, tr)
	if tr.err != nil {
		t.Fatal(tr.err)
	}
	data, err := os.ReadFile(tr.path)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaotlp.ReadSpansJSONL(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	stats := inspectTrace(t, spans)
	if stats.ByKind[cudaotlp.SpanKindRequest] != 1 || stats.ByKind[cudaotlp.SpanKindStep] != 1 {
		t.Errorf("span kinds %v, want one request and one step", stats.ByKind)
	}

	byID := map[string]cudaotlp.Span{}
	for _, s := range spans {
		byID[s.SpanID] = s
	}
	opOf := func(s cudaotlp.Span) string {
		for range len(spans) {
			if op, ok := s.Attrs["kernel.op"].(string); ok {
				return op
			}
			s = byID[s.ParentID]
		}
		return ""
	}
	tagged := map[string]int{} // kernel op -> warp spans with request.id
	for _, s := range spans {
		a := s.Attrs
		switch fmt.Sprint(a["span_kind"]) {
		case cudaotlp.SpanKindStep:
			for k, want := range map[string]string{
				"step.index": "9", "serve.decode_rows": "3", "serve.prompt_rows": "0", "serve.traced_requests": "1",
				"batch.row": "1", "request.id": "req-traced", "request.rows": "1", "request.phase": "decode",
				"iket.recorded_grid": "4x2x1", "host.calibrated_clock": "false",
			} {
				if got := fmt.Sprint(a[k]); got != want {
					t.Errorf("step span %s = %s, want %s", k, got, want)
				}
			}
		case cudaotlp.SpanKindIKETStage:
			op := opOf(s)
			row, hasRow := a["batch.row"]
			id, hasID := a["request.id"]
			cta := fmt.Sprint(a["block_id"])
			switch op {
			case "embed", "input_norm", "rope_kv_store", "post_attention_norm", "final_norm", "argmax":
				if !hasRow || fmt.Sprint(row) != cta {
					t.Errorf("%s warp span in CTA %s: batch.row = %v, want %s", op, cta, row, cta)
				}
				if hasID != (cta == "1") || hasID && id != "req-traced" {
					t.Errorf("%s warp span in CTA %s: request.id = %v (set %v), want it only on row 1", op, cta, id, hasID)
				}
				if hasID {
					tagged[op]++
				}
			default:
				if hasRow || hasID {
					t.Errorf("%s warp span: batch.row %v, request.id %v; want neither", op, row, id)
				}
			}
		}
	}
	for _, op := range []string{"embed", "input_norm", "rope_kv_store", "post_attention_norm", "final_norm", "argmax"} {
		if tagged[op] != 1 {
			t.Errorf("%s: %d warp spans tagged with request.id, want 1", op, tagged[op])
		}
	}
}
