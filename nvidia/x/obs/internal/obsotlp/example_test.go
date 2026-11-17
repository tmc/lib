package obsotlp_test

import (
	"bytes"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
)

func Example() {
	traceID := obsotlp.DeterministicTraceID("example-capture")
	kernelSpanID := obsotlp.DeterministicSpanID("example-capture", "k", "0")

	children, summaries, err := obsotlp.IKETChildSpans(traceID, kernelSpanID, []obsotlp.StageSpan{
		{
			StageName:        "producer_dma",
			StartTick:        1000,
			EndTick:          1640,
			SMID:             2,
			WarpID:           0,
			BlockID:          0,
			TickResolutionNs: 32,
		},
	}, nil, nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	var jsonl, proto bytes.Buffer
	if err := obsotlp.WriteSpansJSONL(&jsonl, children); err != nil {
		fmt.Println("error:", err)
		return
	}
	err = obsotlp.WriteTraces(&proto, children, nil)
	fmt.Printf("children=%d summaries=%d unresolved=%v jsonl_ok=%v wire_ok=%v err=%v\n",
		len(children), len(summaries), summaries[0].Unresolved, jsonl.Len() > 0, proto.Len() > 0, err)
	// Output:
	// children=1 summaries=1 unresolved=false jsonl_ok=true wire_ok=true err=<nil>
}

func ExampleCandidateLineageSpan() {
	traceID := obsotlp.DeterministicTraceID("c7-lineage")
	rootID := obsotlp.DeterministicSpanID("c7-lineage", "root")

	span, err := obsotlp.CandidateLineageSpan(traceID, rootID, obsotlp.CandidateLineage{
		CandidateID:       "cand_01",
		ParentCandidateID: "cand_00",
		Generation:        1,
		EClassID:          3,
		ENode:             "fused_rmsnorm_qkv",
		ABBADeltaPct:      -2.4,
		AANoisePct:        0.15,
		GateStatus:        "passed",
		Promoted:          true,
		StartNs:           1000,
		EndNs:             2000,
	})
	fmt.Printf("kind=%v promoted=%v err=%v\n", span.Attrs["span_kind"], span.Attrs["promoted"], err)
	// Output:
	// kind=candidate promoted=true err=<nil>
}

func ExampleInspectExport() {
	stats, err := obsotlp.InspectExport([]obsotlp.Span{
		{
			TraceID: obsotlp.DeterministicTraceID("example"),
			SpanID:  obsotlp.DeterministicSpanID("kernel"),
			Attrs:   map[string]any{"span_kind": obsotlp.SpanKindKernel},
		},
	})
	fmt.Println(stats.ByKind["kernel"], err)
	// Output: 1 <nil>
}

func ExamplePrepareExport() {
	traceID := obsotlp.DeterministicTraceID("trace")
	kernelID := obsotlp.DeterministicSpanID("kernel")
	spans := []obsotlp.Span{
		{TraceID: traceID, SpanID: kernelID, Start: 100, End: 200,
			Attrs: map[string]any{"span_kind": obsotlp.SpanKindKernel}},
		{TraceID: traceID, SpanID: obsotlp.DeterministicSpanID("warp"), ParentID: kernelID, Start: 110, End: 150,
			Attrs: map[string]any{"span_kind": obsotlp.SpanKindIKETStage, "stage_name": "load"}},
	}
	compact, stats, err := obsotlp.PrepareExport(spans, obsotlp.ExportOptions{})
	fmt.Println(len(compact), stats.Events, err)
	// Output: 1 1 <nil>
}

func ExampleCheckSessionCoverage() {
	spans := []obsotlp.Span{
		{SpanID: "s", Name: "llama_infer.session", Start: 0, End: 100},
		{SpanID: "a", ParentID: "s", Name: "step", Start: 0, End: 90},
		{SpanID: "h", ParentID: "s", Name: "host.readback", Start: 90, End: 98,
			Attrs: map[string]any{"span_kind": "host", "host.wall_duration_ns": 8}},
	}
	c, err := obsotlp.CheckSessionCoverage(spans, 0.95)
	fmt.Println(c.Ratio, c.UncoveredNs, err)
	// Output: 0.98 2 <nil>
}

func ExampleParseTraceMode() {
	mode, err := obsotlp.ParseTraceMode("iket-kernel")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	sample, err := obsotlp.ParseTraceSample("every:4")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(mode, mode.IKET(), mode > obsotlp.TraceModeKernelTimestamps)
	for step := range 9 {
		if sample.Keep(step) {
			fmt.Printf("trace step %d, SampleRate=%d\n", step, sample.SampleRate())
		}
	}
	// Output:
	// iket-kernel true true
	// trace step 0, SampleRate=4
	// trace step 4, SampleRate=4
	// trace step 8, SampleRate=4
}

func ExampleDiffIKETSpans() {
	arm := func(trace, kernel string, start, dur uint64) []obsotlp.Span {
		return []obsotlp.Span{
			{TraceID: trace, SpanID: "0000000000000001", Name: "llama_infer.layer.00", Start: start, End: start + dur,
				Attrs: map[string]any{"span_kind": obsotlp.SpanKindLayer}},
			{TraceID: trace, SpanID: "0000000000000002", ParentID: "0000000000000001", Name: kernel, Start: start, End: start + dur,
				Attrs: map[string]any{"span_kind": obsotlp.SpanKindKernel, "kernel.op": "input_norm"}},
		}
	}
	a := arm("0000000000000000000000000000000a", "cuda.kernel.ServeRMSNorm", 0, 5120)
	b := arm("0000000000000000000000000000000b", "cuda.kernel.ServeRMSNormFP8", 0, 4096)
	spans, sum, err := obsotlp.DiffIKETSpans("bf16", a, "fp8", b)
	if err != nil {
		panic(err)
	}
	fmt.Println(spans[0].Name)
	for _, n := range sum.Nodes[1:] {
		fmt.Printf("%s %s %d -> %d (%.2fx)\n", n.Level, n.Path, n.ADurNs, n.BDurNs, n.SpeedupX)
	}
	// Output:
	// llama_infer.diff.bf16_vs_fp8
	// layer llama_infer.layer.00 5120 -> 4096 (1.25x)
	// kernel llama_infer.layer.00/input_norm 5120 -> 4096 (1.25x)
}
