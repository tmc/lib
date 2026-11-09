package cudaotlp_test

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

func Example() {
	traceID := cudaotlp.DeterministicTraceID("example-capture")
	kernelSpanID := cudaotlp.DeterministicSpanID("example-capture", "k", "0")

	children, summaries, err := cudaotlp.IKETChildSpans(traceID, kernelSpanID, []cudaotlp.StageSpan{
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
	if err := cudaotlp.WriteSpansJSONL(&jsonl, children); err != nil {
		fmt.Println("error:", err)
		return
	}
	err = cudaotlp.WriteTraces(&proto, children, nil)
	fmt.Printf("children=%d summaries=%d unresolved=%v jsonl_ok=%v wire_ok=%v err=%v\n",
		len(children), len(summaries), summaries[0].Unresolved, jsonl.Len() > 0, proto.Len() > 0, err)
	// Output:
	// children=1 summaries=1 unresolved=false jsonl_ok=true wire_ok=true err=<nil>
}

func ExampleCandidateLineageSpan() {
	traceID := cudaotlp.DeterministicTraceID("c7-lineage")
	rootID := cudaotlp.DeterministicSpanID("c7-lineage", "root")

	span, err := cudaotlp.CandidateLineageSpan(traceID, rootID, cudaotlp.CandidateLineage{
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

func ExampleSpanKinds() {
	fmt.Println(cudaotlp.SpanKinds()[0])
	// Output: abba_jitter_comparison
}

func ExampleKernelRoles() {
	fmt.Println(cudaotlp.KernelRoles()[:3])
	// Output: [argmax attention attn_combine]
}

func ExampleAttributeKeys() {
	keys := cudaotlp.AttributeKeys()
	fmt.Println(keys[0])
	// Output: CUDARuntimeVersion
}

func ExampleValidAttributeKey() {
	fmt.Println(cudaotlp.ValidAttributeKey("iket.bogus"))
	fmt.Println(cudaotlp.ValidAttributeKey("iket.load.p99_ns"))
	// Output:
	// false
	// true
}

func ExampleInspectExport() {
	stats, err := cudaotlp.InspectExport([]cudaotlp.Span{
		{
			TraceID: cudaotlp.DeterministicTraceID("example"),
			SpanID:  cudaotlp.DeterministicSpanID("kernel"),
			Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindKernel},
		},
	})
	fmt.Println(stats.ByKind["kernel"], err)
	// Output: 1 <nil>
}

func ExamplePrepareExport() {
	traceID := cudaotlp.DeterministicTraceID("trace")
	kernelID := cudaotlp.DeterministicSpanID("kernel")
	spans := []cudaotlp.Span{
		{TraceID: traceID, SpanID: kernelID, Start: 100, End: 200,
			Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel}},
		{TraceID: traceID, SpanID: cudaotlp.DeterministicSpanID("warp"), ParentID: kernelID, Start: 110, End: 150,
			Attrs: map[string]any{"span_kind": cudaotlp.SpanKindIKETStage, "stage_name": "load"}},
	}
	compact, stats, err := cudaotlp.PrepareExport(spans, cudaotlp.ExportOptions{})
	fmt.Println(len(compact), stats.Events, err)
	// Output: 1 1 <nil>
}

func ExampleCheckSessionCoverage() {
	spans := []cudaotlp.Span{
		{SpanID: "s", Name: "llama_infer.session", Start: 0, End: 100},
		{SpanID: "a", ParentID: "s", Name: "step", Start: 0, End: 90},
		{SpanID: "h", ParentID: "s", Name: "host.readback", Start: 90, End: 98,
			Attrs: map[string]any{"span_kind": "host", "host.wall_duration_ns": 8}},
	}
	c, err := cudaotlp.CheckSessionCoverage(spans, 0.95)
	fmt.Println(c.Ratio, c.UncoveredNs, err)
	// Output: 0.98 2 <nil>
}

func ExampleParseTraceMode() {
	mode, err := cudaotlp.ParseTraceMode("iket-kernel")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	sample, err := cudaotlp.ParseTraceSample("every:4")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(mode, mode.IKET(), mode > cudaotlp.TraceModeKernelTimestamps)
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
