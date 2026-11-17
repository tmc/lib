package pdcost_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tmc/lib/examples/internal/pdcost"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func exampleCapture() pdcost.Capture {
	return pdcost.Capture{Provenance: pdcost.Provenance{Kind: pdcost.MeasurementSynthetic, Commit: "synthetic", GPU: "test-gpu", Driver: "synthetic", Workload: "example", Shape: pdcost.Shape{ConfigSHA256: strings.Repeat("b", 64), Model: "tiny", DType: "bf16", Layers: 1, KVHeads: 1, HeadDim: 1, ElementBytes: 2}, Sources: []pdcost.Source{{Path: "synthetic", SHA256: strings.Repeat("a", 64)}}}, Samples: []pdcost.Sample{
		{ID: "one", Composition: pdcost.Composition{DecodeRows: 1, ContextTokens: 128}, HostMS: .1, StepMS: 1.2, OpMS: map[string]float64{"gemm": 1.1}},
		{ID: "two", Composition: pdcost.Composition{DecodeRows: 2, ContextTokens: 128}, HostMS: .1, StepMS: 1.3, OpMS: map[string]float64{"gemm": 1.2}},
	}}
}

func exampleModel() *pdcost.Model {
	c := exampleCapture()
	m, err := pdcost.Fit(c, []int{2})
	if err != nil {
		fmt.Println(err)
		return nil
	}
	return m
}

func ExampleFit() {
	m := exampleModel()
	fmt.Println(len(m.Pieces), len(m.TrainingIDs))
	// Output: 1 2
}

func ExampleModel_Predict() {
	pred, err := exampleModel().Predict(pdcost.Composition{DecodeRows: 2, ContextTokens: 128})
	fmt.Printf("step=%.1f ms extrapolated=%v err=%v\n", pred.StepMS, pred.Extrapolated, err)
	// Output: step=1.3 ms extrapolated=false err=<nil>
}

func ExampleModel_Evaluator() {
	e, err := exampleModel().Evaluator()
	if err != nil {
		fmt.Println(err)
		return
	}
	pred, err := e.Predict(pdcost.Composition{DecodeRows: 3, ContextTokens: 128})
	fmt.Printf("step=%.1f ms extrapolated=%v err=%v\n", pred.StepMS, pred.Extrapolated, err)
	// Output: step=1.4 ms extrapolated=true err=<nil>
}

func ExampleModel_CheckTarget() {
	m := exampleModel()
	fmt.Println(m.CheckTarget("test-gpu", m.Provenance.Shape))
	// Output: <nil>
}

func ExampleModel_Evaluate() {
	m := exampleModel()
	provenance := m.Provenance
	provenance.Sources = []pdcost.Source{{Path: "inline-holdout", SHA256: strings.Repeat("c", 64)}}
	c := pdcost.Capture{Provenance: provenance, Samples: []pdcost.Sample{{ID: "independent", Composition: pdcost.Composition{DecodeRows: 3, ContextTokens: 128}, HostMS: .1, StepMS: 1.4, OpMS: map[string]float64{"gemm": 1.3}}}}
	report, err := m.Evaluate(c)
	fmt.Println(report.Steps.Samples, err)
	// Output: 1 <nil>
}

func ExampleWrite() {
	var b bytes.Buffer
	err := pdcost.Write(&b, exampleModel())
	fmt.Println(b.Len() > 0, err)
	// Output: true <nil>
}

func ExampleRead() {
	var b bytes.Buffer
	if err := pdcost.Write(&b, exampleModel()); err != nil {
		fmt.Println(err)
		return
	}
	m, err := pdcost.Read(&b)
	fmt.Println(m.Version, err)
	// Output: 1 <nil>
}

func ExampleReadCapture() {
	data, err := json.Marshal(exampleCapture())
	if err != nil {
		fmt.Println(err)
		return
	}
	capture, err := pdcost.ReadCapture(bytes.NewReader(data))
	fmt.Println(len(capture.Samples), err)
	// Output: 2 <nil>
}

func ExampleReadSpans() {
	trace := cudaprof.DeterministicTraceID("cost-example")
	root, step := cudaprof.DeterministicSpanID("root"), cudaprof.DeterministicSpanID("step")
	spans := []cudaprof.Span{
		{TraceID: trace, SpanID: root, Start: 1, End: 1200001, Attrs: map[string]any{"span_kind": "capture", "capture_complete": true, "dropped_records": 0}},
		{TraceID: trace, SpanID: step, ParentID: root, Start: 1, End: 1200001, Attrs: map[string]any{"span_kind": "step", "serve.decode_rows": 1, "serve.prompt_rows": 0, "serve.context_tokens": 128, "serve.host_overhead_ms": .1}},
		{TraceID: trace, SpanID: cudaprof.DeterministicSpanID("kernel"), ParentID: step, Start: 1, End: 1100001, Attrs: map[string]any{"span_kind": "kernel", "op": "gemm"}},
	}
	var buf bytes.Buffer
	if err := cudaprof.WriteSpansJSONL(&buf, spans); err != nil {
		fmt.Println(err)
		return
	}
	capture, err := pdcost.ReadSpans(&buf, exampleCapture().Provenance)
	fmt.Println(len(capture.Samples), err)
	// Output: 1 <nil>
}

func ExampleDiff() {
	a, b := exampleModel(), exampleModel()
	c := b.Pieces[0].Ops["gemm"]
	c[0] *= 2
	b.Pieces[0].Ops["gemm"] = c
	changes, err := pdcost.Diff(a, b)
	fmt.Println(changes[0].Op, err)
	// Output: gemm <nil>
}

func ExampleModel_VerifySources() {
	// Missing remote sources remain unavailable evidence. This verifies only
	// the recorded files that are present and does not attest native execution.
	fmt.Println(exampleModel().VerifySources())
	// Output: <nil>
}

// chunkCapture measures four steps at one chunk size. Gemm costs
// 0.5 + 0.1 ms per decode row + 0.001 ms per prompt row.
func chunkCapture(chunk int) pdcost.ConfigCapture {
	c := exampleCapture()
	name := fmt.Sprintf("chunk%d", chunk)
	c.Provenance.Sources = []pdcost.Source{{Path: name, SHA256: fmt.Sprintf("%064x", chunk)}}
	c.Samples = nil
	for _, d := range []int{1, 2} {
		for _, p := range []int{chunk / 4, chunk} {
			gemm := .5 + .1*float64(d) + .001*float64(p)
			c.Samples = append(c.Samples, pdcost.Sample{ID: fmt.Sprint(d, p), Composition: pdcost.Composition{DecodeRows: d, PromptRows: p, ContextTokens: 128}, HostMS: .1, StepMS: .1 + gemm, OpMS: map[string]float64{"gemm": gemm}})
		}
	}
	return pdcost.ConfigCapture{Config: pdcost.Config{Name: name, Axes: map[string]float64{"chunk_tokens": float64(chunk)}}, Capture: c}
}

func ExampleFitSplit() {
	captures := []pdcost.ConfigCapture{chunkCapture(512), chunkCapture(2048), chunkCapture(1024)}
	split := pdcost.Split{Name: "chunk", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk1024"}}
	m, err := pdcost.FitSplit(split, captures, []int{2})
	if err != nil {
		fmt.Println(err)
		return
	}
	r, err := m.EvaluateSplit(captures)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("inside=%d outside=%d median=%.1f%%\n", r.InsideSteps.Configs, r.OutsideSteps.Configs, r.InsideSteps.MedianPercent)
	// Output: inside=1 outside=0 median=0.0%
}

func ExampleModel_At() {
	captures := []pdcost.ConfigCapture{chunkCapture(512), chunkCapture(2048)}
	split := pdcost.Split{Name: "chunk", Fit: []string{"chunk512"}, HeldOut: []string{"chunk2048"}}
	m, err := pdcost.FitSplit(split, captures, []int{2})
	if err != nil {
		fmt.Println(err)
		return
	}
	bound, err := m.At(captures[1].Config)
	if err != nil {
		fmt.Println(err)
		return
	}
	pred, err := bound.Predict(pdcost.Composition{DecodeRows: 1, ContextTokens: 128})
	fmt.Println(bound.OutOfRange, pred.Extrapolated, err)
	// Output: [axis chunk_tokens=2048 outside [512, 512]] true <nil>
}

func ExampleFitContention() {
	sources := []pdcost.Source{{Path: "synthetic", SHA256: strings.Repeat("a", 64)}}
	c, err := pdcost.FitContention("gc25", pdcost.MeasurementSynthetic, sources, []float64{10, 10, 11}, []float64{14, 15, 15})
	if err != nil {
		fmt.Println(err)
		return
	}
	pred, err := c.Apply(pdcost.Prediction{HostMS: 1, OpMS: map[string]float64{"gemm": 9}, StepMS: 10})
	fmt.Printf("factor=%.1f step=%.1f ms err=%v\n", c.Factor, pred.StepMS, err)
	// Output: factor=1.5 step=14.5 ms err=<nil>
}

func ExampleFitTransfer() {
	sources := []pdcost.Source{{Path: "synthetic", SHA256: strings.Repeat("a", 64)}}
	t, err := pdcost.FitTransfer(pdcost.MeasurementSynthetic, sources, []pdcost.TransferSample{{Bytes: 1 << 20, MS: .15}, {Bytes: 2 << 20, MS: .25}})
	if err != nil {
		fmt.Println(err)
		return
	}
	ms, extrapolated, err := t.Predict(4 << 20)
	fmt.Printf("latency=%.2f ms predicted=%.2f ms extrapolated=%v err=%v\n", t.LatencyMS, ms, extrapolated, err)
	// Output: latency=0.05 ms predicted=0.45 ms extrapolated=true err=<nil>
}

func ExampleCausalPairs() {
	// 100 new tokens after 400 prefix-cache hits.
	fmt.Println(pdcost.CausalPairs(100, 400))
	// Output: 45050
}

func ExampleExpertFraction() {
	moe := &pdcost.MoE{Experts: 64, TopK: 8}
	fmt.Printf("%.3f %.3f\n", pdcost.ExpertFraction(1, moe), pdcost.ExpertFraction(8, moe))
	fmt.Println(pdcost.ExpertFraction(8, nil))
	// Output:
	// 0.125 0.656
	// 1
}

func ExampleFitDecode() {
	// Decode steps of a dense model costing 5 ms + 0.5 ms per request.
	var steps []pdcost.DecodeStep
	var now int64
	for i := range 800 {
		b := 1 + i/40%8 // windows of 8 steps must see different batches
		ms := 5 + 0.5*float64(b)
		steps = append(steps, pdcost.DecodeStep{ID: uint64(i + 1), Start: now, End: now + int64(ms*1e6), MS: ms, Batch: b, Tokens: 1})
		now += int64(ms * 1e6)
	}
	m, err := pdcost.FitDecode(steps, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	service, _ := m.ServiceMS(4, 100)
	fmt.Printf("%v %.3f %.3f\n", m.Fit.Schema, m.StepMS(4, false), service)
	// Output: [steps requests] 7.000 700.000
}
