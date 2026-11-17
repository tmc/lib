package pdcost

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func fixture() Capture {
	c := Capture{Provenance: Provenance{Kind: MeasurementSynthetic, Commit: "synthetic", GPU: "test-gpu", Driver: "synthetic", Workload: "synthetic-host-control", Shape: Shape{ConfigSHA256: strings.Repeat("b", 64), Model: "test-model", DType: "bf16", Layers: 1, KVHeads: 1, HeadDim: 1, ElementBytes: 2}, Sources: []Source{{"synthetic", strings.Repeat("a", 64)}}}}
	for _, d := range []int{0, 2, 4} {
		for _, p := range []int{0, 8, 16} {
			if d+p == 0 {
				continue
			}
			for _, context := range []int{64, 128} {
				op := map[string]float64{"attention": 2 + .02*float64(d) + .01*float64(p) + .0001*float64(context), "gemm": 1 + .03*float64(d) + .02*float64(p) + .0002*float64(context)}
				c.Samples = append(c.Samples, Sample{ID: fmt.Sprintf("%d/%d/%d", d, p, context), Composition: Composition{d, p, context}, HostMS: .1, StepMS: .1 + op["attention"] + op["gemm"], OpMS: op})
			}
		}
	}
	return c
}

func TestFitAndHoldout(t *testing.T) {
	capture := fixture()
	model, err := Fit(capture, []int{4})
	if err != nil {
		t.Fatal(err)
	}
	for op, want := range map[string]Coefficients{"attention": {2, .02, .01, .0001}, "gemm": {1, .03, .02, .0002}} {
		for i, v := range model.Pieces[0].Ops[op] {
			if math.Abs(v-want[i]) > 1e-9 {
				t.Errorf("%s[%d]=%g want %g", op, i, v, want[i])
			}
		}
		if model.Pieces[0].Residuals[op].MaxPercent > 1e-8 {
			t.Fatal("fit residual")
		}
	}
	holdout := capture
	holdout.Provenance.Sources = []Source{{"independent-holdout", strings.Repeat("c", 64)}}
	holdout.Samples = []Sample{{ID: "held-out", Composition: Composition{3, 12, 96}, HostMS: .1, StepMS: 3.6388, OpMS: map[string]float64{"attention": 2.1896, "gemm": 1.3492}}}
	report, err := model.Evaluate(holdout)
	if err != nil {
		t.Fatal(err)
	}
	if report.Steps.MaxPercent > 1e-8 || report.Extrapolated != 0 {
		t.Fatalf("holdout: %+v", report)
	}
	if _, err := model.Evaluate(capture); err == nil {
		t.Fatal("accepted training/holdout leakage")
	}
	pred, err := model.Predict(Composition{5, 20, 256})
	if err != nil || !pred.Extrapolated {
		t.Fatal("unmarked extrapolation", err)
	}
}

func TestJSONAndCoefficientMutant(t *testing.T) {
	model, err := Fit(fixture(), []int{4})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := Write(&buf, model); err != nil {
		t.Fatal(err)
	}
	copy, err := Read(&buf)
	if err != nil {
		t.Fatal(err)
	}
	coeff := copy.Pieces[0].Ops["gemm"]
	for i := range coeff {
		coeff[i] *= 2
	}
	copy.Pieces[0].Ops["gemm"] = coeff
	changes, err := Diff(model, copy)
	if err != nil {
		t.Fatal(err)
	}
	if len(changes) != 1 || changes[0].Op != "gemm" {
		t.Fatalf("diff: %+v", changes)
	}
	independent := fixture()
	independent.Provenance.Sources = []Source{{"independent-holdout", strings.Repeat("c", 64)}}
	independent.Samples = []Sample{{ID: "held-out", Composition: Composition{3, 12, 96}, HostMS: .1, StepMS: 3.6388, OpMS: map[string]float64{"attention": 2.1896, "gemm": 1.3492}}}
	good, err := model.Evaluate(independent)
	if err != nil {
		t.Fatal(err)
	}
	bad, err := copy.Evaluate(independent)
	if err != nil {
		t.Fatal(err)
	}
	if good.Steps.MaxPercent > 1e-8 || bad.Steps.MaxPercent < 20 {
		t.Fatalf("mutant escaped: good=%+v bad=%+v", good, bad)
	}
}

func TestRejectBadInputs(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*Capture)
	}{
		{"gpu", func(c *Capture) { c.Provenance.GPU = "" }},
		{"source", func(c *Capture) { c.Provenance.Sources[0].SHA256 = "bad" }},
		{"duplicate", func(c *Capture) { c.Samples[1].ID = c.Samples[0].ID }},
		{"missing op", func(c *Capture) { delete(c.Samples[0].OpMS, "gemm") }},
		{"overlap", func(c *Capture) { c.Samples[0].StepMS = .01 }},
		{"nan", func(c *Capture) { c.Samples[0].HostMS = math.NaN() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := fixture()
			tc.mutate(&c)
			if _, err := Fit(c, []int{4}); err == nil {
				t.Fatal("invalid input accepted")
			}
		})
	}
	model, err := Fit(fixture(), []int{4})
	if err != nil {
		t.Fatal(err)
	}
	shape := model.Provenance.Shape
	shape.HeadDim++
	if model.CheckTarget("test-gpu", shape) == nil || model.CheckTarget("other-gpu", model.Provenance.Shape) == nil {
		t.Fatal("target mismatch accepted")
	}
	c := fixture()
	for i := range c.Samples {
		c.Samples[i].ContextTokens = c.Samples[i].PromptRows
	}
	if _, err := Fit(c, []int{4}); err == nil {
		t.Fatal("unidentifiable composition accepted")
	}
	data, err := json.Marshal(fixture())
	if err != nil {
		t.Fatal(err)
	}
	data = bytes.Replace(data, []byte(`"host_ms":0.1,`), nil, 1)
	if _, err := ReadCapture(bytes.NewReader(data)); err == nil {
		t.Fatal("missing host measurement accepted as zero")
	}
}

func TestReadSpansSerialWallTime(t *testing.T) {
	trace := cudaprof.DeterministicTraceID("cost")
	step := cudaprof.DeterministicSpanID("step")
	spans := []cudaprof.Span{
		{TraceID: trace, SpanID: cudaprof.DeterministicSpanID("root"), Start: 1000000, End: 5000000, Attrs: map[string]any{"span_kind": "capture", "capture_complete": true, "dropped_records": 0}},
		{TraceID: trace, SpanID: step, ParentID: cudaprof.DeterministicSpanID("root"), Start: 1000000, End: 5000000, Attrs: map[string]any{"span_kind": "step", "serve.decode_rows": 4, "serve.prompt_rows": 8, "serve.context_tokens": 128, "serve.host_overhead_ms": .5}},
		{TraceID: trace, SpanID: cudaprof.DeterministicSpanID("k1"), ParentID: step, Start: 1000000, End: 2000000, Attrs: map[string]any{"span_kind": "kernel", "op": "gemm"}},
		{TraceID: trace, SpanID: cudaprof.DeterministicSpanID("k2"), ParentID: step, Start: 2000000, End: 4000000, Attrs: map[string]any{"span_kind": "kernel", "op": "attention"}},
		{TraceID: trace, SpanID: cudaprof.DeterministicSpanID("warp"), ParentID: cudaprof.DeterministicSpanID("k1"), Start: 1000000, End: 2000000, Attrs: map[string]any{"span_kind": "iket_stage", "duration_ns": 999999999}},
	}
	read := func() (Capture, error) {
		var b bytes.Buffer
		if err := cudaprof.WriteSpansJSONL(&b, spans); err != nil {
			t.Fatal(err)
		}
		return ReadSpans(&b, fixture().Provenance)
	}
	got, err := read()
	if err != nil {
		t.Fatal(err)
	}
	if got.Samples[0].OpMS["gemm"] != 1 || got.Samples[0].OpMS["attention"] != 2 || got.Samples[0].HostMS != .5 {
		t.Fatalf("wrong wall accounting: %+v", got)
	}
	spans[3].Start = 1500000
	if _, err := read(); err == nil {
		t.Fatal("accepted overlapping kernels")
	}
	spans[3].Start = 2000000
	spans[0].Attrs["capture_complete"] = false
	if _, err := read(); err == nil {
		t.Fatal("incomplete capture admitted")
	}
	spans[0].Attrs["capture_complete"] = true
	spans[0].Attrs["dropped_records"] = 1
	if _, err := read(); err == nil {
		t.Fatal("dropped records admitted")
	}
	spans[0].Attrs["dropped_records"] = 0
	original := spans
	spans = spans[1:]
	if _, err := read(); err == nil {
		t.Fatal("missing capture root admitted")
	}
	spans = original
	spans[1].Attrs["batch_rows"] = 13
	if _, err := read(); err == nil {
		t.Fatal("batch_rows total disagrees with decomposition")
	}
	spans[1].Attrs["batch_rows"] = 12
	spans[1].Attrs["padded_rows"] = 8
	if _, err := read(); err == nil {
		t.Fatal("graph width smaller than active rows admitted")
	}
	spans[1].Attrs["padded_rows"] = 16
	delete(spans[1].Attrs, "serve.decode_rows")
	if _, err := read(); err == nil {
		t.Fatal("missing rows became zero")
	}
}

func TestNoisyZeroSlopeAndSignificantNegative(t *testing.T) {
	noisy := fixture()
	for i := range noisy.Samples {
		s := &noisy.Samples[i]
		noise := .04
		if (s.PromptRows/8)%2 != 0 {
			noise = -noise
		}
		// A true zero context slope, with a weak negative trend in this finite
		// noise realization. The nonlinear row noise supplies residual variance.
		s.OpMS["gemm"] = 1 + .03*float64(s.DecodeRows) + .02*float64(s.PromptRows) + noise - .00001*float64(s.ContextTokens)
		s.StepMS = s.HostMS + s.OpMS["gemm"] + s.OpMS["attention"]
	}
	model, err := Fit(noisy, []int{4})
	if err != nil {
		t.Fatal(err)
	}
	if model.Pieces[0].Ops["gemm"][3] != 0 {
		t.Fatal("weak negative context slope not refitted")
	}
	found := false
	for _, dim := range model.Pieces[0].DroppedDimensions["gemm"] {
		found = found || dim == "context_tokens"
	}
	if !found {
		t.Fatal("dropped dimension not recorded")
	}
	negative := fixture()
	for i := range negative.Samples {
		s := &negative.Samples[i]
		s.OpMS["gemm"] = 10 - .01*float64(s.ContextTokens)
		s.StepMS = s.HostMS + s.OpMS["gemm"] + s.OpMS["attention"]
	}
	if _, err := Fit(negative, []int{4}); err == nil || !strings.Contains(err.Error(), "significantly negative") {
		t.Fatalf("strong negative fit accepted: %v", err)
	}
}

func TestRenamedHoldoutAndSourceOverlap(t *testing.T) {
	model, err := Fit(fixture(), []int{4})
	if err != nil {
		t.Fatal(err)
	}
	renamed := fixture()
	renamed.Provenance.Sources = []Source{{"renamed-export", strings.Repeat("c", 64)}}
	for i := range renamed.Samples {
		renamed.Samples[i].ID = "new-capture/" + renamed.Samples[i].ID
	}
	if _, err := model.Evaluate(renamed); err == nil || !strings.Contains(err.Error(), "content") {
		t.Fatalf("renamed training data accepted: %v", err)
	}
	independent := fixture()
	independent.Samples = []Sample{{ID: "new", Composition: Composition{3, 12, 96}, HostMS: .1, StepMS: 3.6388, OpMS: map[string]float64{"attention": 2.1896, "gemm": 1.3492}}}
	if _, err := model.Evaluate(independent); err == nil || !strings.Contains(err.Error(), "source digest") {
		t.Fatalf("overlapping capture source accepted: %v", err)
	}
}

func TestAvailableSourceBytesChecked(t *testing.T) {
	path := filepath.Join(t.TempDir(), "capture.raw")
	data := []byte("retained measured input bytes")
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(data)
	capture := fixture()
	capture.Provenance.Sources = []Source{{path, fmt.Sprintf("%x", digest)}}
	model, err := Fit(capture, []int{4})
	if err != nil {
		t.Fatal(err)
	}
	var encoded bytes.Buffer
	if err := Write(&encoded, model); err != nil {
		t.Fatal(err)
	}
	if err := model.VerifySources(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("modified input"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := Read(&encoded); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
		t.Fatalf("changed source bytes accepted: %v", err)
	}
}

func TestNativeKindCannotUseSyntheticIdentity(t *testing.T) {
	capture := fixture()
	capture.Provenance.Kind = MeasurementNative
	if _, err := Fit(capture, []int{4}); err == nil {
		t.Fatal("synthetic identity claimed native")
	}
}
