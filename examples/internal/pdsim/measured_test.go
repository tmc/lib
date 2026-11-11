package pdsim

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/pdcost"
)

func TestMeasuredStepCostsAndMutant(t *testing.T) {
	base := DefaultL4Llama1BCostModel()
	base.MaxStepRows = 16
	base.DecodeCurve = []DecodeLatencyPoint{{0, 1}, {4, 1}}
	shape := pdcost.Shape{ConfigSHA256: strings.Repeat("b", 64), Model: base.Provenance.Model, DType: base.Provenance.DType, Layers: 16, KVHeads: 8, HeadDim: 64, ElementBytes: 2}
	capture := pdcost.Capture{Provenance: pdcost.Provenance{Kind: pdcost.MeasurementSynthetic, Commit: "synthetic", GPU: base.Provenance.GPU, Driver: "synthetic", Workload: "synthetic-host-control", Shape: shape, Sources: []pdcost.Source{{Path: "synthetic", SHA256: strings.Repeat("a", 64)}}}}
	for _, d := range []int{0, 2, 4} {
		for _, p := range []int{0, 8, 16} {
			if d+p == 0 {
				continue
			}
			op := 1 + .03*float64(d) + .02*float64(p)
			capture.Samples = append(capture.Samples, pdcost.Sample{ID: fmt.Sprintf("%d/%d", d, p), Composition: pdcost.Composition{DecodeRows: d, PromptRows: p, ContextTokens: 128}, HostMS: .1, StepMS: .1 + op, OpMS: map[string]float64{"gemm": op}})
		}
	}
	fitted, err := pdcost.Fit(capture, []int{4})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.json")
	write := func() {
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := pdcost.Write(f, fitted); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	write()
	if _, err := LoadMeasuredCostModel(path, base, shape, 128); err == nil {
		t.Fatal("synthetic model accepted without opt-in")
	}
	options := MeasuredCostOptions{AllowSynthetic: true}
	loaded, err := LoadMeasuredCostModel(path, base, shape, 128, options)
	if err != nil {
		t.Fatal(err)
	}
	// Independent synthetic step oracle; this is not an L4 latency measurement.
	const want = 1.1 + .03*4 + .02*8
	if got := loaded.StepDurationMS(4, 8); math.Abs(got-want) > 1e-9 {
		t.Fatalf("step calibration %g want %g", got, want)
	}
	if env := loaded.Envelope; env == nil || env.MaxDecodeRows != 4 || env.MaxStepRows != 16 || env.Context == nil || env.Context.Min != 128 || env.Context.Max != 128 {
		t.Fatalf("measured envelope %+v, want the fit's observed bounds", loaded.Envelope)
	}
	if loaded.Provenance.StepFit == nil || loaded.Provenance.StepFitContextTokens == nil || loaded.Provenance.StepFit.Kind != pdcost.MeasurementSynthetic {
		t.Fatal("missing fitted provenance")
	}
	wrong := shape
	wrong.HeadDim++
	if _, err := LoadMeasuredCostModel(path, base, wrong, 128, options); err == nil {
		t.Fatal("shape mismatch accepted")
	}
	gpu := base.Clone()
	gpu.Provenance.GPU = "other"
	if _, err := LoadMeasuredCostModel(path, gpu, shape, 128, options); err == nil {
		t.Fatal("gpu mismatch accepted")
	}
	if _, err := LoadMeasuredCostModel(path, base, shape, 256, options); err == nil {
		t.Fatal("unmeasured context accepted")
	}
	coeff := fitted.Pieces[0].Ops["gemm"]
	for i := range coeff {
		coeff[i] *= 2
	}
	fitted.Pieces[0].Ops["gemm"] = coeff
	write()
	mutant, err := LoadMeasuredCostModel(path, base, shape, 128, options)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(mutant.StepDurationMS(4, 8)-want) < .5 {
		t.Fatal("doubled-op mutant passed step calibration")
	}
	clone := loaded.Clone()
	clone.Provenance.StepFit.Sources[0].Path = "mutated"
	if loaded.Provenance.StepFit.Sources[0].Path == "mutated" {
		t.Fatal("clone aliases fit provenance")
	}
	if scaled := loaded.ScaleModel("other", 2, 2); scaled.Provenance.StepFit != nil {
		t.Fatal("scaled estimates retain measured-fit claim")
	}
}

func TestLegacyCostLoadRefusesStepFitClaim(t *testing.T) {
	model := DefaultL4Llama1BCostModel()
	model.Provenance.StepFit = &pdcost.Provenance{Kind: pdcost.MeasurementNative}
	path := filepath.Join(t.TempDir(), "claim.json")
	if err := SaveCostModel(path, model); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCostModel(path); err == nil {
		t.Fatal("legacy JSON accepted a hand-written step_fit claim")
	}
}
