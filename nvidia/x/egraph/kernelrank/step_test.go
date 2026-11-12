package kernelrank_test

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// TestStepParts checks a step whose launches reach different shares of
// the device: declined while its work is recorded only as a whole, priced
// launch by launch once each launch records its own. The device has 48
// SMs, so a grid of 12 reaches a quarter of it.
func TestStepParts(t *testing.T) {
	dev := gb10Device(t)
	zero := 0
	const unit = 1 << 20
	launch := func(kernel string, grid uint32, flops float64) kernelrank.Launch {
		l := kernelrank.Launch{Kernel: kernel, Count: 1, Grid: [3]uint32{grid, 1, 1}, Block: [3]uint32{128, 1, 1},
			Registers: &zero, StaticShared: &zero, FrameBytes: &zero}
		if flops > 0 {
			l.Work = &kernelrank.Work{ScalarFLOPs: flops, Derivation: "test"}
		}
		return l
	}
	step := func(name string, ls ...kernelrank.Launch) kernelrank.Candidate {
		c := kernelrank.Candidate{Name: name, Launches: ls, Work: kernelrank.Work{Derivation: "test"}}
		for _, l := range ls {
			if l.Work != nil {
				c.Work.ScalarFLOPs += l.Work.ScalarFLOPs
			}
		}
		return c
	}
	d := kernelrank.Decision{Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum}}
	rate := kernelrank.Rate{NsPerUnit: 1, Basis: kernelrank.CorpusFit, Note: "test"}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true, Scalar: rate, LaunchFloor: rate}

	// Work recorded for the step as a whole cannot be divided among
	// launches that reach different shares.
	whole := step("whole", launch("rows", 12, 0), launch("rest", 48, 0))
	whole.Work.ScalarFLOPs = 4 * unit
	if _, err := m.Predict(d, whole); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), "different shares") {
		t.Errorf("mixed shares, work as a whole: %v; want ErrUnknown naming the different shares", err)
	}
	even := step("even", launch("rows", 48, 0), launch("rest", 48, 0))
	even.Work.ScalarFLOPs = 4 * unit
	if v, err := m.Predict(d, even); err != nil || v != 4*unit+2 {
		t.Errorf("equal shares, work as a whole: %g, %v; want %d", v, err, 4*unit+2)
	}

	// Each launch at its own share, plus two launch floors.
	for _, tt := range []struct {
		name       string
		rows, rest uint32
		want       float64
	}{
		{"narrow rows", 12, 48, 1*unit*4 + 3*unit},
		{"narrow rest", 48, 12, 1*unit + 3*unit*4},
		{"both full", 48, 48, 4 * unit},
		{"both narrow", 12, 12, 16 * unit},
	} {
		c := step(tt.name, launch("rows", tt.rows, 1*unit), launch("rest", tt.rest, 3*unit))
		if v, err := m.Predict(d, c); err != nil || v != tt.want+2 {
			t.Errorf("%s: %g, %v; want %g", tt.name, v, err, tt.want+2)
		}
	}

	narrow := step("narrow rows", launch("rows", 12, 1*unit), launch("rest", 48, 3*unit))
	full := step("both full", launch("rows", 48, 1*unit), launch("rest", 48, 3*unit))
	other := step("narrow rest", launch("rows", 48, 1*unit), launch("rest", 12, 3*unit))
	both := step("both narrow", launch("rows", 12, 1*unit), launch("rest", 12, 3*unit))
	f, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(dev), narrow, true)
	if err != nil || len(f.Parts) != 2 || f.Coverage != 0 || f.Scalar != 4*unit ||
		f.Parts[0].Coverage != 0.25 || f.Parts[1].Coverage != 1 || f.Parts[0].Kernel != "rows" || f.Parts[1].Scalar != 3*unit {
		t.Errorf("features of %s: %+v, %v", narrow.Name, f, err)
	}
	// The same work part for part at different shares is ordered by
	// the rates, since a part's weight is its own time.
	for _, tt := range []struct {
		a, b  kernelrank.Candidate
		ratio float64
		class string
	}{
		{narrow, full, (7.0*unit + 2) / (4.0*unit + 2), "scalar|scalar|coverage"},
		{narrow, other, (7.0*unit + 2) / (13.0*unit + 2), "scalar|scalar|coverage"},
		{narrow, both, (7.0*unit + 2) / (16.0*unit + 2), "scalar|scalar|coverage"},
		{narrow, narrow, 1, "identical"},
	} {
		v := m.Rank(d, tt.a, tt.b)
		if math.Abs(v.Ratio-tt.ratio) > 1e-12 || v.Class != tt.class {
			t.Errorf("%s against %s: ratio %g class %q (%s); want %g and %q", tt.a.Name, tt.b.Name, v.Ratio, v.Class, v.Reason, tt.ratio, tt.class)
		}
	}
	// A launch that moves its work to the other launch is not the same
	// work, though the step's totals agree.
	moved := step("moved", launch("rows", 12, 3*unit), launch("rest", 48, 1*unit))
	if v := m.Rank(d, narrow, moved); v.Class == "identical" || math.Abs(v.Ratio-(7.0*unit+2)/(13.0*unit+2)) > 1e-12 {
		t.Errorf("work moved between launches: ratio %g class %q", v.Ratio, v.Class)
	}

	// Parts of different operand precision are each priced at their own
	// rate; the step as a whole has no one precision.
	mixed := step("mixed", launch("half", 48, 0), launch("brain", 48, 0))
	mixed.Launches[0].Work = &kernelrank.Work{TensorFLOPs: unit, TensorPrecision: cudaroofline.FP16Tensor, Derivation: "test"}
	mixed.Launches[1].Work = &kernelrank.Work{TensorFLOPs: unit, TensorPrecision: cudaroofline.BF16Tensor, Derivation: "test"}
	mixed.Work.TensorFLOPs = 2 * unit
	mm := *m
	mm.Tensor = map[cudaroofline.Precision]kernelrank.Rate{
		cudaroofline.FP16Tensor: {NsPerUnit: 2, Basis: kernelrank.CorpusFit, Note: "test"},
		cudaroofline.BF16Tensor: {NsPerUnit: 5, Basis: kernelrank.CorpusFit, Note: "test"},
	}
	if v, err := mm.Predict(d, mixed); err != nil || v != 7*unit+2 {
		t.Errorf("two precisions: %g, %v; want %d", v, err, 7*unit+2)
	}
	if f, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(dev), mixed, true); err != nil || f.Precision != "" || f.Tensor != 2*unit {
		t.Errorf("two precisions: precision %q tensor %g, %v; want none and %d", f.Precision, f.Tensor, err, 2*unit)
	}
	delete(mm.Tensor, cudaroofline.BF16Tensor)
	if _, err := mm.Predict(d, mixed); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), string(cudaroofline.BF16Tensor)) {
		t.Errorf("a part with no rate: %v; want ErrUnknown naming %s", err, cudaroofline.BF16Tensor)
	}
}

// TestCalibrateSkipsParts checks that no rate is fitted from a candidate
// priced in parts: its time is a sum over shares, not one rate's.
func TestCalibrateSkipsParts(t *testing.T) {
	dev := gb10Device(t)
	zero := 0
	launch := func(grid uint32, own bool) kernelrank.Launch {
		l := kernelrank.Launch{Kernel: "piece", Count: 1, Grid: [3]uint32{grid, 1, 1}, Block: [3]uint32{128, 1, 1},
			Registers: &zero, StaticShared: &zero, FrameBytes: &zero}
		if own {
			l.Work = &kernelrank.Work{ScalarFLOPs: 1000, Derivation: "test"}
		}
		return l
	}
	cand := func(name string, ns int64, ls ...kernelrank.Launch) kernelrank.Candidate {
		return kernelrank.Candidate{Name: name, Split: kernelrank.Fit, Launches: ls,
			Work:    kernelrank.Work{ScalarFLOPs: 1000 * float64(len(ls)), Derivation: "test"},
			Samples: []kernelrank.Sample{{Ns: ns}, {Ns: ns}, {Ns: ns}}}
	}
	ds := []kernelrank.Decision{{ID: "d", Experiment: "d", Device: dev, Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum},
		Candidates: []kernelrank.Candidate{
			cand("one", 4000, launch(48, false)),
			// Read as one part at any single share this would be a
			// faster scalar rate than the candidate above shows.
			cand("parts", 2000, launch(12, true), launch(48, true)),
		}}}
	m := kernelrank.Calibrate(dev.Product, ds, true)
	if m.Scalar.NsPerUnit != 4 || !strings.Contains(m.Scalar.Note, "d/one") {
		t.Errorf("scalar rate %+v; want 4 ns from d/one", m.Scalar)
	}
}

// TestLaunchWorkRecord checks the record of work per launch: every launch
// or none, each derived, summing to the candidate's.
func TestLaunchWorkRecord(t *testing.T) {
	b, err := os.ReadFile("testdata/synthetic.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	line, _, _ := strings.Cut(string(b), "\n")
	work := func(read float64, derivation string) map[string]any {
		return map[string]any{"read_bytes": read, "write_bytes": 0, "working_set_bytes": read, "tensor_flops": 0,
			"scalar_flops": 0, "access": "sweep", "derivation": derivation}
	}
	for _, tt := range []struct {
		name string
		work []map[string]any // of the first candidate's two launches
		want string           // empty: accepted
	}{
		{"none", nil, ""},
		{"both", []map[string]any{work(4e8, "invented"), work(6e8, "invented")}, ""},
		{"one of two", []map[string]any{work(1e9, "invented"), nil}, "1 of 2 launches"},
		{"short", []map[string]any{work(4e8, "invented"), work(5e8, "invented")}, "does not sum"},
		{"over", []map[string]any{work(6e8, "invented"), work(6e8, "invented")}, "does not sum"},
		{"underived", []map[string]any{work(4e8, ""), work(6e8, "invented")}, "no derivation"},
	} {
		var d map[string]any
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		ls := d["candidates"].([]any)[0].(map[string]any)["launches"].([]any)
		if len(ls) != 2 {
			t.Fatalf("first candidate has %d launches, want 2", len(ls))
		}
		for i, w := range tt.work {
			if w != nil {
				ls[i].(map[string]any)["work"] = w
			}
		}
		out, err := json.Marshal(d)
		if err != nil {
			t.Fatal(err)
		}
		ds, err := kernelrank.Read(strings.NewReader(string(out)))
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%s: %v", tt.name, err)
		case tt.want == "" && (ds[0].Candidates[0].Launches[0].Work != nil) != (tt.work != nil):
			t.Errorf("%s: work of the first launch read as %v", tt.name, ds[0].Candidates[0].Launches[0].Work)
		case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
			t.Errorf("%s: %v; want an error containing %q", tt.name, err, tt.want)
		}
	}
}
