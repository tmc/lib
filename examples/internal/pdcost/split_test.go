package pdcost

import (
	"crypto/sha256"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"
)

// planted is the per-op cost the synthetic captures are drawn from.
var planted = map[string]Coefficients{
	"attention": {0.20, 0.010, 0.0020, 0.00005},
	"gemm":      {0.50, 0.020, 0.0040, 0.00001},
}

// plantedNoise is the uniform relative noise on each measured op time.
const plantedNoise = 0.01

// synthetic returns a capture of cfg with every combination of the given
// compositions. Each op costs planted times scale(cfg), with seeded noise.
func synthetic(cfg Config, decode, prompt, context []int, scale func(Config) float64) ConfigCapture {
	sum := sha256.Sum256([]byte(cfg.Name))
	c := Capture{Provenance: Provenance{
		Kind: MeasurementSynthetic, Commit: "synthetic", GPU: "test-gpu", Driver: "synthetic", Workload: "split-" + cfg.Name,
		Shape:   Shape{ConfigSHA256: strings.Repeat("b", 64), Model: "test-model", DType: "bf16", Layers: 1, KVHeads: 1, HeadDim: 1, ElementBytes: 2},
		Sources: []Source{{"synthetic-" + cfg.Name, fmt.Sprintf("%x", sum)}},
	}}
	r := rand.New(rand.NewPCG(uint64(sum[0]), uint64(sum[1])))
	k := 1.0
	if scale != nil {
		k = scale(cfg)
	}
	for _, d := range decode {
		for _, p := range prompt {
			for _, ctx := range context {
				if d+p == 0 {
					continue
				}
				comp := Composition{d, p, ctx}
				s := Sample{ID: fmt.Sprintf("%d/%d/%d", d, p, ctx), Composition: comp, HostMS: .1, OpMS: map[string]float64{}}
				s.StepMS = s.HostMS + .02
				for _, op := range opNames(planted) {
					v := k * eval(planted[op], vector(comp)) * (1 + plantedNoise*(2*r.Float64()-1))
					s.OpMS[op] = v
					s.StepMS += v
				}
				c.Samples = append(c.Samples, s)
			}
		}
	}
	return ConfigCapture{Config: cfg, Capture: c}
}

func axis(name string, v float64) map[string]float64 { return map[string]float64{name: v} }

type splitCase struct {
	name     string
	split    Split
	captures []ConfigCapture
	outside  []string // held-out configurations expected in the outside column
}

// requiredSplits are the lane's fixed whole-configuration splits, on
// synthetic captures whose per-op cost does not depend on the configuration.
func requiredSplits() []splitCase {
	ctx := []int{512, 1024}
	layout := func(name string, f float64) ConfigCapture {
		return synthetic(Config{Name: name, Axes: axis("prefill_sm_fraction", f)}, []int{1, 2, 4, 8, 16}, []int{0, 256}, ctx, nil)
	}
	topo := func(name string) ConfigCapture {
		return synthetic(Config{Name: name, Labels: map[string]string{"topology": name}}, []int{1, 4, 16}, []int{0, 256}, ctx, nil)
	}
	chunk := func(name string, n int) ConfigCapture {
		return synthetic(Config{Name: name, Axes: axis("chunk_tokens", float64(n))}, []int{1, 4, 16}, []int{0, n}, ctx, nil)
	}
	conc := func(name string, decode ...int) ConfigCapture {
		n := decode[len(decode)-1]
		return synthetic(Config{Name: name, Axes: axis("concurrency", float64(n))}, decode, []int{0, 128}, ctx, nil)
	}
	return []splitCase{
		{"layout", Split{Name: "layout", Fit: []string{"gc25", "gc50"}, HeldOut: []string{"gc33"}},
			[]ConfigCapture{layout("gc25", .25), layout("gc50", .5), layout("gc33", .33)}, nil},
		{"topology", Split{Name: "topology", Fit: []string{"tp1", "pd"}, HeldOut: []string{"mixed_x2"}},
			[]ConfigCapture{topo("tp1"), topo("pd"), topo("mixed_x2")}, []string{"mixed_x2"}},
		{"chunk", Split{Name: "chunk", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk1024"}},
			[]ConfigCapture{chunk("chunk512", 512), chunk("chunk2048", 2048), chunk("chunk1024", 1024)}, nil},
		{"concurrency", Split{Name: "concurrency", Fit: []string{"c4", "c64"}, HeldOut: []string{"c16"}},
			[]ConfigCapture{conc("c4", 1, 2, 4), conc("c64", 16, 32, 64), conc("c16", 4, 8, 16)}, nil},
	}
}

func TestFitSplitRecoversPlantedCost(t *testing.T) {
	// Tolerances for 1% op noise: each predicted op within 2% of the planted
	// noise-free cost, and held-out step error median 2% and p90 3%.
	const opTol, medianTol, p90Tol = 2, 2, 3
	for _, tc := range requiredSplits() {
		t.Run(tc.name, func(t *testing.T) {
			m, err := FitSplit(tc.split, tc.captures, []int{64})
			if err != nil {
				t.Fatal(err)
			}
			for _, cc := range tc.captures[2:] {
				bound, err := m.At(cc.Config)
				if err != nil {
					t.Fatal(err)
				}
				for _, s := range cc.Capture.Samples {
					pred, err := bound.Predict(s.Composition)
					if err != nil {
						t.Fatal(err)
					}
					for op, coeff := range planted {
						want := eval(coeff, vector(s.Composition))
						if e := math.Abs(pred.OpMS[op]-want) / want * 100; e > opTol {
							t.Errorf("%s %s %v: predicted %g, planted %g (%.2f%%)", cc.Config.Name, op, s.Composition, pred.OpMS[op], want, e)
						}
					}
				}
			}
			r, err := m.EvaluateSplit(tc.captures)
			if err != nil {
				t.Fatal(err)
			}
			var outside []string
			for _, cr := range r.Outside {
				outside = append(outside, cr.Config)
			}
			if !reflect.DeepEqual(outside, tc.outside) {
				t.Fatalf("outside column %v, want %v", outside, tc.outside)
			}
			if got := len(r.Inside) + len(r.Outside); got != len(tc.split.HeldOut) {
				t.Fatalf("scored %d of %d held-out configurations", got, len(tc.split.HeldOut))
			}
			for _, cr := range append(r.Inside, r.Outside...) {
				if cr.Steps.Samples == 0 {
					t.Fatalf("%s: no steps scored", cr.Config)
				}
				t.Logf("%s: step error median %.2f%% p90 %.2f%% out of range %q", cr.Config, cr.StepMedianPercent, cr.StepP90Percent, cr.OutOfRange)
				if cr.StepMedianPercent > medianTol || cr.StepP90Percent > p90Tol {
					t.Errorf("%s: step error median %.2f%% p90 %.2f%%", cr.Config, cr.StepMedianPercent, cr.StepP90Percent)
				}
			}
			if r.SHA256 != tc.split.SHA256() || m.Split.SHA256() != tc.split.SHA256() {
				t.Fatal("split not recorded")
			}
		})
	}
}

// TestShuffledSpanControl fits the same splits with measurements shuffled
// across steps. The control must fit, and must miss the lane's 10% median
// threshold on every held-out configuration.
func TestShuffledSpanControl(t *testing.T) {
	for _, tc := range requiredSplits() {
		t.Run(tc.name, func(t *testing.T) {
			captures := append([]ConfigCapture(nil), tc.captures...)
			for i := range captures[:2] {
				captures[i].Capture = Shuffled(captures[i].Capture, uint64(i+1))
			}
			m, err := FitSplit(tc.split, captures, []int{64})
			if err != nil {
				t.Fatalf("shuffled control did not fit: %v", err)
			}
			r, err := m.EvaluateSplit(captures)
			if err != nil {
				t.Fatal(err)
			}
			all := append(r.Inside, r.Outside...)
			if len(all) != len(tc.split.HeldOut) {
				t.Fatalf("scored %d of %d held-out configurations", len(all), len(tc.split.HeldOut))
			}
			for _, cr := range all {
				t.Logf("%s: shuffled step error median %.2f%% p90 %.2f%%", cr.Config, cr.StepMedianPercent, cr.StepP90Percent)
				if cr.StepMedianPercent <= 10 {
					t.Errorf("%s: shuffled control reached %.2f%% median step error", cr.Config, cr.StepMedianPercent)
				}
			}
		})
	}
}

func TestShuffledKeepsCompositions(t *testing.T) {
	c := requiredSplits()[0].captures[0].Capture
	s := Shuffled(c, 1)
	moved := 0
	for i := range c.Samples {
		if s.Samples[i].ID != c.Samples[i].ID || s.Samples[i].Composition != c.Samples[i].Composition {
			t.Fatal("shuffle moved a composition")
		}
		if s.Samples[i].StepMS != c.Samples[i].StepMS {
			moved++
		}
	}
	if moved < len(c.Samples)/2 {
		t.Fatalf("shuffle moved %d of %d measurements", moved, len(c.Samples))
	}
	if err := validateCapture(s); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s.Provenance.Workload, "shuffled") {
		t.Fatal("shuffled capture not marked")
	}
}

// TestOutOfRangeFlag plants a held-out chunk size outside the fitted range.
// It must be flagged, scored in the outside column, and its predictions
// marked extrapolated, also through an Evaluator.
func TestOutOfRangeFlag(t *testing.T) {
	tc := requiredSplits()[2]
	far := synthetic(Config{Name: "chunk4096", Axes: axis("chunk_tokens", 4096)}, []int{1, 4, 16}, []int{0, 1024}, []int{512, 1024}, nil)
	tc.split.HeldOut = append(tc.split.HeldOut, "chunk4096")
	tc.captures = append(tc.captures, far)
	m, err := FitSplit(tc.split, tc.captures, []int{64})
	if err != nil {
		t.Fatal(err)
	}
	r, err := m.EvaluateSplit(tc.captures)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Inside) != 1 || r.Inside[0].Config != "chunk1024" || len(r.Outside) != 1 || r.Outside[0].Config != "chunk4096" {
		t.Fatalf("columns: inside %+v outside %+v", r.Inside, r.Outside)
	}
	if want := []string{"axis chunk_tokens=4096 outside [512, 2048]"}; !reflect.DeepEqual(r.Outside[0].OutOfRange, want) {
		t.Fatalf("out of range %q, want %q", r.Outside[0].OutOfRange, want)
	}
	if r.OutsideSteps.Configs != 1 || r.OutsideSteps.Steps == 0 || r.InsideSteps.Configs != 1 || r.InsideSteps.Steps == 0 {
		t.Fatalf("summaries: inside %+v outside %+v", r.InsideSteps, r.OutsideSteps)
	}
	bound, err := m.At(far.Config)
	if err != nil {
		t.Fatal(err)
	}
	e, err := bound.Evaluator()
	if err != nil {
		t.Fatal(err)
	}
	// This composition is inside every band; only the configuration is out.
	pred, err := e.Predict(Composition{4, 0, 512})
	if err != nil || !pred.Extrapolated {
		t.Fatalf("out-of-range configuration prediction %+v, %v", pred, err)
	}
	inside, err := m.At(tc.captures[2].Config)
	if err != nil {
		t.Fatal(err)
	}
	if pred, err := inside.Predict(Composition{4, 0, 512}); err != nil || pred.Extrapolated {
		t.Fatalf("in-range configuration prediction %+v, %v", pred, err)
	}
}

// TestCompositionOutsideFit holds out a configuration inside the fitted
// range whose steps reach decode rows no fitted configuration ran. It is
// scored in the outside column.
func TestCompositionOutsideFit(t *testing.T) {
	tc := requiredSplits()[2]
	wide := synthetic(Config{Name: "chunk1024wide", Axes: axis("chunk_tokens", 1024)}, []int{1, 4, 32}, []int{0, 1024}, []int{512, 1024}, nil)
	tc.split.HeldOut = []string{"chunk1024wide"}
	tc.captures = append(tc.captures[:2], wide)
	m, err := FitSplit(tc.split, tc.captures, []int{64})
	if err != nil {
		t.Fatal(err)
	}
	r, err := m.EvaluateSplit(tc.captures)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Inside) != 0 || len(r.Outside) != 1 {
		t.Fatalf("columns: inside %+v outside %+v", r.Inside, r.Outside)
	}
	if got, want := r.Outside[0].OutOfRange, []string{"4 steps outside the fitted composition range"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("out of range %q, want %q", got, want)
	}
}

func TestConfigRangeOutside(t *testing.T) {
	r, err := newRange([]Config{
		{Name: "a", Labels: map[string]string{"topology": "tp1"}, Axes: map[string]float64{"chunk_tokens": 512}},
		{Name: "b", Labels: map[string]string{"topology": "pd"}, Axes: map[string]float64{"chunk_tokens": 2048}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name   string
		labels map[string]string
		axes   map[string]float64
		want   []string
	}{
		{"inside", map[string]string{"topology": "pd"}, map[string]float64{"chunk_tokens": 1024}, nil},
		{"lower bound", map[string]string{"topology": "tp1"}, map[string]float64{"chunk_tokens": 512}, nil},
		{"unseen label", map[string]string{"topology": "mixed_x2"}, map[string]float64{"chunk_tokens": 1024}, []string{"label topology=mixed_x2 not fitted"}},
		{"above", map[string]string{"topology": "pd"}, map[string]float64{"chunk_tokens": 2049}, []string{"axis chunk_tokens=2049 outside [512, 2048]"}},
		{"below", map[string]string{"topology": "pd"}, map[string]float64{"chunk_tokens": 256}, []string{"axis chunk_tokens=256 outside [512, 2048]"}},
		{"missing", nil, nil, []string{"axis chunk_tokens missing", "label topology missing"}},
		{"extra", map[string]string{"topology": "pd", "fabric": "pcie"}, map[string]float64{"chunk_tokens": 1024, "concurrency": 16}, []string{"axis concurrency not fitted", "label fabric not fitted"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := r.Outside(Config{Name: "x", Labels: tt.labels, Axes: tt.axes}); !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("Outside = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestInterpolatedAxis plants a layout effect: every op scales with the
// inverse decode share 1/(1-f). Interpolating over that axis recovers the
// held-out layout; pooling the two layouts does not.
func TestInterpolatedAxis(t *testing.T) {
	scale := func(c Config) float64 { return c.Axes["decode_sm_inverse"] }
	layout := func(name string, f float64) ConfigCapture {
		cfg := Config{Name: name, Axes: map[string]float64{"decode_sm_inverse": 1 / (1 - f)}}
		return synthetic(cfg, []int{1, 2, 4, 8, 16}, []int{0, 256}, []int{512, 1024}, scale)
	}
	captures := []ConfigCapture{layout("gc25", .25), layout("gc50", .5), layout("gc33", 1.0/3)}
	split := Split{Name: "layout", Fit: []string{"gc25", "gc50"}, HeldOut: []string{"gc33"}}
	for _, tt := range []struct {
		interpolate []string
		ok          bool
	}{
		{[]string{"decode_sm_inverse"}, true},
		{nil, false},
	} {
		split.Interpolate = tt.interpolate
		m, err := FitSplit(split, captures, []int{64})
		if err != nil {
			t.Fatal(err)
		}
		r, err := m.EvaluateSplit(captures)
		if err != nil {
			t.Fatal(err)
		}
		if len(r.Inside) != 1 {
			t.Fatalf("interpolate %v: inside %+v outside %+v", tt.interpolate, r.Inside, r.Outside)
		}
		t.Logf("interpolate %v: median step error %.2f%%", tt.interpolate, r.Inside[0].StepMedianPercent)
		if got := r.Inside[0].StepMedianPercent; (got <= 2) != tt.ok {
			t.Errorf("interpolate %v: median step error %.2f%%", tt.interpolate, got)
		}
	}
	split.Interpolate = []string{"decode_sm_inverse"}
	m, err := FitSplit(split, captures, []int{64})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Predict(Composition{1, 0, 512}); err == nil {
		t.Fatal("unbound interpolated model predicted")
	}
	if _, err := m.Evaluator(); err == nil {
		t.Fatal("unbound interpolated model gave an Evaluator")
	}
	if got := len(m.Pieces[0].Corners); got != 2 {
		t.Fatalf("%d corners, want 2", got)
	}
}

func TestSplitRejects(t *testing.T) {
	base := requiredSplits()[2]
	renamed := base.captures[0]
	renamed.Config.Name = "copy"
	renamed.Config.Axes = axis("chunk_tokens", 1024)
	renamed.Capture.Provenance.Sources = []Source{{"other", strings.Repeat("d", 64)}}
	for _, tt := range []struct {
		name     string
		split    Split
		captures []ConfigCapture
		want     string
	}{
		{"unassigned", Split{Name: "s", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk1024"}}, append(base.captures, renamed), "not in split"},
		{"overlap", Split{Name: "s", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk2048"}}, base.captures[:2], "repeated"},
		{"missing", Split{Name: "s", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk1024"}}, base.captures[:2], "no capture"},
		{"no held-out", Split{Name: "s", Fit: []string{"chunk512", "chunk2048"}}, base.captures[:2], "held-out"},
		{"constant axis", Split{Name: "s", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"chunk1024"}, Interpolate: []string{"concurrency"}}, base.captures, "must vary"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := FitSplit(tt.split, tt.captures, []int{64}); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("FitSplit error %v, want %q", err, tt.want)
			}
		})
	}
	// A fit configuration's steps relabelled as a held-out one are leakage.
	split := Split{Name: "s", Fit: []string{"chunk512", "chunk2048"}, HeldOut: []string{"copy"}}
	captures := []ConfigCapture{base.captures[0], base.captures[1], renamed}
	m, err := FitSplit(split, captures, []int{64})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.EvaluateSplit(captures); err == nil || !strings.Contains(err.Error(), "used for training") {
		t.Fatalf("EvaluateSplit accepted leaked steps: %v", err)
	}
}

func TestSplitModelRoundTrip(t *testing.T) {
	tc := requiredSplits()[0]
	tc.split.Interpolate = []string{"prefill_sm_fraction"}
	m, err := FitSplit(tc.split, tc.captures, []int{4, 64})
	if err != nil {
		t.Fatal(err)
	}
	for _, model := range []*Model{m, must(m.At(tc.captures[2].Config))} {
		var b strings.Builder
		if err := Write(&b, model); err != nil {
			t.Fatal(err)
		}
		got, err := Read(strings.NewReader(b.String()))
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, model) {
			t.Fatal("round trip changed the model")
		}
	}
	bound := must(m.At(tc.captures[2].Config))
	bound.OutOfRange = []string{"forged"}
	if err := bound.validate(); err == nil {
		t.Fatal("accepted an out-of-range record that does not match its configuration")
	}
}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}
