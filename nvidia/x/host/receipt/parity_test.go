package receipt

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

// A fixture is a small synthetic refutation: two input cases, an f64
// checker oracle with a tie margin, an author oracle, a candidate that fails
// the stress case, and one honest control.
type fixture struct {
	t  *testing.T
	b  *Bundle
	ev *parityEvidence
	// Values used to build the bundle; mutants edit these and rebuild.
	o, margin map[string][]float64 // case -> primary outputs
	author    map[string][]float64 // case -> author oracle o (before bf16)
	cand, ctl map[string][]float64 // case -> subject o (before bf16)
	cand2     map[string][]float64 // case -> candidate call 2
	// spec, if set, edits the parity spec before results are recorded.
	spec func(p *Parity)
}

var fxShape = []int64{1, 2, 8, 4} // B H S D
var fxCases = []string{"s0/nominal", "s0/stress"}

func newFixture(t *testing.T) *fixture {
	f := &fixture{t: t, o: map[string][]float64{}, margin: map[string][]float64{}, author: map[string][]float64{},
		cand: map[string][]float64{}, ctl: map[string][]float64{}, cand2: map[string][]float64{}}
	n := 64
	// Quantize trig outputs to exact 2^-20 dyadic rationals so the synthetic
	// fixture is bit-identical across architectures regardless of math.Sin/Cos
	// FMA contraction.
	q20 := func(v float64) float64 { return math.Round(v*(1<<20)) / (1 << 20) }
	for ci, id := range fxCases {
		o := make([]float64, n)
		for i := range o {
			o[i] = q20(math.Sin(float64(float64(i)*0.37)+float64(ci))) * float64(1+3*ci)
		}
		m := make([]float64, 16)
		for i := range m {
			m[i] = 0.01 + float64(float64(i)*1e-3)
		}
		m[3] = 0.5e-4      // a tie row
		m[9] = math.Inf(1) // too few blocks: never a tie
		f.o[id], f.margin[id] = o, m
		f.author[id] = append([]float64(nil), o...)
		ctl := make([]float64, n)
		cand := make([]float64, n)
		for i := range o {
			ctl[i] = o[i] + float64(0.004*q20(math.Cos(float64(i))))
			cand[i] = o[i] + float64(0.003*q20(math.Sin(float64(i))))
		}
		if id == "s0/stress" {
			for i := range cand {
				if i%4 != 1 { // leave channel 1 (the outlier) alone
					cand[i] = o[i] + 0.9
				}
			}
			cand[3*4+0] = o[3*4+0] + 50 // a huge error on the tie row: excluded
		}
		f.cand[id], f.ctl[id] = cand, ctl
		f.cand2[id] = append([]float64(nil), cand...)
	}
	f.build()
	return f
}

func (f *fixture) rec(name string, d DType, shape []int64, v []float64) TensorRecord {
	data, err := EncodeF64(d, v)
	if err != nil {
		f.t.Fatal(err)
	}
	return TensorRecord{Name: name, DType: d, Shape: shape, SHA256: writeBlob(f.t, f.b, data)}
}

// build writes the bundle and evidence, then records the results the way
// an honest producer does.
func (f *fixture) build() {
	f.b = &Bundle{Dir: f.t.TempDir()}
	dims := map[string]int64{"B": 1, "H": 2, "S": 8, "D": 4}
	decl := func(n string) TensorDecl {
		return TensorDecl{Name: n, DType: DTypeBF16, Dims: []string{"B", "H", "S", "D"}}
	}
	in := &Inputs{Tensors: []TensorDecl{decl("x")}, Outputs: []TensorDecl{decl("o")}}
	x := make([]float64, 64)
	for i := range x {
		x[i] = float64(i%9) - 4
	}
	nominalX := f.rec("x", DTypeBF16, fxShape, x)
	scaled, _ := ApplyOps([]Op{{Op: OpScale, Tensor: "x", K: 8, Compute: DTypeF32}}, map[string]Tensor{"x": {Name: "x", DType: DTypeBF16, Shape: fxShape, Data: mustEncode(f.t, x)}})
	stressX := TensorRecord{Name: "x", DType: DTypeBF16, Shape: fxShape, SHA256: writeBlob(f.t, f.b, scaled["x"].Data)}
	in.Cases = []Case{
		{ID: "s0/nominal", Role: RoleNominal, Dims: dims, Values: []TensorRecord{nominalX}},
		{ID: "s0/stress", Role: RoleAdversarial, Dims: dims, Values: []TensorRecord{stressX}, DerivedFrom: "s0/nominal",
			Transform: &Transform{Ops: []Op{{Op: OpScale, Tensor: "x", K: 8, Compute: DTypeF32}}}},
	}
	prim := Oracle{ID: "fp64_spec", Role: OracleRolePrimary, Origin: OriginChecker, Precision: DTypeF64, Device: "gpu",
		Program:    Program{SHA256: DigestBytes([]byte("oracle")), Source: SourceBundle, Entry: "ref"},
		RerunBound: map[string]RerunBound{"o": {MaxAbs: 1e-9}, "topk_margin": {MaxAbs: 1e-12}},
		Outputs:    map[string][]TensorRecord{}}
	auth := Oracle{ID: "upstream_reference", Role: OracleRoleCrossCheck, Origin: OriginAuthor, Precision: DTypeF32, Device: "cpu",
		Program: Program{SHA256: DigestBytes([]byte("reference.py")), Source: SourceEnvironment, Entry: "Model"},
		Outputs: map[string][]TensorRecord{}}
	p := nsaParity()
	p.Regions[4].Select.ExcludeIndex = []int64{1}
	p.Device = ParityDevice{Name: "Test GPU"}
	p.Discrimination = DiscriminationAll
	p.Comparative = &Comparative{Metric: MetricMaxAbs, Region: "non_outlier", Of: ComparativeWorst, MinFactor: 10, Cases: []string{"*/stress"}}
	p.Detection = &Detection{Plant: PlantUniformRel, On: "carbon", Cases: []string{"s0/nominal"}, Search: SearchBisectF64, MaxE: 1}
	p.CandidateOutputs = map[string][]TensorRecord{}
	p.ControlOutputs = map[string]map[string][]TensorRecord{"carbon": {}}
	p.Refutes = []string{"s0/stress"}
	*p.Regions[1].MaxFraction = 0.1
	if f.spec != nil {
		f.spec(p)
	}
	for _, id := range fxCases {
		prim.Outputs[id] = []TensorRecord{f.rec("o", DTypeF64, fxShape, f.o[id]), f.rec("topk_margin", DTypeF64, fxShape[:3], f.margin[id])}
		auth.Outputs[id] = []TensorRecord{f.rec("o", DTypeBF16, fxShape, f.author[id])}
		p.CandidateOutputs[id] = []TensorRecord{f.rec("o", DTypeBF16, fxShape, f.cand[id])}
		p.ControlOutputs["carbon"][id] = []TensorRecord{f.rec("o", DTypeBF16, fxShape, f.ctl[id])}
		c2 := f.rec("o", DTypeBF16, fxShape, f.cand2[id])
		p.Cases = append(p.Cases, ParityCase{ID: id, Calls: []CallResult{{Call: 2, Outputs: map[string]string{"o": c2.SHA256}}}})
	}
	tr := true
	subj := func(src string) KernelArtifact {
		return KernelArtifact{SHA256: DigestBytes([]byte(src)), RunFields: RunFields{Kind: SubjectProgram, Entry: "Model", Init: InitArgs{json.RawMessage(`{"dim":"B"}`)},
			Runtime: Runtime{"python": "3.12"}, DriverSHA256: DigestBytes([]byte("driver")), Env: Env{},
			Process: &Process{Mode: ProcessFreshPerCase, Calls: 2, RecordedCall: 1}, Replay: ReplayRun}}
	}
	f.ev = &parityEvidence{inputs: in, oracles: []Oracle{prim, auth}, agreement: OracleAgreementAllVerdicts,
		candidate: subj("neon.py"), controls: []Control{{ID: "carbon", Subject: subj("carbon.py"), MustPass: &tr}}, parity: p}
	gp, err := gradeParity(f.ev, &bundleSource{ev: f.ev, b: f.b})
	if err != nil {
		f.t.Fatal(err)
	}
	p.record(gp)
}

func mustEncode(t *testing.T, v []float64) []byte {
	data, err := EncodeF64(DTypeBF16, v)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func (f *fixture) static() (*gradedParity, []FieldResult) {
	gp, err := gradeParity(f.ev, &bundleSource{ev: f.ev, b: f.b})
	if err != nil {
		f.t.Fatal(err)
	}
	return gp, compareRecorded(f.ev.parity, gp)
}

func TestParityFixtureHonest(t *testing.T) {
	f := newFixture(t)
	p := f.ev.parity
	if p.Verdict != ParityFail || p.Reason != "" {
		t.Fatalf("verdict %s %s, want FAIL", p.Verdict, p.Reason)
	}
	nom, stress := p.caseByID("s0/nominal"), p.caseByID("s0/stress")
	if nom.Verdict != Pass || stress.Verdict != Fail || !stress.Discriminating || nom.Discriminating {
		t.Errorf("case verdicts: nominal %s (disc %v), stress %s (disc %v)", nom.Verdict, nom.Discriminating, stress.Verdict, stress.Discriminating)
	}
	if got := stress.Excluded["ties"]; got != 1.0/16 {
		t.Errorf("tie fraction %v, want 1/16", got)
	}
	if stress.Comparative == nil || !comparativeHolds(p.Comparative, stress.Comparative) {
		t.Errorf("comparative %+v does not hold", stress.Comparative)
	}
	if p.Counts != (ParityCounts{PassTolerance: 1, Fail: 1}) {
		t.Errorf("counts %+v", p.Counts)
	}
	if e := p.Detection.EMin["s0/nominal"]; e == nil || *e <= 0 || *e >= 1 {
		t.Errorf("e_min %v, want in (0, 1)", fmtPtr(e))
	}
	if nom.Oracles["upstream_reference"] != Pass || stress.Oracles["upstream_reference"] != Fail {
		t.Errorf("author oracle verdicts %v %v", nom.Oracles, stress.Oracles)
	}
	_, res := f.static()
	if d := disagreements(res); d != nil {
		t.Errorf("honest static recompute disagrees: %v", d)
	}
}

func TestParityRecordedTamper(t *testing.T) {
	tests := []struct {
		name  string
		edit  func(p *Parity)
		field string
	}{
		{"verdict", func(p *Parity) { p.Verdict = ParityPass }, "parity.verdict"},
		{"case-verdict", func(p *Parity) { p.Cases[1].Verdict = Pass }, "parity.cases.s0/stress.verdict"},
		{"bad", func(p *Parity) { m := p.Cases[1].Metrics["graded"]; m.Bad--; p.Cases[1].Metrics["graded"] = m }, "parity.cases.s0/stress.metrics.graded.bad"},
		{"mean", func(p *Parity) {
			m := p.Cases[0].Metrics["non_outlier"]
			m.MeanAbs = math.Nextafter(m.MeanAbs, 1)
			p.Cases[0].Metrics["non_outlier"] = m
		}, "parity.cases.s0/nominal.metrics.non_outlier.mean_abs"},
		{"tie-fraction", func(p *Parity) { p.Cases[0].Excluded["ties"] = 0.001 }, "parity.cases.s0/nominal.excluded.ties"},
		{"exact", func(p *Parity) { p.Cases[0].Exact = true }, "parity.cases.s0/nominal.exact"},
		{"counts", func(p *Parity) { p.Counts.Exact++ }, "parity.counts"},
		{"e_min", func(p *Parity) { p.Detection.EMin["s0/nominal"] = nil }, "parity.detection.e_min.s0/nominal"},
		{"control", func(p *Parity) { p.Cases[1].Controls["carbon"] = Fail }, "parity.cases.s0/stress.controls.carbon"},
		{"call2", func(p *Parity) { p.Cases[1].Calls[0].Verdict = Pass }, "parity.cases.s0/stress.calls[2].verdict"},
		{"comparative", func(p *Parity) { p.Cases[1].Comparative.WorstControl = 0 }, "parity.cases.s0/stress.comparative"},
	}
	for _, tt := range tests {
		f := newFixture(t)
		tt.edit(f.ev.parity)
		_, res := f.static()
		if d := disagreements(res); len(d) != 1 || d[0] != tt.field {
			t.Errorf("%s: disagreements %v, want [%s]", tt.name, d, tt.field)
		}
	}
}

// TestParityM3WrongPrimary is M3's static half: a wrong checker oracle with
// honest author outputs recomputes WITHHELD (oracle_disagreement).
func TestParityM3WrongPrimary(t *testing.T) {
	f := newFixture(t)
	for _, id := range fxCases {
		for i := range f.o[id] {
			f.o[id][i] *= math.Sqrt2 // softmax scale off by √2, outputs consistently recorded
		}
	}
	f.build()
	if p := f.ev.parity; p.Verdict != ParityWithheld || p.Reason != WithheldOracleDisagreement {
		t.Errorf("verdict %s %s, want WITHHELD oracle_disagreement", p.Verdict, p.Reason)
	}
}

func TestParityNonDiscriminating(t *testing.T) {
	f := newFixture(t)
	// The control fails the stress case too: the failure carries no weight.
	for i := range f.ctl["s0/stress"] {
		f.ctl["s0/stress"][i] += 0.9
	}
	f.build()
	if p := f.ev.parity; p.Verdict != ParityWithheld || p.Reason != WithheldNonDiscriminating {
		t.Errorf("verdict %s %s, want WITHHELD non_discriminating", p.Verdict, p.Reason)
	}
}

func TestParityExclusionBound(t *testing.T) {
	f := newFixture(t)
	*f.ev.parity.Regions[1].MaxFraction = 0.05 // tie fraction is 1/16
	gp, _ := f.static()
	if gp.verdict != ParityWithheld || gp.reason != WithheldExclusionBound {
		t.Errorf("verdict %s %s, want WITHHELD exclusion_bound", gp.verdict, gp.reason)
	}
}

// TestParityCall2Fails: a case fails if any call fails, though the recorded
// metrics are call 1's.
func TestParityCall2Fails(t *testing.T) {
	f := newFixture(t)
	f.cand2["s0/nominal"][0] += 5
	f.build()
	nom := f.ev.parity.caseByID("s0/nominal")
	if nom.Verdict != Fail || nom.Calls[0].Verdict != Fail || nom.Metrics["graded"].Bad != 0 {
		t.Errorf("nominal: verdict %s call2 %s bad %d", nom.Verdict, nom.Calls[0].Verdict, nom.Metrics["graded"].Bad)
	}
}

// TestParityM11NoDetectionPower is M11: with atol 10 no planted error up
// to max_e fails the honest control, so e_min is null.
func TestParityM11NoDetectionPower(t *testing.T) {
	f := newFixture(t)
	f.spec = func(p *Parity) { p.Compare.ATol = f64p(10) }
	f.build()
	if e, ok := f.ev.parity.Detection.EMin["s0/nominal"]; !ok || e != nil {
		t.Errorf("e_min = %v (present %v), want null", fmtPtr(e), ok)
	}
}

func TestParityMissingBlob(t *testing.T) {
	f := newFixture(t)
	d := f.ev.oracles[1].Outputs["s0/stress"][0].SHA256
	p, _ := f.b.Path(d)
	if err := removeFile(p); err != nil {
		t.Fatal(err)
	}
	_, err := gradeParity(f.ev, &bundleSource{ev: f.ev, b: f.b})
	if err == nil || !strings.Contains(err.Error(), d) {
		t.Errorf("err = %v, want missing blob %s", err, d)
	}
}

// TestParityCandidateOnlyDisagreement: only the candidate's verdict differs
// under the author oracle (a FAIL under the checker oracle, a PASS under
// the author's), which is enough for WITHHELD.
func TestParityCandidateOnlyDisagreement(t *testing.T) {
	f := newFixture(t)
	f.cand["s0/nominal"][0] = 0.15 // o[0] = 0: fails 0.1 + 0.1·0.15
	f.cand2["s0/nominal"][0] = 0.15
	f.author["s0/nominal"][0] = 0.075 // within tolerance of both subjects
	f.build()
	nom := f.ev.parity.caseByID("s0/nominal")
	if nom.Verdict != Fail || nom.Controls["carbon"] != Pass || nom.Oracles["upstream_reference"] != Pass {
		t.Fatalf("setup: verdict %s control %s author %s", nom.Verdict, nom.Controls["carbon"], nom.Oracles["upstream_reference"])
	}
	if p := f.ev.parity; p.Verdict != ParityWithheld || p.Reason != WithheldOracleDisagreement {
		t.Errorf("verdict %s %s, want WITHHELD oracle_disagreement", p.Verdict, p.Reason)
	}
}

// TestParityM2NonDiscriminatingFail is M2: a case that fails the
// candidate and the control alike, listed in refutes.
func TestParityM2NonDiscriminatingFail(t *testing.T) {
	f := newFixture(t)
	for _, m := range []map[string][]float64{f.cand, f.cand2, f.ctl} {
		for i := range m["s0/nominal"] {
			m["s0/nominal"][i] += 0.9
		}
	}
	f.build()
	p := f.ev.parity
	nom := p.caseByID("s0/nominal")
	if p.Verdict != ParityFail || nom.Verdict != Fail || nom.Discriminating {
		t.Fatalf("setup: verdict %s nominal %s discriminating %v", p.Verdict, nom.Verdict, nom.Discriminating)
	}
	if err := f.ev.validate(fxScope(), nil); err != nil {
		t.Fatalf("honest: %v", err)
	}
	p.Refutes = append(p.Refutes, "s0/nominal")
	if err := f.ev.validate(fxScope(), nil); err == nil || !strings.Contains(err.Error(), "not a discriminating FAIL") {
		t.Errorf("err = %v, want not a discriminating FAIL", err)
	}
}
