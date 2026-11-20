package receipt

import (
	"strings"
	"testing"
)

// honestRun returns the ParityRun a faithful runner would return for the
// fixture: fresh outputs equal to the pinned ones, every call.
func (f *fixture) honestRun() *ParityRun {
	enc := func(name string, d DType, shape []int64, v []float64) Tensor {
		data, err := EncodeF64(d, v)
		if err != nil {
			f.t.Fatal(err)
		}
		return Tensor{Name: name, DType: d, Shape: shape, Data: data}
	}
	run := &ParityRun{Device: ParityDevice{Name: "Test GPU"}, Driver: f.ev.candidate.DriverSHA256,
		Oracles:  map[string]map[string][]Tensor{"fp64_spec": {}, "upstream_reference": {}},
		Subjects: map[string]map[string]map[int][]Tensor{"candidate": {}, "carbon": {}},
		Ports:    map[string]bool{}}
	for _, id := range fxCases {
		run.Oracles["fp64_spec"][id] = []Tensor{enc("o", DTypeF64, fxShape, f.o[id]), enc("topk_margin", DTypeF64, fxShape[:3], f.margin[id])}
		run.Oracles["upstream_reference"][id] = []Tensor{enc("o", DTypeBF16, fxShape, f.author[id])}
		run.Subjects["candidate"][id] = map[int][]Tensor{1: {enc("o", DTypeBF16, fxShape, f.cand[id])}, 2: {enc("o", DTypeBF16, fxShape, f.cand2[id])}}
		run.Subjects["carbon"][id] = map[int][]Tensor{1: {enc("o", DTypeBF16, fxShape, f.ctl[id])}, 2: {enc("o", DTypeBF16, fxShape, f.ctl[id])}}
	}
	return run
}

func TestRerunHonestRefutes(t *testing.T) {
	f := newFixture(t)
	res, err := checkRerun(f.ev, f.b, f.honestRun())
	if err != nil {
		t.Fatal(err)
	}
	if d := disagreements(res); d != nil {
		t.Errorf("honest re-run disagrees: %v", d)
	}
	if !hasField(res, "parity.refutes.s0/stress") || !hasField(res, "parity.controls.carbon.s0/stress") || !hasField(res, "oracles.fp64_spec.s0/stress.topk_margin") {
		t.Errorf("missing checks: %v", fields(res))
	}
}

func hasField(res []FieldResult, f string) bool {
	for _, r := range res {
		if r.Field == f {
			return true
		}
	}
	return false
}

func fields(res []FieldResult) []string {
	var out []string
	for _, r := range res {
		out = append(out, r.Field)
	}
	return out
}

// TestRerunMutants plants the lane-B mutants of SLICE1 §12 as fake runner
// observations or producer forgeries, and checks each gives the specified
// DISAGREE field (or ERROR), and that -static cannot see the producer
// forgeries (the pinned limit of recomputed).
func TestRerunMutants(t *testing.T) {
	tests := []struct {
		name string
		// forge edits the fixture before it is recorded (a producer
		// forgery with consistent digests); run edits the fresh outputs.
		forge    func(f *fixture)
		run      func(f *fixture, r *ParityRun)
		want     string // a disagreeing field, or "ERROR: <text>"
		staticOK bool   // -static recomputes the forged receipt without disagreement
	}{
		{name: "M1-forged-margin", staticOK: true,
			forge: func(f *fixture) {
				// Rows 0 and 1 become ties: their failures are excluded.
				f.margin["s0/stress"][0], f.margin["s0/stress"][1] = 1e-5, 1e-5
				f.spec = func(p *Parity) { *p.Regions[1].MaxFraction = 0.5 }
			},
			run: func(f *fixture, r *ParityRun) {
				// The re-run oracle computes the true margin.
				data, _ := EncodeF64(DTypeF64, newFixture(f.t).margin["s0/stress"])
				r.Oracles["fp64_spec"]["s0/stress"][1].Data = data
			},
			want: "oracles.fp64_spec.s0/stress.topk_margin"},
		{name: "M6-control-outputs-as-candidate", staticOK: true,
			forge: func(f *fixture) {
				// The candidate truly passes; the producer records failing
				// outputs for it.
				f.spec = nil
			},
			run: func(f *fixture, r *ParityRun) {
				good := r.Subjects["carbon"]["s0/stress"]
				r.Subjects["candidate"]["s0/stress"] = map[int][]Tensor{1: good[1], 2: good[2]}
			},
			want: "parity.refutes.s0/stress"},
		{name: "M7-control-fails-on-rerun",
			run: func(f *fixture, r *ParityRun) {
				r.Subjects["carbon"]["s0/stress"][2] = r.Subjects["candidate"]["s0/stress"][2]
			},
			want: "parity.controls.carbon.s0/stress"},
		{name: "M10-env-changed-direct-path",
			run: func(f *fixture, r *ParityRun) {
				good := r.Subjects["carbon"]["s0/stress"]
				r.Subjects["candidate"]["s0/stress"] = map[int][]Tensor{1: good[1], 2: good[2]}
			},
			want: "parity.refutes.s0/stress"},
		{name: "M14-candidate-crash",
			run:  func(f *fixture, r *ParityRun) { delete(r.Subjects["candidate"]["s0/stress"], 2) },
			want: "ERROR: no outputs for subject candidate case s0/stress call 2"},
		{name: "M15-different-driver",
			run:  func(f *fixture, r *ParityRun) { r.Driver = DigestBytes([]byte("perturbing driver")) },
			want: "subjects.candidate.driver"},
		{name: "oracle-rerun-out-of-bound",
			run: func(f *fixture, r *ParityRun) {
				o := append([]float64(nil), f.o["s0/stress"]...)
				o[7] += 1e-6
				data, _ := EncodeF64(DTypeF64, o)
				r.Oracles["fp64_spec"]["s0/stress"][0].Data = data
			},
			want: "oracles.fp64_spec.s0/stress.o"},
		{name: "author-oracle-rerun-not-bitwise",
			run: func(f *fixture, r *ParityRun) {
				a := append([]float64(nil), f.author["s0/stress"]...)
				a[0] += 0.5
				data, _ := EncodeF64(DTypeBF16, a)
				r.Oracles["upstream_reference"]["s0/stress"][0].Data = data
			},
			want: "oracles.upstream_reference.s0/stress.o"},
		{name: "margin-crosses-threshold-within-bound",
			forge: func(f *fixture) { f.margin["s0/stress"][5] = 1e-4 + 5e-13 },
			run: func(f *fixture, r *ParityRun) {
				m := append([]float64(nil), f.margin["s0/stress"]...)
				m[5] = 1e-4 - 4e-13 // within rerun_bound 1e-12, now a tie
				data, _ := EncodeF64(DTypeF64, m)
				r.Oracles["fp64_spec"]["s0/stress"][1].Data = data
			},
			want: "parity.masks.ties.s0/stress"},
		{name: "refuted-case-passes-author-oracle",
			run: func(f *fixture, r *ParityRun) {
				data, _ := EncodeF64(DTypeBF16, f.cand["s0/stress"])
				r.Oracles["upstream_reference"]["s0/stress"][0].Data = data
			},
			want: "parity.refutes.s0/stress"},
		{name: "port-not-reapplied",
			forge: func(f *fixture) {
				f.ev.candidate.Port = &Port{Reason: "arch", Edits: []PortEdit{{Line: 1, Old: "a", New: "b"}}}
			},
			run:  func(f *fixture, r *ParityRun) { r.Ports["candidate"] = false },
			want: "subjects.candidate.port"},
	}
	for _, tt := range tests {
		f := newFixture(t)
		if tt.forge != nil {
			tt.forge(f)
			port := f.ev.candidate.Port
			f.build()
			f.ev.candidate.Port = port
		}
		if tt.staticOK {
			if _, res := f.static(); disagreements(res) != nil {
				t.Errorf("%s: -static disagrees on a consistently forged receipt: %v", tt.name, disagreements(res))
			}
		}
		run := f.honestRun()
		tt.run(f, run)
		res, err := checkRerun(f.ev, f.b, run)
		if want, ok := strings.CutPrefix(tt.want, "ERROR: "); ok {
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("%s: err = %v, want ERROR %q", tt.name, err, want)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		d := disagreements(res)
		if !containsStr(d, tt.want) {
			t.Errorf("%s: disagreements %v, want %s", tt.name, d, tt.want)
		}
		if tt.name == "margin-crosses-threshold-within-bound" && containsStr(d, "oracles.fp64_spec.s0/stress.topk_margin") {
			t.Errorf("%s: margin within rerun_bound reported out of bound", tt.name)
		}
	}
}

func containsStr(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}
