package receipt

import (
	"encoding/json"
	"strings"
	"testing"
)

func fxScope() *ClaimScope {
	return &ClaimScope{CasesOnly: true, ProcessModel: ProcessFreshPerCase, Statement: "covers the listed cases only"}
}

func TestParityValidateHonest(t *testing.T) {
	f := newFixture(t)
	if err := f.ev.validate(fxScope(), &Claim{Relation: RelationAuthorContractPlusAdversarial, Value: 1.35}); err != nil {
		t.Fatal(err)
	}
}

// TestParityValidateMutants plants the Validate-caught mutants of SLICE1
// §12 (M2, M8, M9, M12, M13) and the lane-A Go-code mutants that Validate
// guards, and checks each is rejected with a message naming the rule.
func TestParityValidateMutants(t *testing.T) {
	tests := []struct {
		name string
		edit func(f *fixture) *ClaimScope
		want string
	}{
		{"M2-non-discriminating-in-refutes", func(f *fixture) *ClaimScope {
			f.ev.parity.Refutes = append(f.ev.parity.Refutes, "s0/nominal")
			return fxScope()
		}, "not a discriminating FAIL"},
		{"M8-cross-check-dropped", func(f *fixture) *ClaimScope {
			f.ev.parity.Cases[1].Oracles = nil
			return fxScope()
		}, "no verdict for cross-check oracle"},
		{"M9-must-pass-false", func(f *fixture) *ClaimScope {
			no := false
			f.ev.controls[0].MustPass = &no
			return fxScope()
		}, "must_pass true"},
		{"M9-must-pass-absent", func(f *fixture) *ClaimScope {
			f.ev.controls[0].MustPass = nil
			return fxScope()
		}, "must_pass true"},
		{"M9-comparative-case-not-refuted", func(f *fixture) *ClaimScope {
			f.ev.parity.Comparative.Cases = []string{"*/stress", "*/nominal"}
			return fxScope()
		}, "is not in refutes"},
		{"M12-exact-with-bad", func(f *fixture) *ClaimScope {
			f.ev.parity.Cases[1].Exact = true
			return fxScope()
		}, "exact with bad"},
		{"M13-pass-on-run-only", func(f *fixture) *ClaimScope {
			p := f.ev.parity
			p.Verdict, p.Refutes = ParityPass, nil
			return fxScope()
		}, "forbidden for a run-only candidate"},
		{"control-is-reference", func(f *fixture) *ClaimScope {
			p := f.ev.parity
			p.ControlOutputs["carbon"]["s0/nominal"] = f.ev.oracles[1].Outputs["s0/nominal"]
			return fxScope()
		}, "output is oracle upstream_reference"},
		{"control-is-oracle-program", func(f *fixture) *ClaimScope {
			f.ev.controls[0].Subject.SHA256 = f.ev.oracles[1].Program.SHA256
			return fxScope()
		}, "program"},
		{"no-author-oracle", func(f *fixture) *ClaimScope {
			f.ev.oracles[1].Origin = OriginChecker
			return fxScope()
		}, "origin author"},
		{"no-agreement", func(f *fixture) *ClaimScope {
			f.ev.agreement = ""
			return fxScope()
		}, "oracle_agreement"},
		{"two-primaries", func(f *fixture) *ClaimScope {
			f.ev.oracles[1].Role = OracleRolePrimary
			return fxScope()
		}, "primary oracles"},
		{"gpu-without-rerun-bound", func(f *fixture) *ClaimScope {
			delete(f.ev.oracles[0].RerunBound, "topk_margin")
			return fxScope()
		}, "rerun_bound"},
		{"oracle-missing-case", func(f *fixture) *ClaimScope {
			delete(f.ev.oracles[1].Outputs, "s0/stress")
			return fxScope()
		}, "no outputs for case"},
		{"no-claim-scope", func(f *fixture) *ClaimScope { return nil }, "claim_scope is required"},
		{"no-env", func(f *fixture) *ClaimScope {
			f.ev.candidate.Env = nil
			return fxScope()
		}, "env is required"},
		{"port-without-original", func(f *fixture) *ClaimScope {
			f.ev.candidate.Port = &Port{Reason: "x", Edits: []PortEdit{{Line: 1}}}
			s := fxScope()
			s.Ported = true
			return s
		}, "port without original"},
		{"verdict-region-against", func(f *fixture) *ClaimScope {
			f.ev.parity.Regions[0].Against = "o"
			return fxScope()
		}, "sets against"},
		{"excluded-no-max-fraction", func(f *fixture) *ClaimScope {
			f.ev.parity.Regions[1].MaxFraction = nil
			return fxScope()
		}, "max_fraction in (0, 1)"},
		{"checker-carries-verdict-as-author", func(f *fixture) *ClaimScope {
			f.ev.parity.PerCase = append(f.ev.parity.PerCase, PerCase{Cases: []string{"*/x"}, CarriesVerdict: []string{"all"}, Source: OriginAuthor})
			return fxScope()
		}, "needs source checker"},
		{"verdict-not-from-metrics", func(f *fixture) *ClaimScope {
			m := f.ev.parity.Cases[1].Metrics["graded"]
			m.Bad, m.MaxTolRatio = 0, f64p(0.5)
			f.ev.parity.Cases[1].Metrics["graded"] = m
			f.ev.parity.Cases[1].Calls[0].Verdict = Pass
			return fxScope()
		}, "does not follow from its metrics"},
		{"discriminating-forged", func(f *fixture) *ClaimScope {
			f.ev.parity.Cases[1].Controls["carbon"] = Fail
			return fxScope()
		}, "discriminating=true does not follow"},
		{"counts", func(f *fixture) *ClaimScope {
			f.ev.parity.Counts.Exact = 1
			return fxScope()
		}, "parity.counts"},
		{"section-verdict", func(f *fixture) *ClaimScope {
			f.ev.parity.Verdict = ParityWithheld
			return fxScope()
		}, "does not follow from the cases"},
		{"refutes-empty-on-fail", func(f *fixture) *ClaimScope {
			f.ev.parity.Refutes, f.ev.parity.Comparative = nil, nil
			f.ev.parity.Cases[1].Comparative = nil
			return fxScope()
		}, "non-empty exactly when FAIL"},
		{"comparative-fails", func(f *fixture) *ClaimScope {
			f.ev.parity.Comparative.MinFactor = 1e9
			return fxScope()
		}, "comparative does not hold"},
		{"exclusion-over-bound", func(f *fixture) *ClaimScope {
			f.ev.parity.Cases[0].Excluded["ties"] = 0.5
			return fxScope()
		}, "does not follow from the cases"},
		{"blank-device", func(f *fixture) *ClaimScope {
			f.ev.parity.Device.Name = " "
			return fxScope()
		}, "device.name"},
		{"derived-forward", func(f *fixture) *ClaimScope {
			f.ev.inputs.Cases[1].DerivedFrom = "s0/later"
			return fxScope()
		}, "not an earlier case"},
		{"unknown-op", func(f *fixture) *ClaimScope {
			f.ev.inputs.Cases[1].Transform.Ops[0].Op = "shuffle"
			return fxScope()
		}, "unknown op"},
		{"value-shape", func(f *fixture) *ClaimScope {
			f.ev.inputs.Cases[0].Values[0].Shape = []int64{1, 2, 8, 5}
			return fxScope()
		}, "want bf16[1 2 8 4]"},
		{"e_min-out-of-range", func(f *fixture) *ClaimScope {
			x := 2.0
			f.ev.parity.Detection.EMin["s0/nominal"] = &x
			return fxScope()
		}, "out of [0, max_e]"},
	}
	for _, tt := range tests {
		f := newFixture(t)
		scope := tt.edit(f)
		err := f.ev.validate(scope, nil)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want %q", tt.name, err, tt.want)
		}
	}
}

func TestParityValidateClaim(t *testing.T) {
	f := newFixture(t)
	if err := f.ev.validate(fxScope(), &Claim{Relation: RelationAuthorContract}); err == nil || !strings.Contains(err.Error(), "adversarial") {
		t.Errorf("author_contract with adversarial case: %v", err)
	}
	f.ev.inputs.Cases[1].Role = RoleAuthorStress
	f.ev.parity.Compare.Source = OriginChecker
	if err := f.ev.validate(fxScope(), &Claim{Relation: RelationAuthorContract}); err == nil || !strings.Contains(err.Error(), "checker tolerance") {
		t.Errorf("author_contract with checker tolerance: %v", err)
	}
}

// TestParityGateDigestCoverage checks that every verdict-deciding input
// moves the device-parity v2 digest and that recorded results do not.
func TestParityGateDigestCoverage(t *testing.T) {
	f := newFixture(t)
	digest := func() string {
		params, err := f.ev.gateParams(fxScope())
		if err != nil {
			t.Fatal(err)
		}
		return GateDefinitionDigest(CheckDeviceParity, params)
	}
	base := digest()
	if base != digest() {
		t.Fatal("digest is not deterministic")
	}
	moves := []struct {
		name string
		edit func()
	}{
		{"atol", func() { f.ev.parity.Compare.ATol = f64p(0.2) }},
		{"rtol", func() { f.ev.parity.Compare.RTol = f64p(0.2) }},
		{"formula", func() { f.ev.parity.Compare.Formula = FormulaAllcloseRtolRef }},
		{"compare-source", func() { f.ev.parity.Compare.Source = OriginChecker }},
		{"per-case", func() { f.ev.parity.PerCase[0].ATol = f64p(0.06) }},
		{"threshold", func() { f.ev.parity.Masks[0].Threshold = 2e-4 }},
		{"max-fraction", func() { *f.ev.parity.Regions[1].MaxFraction = 0.2 }},
		{"region", func() { f.ev.parity.Regions[4].Select.ExcludeIndex = []int64{2} }},
		{"comparative", func() { f.ev.parity.Comparative.MinFactor = 5 }},
		{"detection", func() { f.ev.parity.Detection.MaxE = 2 }},
		{"case-bytes", func() { f.ev.inputs.Cases[0].Values[0].SHA256 = DigestBytes([]byte("x")) }},
		{"oracle-output", func() { f.ev.oracles[1].Outputs["s0/nominal"][0].SHA256 = DigestBytes([]byte("x")) }},
		{"rerun-bound", func() { f.ev.oracles[0].RerunBound["o"] = RerunBound{MaxAbs: 1e-6} }},
		{"rerun-mask-rows", func() { f.ev.oracles[0].RerunMaskRows = 3 }},
		{"agreement", func() { f.ev.agreement = "" }},
		{"env", func() { f.ev.candidate.Env = Env{"NSA_DIRECT_MAX_BLOCKS": "64"} }},
		{"process", func() { f.ev.candidate.Process = &Process{Mode: ProcessFreshPerCase, Calls: 1, RecordedCall: 1} }},
		{"port", func() { f.ev.candidate.Port = &Port{Reason: "arch", Edits: []PortEdit{{Line: 9, Old: "a", New: "b"}}} }},
		{"driver", func() { f.ev.candidate.DriverSHA256 = DigestBytes([]byte("other driver")) }},
		{"control", func() { no := false; f.ev.controls[0].MustPass = &no }},
		{"candidate-sha256", func() { f.ev.candidate.SHA256 = DigestBytes([]byte("other neon.py")) }},
		{"control-sha256", func() { f.ev.controls[0].Subject.SHA256 = DigestBytes([]byte("other carbon.py")) }},
		{"init", func() { f.ev.candidate.Init = InitArgs{json.RawMessage(`{"dim":"H"}`)} }},
		{"runtime", func() { f.ev.candidate.Runtime = Runtime{"python": "3.13"} }},
	}
	for _, m := range moves {
		f = newFixture(t)
		m.edit()
		if digest() == base {
			t.Errorf("%s: digest unchanged", m.name)
		}
	}
	f = newFixture(t)
	f.ev.parity.Detection.EMin["s0/nominal"] = nil
	f.ev.parity.Cases[0].Metrics["graded"] = RegionMetrics{}
	f.ev.parity.Verdict = ParityPass
	if digest() != base {
		t.Error("recorded results moved the gate digest")
	}
}

func TestScanSection(t *testing.T) {
	tests := []struct {
		v    any
		want string
	}{
		{map[string]any{"a": []any{"ok", "/home/me/x.py"}}, "s.a[1] contains host path"},
		{map[string]any{"seed": int64(1) << 54}, "exceeds 2^53"},
		{map[string]any{"seed": "18014398509481984", "n": 1 << 53, "x": 1e20}, ""},
		{Provenance(), ""},
		{RunFields{Init: InitArgs{json.RawMessage(`18014398509481985`)}}, "s.init[0]: integer"},
		{RunFields{Init: InitArgs{json.RawMessage(`{"dim":"B"}`), json.RawMessage(`1e20`)}}, ""},
		{RegionMetrics{N: 1 << 54}, "s.n: integer"},
		{&Claim{Statement: "see /Users/x"}, "s.statement contains host path"},
	}
	for _, tt := range tests {
		err := scanSection("s", tt.v)
		if (err == nil) != (tt.want == "") || (err != nil && !strings.Contains(err.Error(), tt.want)) {
			t.Errorf("scanSection(%v) = %v, want %q", tt.v, err, tt.want)
		}
	}
}

func Provenance() map[string]string {
	return map[string]string{"generator": "torch.randn", "seed": "42"}
}
