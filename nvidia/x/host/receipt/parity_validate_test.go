package receipt

import (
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
			f.ev.controls[0].Subject.sha256 = f.ev.oracles[1].Program.SHA256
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
