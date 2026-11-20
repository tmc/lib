package receipt

import (
	"bytes"
	"math"
	"slices"
	"strings"
	"testing"
)

// receipt returns the fixture as a FAIL refutation receipt: a run-only
// candidate, one control, no baseline, and a device-parity check.
func (f *fixture) receipt() *Receipt {
	r := &Receipt{
		Format:          FormatVersion,
		CreatedAt:       "2026-12-04T00:00:00Z",
		Verdict:         Fail,
		Scope:           ScopeIsolatedKernel,
		Candidate:       f.ev.candidate,
		Controls:        f.ev.controls,
		ClaimScope:      fxScope(),
		Claim:           &Claim{Relation: RelationAuthorContractPlusAdversarial, Value: 1.35},
		Inputs:          f.ev.inputs,
		Oracles:         f.ev.oracles,
		OracleAgreement: f.ev.agreement,
		Parity:          f.ev.parity,
	}
	r.Candidate.SourceHint = "neon.py"
	r.Checks = []Check{{Name: CheckDeviceParity, DefinitionDigest: DigestBytes([]byte("gate")), Tool: "cudabin",
		ToolSHA256: DigestBytes([]byte("cudabin")), Verdict: Fail}}
	if d, ok := ExpectedCheckDigest(r, CheckDeviceParity); ok {
		r.Checks[0].DefinitionDigest = d
	}
	return r
}

func TestParityReceiptValidate(t *testing.T) {
	f := newFixture(t)
	if err := f.receipt().Validate(); err != nil {
		t.Fatalf("honest receipt: %v", err)
	}
	tim := &Timing{N: 1}
	tests := []struct {
		name string
		edit func(r *Receipt)
		want string
	}{
		{"parity-and-correctness", func(r *Receipt) { r.Correctness = &Correctness{} }, "exclusive"},
		{"no-check", func(r *Receipt) { r.Checks[0].Name = "custom" }, "without \"device-parity\" check"},
		{"check-pass", func(r *Receipt) { r.Checks[0].Verdict = Pass }, "disagrees with parity.verdict"},
		{"check-without-section", func(r *Receipt) {
			r.Parity, r.Controls, r.ClaimScope, r.Claim, r.Inputs, r.Oracles, r.OracleAgreement = nil, nil, nil, nil, nil, nil, ""
			r.Candidate.RunFields = RunFields{}
			r.Candidate.Kernel, r.Candidate.Launch = "k", LaunchContract{Grid: FixedGrid(1, 1, 1), Block: [3]uint32{1, 1, 1}}
		}, "without correctness or parity section"},
		{"sections-without-parity", func(r *Receipt) { r.Parity = nil }, "need a parity section"},
		{"program-without-parity", func(r *Receipt) {
			r.Parity, r.Controls, r.ClaimScope, r.Claim, r.Inputs, r.Oracles, r.OracleAgreement = nil, nil, nil, nil, nil, nil, ""
			r.Checks[0].Name = "custom"
		}, "needs a parity section"},
		{"timing-without-baseline", func(r *Receipt) { r.Timing = tim }, "without a baseline"},
		{"timing-on-run-candidate", func(r *Receipt) {
			r.Baseline = KernelArtifact{SHA256: DigestBytes([]byte("base")), Kernel: "k", Launch: LaunchContract{Grid: FixedGrid(1, 1, 1), Block: [3]uint32{1, 1, 1}}}
			r.Timing = tim
		}, "forbidden for a run-only candidate"},
		{"program-baseline", func(r *Receipt) { r.Baseline = r.Candidate }, "want a cubin"},
		{"program-with-kernel", func(r *Receipt) { r.Candidate.Kernel = "k" }, "with kernel or launch"},
		{"cubin-without-kernel", func(r *Receipt) { r.Candidate.RunFields = RunFields{} }, "must be a non-empty symbol name"},
		{"run-fields-without-kind", func(r *Receipt) {
			r.Controls[0].Subject.Kind = ""
			r.Controls[0].Subject.Kernel = "k"
			r.Controls[0].Subject.Launch = LaunchContract{Grid: FixedGrid(1, 1, 1), Block: [3]uint32{1, 1, 1}}
		}, "run-subject fields without kind"},
		{"static-contract-on-program", func(r *Receipt) {
			r.Checks = append(r.Checks, Check{Name: CheckStaticContract, DefinitionDigest: StaticContractGateDigest(),
				Tool: "cudabin", ToolSHA256: r.Checks[0].ToolSHA256, Verdict: Pass})
		}, "needs a baseline and a candidate cubin"},
		{"host-path", func(r *Receipt) {
			r.Claim = &Claim{Relation: RelationAuthorContractPlusAdversarial, Source: "/Users/me/site"}
		},
			"claim.source contains host path"},
		{"host-path-control", func(r *Receipt) { r.Controls[0].Subject.Env = Env{"P": "/home/me/x"} },
			"controls[0].subject.env.P contains host path"},
		{"top-level-pass", func(r *Receipt) { r.Verdict = Pass }, "verdict is PASS"},
		{"no-claim-scope", func(r *Receipt) { r.ClaimScope = nil }, "claim_scope is required"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := newFixture(t).receipt()
			tt.edit(r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Validate() = %v, want %q", err, tt.want)
			}
		})
	}
}

// TestParityReceiptRoundTrip checks that a refutation receipt parses back
// to the same bytes, so digests over the parsed sections are stable.
func TestParityReceiptRoundTrip(t *testing.T) {
	r := newFixture(t).receipt()
	b1, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	r2, err := Parse(b1)
	if err != nil {
		t.Fatal(err)
	}
	b2, err := r2.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatalf("round trip changed the receipt:\n%s\n---\n%s", b1, b2)
	}
	if bytes.Contains(b1, []byte(`"baseline"`)) || bytes.Contains(b1, []byte(`"kernel"`)) || bytes.Contains(b1, []byte(`"launch"`)) {
		t.Errorf("baseline-less program receipt carries baseline, kernel or launch:\n%s", b1)
	}
}

// TestDeviceParityGateV0Unchanged pins the v0 device-parity digest to its
// literal JSON, so a receipt without parity keeps v0's map byte for byte.
func TestDeviceParityGateV0Unchanged(t *testing.T) {
	c := Correctness{Workload: "vector_add_f32", Reference: "host_f32",
		Input:     InputSpec{Generator: "pcg64_uniform", N: 1 << 20, DType: "f32"},
		Tolerance: Tolerance{Mode: ToleranceBitExact}}
	const want = `{"name":"device-parity","params":{"dtype":"f32","generator":"pcg64_uniform","n":"1048576","nan_prefill":"true","reference":"host_f32","tolerance":"bit_exact","workload":"vector_add_f32"}}`
	r := &Receipt{Correctness: &c}
	got, ok := ExpectedCheckDigest(r, CheckDeviceParity)
	if !ok || got != DigestBytes([]byte(want)) {
		t.Fatalf("v0 device-parity digest = %q, %v; want digest of %s", got, ok, want)
	}
}

func TestParityGateDigestV2(t *testing.T) {
	f := newFixture(t)
	r := f.receipt()
	params, err := r.evidence().gateParams(r.ClaimScope)
	if err != nil {
		t.Fatal(err)
	}
	if params["gate_version"] != GateVersionParity || params["grading"] != GradingF64Unfused || len(params) != 7 {
		t.Fatalf("params %v", params)
	}
	got, ok := ExpectedCheckDigest(r, CheckDeviceParity)
	if !ok || got != GateDefinitionDigest(CheckDeviceParity, params) || got != r.Checks[0].DefinitionDigest {
		t.Fatalf("ExpectedCheckDigest = %q, %v", got, ok)
	}
	// The claim scope is under the digest; the informational claim is not.
	r.ClaimScope = &ClaimScope{CasesOnly: true, ProcessModel: ProcessFreshPerCase, Statement: "covers everything"}
	if d, _ := ExpectedCheckDigest(r, CheckDeviceParity); d == got {
		t.Error("claim_scope statement did not move the digest")
	}
	r = f.receipt()
	r.Claim.Value = 2
	if d, _ := ExpectedCheckDigest(r, CheckDeviceParity); d != got {
		t.Error("informational claim moved the digest")
	}
	// A spec that cannot be encoded yields a value no digest equals.
	r.Parity.Comparative.MinFactor = math.Inf(1)
	if d, ok := ExpectedCheckDigest(r, CheckDeviceParity); !ok || ValidDigest(d) {
		t.Errorf("unencodable spec: digest %q, %v", d, ok)
	}
}

// TestRecordParity fills a skeleton's results the way the fixture's honest
// producer did, so a static verify of the result recomputes it.
func TestRecordParity(t *testing.T) {
	f := newFixture(t)
	r := f.receipt()
	want, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	p := r.Parity
	for i := range p.Cases {
		calls := p.Cases[i].Calls
		for j := range calls {
			calls[j].Verdict = ""
		}
		p.Cases[i] = ParityCase{ID: p.Cases[i].ID, Calls: calls}
	}
	p.Counts, p.Verdict, p.Reason, p.Detection.EMin = ParityCounts{}, "", "", nil
	if err := RecordParity(r, f.b); err != nil {
		t.Fatal(err)
	}
	got, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Errorf("RecordParity:\n%s\nwant:\n%s", got, want)
	}
	if err := RecordParity(&Receipt{}, f.b); err == nil {
		t.Error("RecordParity without parity: no error")
	}
}

func TestOracleInitUnderDigest(t *testing.T) {
	r := newFixture(t).receipt()
	before, _ := ExpectedCheckDigest(r, CheckDeviceParity)
	r.Oracles[1].Program.Init = InitArgs{[]byte(`{"dim":"B"}`)}
	if after, _ := ExpectedCheckDigest(r, CheckDeviceParity); after == before {
		t.Error("oracle program init did not move the digest")
	}
}

// TestComparativeOnUnrefutedCase checks SLICE1 §5.4: a comparative case
// outside refutes gets its comparative computed and reported, and
// conditions nothing, even when its factor is below min_factor; a refuted
// case below min_factor fails.
func TestComparativeOnUnrefutedCase(t *testing.T) {
	f := newFixture(t)
	r := f.receipt()
	p := r.Parity
	cmp := *p.Comparative
	p.Comparative = &cmp
	cmp.Cases = append(slices.Clone(cmp.Cases), "*/nominal")
	record := func() {
		t.Helper()
		for i := range p.Cases {
			calls := p.Cases[i].Calls
			for j := range calls {
				calls[j].Verdict = ""
			}
			p.Cases[i] = ParityCase{ID: p.Cases[i].ID, Calls: calls}
		}
		p.Counts, p.Verdict, p.Reason, p.Detection.EMin = ParityCounts{}, "", "", nil
		if err := RecordParity(r, f.b); err != nil {
			t.Fatal(err)
		}
		r.Checks[0].DefinitionDigest, _ = ExpectedCheckDigest(r, CheckDeviceParity)
	}
	record()
	// Put min_factor between the unrefuted and the refuted factors.
	unrefuted, refuted := 0.0, math.Inf(1)
	for _, pc := range p.Cases {
		if pc.Comparative == nil || pc.Comparative.Factor == nil {
			continue
		}
		if slices.Contains(p.Refutes, pc.ID) {
			refuted = min(refuted, *pc.Comparative.Factor)
		} else {
			unrefuted = max(unrefuted, *pc.Comparative.Factor)
		}
	}
	if !(unrefuted > 0 && unrefuted < refuted) {
		t.Fatalf("fixture factors: unrefuted %v, refuted %v", unrefuted, refuted)
	}
	cmp.MinFactor = (unrefuted + refuted) / 2
	record()
	if err := r.Validate(); err != nil {
		t.Fatalf("unrefuted case below min_factor conditioned refuted: %v", err)
	}
	if rep := verifyParity(t, r, f.store()); !rep.Agree {
		t.Errorf("verify: %v", failedFields(rep))
	}
	cmp.MinFactor = refuted * 2
	record()
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "comparative does not hold") {
		t.Errorf("refuted case below min_factor: %v", err)
	}
}
