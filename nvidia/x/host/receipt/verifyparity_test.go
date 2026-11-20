package receipt

import (
	"context"
	"errors"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

// A skipRunner skips every v0 check.
type skipRunner struct{}

func (skipRunner) RunStatic(context.Context, *Receipt, []byte, []byte) (*StaticObservation, error) {
	return nil, ErrSkipCheck
}
func (skipRunner) RunCorrectness(context.Context, *Receipt, []byte, []byte) (*Correctness, error) {
	return nil, ErrSkipCheck
}
func (skipRunner) RunTiming(context.Context, *Receipt, []byte, []byte) (*Timing, error) {
	return nil, ErrSkipCheck
}

// A storeRunner is a static runner with a parity store: the fixture's
// bundle, an environment holding the author oracle, and a driver digest.
type storeRunner struct {
	skipRunner
	b      *Bundle
	env    map[string][]byte
	driver string
}

func (s storeRunner) ParityBundle() *Bundle { return s.b }
func (s storeRunner) DriverSHA256() string  { return s.driver }
func (s storeRunner) EnvironmentFile(d string) ([]byte, error) {
	if b, ok := s.env[d]; ok {
		return b, nil
	}
	return nil, &MissingBlobError{Digest: d}
}

// A rerunRunner also re-runs: it returns run, or err.
type rerunRunner struct {
	storeRunner
	run *ParityRun
	err error
}

func (r rerunRunner) RunParity(context.Context, *Receipt, *Bundle) (*ParityRun, error) {
	return r.run, r.err
}

// store writes the fixture's program files and returns its store.
func (f *fixture) store() storeRunner {
	for _, src := range []string{"neon.py", "carbon.py", "oracle"} {
		writeBlob(f.t, f.b, []byte(src))
	}
	ref := []byte("reference.py")
	return storeRunner{b: f.b, env: map[string][]byte{DigestBytes(ref): ref}, driver: f.ev.candidate.DriverSHA256}
}

func verifyParity(t *testing.T, r *Receipt, runner Runner) *VerifyReport {
	t.Helper()
	rep, err := Verify(context.Background(), r, nil, nil, runner)
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	return rep
}

func failedFields(rep *VerifyReport) []string {
	var out []string
	for _, f := range rep.Fields {
		if !f.Agree {
			out = append(out, f.Field+" ("+f.Recorded+" / "+f.Observed+" "+f.Detail+")")
		}
	}
	return out
}

// TestVerifyParityUnportedInEnvironment checks that an unported subject's
// program is found in the environment when the bundle lacks it (SLICE1 §10
// step 1: "against the bundle or the environment").
func TestVerifyParityUnportedInEnvironment(t *testing.T) {
	f := newFixture(t)
	s := f.store()
	carbon := []byte("carbon.py")
	p, err := f.b.Path(DigestBytes(carbon))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(p); err != nil {
		t.Fatal(err)
	}
	rep := verifyParity(t, f.receipt(), s)
	if rep.Correctness != ClaimUnverified || !slices.Contains(rep.Missing, DigestBytes(carbon)) {
		t.Fatalf("carbon.py nowhere: status %q, missing %v", rep.Correctness, rep.Missing)
	}
	s.env[DigestBytes(carbon)] = carbon
	rep = verifyParity(t, f.receipt(), s)
	if !rep.Agree || rep.Correctness != ClaimRecomputed || rep.Missing != nil {
		t.Fatalf("carbon.py in the environment: agree %v, status %q, missing %v: %v", rep.Agree, rep.Correctness, rep.Missing, failedFields(rep))
	}
	s.env[DigestBytes(carbon)] = []byte("tampered")
	if _, err := Verify(context.Background(), f.receipt(), nil, nil, s); err == nil {
		t.Error("tampered environment file: no error")
	}
}

func TestVerifyParityStatic(t *testing.T) {
	f := newFixture(t)
	rep := verifyParity(t, f.receipt(), f.store())
	if !rep.Agree {
		t.Fatalf("honest static verify disagrees: %v", failedFields(rep))
	}
	if rep.Correctness != ClaimRecomputed {
		t.Errorf("status %q, want %q", rep.Correctness, ClaimRecomputed)
	}
	if rep.StatusNote != "parity recomputed from stored outputs (not re-run)" {
		t.Errorf("note %q", rep.StatusNote)
	}
	if rep.ClaimAssessment != "contract_failed_here (on Test GPU)" || rep.ClaimScope != fxScope().Statement {
		t.Errorf("assessment %q, scope %q", rep.ClaimAssessment, rep.ClaimScope)
	}
	if rep.Mode != "static" || !slices.Contains(rep.Skipped, CheckDeviceParity) || rep.Missing != nil {
		t.Errorf("mode %s, skipped %v, missing %v", rep.Mode, rep.Skipped, rep.Missing)
	}
	for _, want := range []string{"subjects.candidate.driver", "subjects.carbon.sha256", "oracles.upstream_reference.program",
		"inputs.s0/stress.x", "parity.verdict", "checks[0].definition_digest"} {
		if !slices.ContainsFunc(rep.Fields, func(r FieldResult) bool { return r.Field == want }) {
			t.Errorf("no field %s", want)
		}
	}
}

func TestVerifyParityRefuted(t *testing.T) {
	f := newFixture(t)
	run := f.honestRun()
	// The verifier's observed env differs from the producer's; it is
	// reported and never changes agreement.
	run.EnvObserved = map[string]*EnvObserved{"candidate": {Norm: EnvNormV1, Values: map[string]string{"CUDA_VISIBLE_DEVICES": "1"}}}
	rep := verifyParity(t, f.receipt(), rerunRunner{storeRunner: f.store(), run: run})
	if !rep.Agree || rep.Correctness != ClaimRefuted {
		t.Fatalf("agree %v, status %q: %v", rep.Agree, rep.Correctness, failedFields(rep))
	}
	if rep.EnvObserved["candidate"] == nil {
		t.Error("verifier's env_observed not reported")
	}
	if rep.StatusNote != "refuted on Test GPU: 1 case" || rep.Mode != "full" {
		t.Errorf("note %q, mode %s", rep.StatusNote, rep.Mode)
	}
	if !slices.Equal(rep.NotRerun, []string{"s0/nominal"}) {
		t.Errorf("not re-run %v", rep.NotRerun)
	}
}

func TestVerifyParityUnverified(t *testing.T) {
	f := newFixture(t)
	r := f.receipt()
	rep := verifyParity(t, r, skipRunner{})
	if !rep.Agree || rep.Correctness != ClaimUnverified || rep.StatusNote != "parity unverified (no bundle)" {
		t.Errorf("no store: agree %v, status %q, note %q", rep.Agree, rep.Correctness, rep.StatusNote)
	}

	// A minimal bundle (SLICE1 §16.2): no oracle outputs. -static names
	// them; plain verify still refutes from fresh outputs.
	s := f.store()
	var gone []string
	for _, o := range f.ev.oracles {
		for _, recs := range o.Outputs {
			for _, rec := range recs {
				removeBlob(t, f.b, rec.SHA256)
				gone = append(gone, rec.SHA256)
			}
		}
	}
	slices.Sort(gone)
	gone = slices.Compact(gone)
	rep = verifyParity(t, r, s)
	if !rep.Agree || rep.Correctness != ClaimUnverified || !slices.Equal(rep.Missing, gone) {
		t.Errorf("minimal static: agree %v, status %q, missing %v want %v", rep.Agree, rep.Correctness, rep.Missing, gone)
	}
	if !strings.Contains(rep.StatusNote, "blobs missing") || !strings.HasPrefix(rep.ClaimAssessment, "not assessed") {
		t.Errorf("minimal static: note %q, assessment %q", rep.StatusNote, rep.ClaimAssessment)
	}
	rep = verifyParity(t, r, rerunRunner{storeRunner: s, run: f.honestRun()})
	if !rep.Agree || rep.Correctness != ClaimRefuted {
		t.Errorf("minimal plain: agree %v, status %q: %v", rep.Agree, rep.Correctness, failedFields(rep))
	}

	// No embedded driver: the driver digest cannot be checked.
	f = newFixture(t)
	s = f.store()
	s.driver = ""
	rep = verifyParity(t, f.receipt(), s)
	if rep.Correctness != ClaimUnverified || !slices.Contains(rep.Missing, f.ev.candidate.DriverSHA256) {
		t.Errorf("no driver: status %q, missing %v", rep.Correctness, rep.Missing)
	}
}

func removeBlob(t *testing.T, b *Bundle, d string) {
	p, err := b.Path(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(p); err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
}

func TestVerifyParityDisagree(t *testing.T) {
	tests := []struct {
		name  string
		edit  func(f *fixture, r *Receipt, s *storeRunner)
		field string
	}{
		{"driver", func(f *fixture, r *Receipt, s *storeRunner) { s.driver = DigestBytes([]byte("other driver")) }, "subjects.candidate.driver"},
		{"metric", func(f *fixture, r *Receipt, s *storeRunner) {
			m := r.Parity.Cases[1].Metrics["graded"]
			m.MeanAbs = math.Nextafter(m.MeanAbs, 0) // one ulp: only an exact recompute sees it
			r.Parity.Cases[1].Metrics["graded"] = m
		}, "parity.cases.s0/stress.metrics.graded.mean_abs"},
		{"gate-digest", func(f *fixture, r *Receipt, s *storeRunner) { r.Oracles[0].RerunMaskRows = 3 }, "checks[0].definition_digest"},
		{"input", func(f *fixture, r *Receipt, s *storeRunner) {
			// M4: the stress case carries the nominal bytes.
			r.Inputs.Cases[1].Values[0] = r.Inputs.Cases[0].Values[0]
			r.Checks[0].DefinitionDigest, _ = ExpectedCheckDigest(r, CheckDeviceParity)
		}, "inputs.s0/stress.x"},
		{"author-oracle-program", func(f *fixture, r *Receipt, s *storeRunner) {
			s.env = map[string][]byte{DigestBytes([]byte("other")): []byte("reference.py")}
		}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFixture(t)
			r, s := f.receipt(), f.store()
			tt.edit(f, r, &s)
			rep, err := Verify(context.Background(), r, nil, nil, s)
			if tt.field == "" {
				if err == nil && rep.Correctness != ClaimUnverified {
					t.Fatalf("status %q, want unverified or error", rep.Correctness)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if rep.Agree || !slices.ContainsFunc(failedFields(rep), func(s string) bool { return strings.HasPrefix(s, tt.field+" ") }) {
				t.Fatalf("agree %v, failed %v, want %s", rep.Agree, failedFields(rep), tt.field)
			}
			if rep.Correctness != "" || rep.StatusNote != "" {
				t.Errorf("disagreeing report carries status %q, note %q", rep.Correctness, rep.StatusNote)
			}
		})
	}
}

func TestVerifyParityErrors(t *testing.T) {
	// M14: a crash on re-run is ERROR, never refuted.
	f := newFixture(t)
	r := f.receipt()
	crash := errors.New("candidate exited 139")
	if _, err := Verify(context.Background(), r, nil, nil, rerunRunner{storeRunner: f.store(), err: crash}); !errors.Is(err, crash) {
		t.Errorf("crash: err %v", err)
	}
	// A corrupt blob is an error, not a missing one.
	p, _ := f.b.Path(r.Parity.CandidateOutputs["s0/stress"][0].SHA256)
	if err := os.WriteFile(p, []byte("corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Verify(context.Background(), r, nil, nil, f.store()); err == nil || !strings.Contains(err.Error(), "content digest") {
		t.Errorf("corrupt blob: err %v", err)
	}
	// An environment file whose bytes do not match its digest is an error.
	f = newFixture(t)
	r = f.receipt()
	s := f.store()
	s.env = map[string][]byte{DigestBytes([]byte("reference.py")): []byte("tampered reference.py")}
	if _, err := Verify(context.Background(), r, nil, nil, s); err == nil || !strings.Contains(err.Error(), "content digest") {
		t.Errorf("tampered environment file: err %v", err)
	}
	// Plain verify without a refuted case's inputs is an error.
	f = newFixture(t)
	r = f.receipt()
	removeBlob(t, f.b, r.Inputs.Cases[0].Values[0].SHA256)
	if _, err := Verify(context.Background(), r, nil, nil, rerunRunner{storeRunner: f.store(), run: f.honestRun()}); err == nil || !strings.Contains(err.Error(), "missing input blobs") {
		t.Errorf("missing inputs: err %v", err)
	}
	// M19: a NaN tie margin is an error naming the case.
	f = newFixture(t)
	r = f.receipt()
	f.margin["s0/nominal"][2] = math.NaN()
	o := &r.Oracles[0]
	o.Outputs["s0/nominal"][1] = f.rec("topk_margin", DTypeF64, fxShape[:3], f.margin["s0/nominal"])
	r.Checks[0].DefinitionDigest, _ = ExpectedCheckDigest(r, CheckDeviceParity)
	if _, err := Verify(context.Background(), r, nil, nil, f.store()); err == nil || !strings.Contains(err.Error(), "s0/nominal") {
		t.Errorf("NaN margin: err %v", err)
	}
}

// TestVerifyParityWithheldNeverRefuted is M3 at verify: a re-run of a
// WITHHELD section agrees but never refutes, whatever the runner returns.
func TestVerifyParityWithheldNeverRefuted(t *testing.T) {
	f := newFixture(t)
	for _, id := range fxCases {
		for i := range f.o[id] {
			f.o[id][i] *= 1.4142135623730951
		}
	}
	// A WITHHELD section refutes nothing, so the re-run compares only the
	// driver and ports: every field agrees.
	f.spec = func(p *Parity) { p.Refutes, p.Comparative = nil, nil }
	f.build()
	r := f.receipt()
	r.Checks[0].Detail = "WITHHELD oracle_disagreement"
	rep := verifyParity(t, r, rerunRunner{storeRunner: f.store(), run: f.honestRun()})
	if !rep.Agree || rep.Correctness != ClaimRecomputed {
		t.Fatalf("WITHHELD re-run: agree %v, status %q, want recomputed: %v", rep.Agree, rep.Correctness, failedFields(rep))
	}
	if !strings.HasPrefix(rep.ClaimAssessment, "undecided_here (oracle_disagreement)") {
		t.Errorf("assessment %q", rep.ClaimAssessment)
	}
}

// TestVerifyParityPort re-applies a ported candidate's edits to the
// original from the environment (step 3b); M16, an edit beyond the one
// recorded, gives DISAGREE on subjects.candidate.port.
func TestVerifyParityPort(t *testing.T) {
	ported := func(edit string) (*Receipt, storeRunner) {
		f := newFixture(t)
		r, s := f.receipt(), f.store()
		orig := []byte("import torch\nflags = ['-arch=sm_120a']\n")
		port := &Port{Reason: "arch flag for sm_121a", Edits: []PortEdit{{Line: 2, Old: "flags = ['-arch=sm_120a']", New: "flags = ['-arch=sm_121a']"}}}
		out, err := ApplyPort(orig, port)
		if err != nil {
			t.Fatal(err)
		}
		r.Candidate.SHA256 = DigestBytes(out)
		r.Candidate.Original = &Original{SHA256: DigestBytes(orig), Source: SourceEnvironment}
		port.Edits[0].New = edit
		r.Candidate.Port = port
		r.ClaimScope.Ported = true
		r.Checks[0].DefinitionDigest, _ = ExpectedCheckDigest(r, CheckDeviceParity)
		s.env[DigestBytes(orig)] = orig
		return r, s
	}
	r, s := ported("flags = ['-arch=sm_121a']")
	rep := verifyParity(t, r, s)
	if !rep.Agree || rep.Correctness != ClaimRecomputed {
		t.Fatalf("honest port: agree %v, status %q: %v", rep.Agree, rep.Correctness, failedFields(rep))
	}
	if !slices.ContainsFunc(rep.Fields, func(f FieldResult) bool { return f.Field == "subjects.candidate.port" && f.Agree }) {
		t.Errorf("no agreeing subjects.candidate.port field")
	}
	r, s = ported("flags = ['-arch=sm_121a', '-DNSA_SKIP_INT8']")
	rep = verifyParity(t, r, s)
	if rep.Agree || !slices.ContainsFunc(failedFields(rep), func(f string) bool { return strings.HasPrefix(f, "subjects.candidate.port ") }) {
		t.Errorf("M16: agree %v, failed %v", rep.Agree, failedFields(rep))
	}
}

// TestVerifyParityRerunDisagrees drives disagreeing re-runs through
// Verify: each is DISAGREE on the named field, with no status.
func TestVerifyParityRerunDisagrees(t *testing.T) {
	tests := []struct {
		name  string
		edit  func(f *fixture, run *ParityRun)
		field string
	}{
		{"candidate-passes", func(f *fixture, run *ParityRun) {
			for _, call := range []int{1, 2} {
				run.Subjects["candidate"]["s0/stress"][call] = run.Subjects["carbon"]["s0/stress"][call]
			}
		}, "parity.refutes.s0/stress"},
		{"control-fails", func(f *fixture, run *ParityRun) {
			run.Subjects["carbon"]["s0/stress"][2] = run.Subjects["candidate"]["s0/stress"][1]
		}, "parity.controls.carbon.s0/stress"},
		{"driver", func(f *fixture, run *ParityRun) { run.Driver = DigestBytes([]byte("other driver")) }, "subjects.candidate.driver"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFixture(t)
			run := f.honestRun()
			tt.edit(f, run)
			rep := verifyParity(t, f.receipt(), rerunRunner{storeRunner: f.store(), run: run})
			if rep.Agree || !slices.ContainsFunc(failedFields(rep), func(s string) bool { return strings.HasPrefix(s, tt.field+" ") }) {
				t.Fatalf("agree %v, failed %v, want %s", rep.Agree, failedFields(rep), tt.field)
			}
			if rep.Correctness != "" || rep.StatusNote != "" {
				t.Errorf("disagreeing re-run carries status %q, note %q", rep.Correctness, rep.StatusNote)
			}
		})
	}
}
