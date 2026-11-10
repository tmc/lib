package changeadmission

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/pairedtiming"
)

var testCandidate = Candidate{
	Kind:      "patch",
	Base:      "ae512c8e1",
	Patch:     "9f2c",
	Incumbent: "ae512c8e1",
}

// passing returns runner results that pass every gate.
func passing() map[Kind]*Result {
	rec := func(name string) []*Record {
		return []*Record{{Name: name, Samples: []float64{1, 2}}}
	}
	timing := func() *Timing {
		return &Timing{Pairs: 10, Wins: 10, Effect: 1.10, SignP: pairedtiming.SignTest(10, 0), FloorIncumbent: 0.02, FloorCandidate: 0.03}
	}
	return map[Kind]*Result{
		Host:    {Counts: Counts{Total: 12, Passed: 10, Skipped: 2}, Required: []string{"TestNew"}, RequiredPassed: []string{"TestNew"}, Records: rec("go test")},
		Mutant:  {Mutation: &Mutation{Description: "zero output", Before: "a", After: "b", RejectedBy: Parity}, Records: rec("mutant")},
		Parity:  {Counts: Counts{Total: 8, Passed: 8}, Records: rec("parity")},
		Paired:  {Timing: timing(), Workload: "tune-v1", Records: rec("abba")},
		HeldOut: {Timing: timing(), Workload: "heldout-v1", Records: rec("abba heldout")},
	}
}

// admit runs a sequence whose runners return results, or errs for the
// gates in errs, and stores records in a fresh directory.
func admit(t *testing.T, results map[Kind]*Result, errs map[Kind]error) (*Receipt, string) {
	t.Helper()
	dir := t.TempDir()
	clock := time.Date(2026, 11, 9, 0, 0, 0, 0, time.UTC)
	s := &Sequence{
		Store: &DirStore{Dir: dir},
		RunID: "run-1",
		Now:   func() time.Time { clock = clock.Add(time.Second); return clock },
	}
	for _, k := range order {
		s.Gates = append(s.Gates, Gate{Kind: k, Runner: RunnerFunc(func(context.Context, *Candidate) (Result, error) {
			if err := errs[k]; err != nil {
				return Result{Counts: Counts{Total: 1, Passed: 1}}, err
			}
			return *results[k], nil
		})})
	}
	r, err := s.Run(context.Background(), testCandidate)
	if err != nil {
		t.Fatal(err)
	}
	return r, dir
}

func TestSequence(t *testing.T) {
	tests := []struct {
		name    string
		edit    func(map[Kind]*Result)
		errs    map[Kind]error
		verdict Verdict
		at      Kind   // first gate that did not pass; "" if none
		reason  string // substring of the receipt reason
	}{
		{name: "all pass", verdict: Retained},
		{name: "host test fails", edit: func(m map[Kind]*Result) { m[Host].Counts = Counts{Total: 3, Passed: 2, Failed: 1} },
			verdict: Rejected, at: Host, reason: "1 of 3 failed"},
		{name: "host all skipped", edit: func(m map[Kind]*Result) { m[Host].Counts = Counts{Total: 3, Skipped: 3} },
			verdict: Withheld, at: Host, reason: "0 of 3 passed"},
		{name: "host required test skipped", edit: func(m map[Kind]*Result) { m[Host].RequiredPassed = nil },
			verdict: Withheld, at: Host, reason: "required check TestNew did not pass"},
		{name: "host counts do not add up", edit: func(m map[Kind]*Result) { m[Host].Counts = Counts{Total: 5, Passed: 3} },
			verdict: Withheld, at: Host, reason: "counts do not add up"},
		{name: "host has no records", edit: func(m map[Kind]*Result) { m[Host].Records = nil },
			verdict: Withheld, at: Host, reason: "no run records"},
		{name: "host runner error", errs: map[Kind]error{Host: errors.New("no toolchain")},
			verdict: Withheld, at: Host, reason: "runner: no toolchain"},
		{name: "mutation does not apply", edit: func(m map[Kind]*Result) { m[Mutant].Mutation.After = "a" },
			verdict: Withheld, at: Mutant, reason: "did not change what runs"},
		{name: "mutant not rejected", edit: func(m map[Kind]*Result) { m[Mutant].Mutation.RejectedBy = "" },
			verdict: Withheld, at: Mutant, reason: "no gate rejected the mutant"},
		{name: "mutant rejected by itself", edit: func(m map[Kind]*Result) { m[Mutant].Mutation.RejectedBy = Mutant },
			verdict: Withheld, at: Mutant, reason: "unknown gate"},
		{name: "no mutant", edit: func(m map[Kind]*Result) { m[Mutant].Mutation = nil },
			verdict: Withheld, at: Mutant, reason: "no mutant generated"},
		{name: "mutant has no records", edit: func(m map[Kind]*Result) { m[Mutant].Records = nil },
			verdict: Withheld, at: Mutant, reason: "no run records"},
		{name: "tokens change", edit: func(m map[Kind]*Result) { m[Parity].Counts = Counts{Total: 8, Passed: 7, Failed: 1} },
			verdict: Rejected, at: Parity, reason: "1 of 8 failed"},
		{name: "slower", edit: func(m map[Kind]*Result) { m[Paired].Timing.Effect = 0.9 },
			verdict: Rejected, at: Paired, reason: "slower"},
		{name: "effect inside A/A floor", edit: func(m map[Kind]*Result) { m[Paired].Timing.Effect = 1.025 },
			verdict: Rejected, at: Paired, reason: "inside A/A floor"},
		{name: "A/A floor not measured", edit: func(m map[Kind]*Result) { m[Paired].Timing.FloorCandidate = 0 },
			verdict: Withheld, at: Paired, reason: "A/A floor not measured"},
		{name: "sign p not from wins", edit: func(m map[Kind]*Result) { m[Paired].Timing.SignP = 0.001 },
			verdict: Withheld, at: Paired, reason: "is not SignTest"},
		{name: "too few pairs", edit: func(m map[Kind]*Result) {
			m[Paired].Timing = &Timing{Pairs: 3, Wins: 3, Effect: 1.2, SignP: pairedtiming.SignTest(3, 0), FloorIncumbent: 0.01, FloorCandidate: 0.01}
		}, verdict: Rejected, at: Paired, reason: "sign test p=0.25"},
		{name: "no pairs", edit: func(m map[Kind]*Result) { m[Paired].Timing = nil },
			verdict: Withheld, at: Paired, reason: "no pairs"},
		{name: "timing has no records", edit: func(m map[Kind]*Result) { m[Paired].Records = nil },
			verdict: Withheld, at: Paired, reason: "no run records"},
		{name: "held-out is the tuning workload", edit: func(m map[Kind]*Result) { m[HeldOut].Workload = "tune-v1" },
			verdict: Withheld, at: HeldOut, reason: "is the paired workload"},
		{name: "held-out slower", edit: func(m map[Kind]*Result) { m[HeldOut].Timing.Effect = 0.95 },
			verdict: Rejected, at: HeldOut, reason: "slower"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			results := passing()
			if tt.edit != nil {
				tt.edit(results)
			}
			r, dir := admit(t, results, tt.errs)
			if r.Verdict != tt.verdict {
				t.Fatalf("verdict %s (%s), want %s", r.Verdict, r.Reason, tt.verdict)
			}
			if !strings.Contains(r.Reason, tt.reason) {
				t.Errorf("reason %q, want it to contain %q", r.Reason, tt.reason)
			}
			stopped := false
			for _, g := range r.Gates {
				switch {
				case stopped:
					if g.Status != NotRun || g.Reason != stoppedReason(tt.at) || len(g.Records) > 0 {
						t.Errorf("%s after stop: %s %q with %d records", g.Gate, g.Status, g.Reason, len(g.Records))
					}
				case g.Gate == tt.at:
					stopped = true
					if g.Status == Pass {
						t.Errorf("%s passed", g.Gate)
					}
				case g.Status != Pass:
					t.Errorf("%s: %s %q before the expected stop", g.Gate, g.Status, g.Reason)
				}
			}
			if err := Verify(os.DirFS(dir), r); err != nil {
				t.Errorf("Verify: %v", err)
			}
		})
	}
}

func TestSequenceRunnerErrorDiscardsEvidence(t *testing.T) {
	r, _ := admit(t, passing(), map[Kind]error{Parity: errors.New("no gpu")})
	g := r.Gates[2]
	if g.Gate != Parity || g.Status != NotRun || g.Counts != (Counts{}) || len(g.Records) != 0 {
		t.Fatalf("parity gate = %+v, want NOT_RUN with no evidence", g)
	}
}

func TestSequenceStampsRecords(t *testing.T) {
	results := passing()
	results[Host].Records[0].RunID = "another-run"
	results[Host].Records[0].Gate = Paired
	r, dir := admit(t, results, nil)
	if err := Verify(os.DirFS(dir), r); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}

func TestSequenceRefuses(t *testing.T) {
	run := RunnerFunc(func(context.Context, *Candidate) (Result, error) { return Result{}, nil })
	gates := func(kinds ...Kind) []Gate {
		var g []Gate
		for _, k := range kinds {
			g = append(g, Gate{Kind: k, Runner: run})
		}
		return g
	}
	setting := Candidate{Kind: "setting", Base: "b", Incumbent: "b", Setting: &Setting{Name: "x", From: "1", To: "1"}}
	tests := []struct {
		name string
		seq  Sequence
		c    Candidate
	}{
		{"missing gate", Sequence{Gates: gates(Host, Mutant, Parity, Paired)}, testCandidate},
		{"gates out of order", Sequence{Gates: gates(Host, Parity, Mutant, Paired, HeldOut)}, testCandidate},
		{"nil runner", Sequence{Gates: []Gate{{Kind: Host}, {Kind: Mutant}, {Kind: Parity}, {Kind: Paired}, {Kind: HeldOut}}}, testCandidate},
		{"no incumbent", Sequence{Gates: gates(order...)}, Candidate{Kind: "patch", Base: "b", Patch: "p"}},
		{"patch without hash", Sequence{Gates: gates(order...)}, Candidate{Kind: "patch", Base: "b", Incumbent: "b"}},
		{"setting unchanged", Sequence{Gates: gates(order...)}, setting},
		{"unknown kind", Sequence{Gates: gates(order...)}, Candidate{Kind: "vibes", Base: "b", Incumbent: "b"}},
		{"bad alpha", Sequence{Gates: gates(order...), Alpha: 1.5}, testCandidate},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.seq.Store = &DirStore{Dir: t.TempDir()}
			if _, err := tt.seq.Run(context.Background(), tt.c); err == nil {
				t.Fatal("Run succeeded")
			}
		})
	}
}
