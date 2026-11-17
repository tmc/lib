package eval

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

var testCandidate = Candidate{
	Kind:      "patch",
	Base:      "ae512c8e1",
	Patch:     "9f2c",
	Incumbent: "ae512c8e1",
}

// hostRecords returns a go test -json record of ten tests and two skips in
// which TestNew's action is newAction.
func hostRecords(newAction string) []*Record {
	var out []byte
	for i := range 9 {
		out = fmt.Appendf(out, `{"Action":"pass","Package":"m","Test":"TestOld%d"}`+"\n", i)
	}
	out = fmt.Appendf(out, `{"Action":%q,"Package":"m","Test":"TestNew"}`+"\n", newAction)
	out = fmt.Appendf(out, `{"Action":"skip","Package":"m","Test":"TestGPU1"}`+"\n")
	out = fmt.Appendf(out, `{"Action":"skip","Package":"m","Test":"TestGPU2"}`+"\n")
	exit := 0
	if newAction == "fail" {
		exit = 1
	}
	return []*Record{{Name: "go test", Format: FormatTest2JSON, Output: out, ExitCode: exit}}
}

// timingRecords returns n ABBA blocks in which the candidate's relative
// difference from the incumbent is delta, and A/A blocks with floors 1/64
// for the incumbent and 1/32 for the candidate. The samples are exact in
// binary, so the derived numbers are too.
func timingRecords(n int, delta float64) []*Record {
	var ab []float64
	b := 16 * (1 + delta)
	for range n {
		ab = append(ab, 16, b, b, 16)
	}
	return []*Record{
		{Name: "abba", Format: FormatABBA, Samples: ab},
		{Name: "aa incumbent", Format: FormatAAIncumbent, Samples: []float64{16, 16.25, 16.25, 16, 16, 16.125, 16.125, 16}},
		{Name: "aa candidate", Format: FormatAACandidate, Samples: []float64{16, 16.5, 16.5, 16}},
	}
}

// passing returns runner results that pass every gate.
func passing() map[Kind]*AdmissionResult {
	rec := func(name string) []*Record {
		return []*Record{{Name: name, Samples: []float64{1, 2}}}
	}
	return map[Kind]*AdmissionResult{
		Host:    {Required: []string{"TestNew"}, Records: hostRecords("pass")},
		Mutant:  {Mutation: &Mutation{Description: "zero output", Before: "a", After: "b", RejectedBy: Parity}, Records: rec("mutant")},
		Parity:  {Counts: Counts{Total: 8, Passed: 8}, Records: rec("parity")},
		Paired:  {Workload: "tune-v1", Records: timingRecords(10, -0.125)},
		HeldOut: {Workload: "heldout-v1", Records: timingRecords(10, -0.125)},
	}
}

// admit runs a sequence whose runners return results, or errs for the
// gates in errs, and stores records in a fresh directory.
func admit(t *testing.T, results map[Kind]*AdmissionResult, errs map[Kind]error) (*Receipt, string) {
	t.Helper()
	dir := t.TempDir()
	clock := time.Date(2026, 11, 9, 0, 0, 0, 0, time.UTC)
	s := &Sequence{
		Store: &DirStore{Dir: dir},
		RunID: "run-1",
		Now:   func() time.Time { clock = clock.Add(time.Second); return clock },
	}
	for _, k := range order {
		s.Gates = append(s.Gates, AdmissionGate{Kind: k, Runner: RunnerFunc(func(context.Context, *Candidate) (AdmissionResult, error) {
			if err := errs[k]; err != nil {
				return AdmissionResult{Counts: Counts{Total: 1, Passed: 1}}, err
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
		edit    func(map[Kind]*AdmissionResult)
		errs    map[Kind]error
		verdict AdmissionVerdict
		at      Kind   // first gate that did not pass; "" if none
		reason  string // substring of the receipt reason
	}{
		{name: "all pass", verdict: Retained},
		{name: "host test fails", edit: func(m map[Kind]*AdmissionResult) { m[Host].Records = hostRecords("fail") },
			verdict: Rejected, at: Host, reason: "1 of 12 failed"},
		{name: "host all skipped", edit: func(m map[Kind]*AdmissionResult) {
			m[Host].Records = []*Record{{Format: FormatTest2JSON, Output: []byte(`{"Action":"skip","Test":"TestNew"}`)}}
		}, verdict: Withheld, at: Host, reason: "0 of 1 passed"},
		{name: "host required test skipped", edit: func(m map[Kind]*AdmissionResult) { m[Host].Records = hostRecords("skip") },
			verdict: Withheld, at: Host, reason: "required check TestNew did not pass"},
		{name: "host runner overstates its records", edit: func(m map[Kind]*AdmissionResult) {
			m[Host].Counts = Counts{Total: 12, Passed: 12}
		}, verdict: Withheld, at: Host, reason: "records derive"},
		{name: "host runner claims a required pass", edit: func(m map[Kind]*AdmissionResult) {
			m[Host].Records = hostRecords("skip")
			m[Host].Counts = Counts{Total: 12, Passed: 9, Skipped: 3}
			m[Host].RequiredPassed = []string{"TestNew"}
		}, verdict: Withheld, at: Host, reason: "records derive"},
		{name: "host record format unknown", edit: func(m map[Kind]*AdmissionResult) { m[Host].Records[0].Format = "" },
			verdict: Withheld, at: Host, reason: "cannot read format"},
		{name: "host has no records", edit: func(m map[Kind]*AdmissionResult) {
			m[Host].Records = nil
			m[Host].Counts = Counts{Total: 1, Passed: 1}
			m[Host].Required = nil
		}, verdict: Withheld, at: Host, reason: "no run records"},
		{name: "host runner error", errs: map[Kind]error{Host: errors.New("no toolchain")},
			verdict: Withheld, at: Host, reason: "runner: no toolchain"},
		{name: "mutation does not apply", edit: func(m map[Kind]*AdmissionResult) { m[Mutant].Mutation.After = "a" },
			verdict: Withheld, at: Mutant, reason: "did not change what runs"},
		{name: "mutant not rejected", edit: func(m map[Kind]*AdmissionResult) { m[Mutant].Mutation.RejectedBy = "" },
			verdict: Withheld, at: Mutant, reason: "no gate rejected the mutant"},
		{name: "mutant rejected by itself", edit: func(m map[Kind]*AdmissionResult) { m[Mutant].Mutation.RejectedBy = Mutant },
			verdict: Withheld, at: Mutant, reason: "unknown gate"},
		{name: "no mutant", edit: func(m map[Kind]*AdmissionResult) { m[Mutant].Mutation = nil },
			verdict: Withheld, at: Mutant, reason: "no mutant generated"},
		{name: "mutant has no records", edit: func(m map[Kind]*AdmissionResult) { m[Mutant].Records = nil },
			verdict: Withheld, at: Mutant, reason: "no run records"},
		{name: "tokens change", edit: func(m map[Kind]*AdmissionResult) { m[Parity].Counts = Counts{Total: 8, Passed: 7, Failed: 1} },
			verdict: Rejected, at: Parity, reason: "1 of 8 failed"},
		{name: "slower", edit: func(m map[Kind]*AdmissionResult) { m[Paired].Records = timingRecords(10, 0.125) },
			verdict: Rejected, at: Paired, reason: "slower"},
		{name: "effect inside A/A floor", edit: func(m map[Kind]*AdmissionResult) { m[Paired].Records = timingRecords(10, -0.0078125) },
			verdict: Rejected, at: Paired, reason: "within the A/A floor"},
		{name: "A/A floor not measured", edit: func(m map[Kind]*AdmissionResult) {
			m[Paired].Records[2].Samples = []float64{16, 16, 16, 16}
		}, verdict: Withheld, at: Paired, reason: "A/A floor not measured"},
		{name: "no A/A record", edit: func(m map[Kind]*AdmissionResult) { m[Paired].Records = m[Paired].Records[:2] },
			verdict: Withheld, at: Paired, reason: "need A/B and A/A blocks"},
		{name: "runner overstates timing", edit: func(m map[Kind]*AdmissionResult) {
			m[Paired].Timing = &Timing{Pairs: 10, Wins: 10, Delta: -0.5, SignP: timing.SignTest(10, 0), FloorIncumbent: 0.02, FloorCandidate: 0.03}
		}, verdict: Withheld, at: Paired, reason: "records derive"},
		{name: "too few pairs", edit: func(m map[Kind]*AdmissionResult) { m[Paired].Records = timingRecords(3, -0.25) },
			verdict: Rejected, at: Paired, reason: "sign test p=0.25"},
		{name: "partial block", edit: func(m map[Kind]*AdmissionResult) { m[Paired].Records[0].Samples = []float64{16, 14, 14} },
			verdict: Withheld, at: Paired, reason: "not a whole number of ABBA blocks"},
		{name: "no pairs", edit: func(m map[Kind]*AdmissionResult) { m[Paired].Records = nil },
			verdict: Withheld, at: Paired, reason: "no pairs"},
		{name: "timing has no records", edit: func(m map[Kind]*AdmissionResult) {
			m[Paired].Records = nil
			m[Paired].Timing = &Timing{Pairs: 10, Wins: 10, Delta: -0.125, SignP: timing.SignTest(10, 0), FloorIncumbent: 0.02, FloorCandidate: 0.03}
		}, verdict: Withheld, at: Paired, reason: "no run records"},
		{name: "timing delta not a relative difference", edit: func(m map[Kind]*AdmissionResult) {
			m[Paired].Records = nil
			m[Paired].Timing = &Timing{Pairs: 10, Wins: 10, Delta: math.Inf(-1), SignP: timing.SignTest(10, 0), FloorIncumbent: 0.02, FloorCandidate: 0.03}
		}, verdict: Withheld, at: Paired, reason: "not a relative difference"},
		{name: "held-out is the tuning workload", edit: func(m map[Kind]*AdmissionResult) { m[HeldOut].Workload = "tune-v1" },
			verdict: Withheld, at: HeldOut, reason: "is the paired workload"},
		{name: "held-out slower", edit: func(m map[Kind]*AdmissionResult) { m[HeldOut].Records = timingRecords(10, 0.0625) },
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
					if g.Status != GateNotRun || g.Reason != stoppedReason(tt.at) || len(g.Records) > 0 {
						t.Errorf("%s after stop: %s %q with %d records", g.Gate, g.Status, g.Reason, len(g.Records))
					}
				case g.Gate == tt.at:
					stopped = true
					if g.Status == GatePass {
						t.Errorf("%s passed", g.Gate)
					}
				case g.Status != GatePass:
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
	if g.Gate != Parity || g.Status != GateNotRun || g.Counts != (Counts{}) || len(g.Records) != 0 {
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
	run := RunnerFunc(func(context.Context, *Candidate) (AdmissionResult, error) { return AdmissionResult{}, nil })
	gates := func(kinds ...Kind) []AdmissionGate {
		var g []AdmissionGate
		for _, k := range kinds {
			g = append(g, AdmissionGate{Kind: k, Runner: run})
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
		{"nil runner", Sequence{Gates: []AdmissionGate{{Kind: Host}, {Kind: Mutant}, {Kind: Parity}, {Kind: Paired}, {Kind: HeldOut}}}, testCandidate},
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
