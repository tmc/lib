package changeadmission

import (
	"bytes"
	"fmt"
	"reflect"
	"slices"

	"github.com/tmc/lib/nvidia/internal/gotest"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
)

// Record formats: how a [Derivation] reads a record.
const (
	// FormatExit is a command that passes if it exits 0.
	FormatExit = "exit"
	// FormatQuiet is a command that passes if it exits 0 and prints
	// nothing, such as gofmt -l.
	FormatQuiet = "quiet"
	// FormatTest2JSON is go test -json output; each test is a check.
	FormatTest2JSON = "test2json"
	// FormatABBA holds ABBA blocks of incumbent A and candidate B as
	// samples in the order A1, B1, B2, A2.
	FormatABBA = "abba"
	// FormatAAIncumbent and FormatAACandidate hold blocks of one arm
	// timed against itself, in the same order.
	FormatAAIncumbent = "aa-incumbent"
	FormatAACandidate = "aa-candidate"
)

// Evidence is what a gate's records determine.
type Evidence struct {
	Counts         Counts
	RequiredPassed []string
	Timing         *Timing
}

// A Derivation recomputes a gate's evidence from the records it cites.
// required names the checks the candidate adds or changes.
type Derivation func(required []string, recs []*Record) (Evidence, error)

// derivations are the derivations of the gates that have one. The mutant
// and parity gates have none yet, and their evidence is the runner's.
var derivations = map[Kind]Derivation{
	Host:    DeriveHost,
	Paired:  DeriveTiming,
	HeldOut: DeriveTiming,
}

// evidence returns g's evidence fields.
func (g *GateResult) evidence() Evidence {
	return Evidence{Counts: g.Counts, RequiredPassed: g.RequiredPassed, Timing: g.Timing}
}

// Verify derives the evidence of g from recs and reports whether it is the
// evidence g states.
func (d Derivation) Verify(g *GateResult, recs []*Record) error {
	ev, err := d(g.Required, recs)
	if err != nil {
		return fmt.Errorf("derive: %w", err)
	}
	return sameEvidence(g.evidence(), ev)
}

func sameEvidence(stated, derived Evidence) error {
	if len(stated.RequiredPassed) == 0 {
		stated.RequiredPassed = nil
	}
	if len(derived.RequiredPassed) == 0 {
		derived.RequiredPassed = nil
	}
	if reflect.DeepEqual(stated, derived) {
		return nil
	}
	return fmt.Errorf("evidence %s, records derive %s", evidenceString(stated), evidenceString(derived))
}

func evidenceString(e Evidence) string {
	t := "no timing"
	if e.Timing != nil {
		t = fmt.Sprintf("timing %+v", *e.Timing)
	}
	return fmt.Sprintf("{counts %+v, required passed %q, %s}", e.Counts, e.RequiredPassed, t)
}

// DeriveHost counts the checks in host gate records: one per FormatExit
// or FormatQuiet record and one per test in a FormatTest2JSON record (see
// [CountTestJSON]). A required check passed if a test of that name passed.
func DeriveHost(required []string, recs []*Record) (Evidence, error) {
	var ev Evidence
	var passed []string
	add := func(c Counts) {
		ev.Counts.Total += c.Total
		ev.Counts.Passed += c.Passed
		ev.Counts.Failed += c.Failed
		ev.Counts.Skipped += c.Skipped
	}
	for _, r := range recs {
		switch r.Format {
		case FormatExit, FormatQuiet:
			ok := r.ExitCode == 0 && (r.Format == FormatExit || len(bytes.TrimSpace(r.Output)) == 0)
			if ok {
				add(Counts{Total: 1, Passed: 1})
			} else {
				add(Counts{Total: 1, Failed: 1})
			}
		case FormatTest2JSON:
			c, p := CountTestJSON(r.Output, r.ExitCode)
			add(c)
			passed = append(passed, p...)
		default:
			return Evidence{}, fmt.Errorf("record %q: host gate cannot read format %q", r.Name, r.Format)
		}
	}
	for _, name := range required {
		if slices.Contains(passed, name) {
			ev.RequiredPassed = append(ev.RequiredPassed, name)
		}
	}
	return ev, nil
}

// CountTestJSON counts the test events in go test -json output from a go
// test that exited with exitCode, as [gotest.Count] does, and returns the
// names of the tests that passed. A package that fails without a failing
// test, such as one that does not build, counts as one failed check; so
// does output that is not test2json, and a nonzero exit without any
// failure reported.
func CountTestJSON(out []byte, exitCode int) (Counts, []string) {
	var runErr error
	if exitCode != 0 {
		runErr = fmt.Errorf("exit status %d", exitCode)
	}
	rep, err := gotest.Count(bytes.NewReader(out), runErr)
	if err != nil {
		return Counts{Total: 1, Failed: 1}, nil
	}
	var passed []string
	for _, t := range rep.With(gotest.Pass) {
		passed = append(passed, t.Name)
	}
	c := Counts{Passed: rep.Passed, Failed: rep.Failed, Skipped: rep.Skipped}
	c.Total = c.Passed + c.Failed + c.Skipped
	return c, passed
}

// DeriveTiming judges timing records with [pairedtiming.Judge]: the ABBA
// blocks of its FormatABBA records against the A/A blocks of its
// FormatAAIncumbent records, and again against those of its
// FormatAACandidate records, for each arm's floor. Alpha does not enter
// the evidence, so only the measurements are kept.
func DeriveTiming(_ []string, recs []*Record) (Evidence, error) {
	var ab, aaInc, aaCand []pairedtiming.Block
	for _, r := range recs {
		blocks, err := blocksOf(r)
		if err != nil {
			return Evidence{}, err
		}
		switch r.Format {
		case FormatABBA:
			ab = append(ab, blocks...)
		case FormatAAIncumbent:
			aaInc = append(aaInc, blocks...)
		case FormatAACandidate:
			aaCand = append(aaCand, blocks...)
		default:
			return Evidence{}, fmt.Errorf("record %q: timing gate cannot read format %q", r.Name, r.Format)
		}
	}
	inc, err := pairedtiming.Judge(ab, aaInc, 0.05)
	if err != nil {
		return Evidence{}, fmt.Errorf("incumbent: %w", err)
	}
	cand, err := pairedtiming.Judge(ab, aaCand, 0.05)
	if err != nil {
		return Evidence{}, fmt.Errorf("candidate: %w", err)
	}
	return Evidence{Timing: &Timing{
		Pairs:          inc.Blocks,
		Wins:           inc.Wins,
		Losses:         inc.Losses,
		Delta:          inc.Delta,
		SignP:          inc.P,
		FloorIncumbent: inc.Floor,
		FloorCandidate: cand.Floor,
	}}, nil
}

func blocksOf(r *Record) ([]pairedtiming.Block, error) {
	s := r.Samples
	if len(s) == 0 || len(s)%4 != 0 {
		return nil, fmt.Errorf("record %q: %d samples is not a whole number of ABBA blocks", r.Name, len(s))
	}
	var blocks []pairedtiming.Block
	for i := 0; i < len(s); i += 4 {
		blocks = append(blocks, pairedtiming.Block{A1: s[i], B1: s[i+1], B2: s[i+2], A2: s[i+3]})
	}
	return blocks, nil
}

// derive replaces g's evidence with what its records derive, if its kind
// has a derivation and it reported records. A runner may also report the
// evidence; if it differs from its records', the gate could not run.
func derive(g *GateResult, recs []*Record) error {
	d, ok := derivations[g.Gate]
	if !ok || len(recs) == 0 {
		return nil
	}
	ev, err := d(g.Required, recs)
	if err != nil {
		return fmt.Errorf("derive: %w", err)
	}
	if stated := g.evidence(); !reflect.DeepEqual(stated, Evidence{}) && !reflect.DeepEqual(stated, Evidence{RequiredPassed: []string{}}) {
		if err := sameEvidence(stated, ev); err != nil {
			return fmt.Errorf("runner %w", err)
		}
	}
	g.Counts, g.RequiredPassed, g.Timing = ev.Counts, ev.RequiredPassed, ev.Timing
	return nil
}
