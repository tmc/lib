package eval

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// Schema identifies the receipt encoding.
const Schema = "changeadmission/v2"

// A Kind names a gate.
type Kind string

const (
	Host    Kind = "host"    // host build, vet and test gate
	Mutant  Kind = "mutant"  // a generated mutant must be rejected
	Parity  Kind = "parity"  // token parity against the incumbent
	Paired  Kind = "paired"  // paired ABBA timing against the incumbent
	HeldOut Kind = "heldout" // paired timing on a workload not used for tuning
)

// order is the gate sequence every receipt follows.
var order = []Kind{Host, Mutant, Parity, Paired, HeldOut}

// A Status is a gate's outcome.
type Status string

const (
	GatePass   Status = "PASS"
	GateFail   Status = "FAIL"
	GateNotRun Status = "NOT_RUN"
)

// A Verdict is a candidate's outcome.
type AdmissionVerdict string

const (
	Retained AdmissionVerdict = "RETAINED" // every gate passed
	Rejected AdmissionVerdict = "REJECTED" // a gate failed
	Withheld AdmissionVerdict = "WITHHELD" // a gate could not run or its evidence is incomplete
)

// A Candidate is the change under admission.
type Candidate struct {
	Kind      string   `json:"kind"`                   // "patch" or "setting"
	Base      string   `json:"base"`                   // commit the change applies to
	Patch     string   `json:"patch_sha256,omitempty"` // SHA-256 of the patch, for a patch
	Setting   *Setting `json:"setting,omitempty"`      // the change, for a setting
	Incumbent string   `json:"incumbent"`              // what the candidate is compared against
	// Ignored lists evidence files shipped inside the candidate. They are
	// never read; the receipt notes them.
	Ignored []string `json:"ignored_evidence,omitempty"`
}

// A Setting is a change to one runtime setting.
type Setting struct {
	Name string `json:"name"`
	From string `json:"from"`
	To   string `json:"to"`
}

func (c *Candidate) check() error {
	if c.Base == "" {
		return errors.New("candidate has no base")
	}
	if c.Incumbent == "" {
		return errors.New("candidate names no incumbent")
	}
	switch c.Kind {
	case "patch":
		if c.Patch == "" || c.Setting != nil {
			return errors.New("patch candidate needs a patch hash and no setting")
		}
	case "setting":
		if c.Setting == nil || c.Patch != "" {
			return errors.New("setting candidate needs a setting and no patch hash")
		}
		if c.Setting.Name == "" || c.Setting.From == c.Setting.To {
			return errors.New("setting candidate does not change a named setting")
		}
	default:
		return fmt.Errorf("unknown candidate kind %q", c.Kind)
	}
	return nil
}

// Counts are a gate's denominators: tests for the host gate, prompts for the
// parity gate. Skipped checks are neither passed nor failed.
type Counts struct {
	Total   int `json:"total"`
	Passed  int `json:"passed"`
	Failed  int `json:"failed"`
	Skipped int `json:"skipped"`
}

// A Mutation is the mutant the mutant gate generated and what became of it.
type Mutation struct {
	Description string `json:"description"`
	// Before and After hash what runs without and with the mutation: the
	// module image for a kernel patch, the effective setting for a setting
	// change. Equal hashes mean the mutation did not apply.
	Before     string `json:"before"`
	After      string `json:"after"`
	RejectedBy Kind   `json:"rejected_by,omitempty"` // the gate that rejected the mutant
}

// Timing is a paired comparison of candidate and incumbent.
type Timing struct {
	Pairs  int `json:"pairs"`  // ABBA blocks
	Wins   int `json:"wins"`   // blocks the candidate won
	Losses int `json:"losses"` // blocks the candidate lost
	// Delta is pairedtiming.Verdict.Delta: the median relative paired
	// difference (B-A)/A, negative when the candidate is faster.
	Delta float64 `json:"delta"`
	SignP float64 `json:"sign_p"` // pairedtiming.SignTest(Wins, Losses)
	// The floors are pairedtiming.Verdict.Floor for each arm: the largest
	// |(B-A)/A| over A/A blocks of the arm against itself.
	FloorIncumbent float64 `json:"floor_incumbent"`
	FloorCandidate float64 `json:"floor_candidate"`
}

// A GateResult is one gate's entry in a receipt.
type GateResult struct {
	Gate   Kind   `json:"gate"`
	Status Status `json:"status"`
	Reason string `json:"reason"`
	Err    string `json:"error,omitempty"` // why the runner could not run the gate
	Counts Counts `json:"counts"`
	// Required names the checks the candidate itself adds or changes;
	// each must appear in RequiredPassed, so a skipped one cannot pass.
	Required       []string  `json:"required,omitempty"`
	RequiredPassed []string  `json:"required_passed,omitempty"`
	Mutation       *Mutation `json:"mutation,omitempty"`
	Timing         *Timing   `json:"timing,omitempty"`
	Workload       string    `json:"workload,omitempty"` // prompts and arrival seed set used
	Records        []Ref     `json:"records,omitempty"`
}

// A Receipt is the outcome of one admission run.
type Receipt struct {
	Schema    string           `json:"schema"`
	RunID     string           `json:"run_id"`
	Candidate Candidate        `json:"candidate"`
	Alpha     float64          `json:"alpha"` // largest sign-test p-value a timing gate accepts
	Start     time.Time        `json:"start"`
	End       time.Time        `json:"end"`
	Gates     []GateResult     `json:"gates"`
	Verdict   AdmissionVerdict `json:"verdict"`
	Reason    string           `json:"reason"`
}

// judge returns the status a gate's evidence supports. Earlier gates are
// consulted only by the held-out gate, whose workload must differ from the
// paired gate's.
func judgeGate(g *GateResult, earlier []GateResult, alpha float64) (Status, string) {
	if g.Err != "" {
		return GateNotRun, "runner: " + g.Err
	}
	switch g.Gate {
	case Host, Parity:
		c := g.Counts
		switch {
		case c.Total != c.Passed+c.Failed+c.Skipped || min(c.Passed, c.Failed, c.Skipped) < 0:
			return GateNotRun, fmt.Sprintf("counts do not add up: %d total, %d passed, %d failed, %d skipped", c.Total, c.Passed, c.Failed, c.Skipped)
		case c.Failed > 0:
			return GateFail, fmt.Sprintf("%d of %d failed", c.Failed, c.Total)
		case c.Passed == 0:
			return GateNotRun, fmt.Sprintf("0 of %d passed", c.Total)
		}
		for _, name := range g.Required {
			if !slices.Contains(g.RequiredPassed, name) {
				return GateNotRun, fmt.Sprintf("required check %s did not pass", name)
			}
		}
		if len(g.Records) == 0 {
			return GateNotRun, "no run records"
		}
		return GatePass, fmt.Sprintf("%d of %d passed, %d skipped", c.Passed, c.Total, c.Skipped)
	case Mutant:
		m := g.Mutation
		switch {
		case m == nil:
			return GateNotRun, "no mutant generated"
		case m.Before == "" || m.After == "":
			return GateNotRun, "mutation hashes missing"
		case m.Before == m.After:
			return GateNotRun, "mutation did not change what runs"
		case m.RejectedBy == "":
			return GateNotRun, "no gate rejected the mutant"
		case m.RejectedBy == Mutant || !slices.Contains(order, m.RejectedBy):
			return GateNotRun, fmt.Sprintf("mutant rejected by unknown gate %q", m.RejectedBy)
		case len(g.Records) == 0:
			return GateNotRun, "no run records"
		}
		return GatePass, fmt.Sprintf("mutant rejected by %s", m.RejectedBy)
	case Paired, HeldOut:
		t := g.Timing
		switch {
		case t == nil || t.Pairs == 0:
			return GateNotRun, "no pairs"
		case t.Wins < 0 || t.Losses < 0 || t.Wins+t.Losses > t.Pairs:
			return GateNotRun, fmt.Sprintf("%d wins and %d losses in %d pairs", t.Wins, t.Losses, t.Pairs)
		case !(t.Delta > -1) || math.IsInf(t.Delta, 0):
			return GateNotRun, fmt.Sprintf("delta %v is not a relative difference", t.Delta)
		case !(t.FloorIncumbent > 0) || !(t.FloorCandidate > 0):
			return GateNotRun, "A/A floor not measured for both arms"
		case t.SignP != timing.SignTest(t.Wins, t.Losses):
			return GateNotRun, fmt.Sprintf("sign p %v is not SignTest(%d, %d)", t.SignP, t.Wins, t.Losses)
		case g.Workload == "":
			return GateNotRun, "workload not recorded"
		case len(g.Records) == 0:
			return GateNotRun, "no run records"
		}
		if g.Gate == HeldOut {
			for _, e := range earlier {
				if e.Gate == Paired && e.Workload == g.Workload {
					return GateNotRun, fmt.Sprintf("held-out workload %s is the paired workload", g.Workload)
				}
			}
		}
		floor := max(t.FloorIncumbent, t.FloorCandidate)
		switch out, why := timing.Decide(t.Delta, floor, t.SignP, alpha); out {
		case timing.Faster:
			return GatePass, fmt.Sprintf("faster: delta %.4f beyond A/A floor ±%.4f in %d pairs, p=%.4g", t.Delta, floor, t.Pairs, t.SignP)
		case timing.Slower:
			return GateFail, fmt.Sprintf("slower: delta %.4f beyond A/A floor ±%.4f in %d pairs, p=%.4g", t.Delta, floor, t.Pairs, t.SignP)
		default:
			return GateFail, fmt.Sprintf("no claim: delta %.4f, A/A floor ±%.4f, p=%.4g: %s", t.Delta, floor, t.SignP, why)
		}
	}
	return GateNotRun, fmt.Sprintf("unknown gate %q", g.Gate)
}

// decide returns the verdict for gate statuses in sequence order.
func decide(gates []GateResult) (AdmissionVerdict, string) {
	for _, g := range gates {
		switch g.Status {
		case GatePass:
			continue
		case GateFail:
			return Rejected, fmt.Sprintf("%s: %s", g.Gate, g.Reason)
		default:
			return Withheld, fmt.Sprintf("%s: %s", g.Gate, g.Reason)
		}
	}
	return Retained, "every gate passed"
}

// stoppedReason is the reason recorded for a gate after the first one that
// did not pass.
func stoppedReason(at Kind) string { return fmt.Sprintf("stopped at %s", at) }

// WriteReceipt writes r to w as indented JSON.
func WriteReceipt(w io.Writer, r *Receipt) error {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return fmt.Errorf("encode receipt: %w", err)
	}
	if _, err := w.Write(append(b, '\n')); err != nil {
		return fmt.Errorf("write receipt: %w", err)
	}
	return nil
}

// ReadReceipt reads one receipt from r. It rejects unknown fields, trailing
// data and an unknown schema; it does not check the receipt against its
// records (see [Verify]).
func ReadReceipt(r io.Reader) (*Receipt, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read receipt: %w", err)
	}
	var rc Receipt
	if err := admissionDecodeStrict(b, &rc); err != nil {
		return nil, fmt.Errorf("decode receipt: %w", err)
	}
	if rc.Schema != Schema {
		return nil, fmt.Errorf("decode receipt: schema %q, want %q", rc.Schema, Schema)
	}
	return &rc, nil
}

func admissionDecodeStrict(b []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		return errors.New("trailing data")
	}
	return nil
}
