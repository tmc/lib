package eval

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"time"
)

// A Runner runs one gate for a candidate and reports its evidence. An error
// means the gate could not run; the gate is then NOT_RUN and any evidence the
// runner returned is discarded.
type Runner interface {
	Run(ctx context.Context, c *Candidate) (AdmissionResult, error)
}

// RunnerFunc adapts a function to the [Runner] interface.
type RunnerFunc func(ctx context.Context, c *Candidate) (AdmissionResult, error)

// Run calls f(ctx, c).
func (f RunnerFunc) Run(ctx context.Context, c *Candidate) (AdmissionResult, error) { return f(ctx, c) }

// A Result is the evidence a runner reports for one gate. The gate's status
// is computed from it; a runner cannot set the status directly. For a gate
// with a [Derivation], the counts, required checks passed and timing are
// derived from Records; a runner may leave them zero, and if it does not,
// they must be what its records derive.
type AdmissionResult struct {
	Counts         Counts
	Required       []string
	RequiredPassed []string
	Mutation       *Mutation
	Timing         *Timing
	Workload       string
	Records        []*Record
}

// A Gate pairs a gate kind with the runner that runs it.
type AdmissionGate struct {
	Kind   Kind
	Runner Runner
}

// A Sequence runs gates for a candidate and builds its receipt.
type Sequence struct {
	// Gates are the host, mutant, parity, paired and held-out gates, in
	// that order. Run refuses any other sequence.
	Gates []AdmissionGate
	// Store writes the records runners report.
	Store RecordWriter
	// Alpha is the largest sign-test p-value a timing gate accepts;
	// zero means 0.05.
	Alpha float64
	// RunID identifies the run; empty means a random one.
	RunID string
	// Now returns the current time; nil means time.Now.
	Now func() time.Time
}

// Run runs the gates in order for c and returns the receipt. The first gate
// that does not pass stops the run and every later gate is recorded as
// NOT_RUN. Run returns an error only if the sequence or candidate is
// malformed; a gate that cannot run, including one whose records cannot be
// written, is recorded in the receipt.
func (s *Sequence) Run(ctx context.Context, c Candidate) (*Receipt, error) {
	if err := c.check(); err != nil {
		return nil, fmt.Errorf("admission: %w", err)
	}
	if len(s.Gates) != len(order) {
		return nil, fmt.Errorf("admission: %d gates, want %d", len(s.Gates), len(order))
	}
	for i, g := range s.Gates {
		if g.Kind != order[i] || g.Runner == nil {
			return nil, fmt.Errorf("admission: gate %d is %q, want %s with a runner", i, g.Kind, order[i])
		}
	}
	if s.Store == nil {
		return nil, errors.New("admission: no record store")
	}
	now := s.Now
	if now == nil {
		now = time.Now
	}
	r := &Receipt{
		Schema:    Schema,
		RunID:     s.RunID,
		Candidate: c,
		Alpha:     s.Alpha,
		Start:     now(),
	}
	if r.Alpha == 0 {
		r.Alpha = 0.05
	}
	if !(r.Alpha > 0 && r.Alpha < 1) {
		return nil, fmt.Errorf("admission: alpha %v not in (0, 1)", r.Alpha)
	}
	if r.RunID == "" {
		r.RunID = newRunID()
	}

	var stopped Kind
	for _, gate := range s.Gates {
		g := GateResult{Gate: gate.Kind}
		if stopped != "" {
			g.Status, g.Reason = GateNotRun, stoppedReason(stopped)
			r.Gates = append(r.Gates, g)
			continue
		}
		s.runGate(ctx, &g, gate.Runner, r)
		g.Status, g.Reason = judgeGate(&g, r.Gates, r.Alpha)
		if g.Status != GatePass {
			stopped = g.Gate
		}
		r.Gates = append(r.Gates, g)
	}
	r.Verdict, r.Reason = decide(r.Gates)
	r.End = now()
	return r, nil
}

// runGate runs one gate into g and writes the records it reports.
func (s *Sequence) runGate(ctx context.Context, g *GateResult, run Runner, r *Receipt) {
	cand := r.Candidate
	res, err := run.Run(ctx, &cand)
	if err == nil {
		err = ctx.Err()
	}
	if err != nil {
		g.Err = err.Error()
		return
	}
	g.Counts = res.Counts
	g.Required = res.Required
	g.RequiredPassed = res.RequiredPassed
	g.Mutation = res.Mutation
	g.Timing = res.Timing
	g.Workload = res.Workload
	if err := derive(g, res.Records); err != nil {
		*g = GateResult{Gate: g.Gate, Err: err.Error()}
		return
	}
	for _, rec := range res.Records {
		rec.RunID, rec.Gate = r.RunID, g.Gate
		ref, err := s.Store.WriteRecord(rec)
		if err != nil {
			*g = GateResult{Gate: g.Gate, Err: err.Error()}
			return
		}
		g.Records = append(g.Records, ref)
	}
}

func newRunID() string {
	var b [16]byte
	rand.Read(b[:])
	return hex.EncodeToString(b[:])
}
