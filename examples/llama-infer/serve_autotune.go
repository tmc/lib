package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"time"

	"github.com/tmc/lib/nvidia/x/changeadmission"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
)

// Continual autotuning (serve.continual_autotune) challenges the serving
// step's active variant, the incumbent, with candidate variants one at a
// time. A candidate replaces the incumbent only after four gates, in order:
//
//  1. static: the engine can run the candidate at all;
//  2. parity: on the same input the candidate's greedy tokens match the
//     incumbent's;
//  3. ABBA: interleaved ABBA blocks of IKET-traced sessions, compared by
//     cudaotlp.DiffIKETSpans as step sums, show the candidate faster in
//     the median, by more than the A/A noise floor, with a sign test
//     p-value below alpha;
//  4. swap: the engine makes the candidate live between steps.
//
// No single timing decides a swap: the sign test needs every block, and a
// block count that could not reach alpha even with every block a win is
// rejected before anything runs. An A/A run of the incumbent against itself
// precedes the candidates; if the sign test separates the incumbent from
// itself the instrument is broken and the round swaps nothing.

// A serveAutotuneCandidate is a serving-step variant that can be swapped in
// between steps without reloading weights or dropping sequences.
type serveAutotuneCandidate struct {
	ID string
	// Splits is the number of blocks that attend each row and key head of
	// a step, capped by the step's partial-result capacity; 0 selects the
	// default heuristic.
	Splits int

	// combineMutant, set only by tests, makes ServeAttentionCombine join
	// one split fewer than attention wrote: a candidate parity must reject.
	combineMutant bool
}

// enode describes c for the enode attribute of its lineage span.
func (c serveAutotuneCandidate) enode() string {
	s := "serve_attention.splits=" + strconv.Itoa(c.Splits)
	if c.Splits == 0 {
		s = "serve_attention.splits=default"
	}
	if c.combineMutant {
		s += ",combine_mutant"
	}
	return s
}

// A serveAutotuneEngine runs the gates' work for runServeAutotune.
type serveAutotuneEngine interface {
	// Check reports whether c can run on the engine, without running it.
	Check(c serveAutotuneCandidate) error
	// Parity runs one input under incumbent and under c and reports an
	// error if their outputs disagree.
	Parity(ctx context.Context, incumbent, c serveAutotuneCandidate) error
	// Session runs one IKET-traced timing session with c active and
	// returns its spans: a capture span whose children are the steps.
	// Every session of a round runs the same steps.
	Session(ctx context.Context, c serveAutotuneCandidate) ([]cudaotlp.Span, error)
	// Swap makes c the live variant between steps. On error the
	// incumbent stays live.
	Swap(ctx context.Context, c serveAutotuneCandidate) error
}

// serveAutotuneOptions configures runServeAutotune.
type serveAutotuneOptions struct {
	// Blocks is the number of ABBA blocks per comparison; 12 if zero.
	Blocks int
	// Alpha is the sign test's significance level; 0.05 if zero.
	Alpha float64
	// Now returns the time recorded in lineage; time.Now if nil.
	Now func() time.Time
}

func (o serveAutotuneOptions) withDefaults() serveAutotuneOptions {
	if o.Blocks == 0 {
		o.Blocks = 12
	}
	if o.Alpha == 0 {
		o.Alpha = 0.05
	}
	if o.Now == nil {
		o.Now = time.Now
	}
	return o
}

// Gates a candidate can fail, recorded as its trial's Gate.
const (
	serveAutotuneGateStatic = "static"
	serveAutotuneGateParity = "parity"
	serveAutotuneGateABBA   = "abba"
	serveAutotuneGateSwap   = "swap"
)

// A serveAutotuneTrial is one candidate's evaluation.
type serveAutotuneTrial struct {
	Candidate serveAutotuneCandidate
	// Parent is the ID of the incumbent the candidate challenged, and
	// Generation the generation it would become.
	Parent     string
	Generation int
	// Gate is the gate the candidate failed, or "" if it was promoted;
	// Err says why.
	Gate string
	Err  error
	// ABBA is the comparison against the incumbent, set when the
	// candidate reached gate 3. Its ratios are incumbent over candidate
	// step sums: above 1 means the candidate is faster.
	ABBA       pairedtiming.Summary
	Promoted   bool
	Start, End time.Time
}

// A serveAutotuneRound is the outcome of runServeAutotune.
type serveAutotuneRound struct {
	// Champion is the live variant after the round.
	Champion serveAutotuneCandidate
	// Control is the A/A comparison of the starting incumbent with itself,
	// and NoisePct its noise floor: the median over blocks of
	// |ratio - 1|, in percent.
	Control  pairedtiming.Summary
	NoisePct float64
	// Alpha is the significance level the round used.
	Alpha  float64
	Trials []serveAutotuneTrial
}

// verdict returns the round's admission outcome: RETAINED if a candidate
// was promoted, REJECTED if candidates ran and none was, and WITHHELD for a
// round that judged none, including a nil round.
func (r *serveAutotuneRound) verdict() (changeadmission.Verdict, string) {
	switch {
	case r == nil:
		return changeadmission.Withheld, "no round"
	case len(r.Trials) == 0:
		return changeadmission.Withheld, "no candidates judged"
	}
	for _, t := range r.Trials {
		if t.Promoted {
			return changeadmission.Retained, fmt.Sprintf("promoted %s, champion %s", t.Candidate.ID, r.Champion.ID)
		}
	}
	return changeadmission.Rejected, fmt.Sprintf("none of %d candidates beat %s", len(r.Trials), r.Champion.ID)
}

// runServeAutotune challenges incumbent with each candidate in turn,
// swapping in each one that passes every gate; later candidates challenge
// the new incumbent. It returns an error, with the round so far, if the
// options are unusable, the candidates are malformed, or the A/A control
// fails.
func runServeAutotune(ctx context.Context, eng serveAutotuneEngine, incumbent serveAutotuneCandidate, cands []serveAutotuneCandidate, opts serveAutotuneOptions) (*serveAutotuneRound, error) {
	opts = opts.withDefaults()
	if p := pairedtiming.SignTest(opts.Blocks, 0); p >= opts.Alpha {
		return nil, fmt.Errorf("autotune: %d blocks cannot reach significance %v (best p %.4g)", opts.Blocks, opts.Alpha, p)
	}
	seen := map[string]bool{incumbent.ID: true}
	if incumbent.ID == "" {
		return nil, errors.New("autotune: incumbent has no id")
	}
	for _, c := range cands {
		if c.ID == "" || seen[c.ID] {
			return nil, fmt.Errorf("autotune: candidate id %q is empty or repeated", c.ID)
		}
		seen[c.ID] = true
	}

	round := &serveAutotuneRound{Champion: incumbent, Alpha: opts.Alpha}
	control, err := serveAutotuneABBA(ctx, eng, incumbent, incumbent, opts.Blocks)
	if err != nil {
		return round, fmt.Errorf("autotune: a/a control: %w", err)
	}
	round.Control = control
	round.NoisePct = serveAutotuneNoisePct(control.Ratios)
	if control.SignP < opts.Alpha {
		return round, fmt.Errorf("autotune: a/a control separates the incumbent from itself: %d wins, %d losses, p %.4g", control.Wins, control.Losses, control.SignP)
	}

	gen := 1
	for _, c := range cands {
		t := serveAutotuneTrial{Candidate: c, Parent: round.Champion.ID, Generation: gen + 1, Start: opts.Now()}
		t.Gate, t.Err = serveAutotuneGates(ctx, eng, round.Champion, c, round.NoisePct, opts, &t.ABBA)
		if t.Gate == "" {
			t.Promoted = true
			round.Champion = c
			gen++
		}
		t.End = opts.Now()
		round.Trials = append(round.Trials, t)
		if err := ctx.Err(); err != nil {
			return round, err
		}
	}
	return round, nil
}

// serveAutotuneGates runs the four gates for c against incumbent and
// returns the gate c failed, or "" once c is live.
func serveAutotuneGates(ctx context.Context, eng serveAutotuneEngine, incumbent, c serveAutotuneCandidate, noisePct float64, opts serveAutotuneOptions, abba *pairedtiming.Summary) (string, error) {
	if err := eng.Check(c); err != nil {
		return serveAutotuneGateStatic, err
	}
	if err := eng.Parity(ctx, incumbent, c); err != nil {
		return serveAutotuneGateParity, err
	}
	s, err := serveAutotuneABBA(ctx, eng, incumbent, c, opts.Blocks)
	if err != nil {
		return serveAutotuneGateABBA, err
	}
	*abba = s
	if gain := 100 * (s.Ratio - 1); s.Ratio <= 1 || s.SignP >= opts.Alpha || gain <= noisePct {
		return serveAutotuneGateABBA, fmt.Errorf("median ratio %.4f (%+.2f%%, a/a noise %.2f%%), %d wins, %d losses, p %.4g",
			s.Ratio, gain, noisePct, s.Wins, s.Losses, s.SignP)
	}
	if err := eng.Swap(ctx, c); err != nil {
		return serveAutotuneGateSwap, err
	}
	return "", nil
}

// serveAutotuneABBA times blocks ABBA blocks of a and b, each sample one
// session's step sum, and returns their paired summary.
func serveAutotuneABBA(ctx context.Context, eng serveAutotuneEngine, a, b serveAutotuneCandidate, blocks int) (pairedtiming.Summary, error) {
	bs := make([]pairedtiming.Block, blocks)
	for i := range bs {
		var s [4][]cudaotlp.Span
		for j, c := range [4]serveAutotuneCandidate{a, b, b, a} {
			if err := ctx.Err(); err != nil {
				return pairedtiming.Summary{}, err
			}
			spans, err := eng.Session(ctx, c)
			if err != nil {
				return pairedtiming.Summary{}, fmt.Errorf("block %d session %d (%s): %w", i, j, c.ID, err)
			}
			s[j] = spans
		}
		a1, b1, err := serveAutotuneStepSums(s[0], s[1])
		if err != nil {
			return pairedtiming.Summary{}, fmt.Errorf("block %d: %w", i, err)
		}
		a2, b2, err := serveAutotuneStepSums(s[3], s[2])
		if err != nil {
			return pairedtiming.Summary{}, fmt.Errorf("block %d: %w", i, err)
		}
		bs[i] = pairedtiming.Block{A1: a1, B1: b1, B2: b2, A2: a2}
	}
	return pairedtiming.Analyze(bs, 0)
}

// serveAutotuneStepSums compares two sessions with cudaotlp.DiffIKETSpans
// and returns each one's step sum in nanoseconds. It fails unless both
// sessions ran the same, nonempty, set of steps.
func serveAutotuneStepSums(a, b []cudaotlp.Span) (aNs, bNs float64, err error) {
	_, sum, err := cudaotlp.DiffIKETSpans("incumbent", a, "candidate", b)
	if err != nil {
		return 0, 0, err
	}
	steps := 0
	for _, n := range sum.Nodes {
		if n.Level != "step" {
			continue
		}
		if n.Status != "both" {
			return 0, 0, fmt.Errorf("sessions differ: step %s is %s", n.Path, n.Status)
		}
		steps++
	}
	if steps == 0 {
		return 0, 0, errors.New("sessions have no steps")
	}
	root := sum.Nodes[0]
	if root.ADurNs <= 0 || root.BDurNs <= 0 {
		return 0, 0, fmt.Errorf("sessions have step sums %d and %d ns", root.ADurNs, root.BDurNs)
	}
	return float64(root.ADurNs), float64(root.BDurNs), nil
}

// serveAutotuneNoisePct returns the median of |r - 1| over ratios, in percent.
func serveAutotuneNoisePct(ratios []float64) float64 {
	if len(ratios) == 0 {
		return 0
	}
	d := make([]float64, len(ratios))
	for i, r := range ratios {
		d[i] = 100 * math.Abs(r-1)
	}
	slices.Sort(d)
	if n := len(d); n%2 == 0 {
		return (d[n/2-1] + d[n/2]) / 2
	}
	return d[len(d)/2]
}

// lineage returns one candidate lineage span per trial, admitted or not,
// in a trace derived from traceSeed.
func (r *serveAutotuneRound) lineage(traceSeed string) ([]cudaotlp.Span, error) {
	traceID := cudaotlp.DeterministicTraceID("llama_infer.autotune", traceSeed)
	var spans []cudaotlp.Span
	for _, t := range r.Trials {
		status := "promoted"
		if t.Gate != "" {
			status = "rejected_" + t.Gate
		}
		var delta float64
		if t.ABBA.Ratio > 0 {
			delta = 100 * (1/t.ABBA.Ratio - 1)
		}
		extra := map[string]any{
			"control_pairs":        len(r.Control.Ratios),
			"control_sign_p_value": r.Control.SignP,
		}
		if t.ABBA.Ratios != nil {
			extra["pairs"] = len(t.ABBA.Ratios)
			extra["sign_wins_a"] = t.ABBA.Losses
			extra["sign_wins_b"] = t.ABBA.Wins
			extra["sign_ties"] = len(t.ABBA.Ratios) - t.ABBA.Wins - t.ABBA.Losses
			extra["sign_p_value"] = t.ABBA.SignP
			extra["statistically_significant"] = t.ABBA.SignP < r.Alpha
		}
		if t.Err != nil {
			extra["error"] = t.Err.Error()
		}
		rec := cudaotlp.CandidateLineage{
			CandidateID:       t.Candidate.ID,
			ParentCandidateID: t.Parent,
			Generation:        t.Generation,
			ENode:             t.Candidate.enode(),
			ABBADeltaPct:      delta,
			AANoisePct:        r.NoisePct,
			GateStatus:        status,
			Promoted:          t.Promoted,
			StartNs:           uint64(t.Start.UnixNano()),
			EndNs:             uint64(t.End.UnixNano()),
			Engine:            "llama-infer",
			ExtraAttrs:        extra,
		}
		sp, err := cudaotlp.CandidateLineageSpan(traceID, "", rec)
		if err != nil {
			return nil, err
		}
		spans = append(spans, sp)
	}
	return spans, nil
}
