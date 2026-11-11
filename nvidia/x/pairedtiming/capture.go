package pairedtiming

import (
	"fmt"
	"math"
)

// CaptureContext binds both ordered source arms to one case, configuration,
// device/runtime and timing boundary. Each digest names a complete explicit
// descriptor, not just a label. Runtime includes image, toolchain, libraries and
// measurement implementation; Boundary includes units, cache, graph, intercept,
// input/prepare and output-check policies. Digests do not authenticate themselves.
// This type is separate from a cudaprof activity capture.
type CaptureContext struct {
	Sources                                 [2][32]byte
	Case, Config, Device, Runtime, Boundary [32]byte
}

// CaptureRound retains one observed ABBA block and its shared input seed.
// A nil Block or InputSeed is unavailable, not zero. InputSeed zero is valid.
// The verifier must establish that both arms actually used this input.
type CaptureRound struct {
	InputSeed *uint64
	Block     *Block
}

// Capture is an independently prepared and graph-captured pair of source arms.
// ID identifies a receipt binding all these fields and the exact raw rounds.
// Process identifies a process incarnation, not a reusable numeric PID. Graphs
// and States identify owned live graph/allocation instances in that process,
// not just virtual addresses. Their identities must not be reused across pairs.
// The verifier must establish actual independence and disjoint arm storage,
// including opaque native resources; these metadata checks alone cannot do so.
// AllocationSeed and Intercept must be present; explicit zero is valid. The
// intercept has the same units as Blocks and must be finite and nonnegative.
type Capture struct {
	Context        CaptureContext
	ID, Process    [32]byte
	Graphs, States [2][32]byte
	AllocationSeed *uint64
	Intercept      *float64
	Rounds         []CaptureRound
}

// CaptureOptions selects the existing estimator and percentile bootstrap.
// MinCaptures must be at least two; the caller must predeclare a justified
// replication policy. Two captures are a structural minimum, not evidence of
// adequate precision. No promotion threshold is supplied by this API.
type CaptureOptions struct {
	Estimator          Estimator
	MinCaptures, Draws int
	Seed               uint64
}

// CaptureEstimate retains the existing per-capture median-block estimate.
// Rounds are not independent replicates. This is not the arithmetic capture-mean
// estimator in the external timing kit.
type CaptureEstimate struct {
	ID     [32]byte
	Result Result
}

// CaptureStatistics summarizes independent captures with equal capture weight.
// Estimate is the existing paired estimator over one reduced block per capture.
// Interval is the existing Bootstrap percentile interval resampling these whole
// reduced captures. It is conditional on caller-verified exchangeability, not
// the judge's interval or an automatic optimization/promotion decision.
// Wins, Losses and SignP count captures, never rounds.
type CaptureStatistics struct {
	Estimate     Result
	Interval     Interval
	Wins, Losses int
	SignP        float64
}

// CaptureReport retains deep copies of every input round, including on error.
// Statistics is nil and Estimates is nil unless the complete pool is admitted.
// No foreign or failed capture is silently discarded. Raw values may be invalid
// on rejection; a persistence layer must retain the original input bytes rather
// than replacing nonfinite values with synthetic zero observations.
type CaptureReport struct {
	Status     string
	Captures   []Capture
	Estimates  []CaptureEstimate
	Statistics *CaptureStatistics
}

// CompareCaptures validates and pools independently prepared graph captures from
// one or more processes at exactly query, retaining all raw ABBA observations.
// It reduces each capture using Paired, then reuses Paired and Bootstrap with one
// reduced block per capture. Adding rounds to one capture cannot add replicates.
//
// verify is required trusted caller policy. It must authenticate source/config/
// device/runtime/boundary, process/graph/state/allocation identities, exact raw
// rounds, correctness and acquisition receipts against independent admission.
// Returning nil without that evidence grants no native qualification. Metadata,
// different seeds or receipt names do not establish physical independence. The
// callback receives a private copy; mutation cannot rewrite reported samples.
// Neither this function nor a nil error supplies execution or spending authority.
func CompareCaptures(query CaptureContext, captures []Capture, opts CaptureOptions, verify func(Capture) error) (CaptureReport, error) {
	report := CaptureReport{Status: "NOT_EVALUATED", Captures: cloneCaptures(captures)}
	fail := func(err error) (CaptureReport, error) { return report, fmt.Errorf("capture comparison: %w", err) }
	if !completeCaptureContext(query) {
		return fail(fmt.Errorf("incomplete query context"))
	}
	if verify == nil {
		return fail(fmt.Errorf("trusted capture verifier required"))
	}
	if opts.Estimator != Geometric && opts.Estimator != Sum {
		return fail(fmt.Errorf("unknown estimator %v", opts.Estimator))
	}
	if opts.MinCaptures < 2 || opts.Draws < 1 {
		return fail(fmt.Errorf("require at least two independent captures and positive bootstrap draws"))
	}
	if len(captures) < opts.MinCaptures {
		return fail(fmt.Errorf("%d captures below required %d", len(captures), opts.MinCaptures))
	}
	ids := make(map[[32]byte]bool)
	type instance struct{ Process, ID [32]byte }
	graphs := make(map[instance]bool)
	states := make(map[instance]bool)
	seeds := make(map[uint64]bool)
	reduced := make([]Block, 0, len(captures))
	estimates := make([]CaptureEstimate, 0, len(captures))
	for i, c := range report.Captures {
		if c.Context != query {
			return fail(fmt.Errorf("capture %d: context mismatch", i))
		}
		if c.ID == ([32]byte{}) || c.Process == ([32]byte{}) || ids[c.ID] {
			return fail(fmt.Errorf("capture %d: missing or duplicate receipt/process identity", i))
		}
		ids[c.ID] = true
		if c.AllocationSeed == nil {
			return fail(fmt.Errorf("capture %d: missing or repeated allocation seed", i))
		}
		if seeds[*c.AllocationSeed] {
			return fail(fmt.Errorf("capture %d: missing or repeated allocation seed", i))
		}
		seeds[*c.AllocationSeed] = true
		for arm := range 2 {
			g, s := instance{c.Process, c.Graphs[arm]}, instance{c.Process, c.States[arm]}
			if g.ID == ([32]byte{}) || s.ID == ([32]byte{}) || graphs[g] || states[s] {
				return fail(fmt.Errorf("capture %d: missing or reused graph/state instance", i))
			}
			graphs[g], states[s] = true, true
		}
		if c.Intercept == nil || !finite(*c.Intercept) || *c.Intercept < 0 || len(c.Rounds) == 0 {
			return fail(fmt.Errorf("capture %d: missing or invalid intercept/rounds", i))
		}
		blocks := make([]Block, len(c.Rounds))
		for j, r := range c.Rounds {
			if r.Block == nil || r.InputSeed == nil {
				return fail(fmt.Errorf("capture %d round %d: unavailable sample/input seed", i, j))
			}
			blocks[j] = *r.Block
		}
		result, err := Paired(blocks, *c.Intercept, opts.Estimator)
		if err != nil {
			return fail(fmt.Errorf("capture %d: %w", i, err))
		}
		if !finiteCaptureResult(result) {
			return fail(fmt.Errorf("capture %d: nonfinite or nonpositive derived estimate", i))
		}
		if err := verify(cloneCaptures([]Capture{c})[0]); err != nil {
			return fail(fmt.Errorf("capture %d admission: %w", i, err))
		}
		estimates = append(estimates, CaptureEstimate{ID: c.ID, Result: result})
		reduced = append(reduced, Block{A1: result.Baseline, B1: result.Candidate, B2: result.Candidate, A2: result.Baseline})
	}
	estimate, err := Paired(reduced, 0, opts.Estimator)
	if err != nil {
		return fail(err)
	}
	if !finiteCaptureResult(estimate) {
		return fail(fmt.Errorf("nonfinite pooled estimate"))
	}
	iv, err := Bootstrap([]Series{{Name: "independent captures", Load: "exact context", Weight: 1, Blocks: reduced}}, opts.Estimator, opts.Draws, opts.Seed)
	if err != nil {
		return fail(err)
	}
	if !finite(iv.Lo) || !finite(iv.Hi) || iv.Lo <= 0 || iv.Hi < iv.Lo {
		return fail(fmt.Errorf("invalid capture bootstrap interval"))
	}
	stats := CaptureStatistics{Estimate: estimate, Interval: iv}
	for _, r := range estimate.Ratios {
		if r > 1 {
			stats.Wins++
		} else if r < 1 {
			stats.Losses++
		}
	}
	stats.SignP = SignTest(stats.Wins, stats.Losses)
	report.Status, report.Estimates, report.Statistics = "CAPTURE_POOL_ADMITTED", estimates, &stats
	return report, nil
}

func completeCaptureContext(c CaptureContext) bool {
	for _, d := range [][32]byte{c.Sources[0], c.Sources[1], c.Case, c.Config, c.Device, c.Runtime, c.Boundary} {
		if d == ([32]byte{}) {
			return false
		}
	}
	return true
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func finiteCaptureResult(r Result) bool {
	for _, v := range append(append([]float64(nil), r.Ratios...), r.Ratio, r.MinRatio, r.Baseline, r.Candidate) {
		if !finite(v) || v <= 0 {
			return false
		}
	}
	return true
}

func cloneCaptures(in []Capture) []Capture {
	out := append([]Capture(nil), in...)
	for i := range out {
		c := &out[i]
		if c.AllocationSeed != nil {
			x := *c.AllocationSeed
			c.AllocationSeed = &x
		}
		if c.Intercept != nil {
			x := *c.Intercept
			c.Intercept = &x
		}
		c.Rounds = append([]CaptureRound(nil), c.Rounds...)
		for j := range c.Rounds {
			r := &c.Rounds[j]
			if r.InputSeed != nil {
				x := *r.InputSeed
				r.InputSeed = &x
			}
			if r.Block != nil {
				x := *r.Block
				r.Block = &x
			}
		}
	}
	return out
}
