package eval

import (
	"fmt"
	"slices"
	"strings"
)

// A Trial runs a configuration once with exactly the named attributes
// enabled, such as PDL or an early trigger on particular ops, and reports
// whether the run broke parity.
type Trial func(enabled []string) (broke bool, err error)

// A BisectResult is a minimal set of attributes that breaks parity and
// the runs that established it.
type BisectResult struct {
	// Minimal breaks parity, and removing any one of its attributes
	// leaves a set that did not break parity in Repeats runs.
	Minimal []string `json:"minimal"`

	Repeats int         `json:"repeats"`
	Runs    []BisectRun `json:"runs"` // every configuration tried, in order

	// Determinism is populated when BisectWithConfig runs with
	// BisectConfig.Determinism enabled, or by BisectDeterminism.
	Determinism *DeterminismReport `json:"determinism,omitempty"`

	// Classification summarizes the combined parity-bisect and determinism
	// outcome when Determinism is populated: "deterministic_parity_bug" or
	// "nondeterministic_kernel".
	Classification string `json:"classification,omitempty"`
}

// A BisectRun is one configuration and how many of its runs broke parity.
type BisectRun struct {
	Enabled []string `json:"enabled"`
	Broke   int      `json:"broke"` // of the result's Repeats
}

// A BisectConfig configures parity bisection with optional determinism auditing.
type BisectConfig struct {
	// Repeats is the number of times each configuration is tried during
	// delta debugging. Must be >= 1.
	Repeats int

	// Determinism enables determinism mode when non-nil: after parity
	// bisection isolates the minimal failing attribute set, StageRunner is
	// audited under perturbed launch and reduction orders to distinguish
	// deterministic parity bugs from nondeterministic kernels.
	Determinism *DeterminismConfig

	// StageRunner captures per-stage dumps for determinism auditing.
	// Required when Determinism is non-nil.
	StageRunner StageRunner
}

func (r BisectResult) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "minimal failing set %v (%d configurations, %d runs each)", r.Minimal, len(r.Runs), r.Repeats)
	if r.Classification != "" {
		fmt.Fprintf(&b, " [%s]", r.Classification)
	}
	for _, run := range r.Runs {
		fmt.Fprintf(&b, "\n\t%d/%d broke: %v", run.Broke, r.Repeats, run.Enabled)
	}
	if r.Determinism != nil {
		fmt.Fprintf(&b, "\n%s", r.Determinism)
	}
	return b.String()
}

// Bisect finds a minimal subset of attrs whose enabling breaks parity, by
// delta debugging (Zeller's ddmin). Parity breaks nondeterministically, so
// each configuration runs repeats times: it breaks if any run breaks, and
// holds only if all of them hold. A configuration that held may still
// break in more runs; the result's counts say how many were made.
//
// Bisect returns an error if enabling all of attrs does not break parity
// in repeats runs, or if enabling none does.
func Bisect(attrs []string, repeats int, trial Trial) (BisectResult, error) {
	if repeats < 1 {
		return BisectResult{}, fmt.Errorf("parity: bisect with %d repeats", repeats)
	}
	r := BisectResult{Repeats: repeats}
	breaks := func(set []string) (bool, error) {
		run := BisectRun{Enabled: slices.Clone(set)}
		for range repeats {
			broke, err := trial(slices.Clone(set))
			if err != nil {
				return false, fmt.Errorf("parity: bisect %v: %w", set, err)
			}
			if broke {
				run.Broke++
			}
		}
		r.Runs = append(r.Runs, run)
		return run.Broke > 0, nil
	}
	if broke, err := breaks(nil); err != nil {
		return r, err
	} else if broke {
		return r, fmt.Errorf("parity: bisect: parity breaks with no attribute enabled")
	}
	set := slices.Clone(attrs)
	if broke, err := breaks(set); err != nil {
		return r, err
	} else if !broke {
		return r, fmt.Errorf("parity: bisect: parity holds with all %d attributes enabled in %d runs", len(attrs), repeats)
	}
	n := 2
	for len(set) >= 2 {
		chunks := split(set, n)
		reduced := false
		for _, c := range chunks {
			broke, err := breaks(c)
			if err != nil {
				return r, err
			}
			if broke {
				set, n, reduced = c, 2, true
				break
			}
		}
		if !reduced && n > 2 {
			for i := range chunks {
				comp := complement(chunks, i)
				broke, err := breaks(comp)
				if err != nil {
					return r, err
				}
				if broke {
					set, n, reduced = comp, max(n-1, 2), true
					break
				}
			}
		}
		if !reduced {
			if n >= len(set) {
				break
			}
			n = min(2*n, len(set))
		}
	}
	r.Minimal = set
	return r, nil
}

// BisectWithConfig runs [Bisect] with cfg.Repeats and, when cfg.Determinism is
// non-nil, audits the minimal failing attribute set via [DeterminismAudit] to
// distinguish deterministic parity bugs from nondeterministic kernels.
func BisectWithConfig(attrs []string, cfg BisectConfig, trial Trial) (BisectResult, error) {
	if cfg.Determinism != nil && cfg.StageRunner == nil {
		return BisectResult{}, fmt.Errorf("parity: bisect determinism mode needs a StageRunner")
	}
	r, err := Bisect(attrs, cfg.Repeats, trial)
	if err != nil {
		return r, err
	}
	if cfg.Determinism == nil {
		return r, nil
	}
	rep, err := DeterminismAudit(r.Minimal, *cfg.Determinism, cfg.StageRunner)
	if err != nil {
		return r, err
	}
	r.Determinism = rep
	if rep.Deterministic {
		r.Classification = "deterministic_parity_bug"
	} else {
		r.Classification = "nondeterministic_kernel"
	}
	return r, nil
}

// BisectDeterminism uses delta debugging to find a minimal subset of attrs
// whose enabling introduces output-bit nondeterminism under cfg's
// perturbations, and attaches the determinism audit report for that subset.
func BisectDeterminism(attrs []string, cfg DeterminismConfig, run StageRunner) (BisectResult, error) {
	if run == nil {
		return BisectResult{}, fmt.Errorf("parity: bisect determinism needs a StageRunner")
	}
	var lastMinimal *DeterminismReport
	var lastMinimalSet []string
	trial := func(enabled []string) (bool, error) {
		rep, err := DeterminismAudit(enabled, cfg, run)
		if err != nil {
			return false, err
		}
		if !rep.Deterministic {
			lastMinimal = rep
			lastMinimalSet = slices.Clone(enabled)
		}
		return !rep.Deterministic, nil
	}
	r, err := Bisect(attrs, 1, trial)
	if err != nil {
		return r, err
	}
	if lastMinimal != nil && slices.Equal(lastMinimalSet, r.Minimal) {
		r.Determinism = lastMinimal
	} else {
		rep, err := DeterminismAudit(r.Minimal, cfg, run)
		if err != nil {
			return r, err
		}
		r.Determinism = rep
	}
	if r.Determinism.Deterministic {
		r.Classification = "deterministic_parity_bug"
	} else {
		r.Classification = "nondeterministic_kernel"
	}
	return r, nil
}

// split divides set into n nearly equal contiguous chunks.
func split(set []string, n int) [][]string {
	var out [][]string
	start := 0
	for i := range n {
		end := start + (len(set)-start)/(n-i)
		out = append(out, set[start:end])
		start = end
	}
	return out
}

func complement(chunks [][]string, skip int) []string {
	var out []string
	for i, c := range chunks {
		if i != skip {
			out = append(out, c...)
		}
	}
	return out
}
