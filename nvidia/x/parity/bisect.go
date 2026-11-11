package parity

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
	Minimal []string

	Repeats int
	Runs    []BisectRun // every configuration tried, in order
}

// A BisectRun is one configuration and how many of its runs broke parity.
type BisectRun struct {
	Enabled []string
	Broke   int // of the result's Repeats
}

func (r BisectResult) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "minimal failing set %v (%d configurations, %d runs each)", r.Minimal, len(r.Runs), r.Repeats)
	for _, run := range r.Runs {
		fmt.Fprintf(&b, "\n\t%d/%d broke: %v", run.Broke, r.Repeats, run.Enabled)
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
