package main

import (
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// report prints, for each decision of ds, the measured medians and the
// noise floor, and for each stock model the ranking tally of
// [kernelrank.Score] over all pairs and over the held-out ones, which are
// the only ones a fitted model has not read. Then it lists predicted
// against measured time for each candidate a model gives a time for.
// The list is raw: no error score is computed from it here. With verbose
// it also lists every scored pair.
func report(w io.Writer, ds []kernelrank.Decision, verbose bool) {
	for _, d := range ds {
		fmt.Fprintf(w, "%s (%s on %s, %s)\n", d.ID, d.Boundary.Kind, d.Device.Product, d.Toolchain.Compiler)
		if d.Control != nil {
			ns := slices.Clone(d.Control.Ns)
			slices.Sort(ns)
			fmt.Fprintf(w, "  null arm (%s): %d samples, %d to %d ns, median %d\n", d.Control.Kernel, len(ns), ns[0], ns[len(ns)-1], (ns[(len(ns)-1)/2]+ns[len(ns)/2])/2)
		}
		fmt.Fprintf(w, "  noise floor %.2f%%: a smaller difference is a tie\n", 100*d.Floor())
		for _, c := range d.Candidates {
			fmt.Fprintf(w, "  %-24s %-8s %12.0f ns median of %d\n", c.Name, c.Split, c.MedianNs(), len(c.Samples))
		}
	}
	models := stockModels(ds)
	for _, m := range models {
		fmt.Fprintf(w, "\n%s\n", m.name)
		all, pairs := kernelrank.Score(ds, m.rank, nil)
		held, _ := kernelrank.Score(ds, m.rank, kernelrank.HeldOutPairs)
		fmt.Fprintf(w, "  all pairs: %v\n  held out:  %v\n", all, held)
		if verbose {
			for _, p := range pairs {
				fmt.Fprintf(w, "    %v\n", p)
			}
		}
	}
	fmt.Fprintf(w, "\npredicted against measured time, per candidate: RAW PAIRS, NOT YET SUMMARIZED\n")
	fmt.Fprintf(w, "(no error score is computed here; a ratio is predicted over the measured median)\n")
	for _, m := range models {
		if m.predict == nil {
			fmt.Fprintf(w, "%s: computes a time but exposes only the ratio of two; no pairs\n", m.name)
			continue
		}
		fmt.Fprintf(w, "%s\n", m.name)
		for _, d := range ds {
			blind := d
			blind.Candidates, blind.Control = nil, nil
			for _, c := range d.Candidates {
				measured := c.MedianNs()
				c.Samples = nil
				ns, err := m.predict(blind, c)
				switch {
				case measured == 0:
					fmt.Fprintf(w, "  %s/%s %s: not measured\n", d.ID, c.Name, c.Split)
				case err != nil:
					fmt.Fprintf(w, "  %s/%s %s: measured %.0f ns, not priced: %v\n", d.ID, c.Name, c.Split, measured, err)
				default:
					fmt.Fprintf(w, "  %s/%s %s: measured %.0f ns, predicted %.0f ns, ratio %.3g\n", d.ID, c.Name, c.Split, measured, ns, ns/measured)
				}
			}
		}
	}
}
