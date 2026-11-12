package main

import (
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank/stockform"
)

// A model is a stock cost model as the report scores it.
type model struct {
	name    string
	rank    kernelrank.Ranker
	predict kernelrank.Predictor
}

// stockModels returns the models every corpus is scored with. The
// structural model is calibrated on the fit candidates of ds for the
// first decision's device.
func stockModels(ds []kernelrank.Decision) []model {
	product := ""
	if len(ds) > 0 {
		product = ds[0].Device.Product
	}
	m := kernelrank.Calibrate(product, ds, true)
	return []model{
		{"stepplan form", kernelrank.Predictor(stockform.Stepplan).Ranker(0), stockform.Stepplan},
		{"cudalower form", kernelrank.Predictor(stockform.Cudalower).Ranker(0), stockform.Cudalower},
		{"structural model", m.Rank, m.Predict},
	}
}

// report prints the time error of each stock model on ds
// ([kernelrank.ScoreError]), then its ranking tally ([kernelrank.Score]),
// then each decision with its measured medians and the noise floor its
// pairs were judged under ([kernelrank.Floors]). Each score is given over
// everything and over the held-out part, which is the only part a fitted
// model has not read. With verbose it lists every scored candidate and
// pair.
func report(w io.Writer, ds []kernelrank.Decision, verbose bool) {
	if len(ds) > 0 {
		fmt.Fprintf(w, "recorded state: %s\n", ds[0].Provenance.Contention)
	}
	models := stockModels(ds)
	fmt.Fprintf(w, "\ntime error, predicted over measured\n")
	for _, m := range models {
		all := kernelrank.ScoreError(ds, m.predict, nil)
		fmt.Fprintf(w, "  %s\n    all:      %v\n    held out: %v\n", m.name, all, kernelrank.ScoreError(ds, m.predict, kernelrank.HeldOutCandidates))
		if !verbose {
			continue
		}
		for _, r := range all.Rows {
			if r.Declined != "" {
				fmt.Fprintf(w, "      %s/%s %s: measured %.0f ns, declined: %s\n", r.Decision, r.Candidate, r.Split, r.MeasuredNs, r.Declined)
				continue
			}
			fmt.Fprintf(w, "      %s/%s %s: measured %.0f ns, predicted %.0f ns, ratio %.3g\n", r.Decision, r.Candidate, r.Split, r.MeasuredNs, r.PredictedNs, r.Ratio)
		}
	}
	fmt.Fprintf(w, "\nranking, each pair judged under its decision's noise floor (below)\n")
	for _, m := range models {
		all, pairs := kernelrank.Score(ds, m.rank, nil)
		held, _ := kernelrank.Score(ds, m.rank, kernelrank.HeldOutPairs)
		fmt.Fprintf(w, "  %s\n    all:      %v\n    held out: %v\n", m.name, all, held)
		if !verbose {
			continue
		}
		for _, p := range pairs {
			fmt.Fprintf(w, "      %v\n", p)
		}
	}
	fmt.Fprintf(w, "\ndecisions and the floor each was judged under\n")
	for _, d := range ds {
		fmt.Fprintf(w, "%s (%s on %s, %s)\n", d.ID, d.Boundary.Kind, d.Device.Product, d.Toolchain.Compiler)
		if d.Control != nil {
			ns := slices.Clone(d.Control.Ns)
			slices.Sort(ns)
			fmt.Fprintf(w, "  null arm (%s): %d samples, %d to %d ns, median %d\n", d.Control.Kernel, len(ns), ns[0], ns[len(ns)-1], (ns[(len(ns)-1)/2]+ns[len(ns)/2])/2)
		}
		f := d.Floors()
		switch {
		case !f.Repeated:
			fmt.Fprintf(w, "  no noise floor: nothing was repeated, so no pair has an order\n")
		default:
			fmt.Fprintf(w, "  noise floor %.2f%% (robust spread or A/A gap; a smaller difference is a tie), A/A gap %.2f%%, range %.2f%%\n",
				100*f.Floor, 100*f.AA, 100*f.Range)
		}
		if f.BimodalControl {
			fmt.Fprintf(w, "  null arm is bimodal: no pair of this decision has an order\n")
		}
		for _, name := range f.Bimodal {
			fmt.Fprintf(w, "  %s is bimodal: its median describes neither group, and no pair with it has an order\n", name)
		}
		for _, c := range d.Candidates {
			fmt.Fprintf(w, "  %-24s %-8s %12.0f ns median of %d\n", c.Name, c.Split, c.MedianNs(), len(c.Samples))
		}
	}
}
