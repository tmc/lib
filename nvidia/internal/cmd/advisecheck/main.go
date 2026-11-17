// Command advisecheck scores cudaprof advise reports.
//
// Usage:
//
//	advisecheck score -manifest manifest.json -labels labels.json [-seed n]
//	advisecheck agree report.json...
//	advisecheck blind -labels labels.json capture...
//	advisecheck rules
//
// score loads the manifest's reports, checks their digests, and prints the
// scorecard against the labels. agree compares replicate reports of one
// build with the first and prints how many agree. blind lists every label
// token found in the named captures and fails if there is one. rules
// prints the frozen rule table.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
)

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "advisecheck:", err)
		os.Exit(1)
	}
}

func run(args []string, w io.Writer) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: advisecheck score|agree|blind|rules")
	}
	switch args[0] {
	case "score":
		return score(args[1:], w)
	case "agree":
		return agree(args[1:], w)
	case "blind":
		return blind(args[1:], w)
	case "rules":
		rules, err := advisecheck.Rules()
		if err != nil {
			return err
		}
		for _, r := range rules {
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", r.ID, r.Group, r.Output, r.Plant)
		}
		return nil
	}
	return fmt.Errorf("unknown command %q", args[0])
}

func score(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("score", flag.ContinueOnError)
	manifest := fs.String("manifest", "", "corpus manifest")
	labels := fs.String("labels", "", "labels file, kept apart from the manifest")
	seed := fs.Uint64("seed", 1, "bootstrap seed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *manifest == "" || *labels == "" {
		return fmt.Errorf("score: -manifest and -labels are required")
	}
	m, err := advisecheck.ReadManifest(*manifest)
	if err != nil {
		return err
	}
	l, err := advisecheck.ReadLabels(*labels)
	if err != nil {
		return err
	}
	reports, err := advisecheck.LoadReports(m, filepath.Dir(*manifest))
	if err != nil {
		return err
	}
	rules, err := advisecheck.Rules()
	if err != nil {
		return err
	}
	sc, err := advisecheck.Score(rules, l, reports, *seed)
	if err != nil {
		return err
	}
	return sc.WriteText(w)
}

func readReport(name string) (*advise.Report, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	var r advise.Report
	if err := json.Unmarshal(data, &r); err != nil {
		return nil, fmt.Errorf("decode %s: %w", name, err)
	}
	return &r, nil
}

func agree(args []string, w io.Writer) error {
	if len(args) < 2 {
		return fmt.Errorf("agree: need at least two reports")
	}
	var reports []*advise.Report
	for _, name := range args {
		r, err := readReport(name)
		if err != nil {
			return err
		}
		reports = append(reports, r)
	}
	a := advisecheck.Agree(args, reports)
	fmt.Fprintf(w, "reference %s; replicates %d\n", args[0], a.Replicates)
	fmt.Fprintf(w, "top-1 rule %d/%d; top-3 rules %d/%d; rule set %d/%d; full verdict sequence %d/%d\n",
		a.Top1, a.Replicates, a.Top3, a.Replicates, a.RuleSet, a.Replicates, a.Sequence, a.Replicates)
	for _, c := range a.Changes {
		fmt.Fprintln(w, c)
	}
	return nil
}

func blind(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("blind", flag.ContinueOnError)
	labels := fs.String("labels", "", "labels file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *labels == "" || fs.NArg() == 0 {
		return fmt.Errorf("blind: -labels and at least one capture are required")
	}
	l, err := advisecheck.ReadLabels(*labels)
	if err != nil {
		return err
	}
	files := make(map[string][]byte)
	for _, name := range fs.Args() {
		data, err := os.ReadFile(name)
		if err != nil {
			return err
		}
		files[name] = data
	}
	leaks := advisecheck.CheckBlind(l, files)
	for _, lk := range leaks {
		fmt.Fprintf(w, "%s: %s\n", lk.File, lk.Token)
	}
	fmt.Fprintf(w, "%d label tokens found in %d captures\n", len(leaks), len(files))
	if len(leaks) > 0 {
		return fmt.Errorf("blind: captures carry labels")
	}
	return nil
}
