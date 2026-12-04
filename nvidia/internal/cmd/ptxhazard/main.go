// Command ptxhazard checks PTX files for synchronization and address hazards.
//
// Usage:
//
//	ptxhazard [-stats] file.ptx ...
//
// Each diagnostic gives a source file, line, severity, rule and function.
// The exit status is 0 for clean files or warnings alone, 1 for hazard
// errors, and 2 for usage, read or parse errors.
//
// The -stats flag prints to standard error, for each file, how the range
// pass classified its index sites. Sites the analysis cannot bound and
// sites left unranged because a function used up the pass's work budget
// are counted apart. It also prints how the cross-cta check classified
// the pairs of global accesses it considered.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func main() {
	stats := flag.Bool("stats", false, "print range-pass site counts to standard error")
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: ptxhazard [-stats] file.ptx ...")
	}
	flag.Parse()
	if flag.NArg() == 0 {
		flag.Usage()
		os.Exit(2)
	}
	os.Exit(run(flag.Args(), *stats, os.Stdout, os.Stderr))
}

// run checks each named file and returns the exit status.
func run(paths []string, stats bool, stdout, stderr io.Writer) int {
	status := 0
	for _, path := range paths {
		src, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(stderr, "ptxhazard: %v\n", err)
			status = 2
			continue
		}
		findings, err := ptxhazard.CheckPTX(src)
		if err != nil {
			fmt.Fprintf(stderr, "ptxhazard: %s: %v\n", path, err)
			status = 2
			continue
		}
		for _, f := range findings {
			fmt.Fprintf(stdout, "%s:%d: %s: %s: %s: %s\n", path, f.Line, f.Severity, f.Rule, f.Function, f.Message)
			if f.Severity == "error" && status == 0 {
				status = 1
			}
		}
		if stats {
			if err := printStats(stderr, path, src); err != nil {
				fmt.Fprintf(stderr, "ptxhazard: %s: %v\n", path, err)
				status = 2
			}
		}
	}
	return status
}

// printStats prints the range pass's verdicts for the index sites of src.
func printStats(w io.Writer, path string, src []byte) error {
	sites, err := ptxhazard.CheckRanges(src, nil)
	if err != nil {
		return err
	}
	var witness, safe, unranged, budget int
	for _, s := range sites {
		switch {
		case s.Verdict == ptxhazard.OverflowWitness:
			witness++
		case s.Verdict == ptxhazard.ProvedSafe:
			safe++
		case s.Reason == "work budget exhausted":
			budget++
		default:
			unranged++
		}
	}
	fmt.Fprintf(w, "%s: range pass: %d index sites: %d overflow-witness, %d proved-safe, %d unranged by analysis, %d unranged by work budget\n",
		path, len(sites), witness, safe, unranged, budget)
	p, err := ptxhazard.CheckPairs(src)
	if err != nil {
		return err
	}
	fmt.Fprintf(w, "%s: cross-cta: %d global accesses, %d pairs: %d overlap, %d disjoint, %d grid-synchronized, %d same value, %d different bases, %d not affine, %d undecided\n",
		path, p.Accesses, p.Pairs, p.Overlap, p.Disjoint, p.Synced, p.Benign, p.Bases, p.Nonaffine, p.Undecided)
	return nil
}
