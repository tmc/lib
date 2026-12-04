// Command ptxdischarge proves or refutes the index-overflow preconditions
// of PTX kernel entries under host contracts, with z3.
//
// Usage:
//
//	ptxdischarge [-contracts file.json] [-entry regexp] [-z3 path] [-timeout d] [-sites] file.ptx ...
//
// For each kernel entry it prints the contract it was held to, then a
// line per index site with -sites, then the kernel's verdict:
//
//	file: entry: PROVED|COUNTEREXAMPLE|UNKNOWN|NO-SITES sites=N proved=P (by slice S) cex=C unknown=U solver=T
//
// See package ptxdischarge for what each verdict means and rests on.
// The -contracts flag is repeatable and takes the format that
// ptxhazard.ReadContractFiles reads. The exit status is 0 if every entry
// was checked, and 2 for usage, read, parse or solver errors.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxdischarge"
	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/host/equiv"
)

func main() {
	var files []string
	flag.Func("contracts", "hold entries to the contracts in `file` (JSON; repeatable)", func(s string) error {
		files = append(files, s)
		return nil
	})
	entry := flag.String("entry", "", "check only entries matching `regexp`")
	z3 := flag.String("z3", "z3", "z3 `path`")
	timeout := flag.Duration("timeout", 60*time.Second, "per-query solver timeout")
	sites := flag.Bool("sites", false, "print a line per index site")
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: ptxdischarge [-contracts file.json] [-entry regexp] [-z3 path] [-timeout d] [-sites] file.ptx ...")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() == 0 {
		flag.Usage()
		os.Exit(2)
	}
	re, err := regexp.Compile(*entry)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ptxdischarge: %v\n", err)
		os.Exit(2)
	}
	k, err := ptxhazard.ReadContractFiles(files)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ptxdischarge: %v\n", err)
		os.Exit(2)
	}
	c := &ptxdischarge.Checker{
		Solver:   &equiv.Z3{Path: *z3, Timeout: *timeout},
		Contract: k.ForEntry,
	}
	os.Exit(run(c, flag.Args(), re.MatchString, *sites, os.Stdout, os.Stderr))
}

func run(c *ptxdischarge.Checker, paths []string, keep func(string) bool, sites bool, stdout, stderr io.Writer) int {
	status := 0
	for _, path := range paths {
		src, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(stderr, "ptxdischarge: %v\n", err)
			status = 2
			continue
		}
		start := time.Now()
		krs, err := c.Check(context.Background(), src, keep)
		if err != nil {
			fmt.Fprintf(stderr, "ptxdischarge: %s: %v\n", path, err)
			status = 2
			continue
		}
		for _, kr := range krs {
			report(stdout, path, kr, sites)
		}
		fmt.Fprintf(stdout, "%s: %d entries in %v\n", path, len(krs), time.Since(start).Round(time.Millisecond))
	}
	return status
}

func report(w io.Writer, path string, kr ptxdischarge.KernelResult, sites bool) {
	fmt.Fprintf(w, "%s: %s: contract %s\n", path, kr.Function, formatContract(kr.Contract))
	var n [4]int
	sliced := 0
	for _, s := range kr.Sites {
		n[s.Verdict]++
		if s.Verdict == ptxdischarge.Proved && s.Method == "slice" {
			sliced++
		}
		if !sites {
			continue
		}
		line := fmt.Sprintf("%s:%d: %s: %s limit %d", path, s.Site.Line, s.Verdict, kr.Function, s.Site.Bound)
		switch s.Verdict {
		case ptxdischarge.Proved:
			if s.Method == "poly" {
				line += fmt.Sprintf(" bound %s", s.Poly)
			}
		case ptxdischarge.Counterexample:
			line += fmt.Sprintf(" bound %s = %d at %s; replay range %v", s.Poly, s.Value, formatModel(s.Model), s.Replay)
		default:
			line += " (" + s.Reason + ")"
		}
		line += fmt.Sprintf(" method=%s queries=%d solver=%v", s.Method, s.Queries, s.Time.Round(time.Microsecond))
		fmt.Fprintln(w, line)
	}
	ex := ""
	if kr.Exhausted {
		ex = " budget-exhausted"
	}
	fmt.Fprintf(w, "%s: %s: %s sites=%d proved=%d (by slice %d) cex=%d unknown=%d%s solver=%v\n",
		path, kr.Function, kr.Verdict, len(kr.Sites), n[ptxdischarge.Proved], sliced, n[ptxdischarge.Counterexample],
		n[ptxdischarge.Unknown], ex, kr.Time.Round(time.Microsecond))
}

func formatModel(m map[string]int64) string {
	var b []string
	for _, s := range slices.Sorted(maps.Keys(m)) {
		b = append(b, fmt.Sprintf("%s=%d", s, m[s]))
	}
	return strings.Join(b, " ")
}

// formatContract formats k on one line.
func formatContract(k *ptxhazard.Contract) string {
	var b []string
	if k.Default != nil {
		b = append(b, "default="+k.Default.String())
	}
	for _, s := range slices.Sorted(maps.Keys(k.Params)) {
		b = append(b, s+"="+k.Params[s].String())
	}
	for i, d := range "xyz" {
		b = append(b, fmt.Sprintf("nctaid.%c=%v", d, k.Grid[i]))
	}
	for i, d := range "xyz" {
		b = append(b, fmt.Sprintf("ntid.%c=%v", d, k.Block[i]))
	}
	for _, p := range k.Products {
		b = append(b, fmt.Sprintf("%s<=%d", strings.Join(p.Terms, "*"), p.Max))
	}
	return strings.Join(b, " ")
}
