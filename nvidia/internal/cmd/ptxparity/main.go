// Command ptxparity measures how well the static PTX detectors find
// labelled bugs in a corpus of compiled kernels.
//
// Usage:
//
//	ptxparity -corpus dir -labels sites.tsv -entries entries.tsv [-jsonl out.jsonl] [-contracts file.json]
//
// The corpus holds one kernel.ptx per instance, at
// dir/<library>/<kernel>/<instance>/kernel.ptx. The instance name is the
// path of that directory relative to dir.
//
// The entries file maps each instance to the .entry it compiles to, one
// tab-separated "instance entry" row per line. A kernel.ptx file may hold
// several entries, and several instances may share one file, so findings
// count toward an instance only when they fall in its entry or in a
// function the entry calls.
//
// The labels file lists the labelled bugs, one tab-separated row
// "instance bug class locator" per site:
//
//	class    the bug class a detector must report: int-overflow, align16, ...
//	locator  re:<regexp> matching the source line of a PTX site in the
//	         instance's scope, or unlocated:<reason>
//
// Rows with the same instance and bug add sites to one bug. Instances that
// are in the corpus but not in the labels file are negatives.
//
// A bug is detected when a finding of its class falls on one of its sites
// or on the forward integer data flow from a site to the instructions that
// use it. A bug whose locator matches nothing is unlocated, never missed.
//
// Ptxparity runs ptxhazard's rules, ptxaddr, and ptxsync's bulk-store
// check. It writes one JSON object per scoped finding to the -jsonl file
// and a Markdown summary to standard output.
//
// Each -contracts file holds launch bounds harvested from upstream host
// code: rules that match a substring of the mangled entry name and bound
// its parameters, grid and products in ptxhazard contract symbols. The
// index-overflow and ctaid-scale checks hold a matched entry to those
// bounds instead of ptxhazard.DefaultContract.
//
// # Pairs
//
// The pairs subcommand measures bug and fix builds of the same kernels:
//
//	ptxparity pairs -manifest pairs.tsv [-root dir] [-o out.tsv] [-detail dir] [-timeout 300s] [-j 4] [-locate]
//
// Each manifest row is tab-separated "row rule kernel site fixsite bug
// fix". Rule is detector/rule, kernel a regexp on .entry names, and bug
// and fix are globs of PTX files relative to -root, by default the
// manifest's directory; fix is "-" when no fix exists. Site and fixsite
// are locators (see [locator]): the rule must report at a site, and on
// the fix side the fixsite locator must match before a silent fix counts
// as quiet.
//
// Every file is measured in a child process under the -timeout limit.
// Each row gets one outcome: fires-on-bug-quiet-on-fix, fires-on-both,
// fires-on-bug-only-no-fix, fires-off-site (the rule reports in the
// expected kernels but at no site), silent, or unmeasured (no file,
// timeout, crash, or a locator that matched nothing). The same_ptx
// column says whether the bug and fix files are identical once nvcc's
// per-build symbol ids and .file directories are normalized. With
// -locate no detector runs; the output shows only where the locators
// match.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func main() {
	if len(os.Args) > 1 && (os.Args[1] == "pairs" || os.Args[1] == "pairs-file") {
		var err error
		if os.Args[1] == "pairs" {
			err = pairsMain(os.Args[2:])
		} else {
			err = pairsFileMain(os.Args[2:], os.Stdout)
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "ptxparity: %v\n", err)
			os.Exit(1)
		}
		return
	}
	corpus := flag.String("corpus", "", "corpus `dir`")
	labels := flag.String("labels", "", "labelled bug sites `file` (TSV)")
	entries := flag.String("entries", "", "instance to entry `file` (TSV)")
	jsonl := flag.String("jsonl", "", "write findings to `file` as JSON lines")
	var contractFiles []string
	flag.Func("contracts", "hold entries to the harvested launch bounds in `file` (JSON; repeatable)", func(s string) error {
		contractFiles = append(contractFiles, s)
		return nil
	})
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: ptxparity -corpus dir -labels sites.tsv -entries entries.tsv [-jsonl out.jsonl] [-contracts file.json]")
		flag.PrintDefaults()
	}
	flag.Parse()
	if *corpus == "" || *labels == "" || *entries == "" || flag.NArg() != 0 {
		flag.Usage()
		os.Exit(2)
	}
	var w io.Writer = io.Discard
	if *jsonl != "" {
		f, err := os.Create(*jsonl)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ptxparity: %v\n", err)
			os.Exit(2)
		}
		defer f.Close()
		w = f
	}
	k, err := ptxhazard.ReadContractFiles(contractFiles)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ptxparity: %v\n", err)
		os.Exit(2)
	}
	if err := run(*corpus, *labels, *entries, k, w, os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "ptxparity: %v\n", err)
		os.Exit(1)
	}
}
