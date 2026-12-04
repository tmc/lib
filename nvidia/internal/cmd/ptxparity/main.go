// Command ptxparity measures how well the static PTX detectors find
// labelled bugs in a corpus of compiled kernels.
//
// Usage:
//
//	ptxparity -corpus dir -labels sites.tsv -entries entries.tsv [-jsonl out.jsonl]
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
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
)

func main() {
	corpus := flag.String("corpus", "", "corpus `dir`")
	labels := flag.String("labels", "", "labelled bug sites `file` (TSV)")
	entries := flag.String("entries", "", "instance to entry `file` (TSV)")
	jsonl := flag.String("jsonl", "", "write findings to `file` as JSON lines")
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: ptxparity -corpus dir -labels sites.tsv -entries entries.tsv [-jsonl out.jsonl]")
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
	if err := run(*corpus, *labels, *entries, w, os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "ptxparity: %v\n", err)
		os.Exit(1)
	}
}
