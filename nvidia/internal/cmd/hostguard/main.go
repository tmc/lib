// Command hostguard checks FlashAttention-2 host API sources for the
// guards that the clauses in package hostguard require.
//
// Usage:
//
//	hostguard file...
//
// For each file, it prints one tab-separated line per verdict: the file,
// the ledger row, the function, the line, the status (guarded or
// missing) and a note. It exits 1 if any file cannot be checked.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/internal/cudahazard/hostguard"
)

func main() {
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: hostguard file...\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() == 0 {
		flag.Usage()
		os.Exit(2)
	}
	failed := false
	for _, name := range flag.Args() {
		if err := run(name); err != nil {
			fmt.Fprintf(os.Stderr, "hostguard: %s: %v\n", name, err)
			failed = true
		}
	}
	if failed {
		os.Exit(1)
	}
}

func run(name string) error {
	src, err := os.ReadFile(name)
	if err != nil {
		return err
	}
	vs, err := hostguard.Check(src, hostguard.FA2)
	if err != nil {
		return err
	}
	for _, v := range vs {
		fmt.Printf("%s\t%d\t%s\t%d\t%s\t%s\n", name, v.Row, v.Func, v.Line, v.Status, v.Note)
	}
	return nil
}
