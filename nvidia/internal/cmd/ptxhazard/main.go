// Command ptxhazard checks PTX files for synchronization and address hazards.
//
// Usage:
//
//	ptxhazard file.ptx ...
//
// Each diagnostic gives a source file, line, severity, rule and function.
// The exit status is 0 for clean files or warnings alone, 1 for hazard
// errors, and 2 for usage, read or parse errors.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func main() {
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: ptxhazard file.ptx ...")
	}
	flag.Parse()
	if flag.NArg() == 0 {
		flag.Usage()
		os.Exit(2)
	}
	os.Exit(run(flag.Args(), os.Stdout, os.Stderr))
}

// run checks each named file and returns the exit status.
func run(paths []string, stdout, stderr io.Writer) int {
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
	}
	return status
}
