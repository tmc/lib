// Stagetext writes kernelbudget's stage rows: the text bytes each stage of
// a kernel executes, derived from line info.
//
// For each kernel in a cut spec it compiles the kernel's unit with nvcc
// -cubin -lineinfo, disassembles it with nvdisasm -gi, and counts 16 bytes
// per instruction at the kernel-body source line the instruction was
// inlined into. The spec cuts the kernel body into stages at lines that
// match regular expressions; a stage runs from its line to the next
// stage's. A kernel that switches on a case macro, such as the serve
// megakernel's SERVE_MEGA_CASE(m), gets one row per case instead: lines
// holding several cases are split so each case has a line of its own,
// and every other line counts as shared. The rows of a kernel must add up
// to its .text section and to the census's text bytes for it, or the tool
// fails.
//
// The rows are upper bounds on what a stage executes, since untaken
// branches count. A measured row, from PC samples, replaces them in
// kernelbudget.
//
// Usage:
//
//	stagetext -spec cuts.json -src dir -census census.jsonl [-o stages.json]
//
// The source directory holds each unit as kernelbudget's
// TestDumpUnitSources writes it: <unit>.cu and <unit>.json, with / in the
// unit's name written as _. x/kernelbudget/testdata/stages_gen.sh runs
// both steps in the CUDA image the census is recorded in.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
)

var (
	specPath   = flag.String("spec", "", "cut spec `file`")
	srcDir     = flag.String("src", "", "`dir` of unit sources from kernelbudget's TestDumpUnitSources")
	censusPath = flag.String("census", "", "kernelbudget census `file`, for each unit's source digest and text bytes")
	outPath    = flag.String("o", "", "write the stage rows to `file` instead of standard output")
	nvccPath   = flag.String("nvcc", "", "nvcc to run; empty means a toolkit install or PATH")
	listingDir = flag.String("listing-dir", "", "also write each unit's nvdisasm -gi listing to `dir`")
)

func usage() {
	fmt.Fprintf(os.Stderr, "usage: stagetext -spec cuts.json -src dir -census census.jsonl [-o stages.json]\n")
	flag.PrintDefaults()
	os.Exit(2)
}

func main() {
	flag.Usage = usage
	flag.Parse()
	if *specPath == "" || *srcDir == "" || *censusPath == "" || flag.NArg() != 0 {
		usage()
	}
	if err := run(context.Background()); err != nil {
		fmt.Fprintf(os.Stderr, "stagetext: %v\n", err)
		os.Exit(1)
	}
}

func run(ctx context.Context) error {
	specs, err := readSpecs(*specPath)
	if err != nil {
		return err
	}
	census, err := readCensus(*censusPath)
	if err != nil {
		return err
	}
	c := &compiler{nvcc: *nvccPath, listingDir: *listingDir}
	var rows []row
	for _, s := range specs {
		u, err := readUnit(*srcDir, s.Unit)
		if err != nil {
			return err
		}
		r, err := stageRows(ctx, c, s, u, census)
		if err != nil {
			return fmt.Errorf("%s %s: %w", s.Unit, s.Entry, err)
		}
		rows = append(rows, r...)
	}
	out := encodeRows(rows)
	if *outPath == "" {
		_, err = os.Stdout.Write(out)
		return err
	}
	return os.WriteFile(*outPath, out, 0o644)
}
