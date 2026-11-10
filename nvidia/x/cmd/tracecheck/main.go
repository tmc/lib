package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/tracecheck"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("tracecheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	claimsFile := fs.String("claims", "", "JSON array of claims to check")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: tracecheck -claims claims.json spans-file")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *claimsFile == "" || fs.NArg() != 1 {
		fs.Usage()
		return 2
	}
	f, err := os.Open(*claimsFile)
	if err != nil {
		fmt.Fprintf(stderr, "tracecheck: %v\n", err)
		return 2
	}
	claims, err := tracecheck.ReadClaims(f)
	f.Close()
	if err != nil {
		fmt.Fprintf(stderr, "tracecheck: %s: %v\n", *claimsFile, err)
		return 2
	}
	spans, err := tracecheck.ReadSpans(fs.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "tracecheck: %v\n", err)
		return 2
	}
	if err := tracecheck.Check(spans, claims); err != nil {
		for _, line := range strings.Split(err.Error(), "\n") {
			fmt.Fprintf(stdout, "FAIL %s\n", line)
		}
		return 1
	}
	fmt.Fprintf(stdout, "ok %d claims over %d spans\n", len(claims), len(spans))
	return 0
}
