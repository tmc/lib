package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

var cuCheckNames = []string{"ptxclobber", "allocdet", "nanexp", "floatatomic", "divbarrier"}

// CuVetReport is the JSON output of "cudavet cu -json".
type CuVetReport struct {
	File              string                    `json:"file"`
	VerificationLevel string                    `json:"verification_level"`
	OK                bool                      `json:"ok"`
	Findings          []cudalsp.CUDALintFinding `json:"findings"`
}

func runCuVet(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cu", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "write JSON report to standard output")
	checksFlag := fs.String("checks", "", "comma-separated checks (default all): "+strings.Join(cuCheckNames, ","))
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() == 0 {
		fmt.Fprintln(stderr, "usage: cudavet cu [-json] [-checks LIST] <file.cu>...")
		return 2
	}
	checks, err := parseChecks(*checksFlag, cuCheckNames)
	if err != nil {
		fmt.Fprintf(stderr, "cudavet cu: -checks: %v\n", err)
		return 2
	}
	allOK := true
	var reports []CuVetReport
	for _, path := range fs.Args() {
		src, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet cu: %v\n", err)
			return 2
		}
		findings := make([]cudalsp.CUDALintFinding, 0)
		for _, f := range cudalsp.LintCUDA(src) {
			if checks.has(f.Check) {
				findings = append(findings, f)
			}
		}
		rep := CuVetReport{File: filepath.Base(path), VerificationLevel: "static-source-only", OK: len(findings) == 0, Findings: findings}
		allOK = allOK && rep.OK
		reports = append(reports, rep)
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		var out any = reports
		if len(reports) == 1 {
			out = reports[0]
		}
		if err := enc.Encode(out); err != nil {
			fmt.Fprintf(stderr, "cudavet cu: encode json: %v\n", err)
			return 2
		}
	} else {
		for _, rep := range reports {
			for _, f := range rep.Findings {
				fmt.Fprintf(stdout, "%s:%d: %s: %s\n", rep.File, f.Line, f.Check, f.Message)
			}
		}
	}
	if !allOK {
		return 1
	}
	return 0
}
