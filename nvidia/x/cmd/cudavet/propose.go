package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

func runPropose(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet evaluate propose", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: cudavet evaluate propose -request FILE -kernel-report FILE -max-registers N [options] [-- campaign flags]")
		fmt.Fprintln(stderr, "Writes a JSON plan with candidate PTX. Compile the PTX, collect ABBA evidence, and pass the plan to evaluate -optimizer -plan.")
		fs.PrintDefaults()
	}
	request := fs.String("request", "", "baseline host gate JSON request")
	reportPath := fs.String("kernel-report", "", "baseline cudaprof kernel JSON")
	maxRegisters := fs.Int("max-registers", 0, "candidate PTX register budget")
	stallPath := fs.String("stall-map", "", "optional baseline stall map JSON")
	cubinPath := fs.String("baseline-cubin", "", "optional retained baseline cubin, required with -stall-map")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int { fmt.Fprintf(stderr, "cudavet evaluate propose: %v\n", err); return 2 }
	if *request == "" || *reportPath == "" || *maxRegisters == 0 || (*stallPath != "" && *cubinPath == "") {
		return fail(errors.New("use -request, -kernel-report, and -max-registers; -stall-map requires -baseline-cubin"))
	}
	var in gateInput
	if err := readGateJSON(*request, &in); err != nil {
		return fail(err)
	}
	req, err := in.load(filepath.Dir(*request))
	if err != nil {
		return fail(err)
	}
	report, err := os.ReadFile(*reportPath)
	if err != nil {
		return fail(err)
	}
	var stalls, cubin []byte
	if *stallPath != "" {
		stalls, err = os.ReadFile(*stallPath)
		if err != nil {
			return fail(err)
		}
	}
	if *cubinPath != "" {
		cubin, err = os.ReadFile(*cubinPath)
		if err != nil {
			return fail(err)
		}
	}
	p, err := kernelfuzz.ProposeOptimizerCandidate(context.Background(), req, report, stalls, cubin, *maxRegisters, fs.Args())
	if err != nil {
		return fail(err)
	}
	if err := json.NewEncoder(stdout).Encode(p); err != nil {
		return fail(err)
	}
	if p.Candidate.Verdict != kernelfuzz.PendingGPU {
		return 1
	}
	return 0
}
