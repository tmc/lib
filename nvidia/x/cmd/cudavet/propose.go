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
		fmt.Fprintln(stderr, "Usage: cudavet evaluate propose -request FILE -kernel-report FILE (-max-registers N | -steering FILE | -source-policy FILE) [options] [-- campaign flags]")
		fmt.Fprintln(stderr, "Writes a JSON plan with candidate PTX and the campaign flags after --.")
		fmt.Fprintln(stderr, "Compile the PTX, collect with cudaprof optimizer-campaign, and export with cudaprof campaign-evidence.")
		fs.PrintDefaults()
	}
	request := fs.String("request", "", "baseline host gate JSON request")
	reportPath := fs.String("kernel-report", "", "baseline cudaprof kernel JSON")
	maxRegisters := fs.Int("max-registers", 0, "candidate PTX register budget")
	steeringPath := fs.String("steering", "", "input-bound source-site register budgets, requires -stall-map and -baseline-cubin")
	sourcePolicy := fs.String("source-policy", "", "reviewed paired-load recipe policy and exact artifact digests")
	baselineSource := fs.String("baseline-source", "", "exact source compiled into the baseline CUBIN for -source-policy")
	stallPath := fs.String("stall-map", "", "optional baseline stall map JSON")
	cubinPath := fs.String("baseline-cubin", "", "optional retained baseline cubin, required with -stall-map")
	compilerPTX := fs.String("compiled-candidate-ptx", "", "original NVRTC candidate PTX matching the normalized register-only proposal")
	compilerCubin := fs.String("compiled-candidate-cubin", "", "exact CUBIN from the same compiler receipt")
	compilerReceipt := fs.String("compiler-receipt", "", "retained BatchArgmax compilation receipt")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int { fmt.Fprintf(stderr, "cudavet evaluate propose: %v\n", err); return 2 }
	var manualBudget bool
	fs.Visit(func(f *flag.Flag) { manualBudget = manualBudget || f.Name == "max-registers" })
	if *request == "" || *reportPath == "" {
		return fail(errors.New("use -request and -kernel-report"))
	}
	if *sourcePolicy != "" {
		if manualBudget || *steeringPath != "" || *baselineSource == "" || *stallPath == "" ||
			*compilerPTX == "" || *compilerCubin == "" || *compilerReceipt == "" || *cubinPath != "" {
			return fail(errors.New("source policy requires -baseline-source, -stall-map and all compiler artifacts; put the baseline CUBIN and NVRTC evidence in -request"))
		}
	} else if *baselineSource != "" || manualBudget == (*steeringPath != "") ||
		(*stallPath != "" && *cubinPath == "") || (*steeringPath != "" && *stallPath == "") {
		return fail(errors.New("use either -max-registers or -steering; steering requires -stall-map and -baseline-cubin"))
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
	if *sourcePolicy != "" {
		in := kernelfuzz.PairedLoadInputs{Report: report, StallMap: stalls, CompilerReceiptPath: *compilerReceipt}
		for _, file := range []struct {
			path string
			dst  *[]byte
		}{
			{*sourcePolicy, &in.Policy}, {*baselineSource, &in.Source}, {*compilerPTX, &in.PTX},
			{*compilerCubin, &in.Cubin}, {*compilerReceipt, &in.CompilerReceipt},
		} {
			*file.dst, err = os.ReadFile(file.path)
			if err != nil {
				return fail(err)
			}
		}
		p, err := kernelfuzz.ProposePairedLoadCandidate(context.Background(), req, in, fs.Args())
		if err != nil {
			return fail(err)
		}
		if err := json.NewEncoder(stdout).Encode(p); err != nil {
			return fail(err)
		}
		return 0
	}
	var p *kernelfuzz.OptimizerPlan
	if *steeringPath == "" {
		p, err = kernelfuzz.ProposeOptimizerCandidate(context.Background(), req, report, stalls, cubin, *maxRegisters, fs.Args())
	} else {
		steering, readErr := os.ReadFile(*steeringPath)
		if readErr != nil {
			return fail(readErr)
		}
		p, err = kernelfuzz.ProposeSteeredOptimizerCandidate(context.Background(), req, report, stalls, cubin, steering, fs.Args())
	}
	if err != nil {
		return fail(err)
	}
	if *compilerPTX != "" || *compilerCubin != "" || *compilerReceipt != "" {
		if *compilerPTX == "" || *compilerCubin == "" || *compilerReceipt == "" || len(cubin) == 0 {
			return fail(errors.New("compiler linkage requires -compiled-candidate-ptx, -compiled-candidate-cubin, -compiler-receipt and -baseline-cubin"))
		}
		data := make([][]byte, 3)
		for i, path := range []string{*compilerPTX, *compilerCubin, *compilerReceipt} {
			data[i], err = os.ReadFile(path)
			if err != nil {
				return fail(err)
			}
		}
		if err := p.BindCompiledCandidate(context.Background(), req, data[0], data[1], data[2]); err != nil {
			return fail(err)
		}
	}
	if err := json.NewEncoder(stdout).Encode(p); err != nil {
		return fail(err)
	}
	if p.Candidate.Verdict != kernelfuzz.PendingGPU {
		return 1
	}
	return 0
}
