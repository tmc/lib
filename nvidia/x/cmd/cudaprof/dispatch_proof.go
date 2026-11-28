package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const dispatchProofUsage = "usage: cudaprof dispatch-proof -trace <journal|capture.pprof|trace.json> -expect <spec.json> [-format=text|json]"

func isDispatchProofInvocation(args []string) bool {
	if len(args) == 0 {
		return false
	}
	return args[0] == "dispatch-proof" || args[0] == "verify-dispatch"
}

func runDispatchProofCLI(args []string, stdout io.Writer) error {
	if len(args) > 0 && isDispatchProofInvocation(args) {
		args = args[1:]
	}
	return runDispatchProofCommand(args, stdout)
}

func runDispatchProofCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("dispatch-proof", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	tracePath := fs.String("trace", "", "path to CUPTI journal, capture.pprof, capture directory, or trace.json")
	expectPath := fs.String("expect", "", "path to JSON dispatch expectation spec")
	format := fs.String("format", "text", "output format: text or json")
	jsonFlag := fs.Bool("json", false, "shorthand for -format=json")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, dispatchProofUsage)
			return err
		}
		return &exitCodeError{Code: 2, Err: fmt.Errorf("dispatch-proof: %w", err)}
	}
	if *jsonFlag {
		*format = "json"
	}
	*format = strings.ToLower(strings.TrimSpace(*format))
	if *format != "text" && *format != "json" {
		return &exitCodeError{Code: 2, Err: fmt.Errorf("dispatch-proof: unsupported -format %q (want text or json)", *format)}
	}
	if *tracePath == "" || *expectPath == "" || fs.NArg() > 0 {
		return &exitCodeError{Code: 2, Err: errors.New(dispatchProofUsage)}
	}

	expectData, err := os.ReadFile(*expectPath)
	if err != nil {
		return fmt.Errorf("dispatch-proof: read expectation: %w", err)
	}
	var expectation cudaprof.DispatchExpectation
	dec := json.NewDecoder(bytes.NewReader(expectData))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&expectation); err != nil {
		return fmt.Errorf("dispatch-proof: decode expectation %s: %w", *expectPath, err)
	}

	trace, err := loadDispatchTrace(*tracePath)
	if err != nil {
		return fmt.Errorf("dispatch-proof: load trace %s: %w", *tracePath, err)
	}

	verdict, err := cudaprof.VerifyDispatchProof(trace, expectation)
	if err != nil {
		return fmt.Errorf("dispatch-proof: %w", err)
	}

	if *format == "json" {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(verdict); err != nil {
			return err
		}
	} else {
		fmt.Fprintf(stdout, "verdict: %s\n", verdict.Status)
		fmt.Fprintf(stdout, "summary: %s\n", verdict.Summary)
		fmt.Fprintf(stdout, "launches: %d\n", verdict.TotalLaunches)
		for _, r := range verdict.Reasons {
			fmt.Fprintf(stdout, "reason: %s\n", r)
		}
	}

	switch verdict.Status {
	case cudaprof.DispatchVerdictPass:
		return nil
	case cudaprof.DispatchVerdictUnproven:
		return &exitCodeError{Code: 3}
	default:
		return &exitCodeError{Code: 1}
	}
}

func loadDispatchTrace(path string) (cudaprof.DispatchTrace, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return cudaprof.DispatchTrace{}, err
	}
	if fi.IsDir() {
		cap, err := cudaprof.ReadDir(path)
		if err != nil {
			return cudaprof.DispatchTrace{}, err
		}
		return extractDispatchTraceFromCapture(cap)
	}

	data, err := os.ReadFile(path)
	if err != nil {
		return cudaprof.DispatchTrace{}, err
	}
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		var trace cudaprof.DispatchTrace
		dec := json.NewDecoder(bytes.NewReader(trimmed))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&trace); err == nil {
			return trace, nil
		}
	}

	if cap, err := cudaprof.Read(bytes.NewReader(data)); err == nil {
		return extractDispatchTraceFromCapture(cap)
	}

	records, err := timeline.Decode(map[string][]byte{filepath.Base(path): data}, timeline.MaxRecords, cudaprof.MaxCaptureInputBytes)
	if err != nil {
		return cudaprof.DispatchTrace{}, err
	}
	return cudaprof.ExtractDispatchTrace(records, nil), nil
}

func extractDispatchTraceFromCapture(cap *cudaprof.Capture) (cudaprof.DispatchTrace, error) {
	journals, err := timeline.Journals(cap)
	if err != nil {
		return cudaprof.DispatchTrace{}, err
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, cudaprof.MaxCaptureInputBytes)
	if err != nil {
		return cudaprof.DispatchTrace{}, err
	}
	return cudaprof.ExtractDispatchTrace(records, cap.Modules), nil
}
