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
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

func runHillClimb(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet hillclimb", flag.ContinueOnError)
	fs.SetOutput(stderr)
	path := fs.String("ledger", "", "append-only JSONL ledger")
	request := fs.String("request", "", "host gate JSON request")
	gpuPath := fs.String("gpu-receipt", "", "optional GPU A/B/B/A receipt JSON")
	comparePath := fs.String("cudaprof-compare", "", "cudaprof compare or ordered benchfmt JSON")
	advisePath := fs.String("cudaprof-advise", "", "optional cudaprof advise JSON")

	parent := fs.String("parent", "", "parent candidate ID")
	best := fs.Bool("best", false, "print the lowest accepted median")
	asJSON := fs.Bool("json", false, "print a JSON entry")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int { fmt.Fprintf(stderr, "cudavet hillclimb: %v\n", err); return 2 }
	if fs.NArg() != 0 || *path == "" || (*best && (*request != "" || *gpuPath != "" || *comparePath != "" || *advisePath != "" || *parent != "")) ||
		(!*best && *request == "") {
		return fail(errors.New("use -ledger with either -best or -request"))
	}
	if (*gpuPath != "" && (*comparePath != "" || *advisePath != "")) ||
		(*advisePath != "" && *comparePath == "") {
		return fail(errors.New("use -gpu-receipt or -cudaprof-compare with optional -cudaprof-advise"))
	}

	var e kernelfuzz.HillClimbEntry
	if *best {
		es, err := kernelfuzz.ReadLedger(*path)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return fail(err)
		}
		var ok bool
		e, ok = kernelfuzz.BestAccepted(es)
		if !ok {
			return 1
		}
	} else {
		var in gateInput
		if err := readGateJSON(*request, &in); err != nil {
			return fail(err)
		}
		req, err := in.load(filepath.Dir(*request))
		if err != nil {
			return fail(err)
		}
		var gpu *kernelfuzz.GPUReceipt
		if *gpuPath != "" {
			if err := readGateJSON(*gpuPath, &gpu); err != nil {
				return fail(err)
			}
			if gpu == nil {
				return fail(errors.New("GPU receipt must be a JSON object"))
			}
		}
		if *comparePath != "" {
			compare, err := os.ReadFile(*comparePath)
			if err != nil {
				return fail(err)
			}
			var advice []byte
			if *advisePath != "" {
				advice, err = os.ReadFile(*advisePath)
				if err != nil {
					return fail(err)
				}
			}
			gpu, err = kernelfuzz.ImportCudaprofReceipt(compare, advice, req.KernelName)
			if err != nil {
				return fail(err)
			}
		}

		e, err = kernelfuzz.EvaluateCandidate(context.Background(), req, gpu)
		if err != nil {
			return fail(err)
		}
		e.ParentID = *parent
		now := time.Now().UTC()
		e.Timestamp = &now
		e, err = kernelfuzz.AppendLedgerEntry(*path, e)
		if err != nil {
			return fail(err)
		}
	}
	if *asJSON {
		if err := json.NewEncoder(stdout).Encode(e); err != nil {
			return fail(err)
		}
	} else {
		if _, err := fmt.Fprintf(stdout, "%s %s attempt %d: %s\n", e.Verdict, e.CandidateID, e.Attempt, e.Reason); err != nil {
			return fail(err)
		}
	}
	if e.Verdict != kernelfuzz.Accepted && e.Verdict != kernelfuzz.PendingGPU {
		return 1
	}
	return 0
}
