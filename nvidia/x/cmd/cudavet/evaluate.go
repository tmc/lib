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
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/cmd/internal/windowattest"
)

func runEvaluate(args []string, stdout, stderr io.Writer) int {
	if len(args) > 0 {
		switch args[0] {
		case "paired-evidence-digest":
			return runPairedEvidenceDigest(args[1:], stdout, stderr)
		case "propose":
			return runPropose(args[1:], stdout, stderr)
		case "deployment-authorization":
			return runDeploymentAuthorization(args[1:], stdout, stderr)
		}
	}
	fs := flag.NewFlagSet("cudavet evaluate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: cudavet evaluate -ledger FILE (-request FILE [options] | -best)")
		fmt.Fprintln(stderr, "       cudavet evaluate propose -h")
		fmt.Fprintln(stderr, "       cudavet evaluate paired-evidence-digest BENCH")
		fmt.Fprintln(stderr, "       cudavet evaluate deployment-authorization -h")
		fs.PrintDefaults()
	}
	path := fs.String("ledger", "", "append-only JSONL ledger")
	request := fs.String("request", "", "host gate JSON request")
	gpuPath := fs.String("gpu-receipt", "", "optional GPU A/B/B/A receipt JSON")
	comparePath := fs.String("cudaprof-compare", "", "cudaprof compare or ordered benchfmt JSON from cudaprof campaign-evidence")
	advisePath := fs.String("cudaprof-advise", "", "optional cudaprof advise JSON")

	plan := fs.String("plan", "", "optimizer proposal JSON (binds feedback and parent)")
	optimizer := fs.Bool("optimizer", false, "require limiter movement for promotion")
	windowCampaign := fs.String("window-campaign", "", "exact campaign JSON verified against independent site receipt")
	var window windowattest.Options
	window.Flags(fs)
	var baselinePaths, candidatePaths []string
	fs.Func("baseline-kernel-report", "baseline cudaprof kernel JSON, repeat in trial order", func(path string) error {
		baselinePaths = append(baselinePaths, path)
		return nil
	})
	fs.Func("candidate-kernel-report", "candidate cudaprof kernel JSON, repeat in trial order", func(path string) error {
		candidatePaths = append(candidatePaths, path)
		return nil
	})
	parent := fs.String("parent", "", "parent candidate ID")
	best := fs.Bool("best", false, "print the lowest accepted median")
	var seal kernelfuzz.LedgerSeal
	fs.StringVar(&seal.Signature, "ledger-signature", "", "detached SSH signature over the exact ledger")
	fs.StringVar(&seal.AllowedSigners, "ledger-allowed-signers", "", "independently provisioned SSH allowed-signers file")
	fs.StringVar(&seal.Principal, "ledger-signer", "", "trusted promotion authority principal")
	asJSON := fs.Bool("json", false, "print a JSON entry")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int { fmt.Fprintf(stderr, "cudavet evaluate: %v\n", err); return 2 }
	if fs.NArg() != 0 || *path == "" || (*best && (*request != "" || *gpuPath != "" || *comparePath != "" || *advisePath != "" || *parent != "")) ||
		(!*best && *request == "") {
		return fail(errors.New("use -ledger with either -best or -request"))
	}
	if (*gpuPath != "" && (*comparePath != "" || *advisePath != "")) ||
		(*advisePath != "" && *comparePath == "") {
		return fail(errors.New("use -gpu-receipt or -cudaprof-compare with optional -cudaprof-advise"))
	}

	if len(baselinePaths)+len(candidatePaths) > 0 && (!*optimizer || *comparePath == "") {
		return fail(errors.New("kernel reports require -optimizer and -cudaprof-compare"))
	}
	if *plan != "" && (!*optimizer || *best || *parent != "" || *comparePath == "") {
		return fail(errors.New("-plan requires -optimizer and -cudaprof-compare and supplies the parent ID"))
	}
	if (window.Requested() || *windowCampaign != "") && (*plan == "" || !window.Requested() || *windowCampaign == "") {
		return fail(errors.New("site window flags require -plan and -window-campaign plus the independent verifier inputs"))
	}
	if *optimizer && *gpuPath != "" {
		return fail(errors.New("-optimizer requires ordered benchfmt JSON via -cudaprof-compare"))
	}

	sealed := seal != (kernelfuzz.LedgerSeal{})
	if sealed && (!*best || !*optimizer || seal.Signature == "" || seal.AllowedSigners == "" || seal.Principal == "") {
		return fail(errors.New("sealed planned selection requires -best -optimizer and all three ledger signature flags"))
	}

	var e kernelfuzz.HillClimbEntry
	if sealed {
		var ok bool
		var err error
		e, ok, err = kernelfuzz.BestAcceptedSealed(context.Background(), *path, seal)
		if err != nil {
			return fail(err)
		}
		if !ok {
			return 1
		}
	} else if *best {
		es, err := kernelfuzz.ReadLedger(*path)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return fail(err)
		}
		if *optimizer {
			es = slices.DeleteFunc(es, func(e kernelfuzz.HillClimbEntry) bool { return e.Optimizer == nil })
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
		var compare, advice []byte
		if *comparePath != "" {
			compare, err = os.ReadFile(*comparePath)
			if err != nil {
				return fail(err)
			}
			if *advisePath != "" {
				advice, err = os.ReadFile(*advisePath)
				if err != nil {
					return fail(err)
				}
			}
		}
		if *optimizer {
			baseline, err := readKernelReports(baselinePaths)
			if err != nil {
				return fail(err)
			}
			candidate, err := readKernelReports(candidatePaths)
			if err != nil {
				return fail(err)
			}
			if *plan == "" {
				e, err = kernelfuzz.EvaluateOptimizerCandidate(context.Background(), req, compare, advice, baseline, candidate)
			} else {
				rawPlan, err := os.ReadFile(*plan)
				if err != nil {
					return fail(err)
				}
				ctx := context.Background()
				var proof windowattest.Evidence
				if window.Requested() {
					rawCampaign, err := os.ReadFile(*windowCampaign)
					if err != nil {
						return fail(err)
					}
					proof, err = windowattest.Verify(ctx, window, rawCampaign, rawPlan)
					if err != nil {
						return fail(err)
					}
				}
				e, err = kernelfuzz.EvaluateOptimizerPlanWithSiteWindow(ctx, rawPlan, req, compare, advice, baseline, candidate, proof)
				if err != nil {
					return fail(err)
				}
			}
			if err != nil {
				return fail(err)
			}
		} else {
			if compare != nil {
				gpu, err = kernelfuzz.ImportCudaprofReceipt(compare, advice, req.KernelName)
				if err != nil {
					return fail(err)
				}
			}
			e, err = kernelfuzz.EvaluateCandidate(context.Background(), req, gpu)
		}
		if err != nil {
			return fail(err)
		}
		if *plan == "" {
			e.ParentID = *parent
		}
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

func readKernelReports(paths []string) ([][]byte, error) {
	var reports [][]byte
	for _, path := range paths {
		report, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		reports = append(reports, report)
	}
	return reports, nil
}
