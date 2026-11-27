package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func runDeploymentAuthorization(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet evaluate deployment-authorization", flag.ContinueOnError)
	fs.SetOutput(stderr)
	path := fs.String("ledger", "", "exact reviewed optimizer ledger")
	receiptPath := fs.String("kernel-receipt", "", "reviewed kernelreceipt/v0")
	var seal kernelfuzz.LedgerSeal
	fs.StringVar(&seal.Signature, "ledger-signature", "", "detached signature over the exact ledger")
	fs.StringVar(&seal.AllowedSigners, "ledger-allowed-signers", "", "independently provisioned ledger allowed-signers file")
	fs.StringVar(&seal.Principal, "ledger-signer", "", "trusted ledger promotion principal")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int {
		fmt.Fprintf(stderr, "cudavet evaluate deployment-authorization: %v\n", err)
		return 2
	}
	if fs.NArg() != 0 || *path == "" || *receiptPath == "" || seal.Signature == "" || seal.AllowedSigners == "" || seal.Principal == "" {
		return fail(errors.New("ledger, all ledger signature flags and kernel receipt are required"))
	}
	e, ledgerDigest, ok, err := kernelfuzz.BestAcceptedSealedSnapshot(context.Background(), *path, seal)
	if err != nil {
		return fail(err)
	}
	if !ok {
		return fail(errors.New("sealed ledger has no qualified planned acceptance"))
	}
	f, err := os.Open(*receiptPath)
	if err != nil {
		return fail(err)
	}
	defer f.Close()
	const maxReceipt = 2 << 20
	data, err := io.ReadAll(io.LimitReader(f, maxReceipt+1))
	if err != nil {
		return fail(err)
	}
	if len(data) > maxReceipt {
		return fail(errors.New("kernel receipt exceeds 2 MiB"))
	}
	r, err := receipt.Parse(data)
	if err != nil {
		return fail(err)
	}
	a, err := deploymentAuthorization(e, ledgerDigest, r)
	if err != nil {
		return fail(err)
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(a); err != nil {
		return fail(err)
	}
	return 0
}

func deploymentAuthorization(e kernelfuzz.HillClimbEntry, ledger string, r *receipt.Receipt) (receipt.DeploymentAuthorization, error) {
	var a receipt.DeploymentAuthorization
	opt := e.Optimizer
	if e.Verdict != kernelfuzz.Accepted || opt == nil || opt.SiteWindow == nil || !opt.SiteWindow.Valid() ||
		e.Stage1 == nil || opt.ArtifactKey != "cubin_sha256" || e.Stage1.CubinSHA256 != opt.CandidateArtifactSHA256 {
		return a, errors.New("planned deployment requires a sealed site acceptance with checked CUBINs")
	}
	if r == nil || r.Verdict != receipt.Pass || r.Correctness == nil || r.Correctness.Verdict != receipt.Pass ||
		r.Timing == nil || r.Timing.Verdict != receipt.Pass || r.Extensions.NVIDIA == nil ||
		r.Extensions.NVIDIA.SMTarget != e.Stage1.TargetArch {
		return a, errors.New("planned deployment requires a passing reviewed kernel receipt for the selected target")
	}
	data, err := r.MarshalIndent()
	if err != nil {
		return a, err
	}
	a = receipt.DeploymentAuthorization{
		Format: receipt.DeploymentNamespace, LedgerSHA256: ledger, CandidateID: e.CandidateID, Attempt: e.Attempt,
		PlanSHA256: "sha256:" + opt.SiteWindow.PlanSHA256, GPU: opt.SiteWindow.GPU, Entry: e.Stage1.KernelName,
		BaselineCUBINSHA256: "sha256:" + opt.BaselineArtifactSHA256, CandidateCUBINSHA256: "sha256:" + opt.CandidateArtifactSHA256,
		KernelReceiptSHA256: receipt.DigestBytes(data),
	}
	return a, a.Check(r, opt.SiteWindow.GPU)
}
