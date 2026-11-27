package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

const (
	batchArgmaxLegacy    = "llama-batch-argmax/v1"
	batchArgmaxOptimizer = "llama-batch-argmax/v2"
)

type batchArgmaxOptimizerIdentity struct {
	LedgerSHA256 string `json:"ledger_sha256"`
	PlanSHA256   string `json:"plan_sha256"`
	CandidateID  string `json:"candidate_id"`
	Attempt      uint64 `json:"attempt"`
	GPU          string `json:"gpu_uuid"`
}

var batchArgmaxGPUUUID = regexp.MustCompile(`^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

func formatBatchArgmaxGPUUUID(b [16]byte) string {
	return fmt.Sprintf("GPU-%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

func (d batchArgmaxDeployment) checkOptimizerFormat() error {
	switch d.Format {
	case batchArgmaxLegacy:
		if d.Optimizer == nil {
			return nil
		}
		return errors.New("legacy BatchArgmax deployment cannot contain optimizer identity")
	case batchArgmaxOptimizer:
		opt := d.Optimizer
		if opt != nil && receipt.ValidDigest(opt.LedgerSHA256) && receipt.ValidDigest(opt.PlanSHA256) &&
			receipt.ValidDigest("sha256:"+opt.CandidateID) &&
			opt.Attempt > 0 && opt.GPU != formatBatchArgmaxGPUUUID([16]byte{}) && batchArgmaxGPUUUID.MatchString(opt.GPU) {
			return nil
		}
		return errors.New("optimizer BatchArgmax deployment requires a pinned attempt and GPU identity")
	default:
		return errors.New("unknown BatchArgmax deployment format")
	}
}

type batchArgmaxOptimizerOptions struct {
	authorization, signature, allowedSigners, principal string
}

func (o batchArgmaxOptimizerOptions) validate(hasManifest bool) error {
	if o == (batchArgmaxOptimizerOptions{}) {
		return nil
	}
	if !hasManifest || o.authorization == "" || o.signature == "" || o.allowedSigners == "" || o.principal == "" {
		return errors.New("BatchArgmax optimizer authorization requires its four flags and a pinned deployment manifest")
	}
	return nil
}

func readBatchArgmaxAuthorization(path string) ([]byte, error) {
	const maxBytes = 64 << 10
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if len(raw) == 0 || len(raw) > maxBytes {
		return nil, errors.New("invalid BatchArgmax optimizer authorization size")
	}
	return raw, nil
}

// checkBatchArgmaxOptimizer runs before constructing the admission gate. The
// independently signed authorization must match both the operator's pinned
// attempt and the receipt on the live CUDA device.
func checkBatchArgmaxOptimizer(ctx context.Context, d batchArgmaxDeployment, o batchArgmaxOptimizerOptions, r *receipt.Receipt, gpuUUID func() (string, error)) error {
	if err := d.checkOptimizerFormat(); err != nil {
		return err
	}
	if err := o.validate(true); err != nil {
		return err
	}
	if d.Format == batchArgmaxLegacy {
		if o != (batchArgmaxOptimizerOptions{}) {
			return errors.New("legacy BatchArgmax deployment cannot use optimizer authorization")
		}
		return nil
	}
	if o == (batchArgmaxOptimizerOptions{}) {
		return errors.New("optimizer BatchArgmax deployment requires independent authorization")
	}
	a, err := verifyBatchArgmaxAuthorization(ctx, o)
	if err != nil {
		return err
	}
	got := batchArgmaxOptimizerIdentity{
		LedgerSHA256: a.LedgerSHA256, PlanSHA256: a.PlanSHA256,
		CandidateID: a.CandidateID, Attempt: a.Attempt, GPU: a.GPU,
	}
	if got != *d.Optimizer {
		return errors.New("optimizer authorization differs from the pinned BatchArgmax attempt")
	}
	gpu, err := gpuUUID()
	if err != nil {
		return err
	}
	return a.Check(r, gpu)
}

func verifyBatchArgmaxAuthorization(ctx context.Context, o batchArgmaxOptimizerOptions) (receipt.DeploymentAuthorization, error) {
	raw, err := readBatchArgmaxAuthorization(o.authorization)
	if err != nil {
		return receipt.DeploymentAuthorization{}, err
	}
	return receipt.VerifyDeploymentAuthorization(ctx, raw, receipt.DeploymentTrust{
		Signature: o.signature, AllowedSigners: o.allowedSigners, Principal: o.principal,
	})
}
