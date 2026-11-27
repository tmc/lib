package main

import (
	"context"
	"encoding/json"
	jsonv2 "encoding/json/v2"
	"errors"
	"flag"
	"io"
	"path/filepath"
	"slices"
	"unicode/utf8"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func runPrepareBatchArgmaxManifest(ctx context.Context, args []string, out, stderr io.Writer) error {
	fs := flag.NewFlagSet("prepare-batch-argmax-manifest", flag.ContinueOnError)
	fs.SetOutput(stderr)
	stagePath := fs.String("stage-receipt", "", "reviewed BatchArgmax stage build JSON")
	stagePin := fs.String("stage-receipt-sha256", "", "independent SHA-256 pin of original stage build JSON")
	sourcePath := fs.String("candidate-source", "", "reviewed full replacement CUDA source")
	sourcePin := fs.String("candidate-source-sha256", "", "independent SHA-256 pin of exact candidate source")
	kernelPath := fs.String("kernel-receipt", "", "canonical kernel receipt named by the signed authorization")
	var opts batchArgmaxOptimizerOptions
	fs.StringVar(&opts.authorization, "optimizer-authorization", "", "signed optimizer deployment authorization JSON")
	fs.StringVar(&opts.signature, "optimizer-signature", "", "detached authorization signature")
	fs.StringVar(&opts.allowedSigners, "optimizer-allowed-signers", "", "independently provisioned SSH allowed-signers file")
	fs.StringVar(&opts.principal, "optimizer-principal", "", "independent deployment reviewer principal")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || *stagePath == "" || *sourcePath == "" || *kernelPath == "" ||
		!receipt.ValidDigest(*stagePin) || !receipt.ValidDigest(*sourcePin) ||
		opts == (batchArgmaxOptimizerOptions{}) {
		return errors.New("BatchArgmax manifest requires reviewed stage and source pins, kernel receipt and signed optimizer authorization")
	}
	if err := opts.validate(true); err != nil {
		return err
	}
	stage, err := readBatchArgmaxCampaignFile(*stagePath, 64<<10)
	if err != nil {
		return err
	}
	if receipt.DigestBytes(stage) != *stagePin {
		return errors.New("BatchArgmax stage build receipt differs from its independent pin")
	}
	source, err := readBatchArgmaxCampaignFile(*sourcePath, maxBatchArgmaxManifest)
	if err != nil {
		return err
	}
	if !utf8.Valid(source) || receipt.DigestBytes(source) != *sourcePin {
		return errors.New("BatchArgmax candidate source differs from its independent pin or is not UTF-8")
	}
	kernel, err := readBatchArgmaxCampaignFile(*kernelPath, maxBatchArgmaxManifest)
	if err != nil {
		return err
	}
	authorization, err := verifyBatchArgmaxAuthorization(ctx, opts)
	if err != nil {
		return err
	}
	d, err := composeBatchArgmaxManifest(stage, source, kernel, authorization)
	if err != nil {
		return err
	}
	_, err = out.Write(d)
	return err
}

func composeBatchArgmaxManifest(stageBytes, source, kernel []byte, auth receipt.DeploymentAuthorization) ([]byte, error) {
	var build batchArgmaxStageBuildReceipt
	if err := jsonv2.Unmarshal(stageBytes, &build, jsonv2.RejectUnknownMembers(true)); err != nil {
		return nil, err
	}
	r, err := receipt.Parse(kernel)
	if err != nil {
		return nil, err
	}
	// The signature identifies the intended GPU. Serving checks the live
	// device independently when it admits the candidate.
	if err := auth.Check(r, auth.GPU); err != nil {
		return nil, err
	}
	vocab, err := batchArgmaxStageReceiptVocab(r)
	if err != nil {
		return nil, err
	}
	wrapper := batchArgmaxStageSource(vocab, build.Toolkit)
	if build.Format != "llama-batch-argmax-stage-build/v1" ||
		build.KernelReceiptSHA256 != auth.KernelReceiptSHA256 ||
		build.BaselineSHA256 != auth.BaselineCUBINSHA256 || build.CandidateSHA256 != auth.CandidateCUBINSHA256 ||
		build.VocabSize != vocab || build.SourceSHA256 != receipt.DigestBytes([]byte(wrapper.Code)) ||
		!slices.Equal(build.Flags, wrapper.Flags) || len(build.Inputs) != 3 ||
		!receipt.ValidDigest(build.Inputs["compiler"]) || !receipt.ValidDigest(build.Inputs["cuda_header"]) ||
		!receipt.ValidDigest(build.Inputs["cuda_stub"]) || build.Libraries[0] == build.Libraries[1] ||
		!filepath.IsAbs(build.Libraries[0]) || !filepath.IsAbs(build.Libraries[1]) {
		return nil, errors.New("BatchArgmax stage build does not match the authorized kernel receipt and production wrapper")
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		return nil, err
	}
	d := batchArgmaxDeployment{
		Format: batchArgmaxOptimizer, VocabSize: vocab, CandidateSource: string(source), KernelReceipt: canonical,
		StageSHA256: build.StageSHA256, Compiler: build.Compiler, BuildDir: build.BuildDirectory, Toolkit: build.Toolkit,
		Optimizer: &batchArgmaxOptimizerIdentity{
			LedgerSHA256: auth.LedgerSHA256, PlanSHA256: auth.PlanSHA256, CandidateID: auth.CandidateID,
			Attempt: auth.Attempt, GPU: auth.GPU,
		},
	}
	data, err := json.MarshalIndent(d, "", "  ")
	if err != nil {
		return nil, err
	}
	data = append(data, '\n')
	if len(data) > maxBatchArgmaxManifest {
		return nil, errors.New("BatchArgmax deployment manifest exceeds the serving size limit")
	}
	if _, err := decodeBatchArgmaxDeployment(data); err != nil {
		return nil, err
	}
	return data, nil
}
