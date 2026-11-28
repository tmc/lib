package kernelfuzz

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// BindCompiledCandidate retains original compiler PTX and checks its CUBIN.
// The register-only normalized proposal must match exactly before raw compiler
// bytes replace the proposal PTX. The original compiler receipt remains a
// required stamped input for the later campaign.
func (p *OptimizerPlan) BindCompiledCandidate(ctx context.Context, baseline GateRequest, ptx, cubin, witness []byte) error {
	if err := p.checkCompilerCandidate(baseline, ptx, cubin, witness); err != nil {
		return err
	}
	req := baseline
	req.PTX = ptx
	pending, err := EvaluateCandidate(ctx, req, nil)
	if err != nil {
		return err
	}
	if pending.Verdict != PendingGPU {
		return fmt.Errorf("compiler PTX host gate: %s", pending.Reason)
	}
	req.Cubin = cubin
	gate, err := RunHostGate(ctx, req)
	if err != nil {
		return err
	}
	if !gate.Pass || gate.CubinSHA256 != contract.SHA256Hex(cubin) {
		return fmt.Errorf("compiler CUBIN host gate: %v", gate.RejectReasons)
	}
	pending.ParentID, pending.Stage1 = p.Candidate.ParentID, gate
	p.Candidate, p.CandidatePTX = pending, string(ptx)
	p.CompilerReceiptSHA256 = contract.SHA256Hex(witness)
	return nil
}

func (p *OptimizerPlan) checkCompilerCandidate(baseline GateRequest, ptx, cubin, witness []byte) error {
	if p == nil || p.Candidate.Verdict != PendingGPU || p.Candidate.Stage1 == nil ||
		p.Candidate.Stage1.KernelName != baseline.KernelName || p.Candidate.Stage1.TargetArch != baseline.TargetArch ||
		p.BaselinePTXSHA256 != contract.SHA256Hex(baseline.PTX) || !isSHA256(p.BaselineCubinSHA256) ||
		len(ptx) == 0 || len(cubin) == 0 || len(witness) == 0 {
		return errors.New("compiler linkage requires a checked proposal, both artifact pairs and the compiler receipt")
	}
	m, err := ptxast.Parse(ptx)
	if err != nil {
		return fmt.Errorf("parse compiler PTX: %w", err)
	}
	normalized, err := CheckPTXRoundTrip(m)
	if err != nil {
		return fmt.Errorf("audit compiler PTX: %w", err)
	}
	if normalized != p.CandidatePTX {
		return errors.New("compiler PTX differs from the normalized register-only proposal")
	}

	return p.checkBatchArgmaxCompilerReceipt(baseline, ptx, cubin, witness)
}

func (p *OptimizerPlan) checkBatchArgmaxCompilerReceipt(baseline GateRequest, ptx, cubin, witness []byte) error {
	type artifact struct {
		Role   string `json:"role"`
		Source string `json:"source_sha256"`
		PTX    string `json:"ptx_sha256"`
		CUBIN  string `json:"cubin_sha256"`
		Target string `json:"target"`
		Key    string `json:"nvrtc_cache_key"`
	}
	var r struct {
		Schema    string     `json:"schema"`
		Entry     string     `json:"entry"`
		Filename  string     `json:"source_filename"`
		GPU       string     `json:"gpu_uuid"`
		NVRTC     string     `json:"nvrtc_version"`
		Driver    int        `json:"cuda_driver_version"`
		Vocab     int        `json:"vocab"`
		Artifacts []artifact `json:"artifacts"`
	}
	if err := json.Unmarshal(witness, &r, json.RejectUnknownMembers(true)); err != nil {
		return fmt.Errorf("parse compiler receipt: %w", err)
	}
	if r.Schema != "llama-batch-argmax-campaign/v1" || r.Entry != "BatchArgmax" || r.Entry != baseline.KernelName ||
		r.Filename != "llama_forward.cu" || r.GPU == "" || r.NVRTC == "" || r.Driver <= 0 || r.Vocab < 2 || len(r.Artifacts) != 2 {
		return errors.New("unsupported or incomplete BatchArgmax compiler receipt")
	}
	a, b := r.Artifacts[0], r.Artifacts[1]
	if p.SourceRecipe != "" && (a.Source != "sha256:"+p.BaselineSourceSHA256 ||
		b.Source != "sha256:"+p.CandidateSourceSHA256 || r.Vocab != 128256) {
		return errors.New("compiler receipt differs from the exact source recipe or workload")
	}
	if a.Role != "base" || b.Role != "target" || a.Target != baseline.TargetArch || b.Target != baseline.TargetArch ||
		!receipt.ValidDigest(a.Source) || !receipt.ValidDigest(b.Source) || a.Source == b.Source || a.Key == "" || b.Key == "" ||
		a.PTX != "sha256:"+p.BaselinePTXSHA256 || a.CUBIN != "sha256:"+p.BaselineCubinSHA256 ||
		b.PTX != receipt.DigestBytes(ptx) || b.CUBIN != receipt.DigestBytes(cubin) || a.CUBIN == b.CUBIN {
		return errors.New("compiler receipt does not bind the exact baseline and candidate PTX and CUBIN")
	}
	return nil
}
