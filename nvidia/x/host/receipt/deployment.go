package receipt

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json/v2"
	"errors"
	"fmt"
	"os/exec"
	"strings"
)

// DeploymentNamespace separates deployment authorizations from ledger seals.
const DeploymentNamespace = "cuda-optimizer-deployment-v1"

// DeploymentAuthorization binds a reviewed kernel receipt to one sealed
// optimizer attempt on a physical GPU. This record requires an independent
// promotion signature before it can serve as deployment authority.
type DeploymentAuthorization struct {
	Format               string `json:"format"`
	LedgerSHA256         string `json:"ledger_sha256"`
	CandidateID          string `json:"candidate_id"`
	Attempt              uint64 `json:"attempt"`
	PlanSHA256           string `json:"plan_sha256"`
	GPU                  string `json:"gpu_uuid"`
	Entry                string `json:"entry"`
	BaselineCUBINSHA256  string `json:"baseline_cubin_sha256"`
	CandidateCUBINSHA256 string `json:"candidate_cubin_sha256"`
	KernelReceiptSHA256  string `json:"kernel_receipt_sha256"`
}

// DeploymentTrust identifies the detached signature and the operator's trust
// policy, provisioned separately from the authorization and deployment assets.
type DeploymentTrust struct {
	Signature      string
	AllowedSigners string
	Principal      string
}

// VerifyDeploymentAuthorization verifies the exact authorization bytes
// against the independently configured OpenSSH signer and parses those bytes.
func VerifyDeploymentAuthorization(ctx context.Context, evidence []byte, trust DeploymentTrust) (DeploymentAuthorization, error) {
	var a DeploymentAuthorization
	if trust.Signature == "" || trust.AllowedSigners == "" || trust.Principal == "" {
		return a, errors.New("deployment authorization requires a signature, trusted allowed-signers file and principal")
	}
	if len(evidence) == 0 || len(evidence) > 64<<10 {
		return a, errors.New("invalid deployment authorization size")
	}
	cmd := exec.CommandContext(ctx, "/usr/bin/ssh-keygen", "-Y", "verify", "-f", trust.AllowedSigners,
		"-I", trust.Principal, "-n", DeploymentNamespace, "-s", trust.Signature)
	cmd.Stdin = bytes.NewReader(evidence)
	if err := cmd.Run(); err != nil {
		return a, fmt.Errorf("verify deployment authorization: %w", err)
	}
	if err := json.Unmarshal(evidence, &a, json.RejectUnknownMembers(true)); err != nil {
		return DeploymentAuthorization{}, err
	}
	if err := a.validate(); err != nil {
		return DeploymentAuthorization{}, err
	}
	return a, nil
}

// Check matches the canonical reviewed receipt, both CUBIN identities and
// kernel entries against the authorization on the actual serving GPU.
func (a DeploymentAuthorization) Check(r *Receipt, gpu string) error {
	if err := a.validate(); err != nil {
		return err
	}
	if r == nil || a.GPU != gpu || a.Entry != r.Baseline.Kernel || a.Entry != r.Candidate.Kernel ||
		a.BaselineCUBINSHA256 != r.Baseline.SHA256 || a.CandidateCUBINSHA256 != r.Candidate.SHA256 {
		return errors.New("deployment authorization differs from serving GPU, kernel entry or CUBIN identities")
	}
	data, err := r.MarshalIndent()
	if err != nil {
		return err
	}
	if DigestBytes(data) != a.KernelReceiptSHA256 {
		return errors.New("deployment authorization differs from the reviewed kernel receipt")
	}
	return nil
}

func (a DeploymentAuthorization) validate() error {
	if a.Format != DeploymentNamespace || a.Attempt == 0 || !ValidDigest("sha256:"+a.CandidateID) || a.Entry == "" || !deploymentGPU(a.GPU) ||
		a.BaselineCUBINSHA256 == a.CandidateCUBINSHA256 {
		return errors.New("invalid deployment authorization identity")
	}
	for _, digest := range []string{a.LedgerSHA256, a.PlanSHA256,
		a.BaselineCUBINSHA256, a.CandidateCUBINSHA256, a.KernelReceiptSHA256} {
		if !ValidDigest(digest) {
			return errors.New("invalid deployment authorization digest")
		}
	}
	return nil
}

func deploymentGPU(s string) bool {
	if len(s) != 40 || !strings.HasPrefix(s, "GPU-") ||
		s[12] != '-' || s[17] != '-' || s[22] != '-' || s[27] != '-' {
		return false
	}
	b, err := hex.DecodeString(strings.ReplaceAll(s[4:], "-", ""))
	return err == nil && len(b) == 16 && !bytes.Equal(b, make([]byte, 16))
}
