package receipt_test

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestDeploymentAuthorization(t *testing.T) {
	r, _, _ := sampleValidReceipt()
	canonical, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	const gpu = "GPU-10000000-0000-0000-0000-000000000001"
	a := receipt.DeploymentAuthorization{
		Format: receipt.DeploymentNamespace, LedgerSHA256: receipt.DigestBytes([]byte("ledger")),
		CandidateID: strings.Repeat("1", 64), Attempt: 2, PlanSHA256: receipt.DigestBytes([]byte("plan")),
		GPU: gpu, Entry: r.Candidate.Kernel, BaselineCUBINSHA256: r.Baseline.SHA256, CandidateCUBINSHA256: r.Candidate.SHA256,
		KernelReceiptSHA256: receipt.DigestBytes(canonical),
	}
	if err := a.Check(r, gpu); err != nil {
		t.Fatal(err)
	}
	if err := a.Check(r, "GPU-10000000-0000-0000-0000-000000000002"); err == nil {
		t.Fatal("accepted another GPU")
	}
	b := a
	b.CandidateCUBINSHA256 = receipt.DigestBytes([]byte("other cubin"))
	if err := b.Check(r, gpu); err == nil {
		t.Fatal("accepted another candidate CUBIN")
	}
	drift := *r
	drift.CreatedAt = "2026-01-01T00:00:00Z"
	if err := a.Check(&drift, gpu); err == nil {
		t.Fatal("accepted another canonical receipt")
	}
	const ssh = "/usr/bin/ssh-keygen"
	if _, err := os.Stat(ssh); os.IsNotExist(err) {
		t.Skip("requires OpenSSH ssh-keygen")
	}
	run := func(args ...string) {
		t.Helper()
		if out, err := exec.CommandContext(t.Context(), ssh, args...).CombinedOutput(); err != nil {
			t.Fatalf("ssh-keygen %v: %v: %s", args, err, out)
		}
	}
	dir := t.TempDir()
	key, allow, path := filepath.Join(dir, "reviewer"), filepath.Join(dir, "allowed"), filepath.Join(dir, "deployment.json")
	run("-q", "-t", "ed25519", "-N", "", "-f", key)
	pub, err := os.ReadFile(key + ".pub")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(allow, append([]byte("reviewer "), pub...), 0600); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(a)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	run("-Y", "sign", "-f", key, "-n", receipt.DeploymentNamespace, path)
	trust := receipt.DeploymentTrust{Signature: path + ".sig", AllowedSigners: allow, Principal: "reviewer"}
	got, err := receipt.VerifyDeploymentAuthorization(t.Context(), data, trust)
	if err != nil || got != a {
		t.Fatalf("authorization = %+v, error %v", got, err)
	}
	ambiguous := append([]byte(`{"attempt":1,`), data[1:]...)
	ambiguousPath := filepath.Join(dir, "ambiguous.json")
	if err := os.WriteFile(ambiguousPath, ambiguous, 0600); err != nil {
		t.Fatal(err)
	}
	run("-Y", "sign", "-f", key, "-n", receipt.DeploymentNamespace, ambiguousPath)
	ambiguousTrust := trust
	ambiguousTrust.Signature = ambiguousPath + ".sig"
	for _, tc := range []struct {
		name  string
		data  []byte
		trust receipt.DeploymentTrust
	}{
		{"signed duplicate attempt", ambiguous, ambiguousTrust},
		{"modified exact bytes", append([]byte(" "), data...), trust},
		{"wrong principal", data, receipt.DeploymentTrust{Signature: path + ".sig", AllowedSigners: allow, Principal: "untrusted"}},
		{"missing policy", data, receipt.DeploymentTrust{Signature: path + ".sig", Principal: "reviewer"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := receipt.VerifyDeploymentAuthorization(t.Context(), tc.data, tc.trust); err == nil {
				t.Fatal("accepted unauthorized evidence")
			}
		})
	}
}
