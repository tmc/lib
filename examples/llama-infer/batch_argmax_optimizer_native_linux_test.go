//go:build linux && native && !tpu

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

type nativeBatchArgmaxAuthorization struct {
	Identity          batchArgmaxOptimizerIdentity `json:"identity"`
	AuthorizationSHA  string                       `json:"authorization_sha256"`
	SignatureSHA      string                       `json:"signature_sha256"`
	AllowedSignersSHA string                       `json:"allowed_signers_sha256"`
	Principal         string                       `json:"principal"`
	ReceiptSHA256     string                       `json:"kernel_receipt_sha256"`
	HeldIdentity      hotswap.StageLaunchIdentity  `json:"held_launch_identity"`
}

func prepareNativeBatchArgmaxAuthorization(t *testing.T, dir string, d batchArgmaxDeployment, gpu string) (*nativeBatchArgmaxAuthorization, batchArgmaxOptimizerOptions) {
	t.Helper()
	if d.Format != batchArgmaxOptimizer || d.Optimizer == nil || d.Optimizer.GPU != gpu {
		t.Fatal("signed qualification requires the v2 attempt pinned to the assigned GPU")
	}
	const prefix = "LLAMA_BATCH_ARGMAX_OPTIMIZER_"
	r := &nativeBatchArgmaxAuthorization{
		Identity:          *d.Optimizer,
		AuthorizationSHA:  os.Getenv(prefix + "AUTHORIZATION_SHA256"),
		SignatureSHA:      os.Getenv(prefix + "SIGNATURE_SHA256"),
		AllowedSignersSHA: os.Getenv(prefix + "ALLOWED_SIGNERS_SHA256"),
		Principal:         os.Getenv(prefix + "PRINCIPAL"),
		ReceiptSHA256:     os.Getenv(prefix + "RECEIPT_SHA256"),
	}
	if r.Principal == "" || !receipt.ValidDigest(r.ReceiptSHA256) {
		t.Fatal("signed qualification requires an approved principal and canonical kernel receipt pin")
	}
	kernel, err := receipt.Parse(d.KernelReceipt)
	if err != nil {
		t.Fatal(err)
	}
	canonical, err := kernel.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	if receipt.DigestBytes(canonical) != r.ReceiptSHA256 {
		t.Fatal("kernel receipt differs from the independently reviewed pin")
	}
	// Snapshot the exact externally reviewed bytes so production startup
	// consumes the same files checked here.
	retain := func(name, pin, dst string) string {
		t.Helper()
		src := os.Getenv(prefix + name)
		if !filepath.IsAbs(src) || !receipt.ValidDigest(pin) {
			t.Fatalf("%s%s requires an absolute file and independent SHA-256 pin", prefix, name)
		}
		raw, err := readBatchArgmaxAuthorization(src)
		if err != nil {
			t.Fatal(err)
		}
		if receipt.DigestBytes(raw) != pin {
			t.Fatalf("%s%s differs from the independently reviewed pin", prefix, name)
		}
		path := filepath.Join(dir, dst)
		if err := os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	o := batchArgmaxOptimizerOptions{
		authorization:  retain("AUTHORIZATION", r.AuthorizationSHA, "optimizer-authorization.json"),
		signature:      retain("SIGNATURE", r.SignatureSHA, "optimizer-authorization.sig"),
		allowedSigners: retain("ALLOWED_SIGNERS", r.AllowedSignersSHA, "optimizer-allowed-signers"),
		principal:      r.Principal,
	}
	if err := checkBatchArgmaxOptimizer(t.Context(), d, o, kernel, func() (string, error) { return gpu, nil }); err != nil {
		t.Fatalf("signed optimizer preflight: %v", err)
	}
	return r, o
}
