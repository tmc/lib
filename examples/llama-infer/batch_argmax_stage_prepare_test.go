package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestPrepareBatchArgmaxStageReceiptVocab(t *testing.T) {
	const vocab = 128256
	makeReceipt := func() *receipt.Receipt {
		r := &receipt.Receipt{
			Verdict:   receipt.Pass,
			Baseline:  receipt.KernelArtifact{Kernel: argmaxEntry, SHA256: receipt.DigestBytes([]byte("base")), Launch: batchArgmaxLaunchContract()},
			Candidate: receipt.KernelArtifact{Kernel: argmaxEntry, SHA256: receipt.DigestBytes([]byte("candidate")), Launch: batchArgmaxLaunchContract()},
			Correctness: &receipt.Correctness{Verdict: receipt.Pass, Input: receipt.InputSpec{N: vocab, DType: "f32"},
				Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}},
			Timing: &receipt.Timing{Verdict: receipt.Pass, N: vocab},
		}
		return r
	}
	r := makeReceipt()
	if n, err := batchArgmaxStageReceiptVocab(r); n != vocab || err != nil {
		t.Fatalf("vocab = %d, error = %v", n, err)
	}
	for _, change := range []func(*receipt.Receipt){
		func(r *receipt.Receipt) { r.Candidate.Kernel = "other" },
		func(r *receipt.Receipt) { r.Candidate.Launch.Block[0] = 128 },
		func(r *receipt.Receipt) { r.Timing.N++ },
		func(r *receipt.Receipt) { r.Correctness.Mismatches = 1 },
	} {
		r := makeReceipt()
		change(r)
		if _, err := batchArgmaxStageReceiptVocab(r); err == nil {
			t.Fatal("accepted an incompatible kernel receipt")
		}
	}
}

func TestPrepareBatchArgmaxStageArtifactBytes(t *testing.T) {
	path := filepath.Join(t.TempDir(), "compiler-file")
	data := []byte("fixture file")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	digest, err := batchArgmaxStageFileDigest(path)
	if digest != receipt.DigestBytes(data) || err != nil {
		t.Fatalf("file digest %q, %v", digest, err)
	}
	if err := checkBatchArgmaxStageLibrary(path, receipt.DigestBytes([]byte("other"))); err == nil || !strings.Contains(err.Error(), "changed") {
		t.Fatalf("substituted file returned %v", err)
	}
	if err := checkBatchArgmaxStageLibrary(path, digest); err == nil {
		t.Fatal("matching digest bypassed shared object validation")
	}
}
