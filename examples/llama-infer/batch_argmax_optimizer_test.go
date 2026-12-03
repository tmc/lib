package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestBatchArgmaxOptimizerAuthorization(t *testing.T) {
	sshKeygen, err := exec.LookPath("ssh-keygen")
	if err != nil {
		t.Skip("ssh-keygen unavailable")
	}
	dir := t.TempDir()
	key := filepath.Join(dir, "review")
	run := func(args ...string) {
		t.Helper()
		if out, err := exec.CommandContext(t.Context(), sshKeygen, args...).CombinedOutput(); err != nil {
			t.Fatalf("ssh-keygen %v: %v: %s", args, err, out)
		}
	}
	run("-q", "-t", "ed25519", "-N", "", "-f", key)
	pub, err := os.ReadFile(key + ".pub")
	if err != nil {
		t.Fatal(err)
	}
	write := func(path string, raw []byte) {
		t.Helper()
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	evidence := filepath.Join(dir, "authorization.json")
	allowed := filepath.Join(dir, "allowed_signers")
	const principal = "kernel-review"
	write(allowed, append([]byte(principal+" "), pub...))

	digest := func(s string) string { return receipt.DigestBytes([]byte(s)) }
	launch := batchArgmaxLaunchContract()
	correctness := &receipt.Correctness{
		Workload: "batch_argmax", Reference: "stock",
		Input:     receipt.InputSpec{Generator: "fixed-seed", Seed: 1, N: 32, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	timing := &receipt.Timing{
		N: 32, Warmup: 2, Rounds: 16, OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: 100,
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 16, Passed: 16},
		BaselineMedianUs: 100, CandidateMedianUs: 70, MedianSpeedup: 1.42, CI95: [2]float64{1.39, 1.45},
		Threshold: 1.02, DeviceName: "fixture device", DriverVersion: "fixture driver", Verdict: receipt.Pass,
	}
	r := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-11-18T22:00:00Z", Verdict: receipt.Pass, Scope: receipt.ScopeIsolatedKernel,
		Baseline:    receipt.KernelArtifact{Kernel: argmaxEntry, SHA256: digest("base"), Launch: launch},
		Candidate:   receipt.KernelArtifact{Kernel: argmaxEntry, SHA256: digest("candidate"), Launch: launch},
		Correctness: correctness, Timing: timing,
		Checks: []receipt.Check{
			{Name: receipt.CheckStaticContract, DefinitionDigest: receipt.StaticContractGateDigest(), Tool: "test", ToolSHA256: digest("tool"), Verdict: receipt.Pass},
			{Name: receipt.CheckDeviceParity, DefinitionDigest: receipt.DeviceParityGateDigest(*correctness), Tool: "test", ToolSHA256: digest("tool"), Verdict: receipt.Pass},
			{Name: receipt.CheckPairedTiming, DefinitionDigest: receipt.PairedTimingGateDigest(*timing), Tool: "test", ToolSHA256: digest("tool"), Verdict: receipt.Pass},
		},
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	const gpu = "GPU-01234567-89ab-cdef-0123-456789abcdef"
	id := batchArgmaxOptimizerIdentity{digest("ledger"), digest("plan"), strings.Repeat("a", 64), 3, gpu}
	a := receipt.DeploymentAuthorization{
		Format: receipt.DeploymentNamespace, LedgerSHA256: id.LedgerSHA256, PlanSHA256: id.PlanSHA256,
		CandidateID: id.CandidateID, Attempt: id.Attempt, GPU: id.GPU, Entry: argmaxEntry,
		BaselineCUBINSHA256: r.Baseline.SHA256, CandidateCUBINSHA256: r.Candidate.SHA256,
		KernelReceiptSHA256: receipt.DigestBytes(canonical),
	}
	raw, err := json.Marshal(a)
	if err != nil {
		t.Fatal(err)
	}
	write(evidence, raw)
	run("-Y", "sign", "-f", key, "-n", receipt.DeploymentNamespace, evidence)
	o := batchArgmaxOptimizerOptions{evidence, evidence + ".sig", allowed, principal}
	d := batchArgmaxDeployment{Format: batchArgmaxOptimizer, Optimizer: &id, KernelReceipt: canonical}
	t.Run("compose pinned manifest", func(t *testing.T) {
		kernelPath, stagePath, sourcePath := filepath.Join(dir, "kernel.json"), filepath.Join(dir, "stage.json"), filepath.Join(dir, "target.cu")
		candidate, err := batchArgmaxCandidateSource(ForwardKernelsCUDA, 48)
		if err != nil {
			t.Fatal(err)
		}
		write(kernelPath, canonical)
		write(sourcePath, []byte(candidate))
		wrapper := batchArgmaxStageSource(32, "/opt/cuda")
		built := batchArgmaxStageBuildReceipt{
			Format: "llama-batch-argmax-stage-build/v1", KernelReceiptSHA256: a.KernelReceiptSHA256,
			BaselineSHA256: a.BaselineCUBINSHA256, CandidateSHA256: a.CandidateCUBINSHA256,
			VocabSize: 32, StageSHA256: digest("stage"), Compiler: "/usr/bin/cc", BuildDirectory: "/private/stage",
			Toolkit: "/opt/cuda", SourceSHA256: digest(wrapper.Code), Flags: wrapper.Flags,
			Inputs:    map[string]string{"compiler": digest("cc"), "cuda_header": digest("cuda.h"), "cuda_stub": digest("stubs/libcuda.so")},
			Libraries: [2]string{"/private/stage/generation-1/stage.so", "/private/stage/generation-2/stage.so"},
		}
		stage, err := json.Marshal(built)
		if err != nil {
			t.Fatal(err)
		}
		write(stagePath, stage)
		args := []string{
			"-stage-receipt", stagePath, "-stage-receipt-sha256", receipt.DigestBytes(stage),
			"-candidate-source", sourcePath, "-candidate-source-sha256", digest(candidate),
			"-kernel-receipt", kernelPath, "-optimizer-authorization", o.authorization,
			"-optimizer-signature", o.signature, "-optimizer-allowed-signers", o.allowedSigners,
			"-optimizer-principal", o.principal,
		}
		var out bytes.Buffer
		if err := runPrepareBatchArgmaxManifest(t.Context(), args, &out, io.Discard); err != nil {
			t.Fatal(err)
		}
		manifestPath := filepath.Join(dir, "manifest.json")
		write(manifestPath, out.Bytes())
		got, err := readBatchArgmaxDeployment(manifestPath, receipt.DigestBytes(out.Bytes()))
		if err != nil || got.Optimizer == nil || *got.Optimizer != id || got.CandidateSource != candidate ||
			got.StageSHA256 != built.StageSHA256 || got.VocabSize != 32 {
			t.Fatalf("manifest identity differs: optimizer=%+v stage=%q vocab=%d error=%v", got.Optimizer, got.StageSHA256, got.VocabSize, err)
		}
		if err := checkBatchArgmaxOptimizer(t.Context(), got, o, r, func() (string, error) { return gpu, nil }); err != nil {
			t.Fatal(err)
		}
		var again bytes.Buffer
		if err := runPrepareBatchArgmaxManifest(t.Context(), args, &again, io.Discard); err != nil || !bytes.Equal(again.Bytes(), out.Bytes()) {
			t.Fatalf("manifest bytes are not deterministic: %v", err)
		}

		for _, tc := range []struct {
			path     string
			original []byte
			message  string
		}{
			{sourcePath, []byte(candidate), "source differs"},
			{stagePath, stage, "stage build receipt differs"},
			{evidence, raw, "verify deployment authorization"},
		} {
			write(tc.path, append(bytes.Clone(tc.original), '\n'))
			out.Reset()
			err := runPrepareBatchArgmaxManifest(t.Context(), args, &out, io.Discard)
			if err == nil || !strings.Contains(err.Error(), tc.message) || out.Len() != 0 {
				t.Fatalf("substituted %s wrote %d bytes and returned %v", filepath.Base(tc.path), out.Len(), err)
			}
			write(tc.path, tc.original)
		}

		for _, edit := range []func(*batchArgmaxStageBuildReceipt){
			func(s *batchArgmaxStageBuildReceipt) { s.SourceSHA256 = digest("other wrapper") },
			func(s *batchArgmaxStageBuildReceipt) { s.CandidateSHA256 = digest("other CUBIN") },
			func(s *batchArgmaxStageBuildReceipt) { s.Flags = nil },
		} {
			s := built
			edit(&s)
			data, err := json.Marshal(s)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := composeBatchArgmaxManifest(data, []byte(candidate), canonical, a); err == nil {
				t.Fatal("composed incompatible stage evidence")
			}
		}
	})
	for _, tc := range []struct {
		name string
		edit func(*batchArgmaxDeployment, *batchArgmaxOptimizerOptions, *receipt.Receipt, *string)
		want string
	}{
		{name: "trusted"},
		{"attempt substitution", func(d *batchArgmaxDeployment, _ *batchArgmaxOptimizerOptions, _ *receipt.Receipt, _ *string) {
			d.Optimizer.Attempt++
		}, "pinned BatchArgmax attempt"},
		{"different site", func(_ *batchArgmaxDeployment, _ *batchArgmaxOptimizerOptions, _ *receipt.Receipt, gpu *string) {
			*gpu = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
		}, "serving GPU"},
		{"different candidate", func(_ *batchArgmaxDeployment, _ *batchArgmaxOptimizerOptions, r *receipt.Receipt, _ *string) {
			r.Candidate.SHA256 = digest("other")
		}, "CUBIN identities"},
		{"receipt substitution", func(_ *batchArgmaxDeployment, _ *batchArgmaxOptimizerOptions, r *receipt.Receipt, _ *string) {
			r.CreatedAt = "2026-11-19T22:00:00Z"
		}, "reviewed kernel receipt"},
		{"untrusted signer", func(_ *batchArgmaxDeployment, o *batchArgmaxOptimizerOptions, _ *receipt.Receipt, _ *string) {
			o.principal = "untrusted"
		}, "verify deployment authorization"},
		{"missing auth", func(_ *batchArgmaxDeployment, o *batchArgmaxOptimizerOptions, _ *receipt.Receipt, _ *string) {
			*o = batchArgmaxOptimizerOptions{}
		}, "requires independent authorization"},
		{"legacy downgrade", func(d *batchArgmaxDeployment, _ *batchArgmaxOptimizerOptions, _ *receipt.Receipt, _ *string) {
			d.Format = batchArgmaxLegacy
		}, "cannot contain optimizer identity"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, opt, r, gotGPU := d, o, *r, gpu
			idCopy := *d.Optimizer
			d.Optimizer = &idCopy
			if tc.edit != nil {
				tc.edit(&d, &opt, &r, &gotGPU)
			}
			err := checkBatchArgmaxOptimizer(t.Context(), d, opt, &r, func() (string, error) { return gotGPU, nil })
			if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("got %v, want %q", err, tc.want)
			}
		})
	}
	write(evidence, append(raw, '\n'))
	if err := checkBatchArgmaxOptimizer(t.Context(), d, o, r, func() (string, error) { return gpu, nil }); err == nil {
		t.Fatal("modified authorization bytes passed")
	}
}

func TestBatchArgmaxOptimizerKeepsLegacyExplicit(t *testing.T) {
	legacy := batchArgmaxDeployment{Format: batchArgmaxLegacy}
	noGPU := func() (string, error) { return "", errors.New("unexpected GPU probe") }
	if err := checkBatchArgmaxOptimizer(t.Context(), legacy, batchArgmaxOptimizerOptions{}, nil, noGPU); err != nil {
		t.Fatal(err)
	}
	opt := batchArgmaxOptimizerOptions{"evidence", "signature", "signers", "principal"}
	if err := checkBatchArgmaxOptimizer(t.Context(), legacy, opt, nil, noGPU); err == nil {
		t.Fatal("legacy manifest accepted optimizer options")
	}
	if err := opt.validate(false); err == nil {
		t.Fatal("optimizer flags accepted without pinned manifest")
	}
	if got := formatBatchArgmaxGPUUUID([16]byte{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef}); got != "GPU-01234567-89ab-cdef-0123-456789abcdef" {
		t.Fatalf("formatted UUID %q", got)
	}
}

// want is the lowercase hex SHA-256 of the externally approved native test
// binary. observe opens the actual executing image through /proc/self/exe.
func checkNativeBatchArgmaxExecutable(want string, observe func() (string, error)) (string, error) {
	if !receipt.ValidDigest("sha256:" + want) {
		return "", fmt.Errorf("LLAMA_BATCH_ARGMAX_OPTIMIZER_EXECUTABLE_SHA256 requires an independently pinned lowercase hex SHA-256")
	}
	got, err := observe()
	if err != nil {
		return "", fmt.Errorf("hash running BatchArgmax test executable: %w", err)
	}
	if got != want {
		return "", fmt.Errorf("running BatchArgmax test executable digest %s differs from approved %s", got, want)
	}
	return got, nil
}

func TestBatchArgmaxOptimizerExecutablePin(t *testing.T) {
	want := strings.Repeat("a", 64)
	if _, err := checkNativeBatchArgmaxExecutable("", func() (string, error) {
		t.Fatal("missing pin reached executable observation")
		return "", nil
	}); err == nil {
		t.Fatal("missing pin accepted")
	}
	if _, err := checkNativeBatchArgmaxExecutable(want, func() (string, error) {
		return strings.Repeat("b", 64), nil
	}); err == nil {
		t.Fatal("wrong executable accepted")
	}
	got, err := checkNativeBatchArgmaxExecutable(want, func() (string, error) { return want, nil })
	if err != nil || got != want {
		t.Fatalf("matching executable digest %q: %v", got, err)
	}
}
