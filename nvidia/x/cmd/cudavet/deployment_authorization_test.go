package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/cmd/internal/windowattest"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestDeploymentAuthorizationBindsSealedSelection(t *testing.T) {
	hash := func(name string) string { return receipt.DigestBytes([]byte(name)) }
	bare := func(name string) string { return strings.TrimPrefix(hash(name), "sha256:") }
	const entry, target = "BatchArgmax", "sm_103a"
	launch := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{256, 1, 1}}
	c := &receipt.Correctness{Workload: "fixture", Reference: "oracle", Input: receipt.InputSpec{Generator: "fixture", N: 512, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass}
	timing := &receipt.Timing{N: 512, Rounds: 16, OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: 100,
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 16, Passed: 16},
		BaselineMedianUs: 100, CandidateMedianUs: 70, MedianSpeedup: 1.42, CI95: [2]float64{1.39, 1.45},
		Threshold: 1.02, DeviceName: "fixture device", DriverVersion: "fixture driver", Verdict: receipt.Pass}
	static := receipt.NVIDIAKernelFacts{EncodingsVerified: true, ContractComplete: true, LaunchOK: true, SASSParity: "equal"}
	r := &receipt.Receipt{Format: receipt.FormatVersion, CreatedAt: "2026-01-01T00:00:00Z", Verdict: receipt.Pass,
		Scope: receipt.ScopeIsolatedKernel, Baseline: receipt.KernelArtifact{SHA256: hash("base"), Kernel: entry, Launch: launch},
		Candidate:   receipt.KernelArtifact{SHA256: hash("candidate"), Kernel: entry, Launch: launch},
		Correctness: c, Timing: timing, Extensions: receipt.Extensions{NVIDIA: &receipt.NVIDIAExtension{SMTarget: target, Baseline: static, Candidate: static}},
	}
	for name, digest := range map[string]string{
		receipt.CheckStaticContract: receipt.StaticContractGateDigest(),
		receipt.CheckDeviceParity:   receipt.DeviceParityGateDigest(*c),
		receipt.CheckPairedTiming:   receipt.PairedTimingGateDigest(*timing),
	} {
		r.Checks = append(r.Checks, receipt.Check{Name: name, DefinitionDigest: digest, Tool: "fixture", ToolSHA256: hash("tool"), Verdict: receipt.Pass})
	}
	e := kernelfuzz.HillClimbEntry{CandidateID: bare("id"), Attempt: 3, Verdict: kernelfuzz.Accepted,
		Stage1: &kernelfuzz.GateReceipt{Pass: true, KernelName: entry, TargetArch: target, CubinSHA256: bare("candidate")},
		Optimizer: &kernelfuzz.OptimizerEvidence{ArtifactKey: "cubin_sha256", BaselineArtifactSHA256: bare("base"), CandidateArtifactSHA256: bare("candidate"),
			SiteWindow: &windowattest.Binding{VerifierSHA256: bare("verifier"), ReceiptSHA256: bare("site"), CampaignSHA256: bare("campaign"),
				PlanSHA256: bare("plan"), GPU: "GPU-10000000-0000-0000-0000-000000000001"}},
	}
	a, err := deploymentAuthorization(e, hash("ledger"), r)
	if err != nil || a.LedgerSHA256 != hash("ledger") || a.PlanSHA256 != hash("plan") || a.CandidateID != e.CandidateID || a.Attempt != e.Attempt {
		t.Fatalf("authorization = %+v, %v", a, err)
	}
	for _, tc := range []struct {
		name string
		edit func(*kernelfuzz.OptimizerEvidence, *receipt.Receipt)
	}{
		{"PTX-only", func(o *kernelfuzz.OptimizerEvidence, _ *receipt.Receipt) { o.ArtifactKey = "ptx_sha256" }},
		{"changed baseline", func(_ *kernelfuzz.OptimizerEvidence, r *receipt.Receipt) { r.Baseline.SHA256 = hash("other") }},
		{"changed candidate", func(_ *kernelfuzz.OptimizerEvidence, r *receipt.Receipt) { r.Candidate.SHA256 = hash("other") }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			o, changed := *e.Optimizer, *r
			tc.edit(&o, &changed)
			e := e
			e.Optimizer = &o
			if _, err := deploymentAuthorization(e, hash("ledger"), &changed); err == nil {
				t.Fatal("accepted different candidate evidence")
			}
		})
	}
}
