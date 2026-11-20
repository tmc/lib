package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func TestHillclimbStep(t *testing.T) {
	for _, tt := range []struct {
		name, reject string
		stage        int
		change       func(*testing.T, *hillclimbEvidence)
		static       bool
		identical    bool
	}{
		{name: "verified faster", stage: 2},
		{name: "no-op bytes", stage: 1, identical: true, reject: "identical_cubin"},
		{name: "no-op timing", stage: 2, reject: "wall_time_not_improved", change: func(_ *testing.T, e *hillclimbEvidence) {
			e.AB = append([]timing.Block(nil), e.AA...)
		}},
		{name: "static reject", stage: 1, static: true, reject: "candidate_static_rejected"},
		{name: "mislabeled capture", stage: 2, reject: "invalid_profile", change: func(_ *testing.T, e *hillclimbEvidence) {
			e.Target.Stallmap.CubinSHA256 = e.Base.Stallmap.CubinSHA256
		}},
		{name: "no limiter relief", stage: 2, reject: "limiter_not_relieved", change: func(_ *testing.T, e *hillclimbEvidence) {
			e.Target.Verdicts = e.Base.Verdicts
		}},
		{name: "no stall relief", stage: 2, reject: "stall_not_relieved", change: func(_ *testing.T, e *hillclimbEvidence) {
			e.Target.Stallmap.PCs = e.Base.Stallmap.PCs
		}},
		{name: "nonstandard paired protocol", stage: 2, reject: "receipt_not_improved", change: func(t *testing.T, e *hillclimbEvidence) {
			r, err := receipt.Parse(e.Receipt)
			if err != nil {
				t.Fatal(err)
			}
			r.Timing.OrderRandomization = "unknown_protocol"
			for i := range r.Checks {
				if r.Checks[i].Name == receipt.CheckPairedTiming {
					r.Checks[i].DefinitionDigest = receipt.PairedTimingGateDigest(*r.Timing)
				}
			}
			e.Receipt, err = r.MarshalIndent()
			if err != nil {
				t.Fatal(err)
			}
		}},
		{name: "invalid receipt", stage: 2, reject: "invalid_kernel_receipt", change: func(_ *testing.T, e *hillclimbEvidence) {
			e.Receipt = json.RawMessage(`{"format":"kernelreceipt/v0"}`)
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			o := hillclimbOptions{cohort: "sm_121a", kernel: "f", base: "A", candidate: "B", ledger: filepath.Join(t.TempDir(), "cohort.jsonl")}
			launch := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{128, 1, 1}}
			e := hillclimbFixture(t, launch)
			if tt.change != nil {
				tt.change(t, &e)
			}
			staticChecks := 0
			check := func(path, _, kernel string, _ receipt.LaunchContract) ([]byte, *kernelcheck.StaticResult, error) {
				staticChecks++
				if tt.static && path == o.candidate {
					return nil, nil, errors.New("planted ABI defect")
				}
				if tt.identical {
					path = o.base
				}
				return []byte(path), &kernelcheck.StaticResult{
					Kernel: kernel, Target: o.cohort,
					Facts: receipt.NVIDIAKernelFacts{EncodingsVerified: true, ContractComplete: true, LaunchOK: true},
				}, nil
			}
			loads := 0
			result := evaluateHillclimb(o, launch, check, func() (hillclimbEvidence, []byte, error) {
				loads++
				b, err := json.Marshal(e)
				return e, b, err
			})
			if result.Promoted != (tt.reject == "") || result.Stage != tt.stage || result.DeadEnd != tt.reject || result.GPUSeconds != 0 ||
				loads != tt.stage-1 {
				t.Fatalf("result %+v after %d static checks and %d evidence loads", result, staticChecks, loads)
			}

			if result.Promoted {
				r, err := receipt.Parse(e.Receipt)
				if err != nil {
					t.Fatal(err)
				}
				canonical, err := r.MarshalIndent()
				if err != nil || result.ReceiptSHA256 != receipt.DigestBytes(canonical) {
					t.Fatalf("promotion receipt identity %q, err %v", result.ReceiptSHA256, err)
				}
			}
			if result.Promoted && (result.Speedup <= 1 || result.Before != limiter.Latency || result.After != limiter.Barrier ||
				result.Stall == nil || result.Stall.HotPC != 16 || result.Action == nil || result.Action.ID != "hide-latency") {
				t.Fatalf("promotion lacks measured relief or ranked action: %+v", result)
			}
			if err := appendHillclimb(o, result); err != nil {
				t.Fatal(err)
			}
			if err := appendHillclimb(o, result); err != nil {
				t.Fatal(err)
			}
			b, err := os.ReadFile(o.ledger)
			if err != nil {
				t.Fatal(err)
			}
			lines := bytes.Split(bytes.TrimSuffix(b, []byte("\n")), []byte("\n"))
			if len(lines) != 2 || !bytes.Equal(lines[0], lines[1]) {
				t.Fatalf("not an append-only JSONL ledger: %q", b)
			}
		})
	}
}

func TestHillclimbCLIRejectsStaticBeforeOpeningEvidence(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "defective.cubin")
	if err := os.WriteFile(target, []byte("not a valid cubin"), 0600); err != nil {
		t.Fatal(err)
	}
	launch, err := json.Marshal(receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{128, 1, 1}})
	if err != nil {
		t.Fatal(err)
	}
	launchPath := filepath.Join(dir, "launch.json")
	if err := os.WriteFile(launchPath, launch, 0600); err != nil {
		t.Fatal(err)
	}
	var stdout bytes.Buffer
	ledger := filepath.Join(dir, "cohort.jsonl")
	c, ok := lookupCommand("hillclimb")
	if !ok || c.usage != hillclimbUsage {
		t.Fatalf("hillclimb command missing: %+v", c)
	}
	err = runHillclimb([]string{
		"-cohort", "sm_103a", "-kernel", "f", "-launch", launchPath, "-base", "never-open.cubin",
		"-candidate", target, "-evidence", "never-open.json", "-ledger", ledger,
	}, &stdout, &stdout)
	if err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(ledger)
	if err != nil || !bytes.Equal(body, stdout.Bytes()) {
		t.Fatalf("ledger %q, stdout %q, error %v", body, stdout.Bytes(), err)
	}
	var step hillclimbEntry
	if err := json.Unmarshal(body, &step); err != nil {
		t.Fatal(err)
	}
	if step.Stage != 1 || step.GPUSeconds != 0 || step.Promoted || step.DeadEnd != "candidate_static_rejected" ||
		!strings.Contains(step.Details, "open cubin") {
		t.Fatalf("static path unexpectedly advanced: %+v", step)
	}
}

func TestHillclimbPlantedLaunchReject(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join("..", "cudavet", "testdata", "kernels", "plant.sm_121a.cubin.hex")
	o := hillclimbOptions{cohort: "sm_121a", kernel: "smem_ok", candidate: path, ledger: filepath.Join(dir, "ledger.jsonl")}
	launch := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{512, 1, 1}}
	result := evaluateHillclimb(o, launch, kernelcheck.CheckStaticFiles, func() (hillclimbEvidence, []byte, error) {
		t.Fatal("opened evidence despite planted launch ABI mismatch")
		return hillclimbEvidence{}, nil, nil
	})
	if result.Stage != 1 || result.GPUSeconds != 0 || result.DeadEnd != "candidate_static_rejected" ||
		!strings.Contains(result.Details, "exceeds EIATTR_MAX_THREADS") {
		t.Fatalf("planted launch mismatch result = %+v", result)
	}
}

func hillclimbFixture(t *testing.T, launch receipt.LaunchContract) hillclimbEvidence {
	t.Helper()
	correctness := &receipt.Correctness{
		Workload: "throughput", Reference: "reference", Input: receipt.InputSpec{Generator: "uniform", N: 1024, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	paired := &receipt.Timing{
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 20, Passed: 20},
		N: 1024, Rounds: 20, OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaselineMedianUs: 2, CandidateMedianUs: 1, MedianSpeedup: 2, CI95: [2]float64{1.8, 2.1}, Threshold: 1.1,
		DeviceName: "test GPU", DriverVersion: "test driver", Verdict: receipt.Pass,
	}
	r := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-01-01T00:00:00Z", Verdict: receipt.Pass, Scope: receipt.ScopeIsolatedKernel,
		Baseline:    receipt.KernelArtifact{SHA256: receipt.DigestBytes([]byte("A")), Kernel: "f", Launch: launch},
		Candidate:   receipt.KernelArtifact{SHA256: receipt.DigestBytes([]byte("B")), Kernel: "f", Launch: launch},
		Correctness: correctness, Timing: paired,
	}
	for _, check := range []struct{ name, digest string }{
		{receipt.CheckStaticContract, receipt.StaticContractGateDigest()},
		{receipt.CheckDeviceParity, receipt.DeviceParityGateDigest(*correctness)},
		{receipt.CheckPairedTiming, receipt.PairedTimingGateDigest(*paired)},
	} {
		r.Checks = append(r.Checks, receipt.Check{Name: check.name, DefinitionDigest: check.digest,
			Tool: "test", ToolSHA256: receipt.DigestBytes([]byte("test check")), Verdict: receipt.Pass})
	}
	receiptJSON, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	profile := func(digest string, kind limiter.Limiter, first, second float64, stalls uint64) hillclimbProfile {
		return hillclimbProfile{CubinSHA256: digest,
			Verdicts: []*limiter.Verdict{
				{Kernel: "f", Limiter: kind, Confidence: 0.9, Actions: []limiter.Action{{ID: "hide-latency", Relieves: limiter.Latency}},
					Scores: []limiter.Score{{Limiter: limiter.Latency, Score: first}, {Limiter: limiter.Barrier, Score: second}}},
				{Kernel: "f", Limiter: kind, Confidence: 0.9,
					Scores: []limiter.Score{{Limiter: limiter.Latency, Score: first - 0.01}, {Limiter: limiter.Barrier, Score: second - 0.01}}},
			},
			Stallmap: &stallmap.Map{Schema: stallmap.Schema, Kernel: "f", Arch: "sm_121a", Device: "test GPU",
				CubinSHA256: strings.TrimPrefix(digest, "sha256:"), TotalSamples: 100,
				PCs: []stallmap.PC{{Offset: 16, Opcode: "LDG.E", Samples: 100, Stalls: map[string]uint64{"long_scoreboard": stalls, "selected": 100 - stalls}}},
			},
		}
	}
	e := hillclimbEvidence{Schema: hillclimbEvidenceVersion, Cohort: "sm_121a", Receipt: receiptJSON,
		Base: profile(r.Baseline.SHA256, limiter.Latency, .80, .2, 70), Target: profile(r.Candidate.SHA256, limiter.Barrier, .30, .6, 15)}
	for i := range 6 {
		off := float64(i)
		e.AB = append(e.AB, timing.Block{A1: 200 + off, B1: 100 + off, B2: 101 + off, A2: 202 + off})
		e.AA = append(e.AA, timing.Block{A1: 200 + off, B1: 200 + off, B2: 201 + off, A2: 200 + off})
	}
	return e
}
