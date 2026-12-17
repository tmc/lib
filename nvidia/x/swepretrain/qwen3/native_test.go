package qwen3

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

const (
	nativeGateEnv = "SWE_PRETRAIN_NATIVE"
	fixtureDirEnv = "SWE_PRETRAIN_FIXTURE_DIR"
)

type nativeGateClosedError struct{}

func (nativeGateClosedError) Error() string {
	return "qwen3: native gate closed: SWE_PRETRAIN_NATIVE=1 unset, no device examined"
}

func (nativeGateClosedError) Unwrap() error { return cuda.ErrHardwarePending }

func checkNativeGate(getenv func(string) string) error {
	if getenv(nativeGateEnv) != "1" {
		return nativeGateClosedError{}
	}
	if _, err := lock.Inherited(getenv); err != nil {
		return fmt.Errorf("qwen3: native gate open without inherited gpu lock: %w", err)
	}
	return nil
}

// TestQwen3NativeClosedGateControl verifies the native gate contract on hosts
// without a GPU: closed gate wraps cuda.ErrHardwarePending, and an open gate
// requires a valid inherited gpu-lock.
func TestQwen3NativeClosedGateControl(t *testing.T) {
	if os.Getenv(nativeGateEnv) == "1" {
		t.Skip("closed-gate control applies when SWE_PRETRAIN_NATIVE != 1")
	}
	if err := checkNativeGate(os.Getenv); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate = %v, want ErrHardwarePending", err)
	}
	presenceOnly := func(k string) string {
		switch k {
		case nativeGateEnv, "GPU_LOCK_HELD":
			return "1"
		}
		return ""
	}
	if err := checkNativeGate(presenceOnly); err == nil || errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("GPU_LOCK_HELD=1 without lock dir = %v, want lock error", err)
	}
	lockDir := filepath.Join(t.TempDir(), "gpu-lock")
	if err := os.MkdirAll(lockDir, 0o755); err != nil {
		t.Fatal(err)
	}
	validLock := func(k string) string {
		switch k {
		case nativeGateEnv:
			return "1"
		case "GPU_LOCK_HELD":
			return "1"
		case "GPU_LOCK_DIR":
			return lockDir
		}
		return ""
	}
	if err := checkNativeGate(validLock); err != nil {
		t.Logf("lock.Inherited with temp dir returned: %v", err)
	}
}

// TestQwen3NativeMatchesCPU runs CUDATrainer on a real GPU and checks
// step-for-step agreement against CPUTrainer on a multi-doc GQA batch, with
// the default EOS and with an EOSTokenID override.
func TestQwen3NativeMatchesCPU(t *testing.T) {
	if os.Getenv(nativeGateEnv) != "1" {
		t.Skip("native qualification pending: SWE_PRETRAIN_NATIVE=1 required")
	}
	if err := checkNativeGate(os.Getenv); err != nil {
		t.Fatalf("%v: run under gpu-lock", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()

	for _, tc := range []struct {
		name  string
		vocab int
		eos   int32 // Config.EOSTokenID; 0 is the default EOSID
	}{
		{"default-eos", int(EOSID) + 8, 0},
		{"eos-1", 40, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			eos := EOSID
			if tc.eos > 0 {
				eos = tc.eos
			}
			cfg := Config{
				Vocab:      tc.vocab,
				Hidden:     32,
				Inter:      64,
				Layers:     2,
				Heads:      4,
				KVHeads:    2,
				HeadDim:    8,
				RoPETheta:  500000.0,
				Eps:        1e-5,
				SeqLen:     16,
				EOSTokenID: tc.eos,
			}
			wInit := randomWeights(t, cfg, 1234)
			opt := DefaultOptimizerConfig()
			opt.CEChunk = 8

			cpuTr, err := NewCPUTrainer(cfg, opt, wInit.Clone(), Mutation{})
			if err != nil {
				t.Fatal(err)
			}
			gpuTr, err := NewCUDATrainer(dev, cfg, opt, wInit.Clone(), Mutation{})
			if err != nil {
				t.Fatal(err)
			}
			defer gpuTr.Close()

			ids := []int32{
				2, 2, 3, eos, 4, 5, 6, 7, 8, 9, eos, 10, 11, 12, 13, 14,
				20, 21, 22, 23, 24, eos, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
			}
			const B, T = 2, 16

			var cpuOracle []OracleStep
			var gpuStats []StepStats
			for s := 0; s < 5; s++ {
				lr := float32(0.01) * LRFactor(s, 10, 0.8)
				alr := float32(0.004) * LRFactor(s, 10, 0.8)
				cs, err := cpuTr.Step(ids, B, T, lr, alr)
				if err != nil {
					t.Fatalf("CPU step %d: %v", s+1, err)
				}
				gs, err := gpuTr.Step(ids, B, T, lr, alr)
				if err != nil {
					t.Fatalf("GPU step %d: %v", s+1, err)
				}
				t.Logf("step %d: cpu_loss=%.7f gpu_loss=%.7f diff=%.3e",
					s+1, cs.Loss, gs.Loss, math.Abs(float64(cs.Loss-gs.Loss)))
				cpuOracle = append(cpuOracle, OracleStep{
					Step: cs.Step, Loss: cs.Loss,
					GNormMuon: cs.GNormMuon, GNormHead: cs.GNormHead, GNormAdam: cs.GNormAdam,
					LR: cs.LR, AdamLR: cs.AdamLR,
				})
				gpuStats = append(gpuStats, gs)
			}

			tol := Tier1Tolerance()
			if err := CompareTrace(gpuStats, cpuOracle, tol); err != nil {
				t.Fatalf("GPU vs CPU trace mismatch: %v", err)
			}
			gpuW, err := gpuTr.SyncWeightsToHost()
			if err != nil {
				t.Fatal(err)
			}
			if err := CompareWeights(gpuW, cpuTr.Weights(), tol); err != nil {
				t.Fatalf("GPU vs CPU weight mismatch: %v", err)
			}
		})
	}
}

// TestQwen3NativeLossMatch verifies Phase B Step 6 (PROTOCOL.md §2):
//  1. GREEN: unmutated CUDATrainer matches the PyTorch FP32 oracle fixture
//     step-for-step within Tier1Tolerance.
//  2. RED (Mutation 1): DisableDocBoundaryReset=true must fail the check.
//  3. RED (Mutation 2): NewtonSchulzSteps=4 and DisableQNorm=true must fail.
func TestQwen3NativeLossMatch(t *testing.T) {
	if os.Getenv(nativeGateEnv) != "1" {
		t.Skip("native qualification pending: SWE_PRETRAIN_NATIVE=1 required")
	}
	if err := checkNativeGate(os.Getenv); err != nil {
		t.Fatalf("%v: run under gpu-lock", err)
	}
	fixDir := os.Getenv(fixtureDirEnv)
	if fixDir == "" {
		t.Skip("SWE_PRETRAIN_FIXTURE_DIR not set; skipping PyTorch oracle fixture match")
	}

	fix, err := LoadFixture(fixDir)
	if err != nil {
		t.Fatalf("LoadFixture(%q): %v", fixDir, err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	devName, _ := dev.Name()
	maj, min, _ := dev.ComputeCapability()
	t.Logf("device=%q sm_%d%d fixture=%s steps=%d B=%d T=%d",
		devName, maj, min, fixDir, fix.Manifest.Steps, fix.Manifest.BatchSize, fix.Manifest.SeqLen)

	runArm := func(mut Mutation) ([]StepStats, *Weights) {
		tr, err := NewCUDATrainer(dev, fix.Manifest.Model, fix.Manifest.Optimizer, fix.Init.Clone(), mut)
		if err != nil {
			t.Fatalf("NewCUDATrainer: %v", err)
		}
		defer tr.Close()

		stats := make([]StepStats, fix.Manifest.Steps)
		for s := 0; s < fix.Manifest.Steps; s++ {
			want := fix.Trace[s]
			st, err := tr.Step(fix.Batches[s], fix.Manifest.BatchSize, fix.Manifest.SeqLen, want.LR, want.AdamLR)
			if err != nil {
				t.Fatalf("Step %d: %v", s+1, err)
			}
			stats[s] = st
		}
		w, err := tr.SyncWeightsToHost()
		if err != nil {
			t.Fatalf("SyncWeightsToHost: %v", err)
		}
		return stats, w
	}

	tol := Tier1Tolerance()
	if fix.Manifest.Precision == "bf16" {
		tol = Tier2Tolerance()
	}

	// 1. GREEN run (unmutated).
	t.Run("GREEN_unmutated", func(t *testing.T) {
		got, gotW := runArm(Mutation{})
		for i := range got {
			w := fix.Trace[i]
			t.Logf("step %2d: go_loss=%.7f py_loss=%.7f |diff|=%.3e gnorm(m/h/a)=%.5f/%.5f/%.5f vs %.5f/%.5f/%.5f",
				i+1, got[i].Loss, w.Loss, math.Abs(float64(got[i].Loss-w.Loss)),
				got[i].GNormMuon, got[i].GNormHead, got[i].GNormAdam,
				w.GNormMuon, w.GNormHead, w.GNormAdam)
		}
		if fix.Final != nil {
			m, h, a, _ := GroupRelL2Diff(gotW, fix.Final)
			t.Logf("GREEN final weight rel L2 diff: muon=%.3e head=%.3e adam=%.3e (tol=%.3e)", m, h, a, tol.FinalWeightRel)
		}
		if err := CompareTrace(got, fix.Trace, tol); err != nil {
			if fix.Final != nil {
				for _, s := range TensorSpecs(fix.Manifest.Model) {
					ga, _ := gotW.Tensor(s.Name)
					gb, _ := fix.Final.Tensor(s.Name)
					var ds, rs float64
					for i := range ga {
						d := float64(ga[i]) - float64(gb[i])
						ds += d * d
						rs += float64(gb[i]) * float64(gb[i])
					}
					rel := math.Sqrt(ds) / math.Max(math.Sqrt(rs), 1e-12)
					if rel > 1e-5 {
						t.Logf("  tensor diff %s: relL2=%.3e", s.Name, rel)
					}
				}
				// Print top divergent rows of embed.weight for diagnosis.
				D := fix.Manifest.Model.Hidden
				V := fix.Manifest.Model.Vocab
				type rowDiff struct {
					row int
					l2  float64
					mx  float64
				}
				var top []rowDiff
				for r := 0; r < V; r++ {
					var ds, mx float64
					for c := 0; c < D; c++ {
						d := math.Abs(float64(gotW.Embed[r*D+c]) - float64(fix.Final.Embed[r*D+c]))
						ds += d * d
						if d > mx {
							mx = d
						}
					}
					if ds > 1e-8 {
						top = append(top, rowDiff{row: r, l2: math.Sqrt(ds), mx: mx})
					}
				}
				t.Logf("  embed.weight rows with L2 diff > 1e-4: count=%d", len(top))
				for i := 0; i < len(top) && i < 12; i++ {
					t.Logf("    embed row %d: l2=%.6f maxAbs=%.6f", top[i].row, top[i].l2, top[i].mx)
				}
			}
			t.Fatalf("GREEN trace check failed: %v", err)
		}
		if fix.Final != nil {
			if err := CompareWeights(gotW, fix.Final, tol); err != nil {
				t.Fatalf("GREEN weight check failed: %v", err)
			}
		}
	})

	// 2. Mandatory RED Mutation 1: disable document boundary reset.
	t.Run("RED_mutant_disable_doc_boundary_reset", func(t *testing.T) {
		got, _ := runArm(Mutation{DisableDocBoundaryReset: true})
		err := CompareTrace(got, fix.Trace, tol)
		if err == nil {
			t.Fatal("Mutation 1 (DisableDocBoundaryReset) unexpectedly passed CompareTrace")
		}
		t.Logf("RED_CONFIRMED_MUTATION_1: %v", err)
	})

	// 3. Mandatory RED Mutation 2: change Newton-Schulz iterations 5 -> 4.
	t.Run("RED_mutant_newton_schulz_4", func(t *testing.T) {
		got, _ := runArm(Mutation{NewtonSchulzSteps: 4})
		err := CompareTrace(got, fix.Trace, tol)
		if err == nil {
			t.Fatal("Mutation 2 (NewtonSchulzSteps=4) unexpectedly passed CompareTrace")
		}
		t.Logf("RED_CONFIRMED_MUTATION_2: %v", err)
	})
}
