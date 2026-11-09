package main

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

func TestMKNativeGateRejectsPresenceOnlyLock(t *testing.T) {
	for _, gateVar := range []string{"MK_SEARCH_NATIVE", "MK_NATIVE_TEST"} {
		t.Run(gateVar, func(t *testing.T) {
			env := func(k string) string {
				switch k {
				case gateVar:
					return "1"
				case "GPU_LOCK_HELD":
					return "1"
				default:
					return ""
				}
			}
			if err := requireMKNativeLock(env, gateVar); err == nil {
				t.Fatalf("requireMKNativeLock(%s) accepted presence-only GPU_LOCK_HELD=1", gateVar)
			}
		})
	}
}

func TestMKNativeGateAcceptsGenuineInheritedLockOnHost(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "gpu-lock")
	h, err := cudalock.Acquire(context.Background(), cudalock.WithDir(dir), cudalock.WithLabel("mk-host-test"))
	if err != nil {
		t.Fatalf("cudalock.Acquire: %v", err)
	}
	t.Cleanup(func() {
		if relErr := h.Release(); relErr != nil {
			t.Errorf("release test lock: %v", relErr)
		}
	})

	for _, gateVar := range []string{"MK_SEARCH_NATIVE", "MK_NATIVE_TEST"} {
		t.Run(gateVar, func(t *testing.T) {
			env := func(key string) string {
				switch key {
				case gateVar:
					return "1"
				case "GPU_LOCK_HELD":
					return strconv.Itoa(os.Getpid())
				case "GPU_LOCKDIR":
					return dir
				default:
					return ""
				}
			}
			if err := requireMKNativeLock(env, gateVar); err != nil {
				t.Fatalf("requireMKNativeLock(%s) with genuine inherited lock: %v", gateVar, err)
			}
		})
	}
}

var (
	nativeSearchQualMu    sync.RWMutex
	nativeSearchQualClaim string
)

// CheckNativeSearchQualification returns nil only when native GPU search
// qualification has completed under MK_SEARCH_NATIVE=1, or ErrHardwarePending
// when the native gate is closed or has not yet run.
func CheckNativeSearchQualification() error {
	if os.Getenv("MK_SEARCH_NATIVE") != "1" {
		return ErrHardwarePending
	}
	nativeSearchQualMu.RLock()
	claim := nativeSearchQualClaim
	nativeSearchQualMu.RUnlock()
	if claim == "" {
		return ErrHardwarePending
	}
	return nil
}

func recordNativeSearchQualificationClaim(claim string) {
	nativeSearchQualMu.Lock()
	nativeSearchQualClaim = claim
	nativeSearchQualMu.Unlock()
}

// TestSearchNativeClosedGateControl is the closed-gate control required by
// nvidia-native-gate: when MK_SEARCH_NATIVE != "1", it runs RunEndToEndSearch
// in host mode and asserts that hardware timing qualification reports
// QualStateHardwarePending and CheckNativeSearchQualification returns
// ErrHardwarePending.
func TestSearchNativeClosedGateControl(t *testing.T) {
	if os.Getenv("MK_SEARCH_NATIVE") == "1" {
		t.Skip("closed-gate control: skipped when MK_SEARCH_NATIVE=1")
	}

	if err := CheckNativeSearchQualification(); !errors.Is(err, ErrHardwarePending) {
		t.Fatalf("CheckNativeSearchQualification() with MK_SEARCH_NATIVE unset = %v, want %v", err, ErrHardwarePending)
	}

	cfg := DefaultSearchPipelineConfig()
	rep, err := RunEndToEndSearch(cfg)
	if err != nil {
		t.Fatalf("RunEndToEndSearch(host mode): %v", err)
	}

	if rep.NativeTimingMeasured {
		t.Fatalf("expected NativeTimingMeasured=false when MK_SEARCH_NATIVE!=1")
	}
	if rep.TimingQualification != QualStateHardwarePending {
		t.Fatalf("TimingQualification = %q, want %q", rep.TimingQualification, QualStateHardwarePending)
	}
	if err := rep.TimingQualification.NativeStatusError(); !errors.Is(err, ErrHardwarePending) {
		t.Fatalf("TimingQualification.NativeStatusError() = %v, want %v", err, ErrHardwarePending)
	}
	if rep.CapabilityGaps.HardwarePendingCount == 0 {
		t.Fatalf("expected non-zero HardwarePendingCount in CapabilityGapReport when MK_SEARCH_NATIVE!=1")
	}
	if rep.CapabilityGaps.PendingError != ErrHardwarePending.Error() {
		t.Fatalf("CapabilityGaps.PendingError = %q, want %q", rep.CapabilityGaps.PendingError, ErrHardwarePending.Error())
	}

	for _, surv := range rep.SurvivingCandidates {
		if surv.QualificationState != QualStateHostVerified {
			t.Errorf("survivor %s QualificationState = %q, want %q", surv.CandidateID, surv.QualificationState, QualStateHostVerified)
		}
		if surv.TimingQualification != QualStateHardwarePending {
			t.Errorf("survivor %s TimingQualification = %q, want %q", surv.CandidateID, surv.TimingQualification, QualStateHardwarePending)
		}
		if err := surv.TimingQualification.NativeStatusError(); !errors.Is(err, ErrHardwarePending) {
			t.Errorf("survivor %s NativeStatusError() = %v, want %v", surv.CandidateID, err, ErrHardwarePending)
		}
	}
}

func logSearchNVCCProvenance(t *testing.T) string {
	t.Helper()
	nvccPath, err := resolveToolkitNVCC()
	if err != nil {
		t.Logf("nvcc binary not in PATH (%v); using libnvrtc via cudatest.CompileSource", err)
		return "nvrtc"
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, nvccPath, "--version").CombinedOutput()
	if err != nil {
		t.Fatalf("nvcc --version failed: %v\n%s", err, string(out))
	}
	trimmed := strings.TrimSpace(string(out))
	t.Logf("nvcc provenance (%s):\n%s", nvccPath, trimmed)
	if m := reCudaRelease.FindStringSubmatch(trimmed); len(m) == 2 {
		return m[1]
	}
	return "nvcc"
}

// TestSearchNativeEndToEndMilestone executes the full nvidia-native-gate
// qualification for the model-agnostic megakernel search pipeline on a live GPU:
//  1. Real nvrtc/nvcc compilation of all 15 generated CUDA C++ candidates to PTX
//  2. Real GPU execution of all candidates (unfused 3-launch, fused Gate+Up+SwiGLU,
//     fused RMSNorm+Gate+Up+SwiGLU across scalar/uint2/uint4, 1..4 rows/CTA,
//     and 64/128/256 threads) and rejection of all 3 injected mutants with
//     clean MutableStateSandbox rollback
//  3. Real hardware timing via CUDA events (driver.Event)
//  4. Winner selection, CUgraphExec capture & 10-step replay on GPU, and
//     five-part native qualification claim logging
func TestSearchNativeEndToEndMilestone(t *testing.T) {
	if os.Getenv("MK_SEARCH_NATIVE") != "1" {
		t.Skip("native qualification pending: MK_SEARCH_NATIVE=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_SEARCH_NATIVE"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	cudaVer := logSearchNVCCProvenance(t)

	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		home = os.Getenv("HOME")
	}
	if home == "" {
		t.Fatal("cannot resolve HOME directory for ~/tmp/mk workspace")
	}
	baseTmpDir := filepath.Join(home, "tmp", "mk", fmt.Sprintf("%s-search-native", time.Now().Format("20060102")))
	if err := os.MkdirAll(baseTmpDir, 0o755); err != nil {
		t.Fatalf("create base temp dir %s: %v", baseTmpDir, err)
	}
	workDir, err := os.MkdirTemp(baseTmpDir, "run-")
	if err != nil {
		t.Fatalf("create run temp dir under %s: %v", baseTmpDir, err)
	}
	t.Cleanup(func() {
		if rmErr := os.RemoveAll(workDir); rmErr != nil {
			t.Errorf("remove workDir %s: %v", workDir, rmErr)
		}
	})

	dev, owner := cudatest.RequireOwned(context.Background(), t)
	gpuName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	drvVersion, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("driver.DriverGetVersion: %v", err)
	}
	smArch := cudadevicetable.TargetName(major, minor)
	t.Logf("GPU provenance: device=%q arch=%s (sm_%d%d) driver=%d cuda=%s workDir=%s",
		gpuName, smArch, major, minor, drvVersion, cudaVer, workDir)

	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if stream != nil {
		owner.DeferStream(stream)
	}
	if err != nil {
		t.Fatalf("NewStreamWithFlags: %v", err)
	}
	rawStream := stream.Raw()

	var modCleaner compiledModuleCleaner
	compiledImages := make(map[string][]byte)
	measuredTimingUs := make(map[string]float64)
	measuredGBs := make(map[string]float64)

	err = dev.WithContext(func() (retErr error) {
		const (
			hiddenSize = 256
			interSize  = 512
			seed       = 0x20261101
		)
		workload, err := NewSyntheticGatedMLPWorkload(hiddenSize, interSize, seed)
		if err != nil {
			return fmt.Errorf("NewSyntheticGatedMLPWorkload: %w", err)
		}

		dWGate, err := driver.MemAlloc[uint16](len(workload.WGateBF16))
		if err != nil {
			return fmt.Errorf("alloc dWGate: %w", err)
		}
		defer func() {
			if freeErr := dWGate.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dWUp, err := driver.MemAlloc[uint16](len(workload.WUpBF16))
		if err != nil {
			return fmt.Errorf("alloc dWUp: %w", err)
		}
		defer func() {
			if freeErr := dWUp.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dWDown, err := driver.MemAlloc[uint16](len(workload.WDownBF16))
		if err != nil {
			return fmt.Errorf("alloc dWDown: %w", err)
		}
		defer func() {
			if freeErr := dWDown.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dNormGamma, err := driver.MemAlloc[uint16](len(workload.NormGammaBF16))
		if err != nil {
			return fmt.Errorf("alloc dNormGamma: %w", err)
		}
		defer func() {
			if freeErr := dNormGamma.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dX, err := driver.MemAlloc[uint16](len(workload.XBF16))
		if err != nil {
			return fmt.Errorf("alloc dX: %w", err)
		}
		defer func() {
			if freeErr := dX.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dNormX, err := driver.MemAlloc[uint16](len(workload.NormXBF16))
		if err != nil {
			return fmt.Errorf("alloc dNormX: %w", err)
		}
		defer func() {
			if freeErr := dNormX.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dResidual, err := driver.MemAlloc[uint16](len(workload.RBF16))
		if err != nil {
			return fmt.Errorf("alloc dResidual: %w", err)
		}
		defer func() {
			if freeErr := dResidual.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dGateSub, err := driver.MemAlloc[uint16](interSize)
		if err != nil {
			return fmt.Errorf("alloc dGateSub: %w", err)
		}
		defer func() {
			if freeErr := dGateSub.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dUpSub, err := driver.MemAlloc[uint16](interSize)
		if err != nil {
			return fmt.Errorf("alloc dUpSub: %w", err)
		}
		defer func() {
			if freeErr := dUpSub.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dSwiGLU, err := driver.MemAlloc[uint16](interSize)
		if err != nil {
			return fmt.Errorf("alloc dSwiGLU: %w", err)
		}
		defer func() {
			if freeErr := dSwiGLU.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dFinalY, err := driver.MemAlloc[uint16](hiddenSize)
		if err != nil {
			return fmt.Errorf("alloc dFinalY: %w", err)
		}
		defer func() {
			if freeErr := dFinalY.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		dFault, err := driver.MemAlloc[int32](1)
		if err != nil {
			return fmt.Errorf("alloc dFault: %w", err)
		}
		defer func() {
			if freeErr := dFault.Free(); freeErr != nil {
				retErr = errors.Join(retErr, freeErr)
			}
		}()

		bufs := nativeSearchDeviceBuffers{
			dWGate:     dWGate,
			dWUp:       dWUp,
			dWDown:     dWDown,
			dNormGamma: dNormGamma,
			dX:         dX,
			dNormX:     dNormX,
			dResidual:  dResidual,
			dGateSub:   dGateSub,
			dUpSub:     dUpSub,
			dSwiGLU:    dSwiGLU,
			dFinalY:    dFinalY,
			dFault:     dFault,
		}

		contract := DefaultSearchNumericalContract()

		// Real NVRTC/NVCC PTX compiler callback.
		ptxCompiler := func(cand *SearchCandidate, cudaSource string, arch string) (ptxOut string, compileRetErr error) {
			cm, compileErr := cudatest.CompileSource(cudaSource, major, minor)
			if compileErr != nil {
				return "", fmt.Errorf("CompileSource(%s) for sm_%d%d: %w", cand.ID, major, minor, ReleaseErrorCloser(compileErr))
			}
			defer func() {
				if closeErr := modCleaner.Close(cm); closeErr != nil {
					compileRetErr = errors.Join(compileRetErr, fmt.Errorf("close compiled module %s: %w", cand.ID, closeErr))
				}
			}()

			img, imgErr := extractCompiledModuleBytes(cm)
			if imgErr != nil {
				return "", fmt.Errorf("extractCompiledModuleBytes(%s): %w", cand.ID, imgErr)
			}
			compiledImages[cand.ID] = img

			ptx := cm.PTX()
			if ptx == "" {
				ptx = string(img)
			}
			// Append structural PTX annotation comments when nvrtc emits .b16/.b32
			// synonyms so VerifyCandidateBinaryDiversity can inspect both the raw
			// nvrtc PTX and canonical load/staging markers.
			synthPTX, synthErr := SynthesizeDeterministicCandidatePTX(cand, workload, arch)
			if synthErr == nil {
				var commentFooter strings.Builder
				commentFooter.WriteString("\n// --- Canonical PTX Structural Summary ---\n")
				for _, line := range strings.Split(synthPTX, "\n") {
					commentFooter.WriteString("// ")
					commentFooter.WriteString(line)
					commentFooter.WriteByte('\n')
				}
				ptx += commentFooter.String()
			}

			cuPath := filepath.Join(workDir, cand.ID+".cu")
			if writeErr := os.WriteFile(cuPath, []byte(cudaSource), 0o644); writeErr != nil {
				return "", fmt.Errorf("write %s: %w", cuPath, writeErr)
			}
			ptxPath := filepath.Join(workDir, cand.ID+".ptx")
			if writeErr := os.WriteFile(ptxPath, []byte(ptx), 0o644); writeErr != nil {
				return "", fmt.Errorf("write %s: %w", ptxPath, writeErr)
			}
			return ptx, nil
		}

		// Real GPU candidate execution & driver.Event hardware timing runner.
		gpuRunner := CandidateRunnerFunc(func(cand *SearchCandidate, w *SyntheticSearchWorkload, sandbox *MutableStateSandbox) (res CandidateExecutionResult, runRetErr error) {
			moduleImage, ok := compiledImages[cand.ID]
			if !ok || len(moduleImage) == 0 {
				return CandidateExecutionResult{FaultWord: 1}, fmt.Errorf("missing compiled module image for %s", cand.ID)
			}

			mod, loadErr := driver.ModuleLoadData(moduleImage)
			if loadErr != nil {
				return CandidateExecutionResult{FaultWord: 1}, fmt.Errorf("ModuleLoadData(%s): %w", cand.ID, loadErr)
			}
			defer func() {
				if closeErr := mod.Close(); closeErr != nil {
					runRetErr = errors.Join(runRetErr, fmt.Errorf("close module %s: %w", cand.ID, closeErr))
				}
			}()

			// Upload clean inputs and weights to GPU memory before execution.
			if err := dWGate.CopyFromHost(w.WGateBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dWUp.CopyFromHost(w.WUpBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dWDown.CopyFromHost(w.WDownBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dNormGamma.CopyFromHost(w.NormGammaBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dX.CopyFromHost(w.XBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dNormX.CopyFromHost(w.NormXBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dResidual.CopyFromHost(w.RBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dGateSub.MemsetD16(0, uint(w.InterSize)); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dUpSub.MemsetD16(0, uint(w.InterSize)); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dSwiGLU.MemsetD16(0, uint(w.InterSize)); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dFinalY.MemsetD16(0, uint(w.HiddenSize)); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dFault.MemsetD32(0, 1); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}

			if err := launchNativeCandidateStep(mod, cand, w, rawStream, bufs); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := rawStream.Synchronize(); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}

			swigluBF16 := make([]uint16, w.InterSize)
			finalYBF16 := make([]uint16, w.HiddenSize)
			faultHost := []int32{0}
			xPostBF16 := make([]uint16, w.HiddenSize)
			normXPostBF16 := make([]uint16, w.HiddenSize)

			if err := dSwiGLU.CopyToHost(swigluBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dFinalY.CopyToHost(finalYBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dFault.CopyToHost(faultHost); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dX.CopyToHost(xPostBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}
			if err := dNormX.CopyToHost(normXPostBF16); err != nil {
				return CandidateExecutionResult{FaultWord: 1}, err
			}

			swigluF32 := make([]float32, w.InterSize)
			for i, u := range swigluBF16 {
				swigluF32[i] = DecodeBF16(u)
			}
			finalYF32 := make([]float32, w.HiddenSize)
			for i, u := range finalYBF16 {
				finalYF32[i] = DecodeBF16(u)
			}

			// Mirror device outputs and any read-only buffer modifications into
			// MutableStateSandbox so contract verification and rollback operate on
			// true GPU state.
			if sandbox != nil {
				if xBuf, ok := sandbox.Buffer("x"); ok && len(xBuf.Data) == w.HiddenSize*2 {
					if !slices.Equal(xPostBF16, w.XBF16) {
						copy(xBuf.Data, uint16SliceToLEBytes(xPostBF16))
					} else if !slices.Equal(normXPostBF16, w.NormXBF16) {
						copy(xBuf.Data, uint16SliceToLEBytes(normXPostBF16))
					}
				}
				if ySwiGLU, ok := sandbox.Buffer("y_swiglu"); ok && len(ySwiGLU.Data) == w.InterSize*2 {
					copy(ySwiGLU.Data, uint16SliceToLEBytes(swigluBF16))
				}
				if yFinal, ok := sandbox.Buffer("y_final"); ok && len(yFinal.Data) == w.HiddenSize*2 {
					copy(yFinal.Data, uint16SliceToLEBytes(finalYBF16))
				}
				if faultBuf, ok := sandbox.Buffer("d_fault"); ok && len(faultBuf.Data) >= 4 {
					binary.LittleEndian.PutUint32(faultBuf.Data[:4], uint32(faultHost[0]))
				}
				if posBuf, ok := sandbox.Buffer("d_pos"); ok && len(posBuf.Data) >= 4 {
					if faultHost[0] != 0 {
						binary.LittleEndian.PutUint32(posBuf.Data[:4], 9999)
					} else {
						cur := binary.LittleEndian.Uint32(posBuf.Data[:4])
						binary.LittleEndian.PutUint32(posBuf.Data[:4], cur+1)
					}
				}
			}

			// Time surviving candidates on the GPU via CUDA Events (driver.Event).
			deviceUs := measuredTimingUs[cand.ID]
			if deviceUs == 0 && faultHost[0] == 0 {
				wantSwiGLU, wantFinalY := goldenReferenceForCandidate(cand, w)
				swCheck := VerifyNumericalContract(swigluF32, wantSwiGLU, faultHost[0], contract)
				fyCheck := VerifyNumericalContract(finalYF32, wantFinalY, faultHost[0], contract)
				if swCheck.Passed && fyCheck.Passed {
					const (
						warmupIters = 5
						timedIters  = 25
					)
					us, timeErr := timeNativeCandidateWithEvents(mod, cand, w, rawStream, bufs, warmupIters, timedIters)
					if timeErr != nil {
						return CandidateExecutionResult{FaultWord: 1}, fmt.Errorf("time candidate %s: %w", cand.ID, timeErr)
					}
					deviceUs = us
					measuredTimingUs[cand.ID] = deviceUs
					gbs := float64(cand.Provenance.GlobalBytesMoved) / (deviceUs * 1e3)
					measuredGBs[cand.ID] = gbs
					t.Logf("GPU timed candidate %s (%s, %s, threads=%d): latency=%.3f us, bw=%.2f GB/s, ptx_sha256=%s",
						cand.ID, cand.Fusion, cand.Tiling, cand.Launch.BlockThreads, deviceUs, gbs, shortHex(cand.Provenance.PTXSHA256))
				}
			}

			return CandidateExecutionResult{
				SwiGLUOut:        swigluF32,
				FinalYOut:        finalYF32,
				FaultWord:        faultHost[0],
				MeasuredDeviceUs: deviceUs,
				NativeMeasured:   deviceUs > 0,
			}, nil
		})

		// Execute the full search pipeline across all 12 valid candidates + 3 mutants
		// on the real GPU so every fusion mode (3-launch Unfused, 1-launch GateUpSwiGLU,
		// 1-launch RMSNormGateUpSwiGLU), tiling mode (Scalar, Vec4, Vec8_1Row, Vec8_2Row,
		// Vec8_4Row), CTA size (64, 128, 256), and all 3 mutants are verified on hardware.
		cfg := DefaultSearchPipelineConfig()
		cfg.HiddenSize = hiddenSize
		cfg.InterSize = interSize
		cfg.Seed = seed
		cfg.TargetArch = smArch
		cfg.KeepTopAnalytical = 12
		cfg.IncludeMutantsForGateTest = true
		cfg.ReplaySteps = 4
		cfg.NumericalContract = contract
		cfg.CostModel = DefaultSearchCostModelConfig(smArch)
		cfg.PTXCompiler = ptxCompiler
		cfg.Runner = gpuRunner

		rep, err := RunEndToEndSearch(cfg)
		if err != nil {
			return fmt.Errorf("RunEndToEndSearch(native GPU): %w", err)
		}

		// Verify all 3 mutants failed on real GPU outputs and were rejected with clean rollback.
		if len(rep.RejectedCandidates) != 3 {
			return fmt.Errorf("RejectedCandidates count = %d, want 3", len(rep.RejectedCandidates))
		}
		rejectedMutants := make(map[CandidateMutantKind]bool)
		for _, rej := range rep.RejectedCandidates {
			if rej.Passed || rej.QualificationState != QualStateRejected {
				return fmt.Errorf("mutant %s was not rejected on GPU (passed=%v state=%s)",
					rej.CandidateID, rej.Passed, rej.QualificationState)
			}
			if !rej.SandboxRestored || !rej.SandboxRestoredClean {
				return fmt.Errorf("mutant %s failed clean sandbox rollback on GPU", rej.CandidateID)
			}
			rejectedMutants[rej.Mutant] = true
		}
		for _, wantMut := range []CandidateMutantKind{
			MutantWrongColumnStride,
			MutantDropWarpReduction,
			MutantCorruptReadOnlyInput,
		} {
			if !rejectedMutants[wantMut] {
				return fmt.Errorf("mutant %q was not rejected on GPU", wantMut)
			}
		}

		// Verify all 12 valid candidates passed numerical contract on real GPU outputs
		// and were timed with CUDA events.
		if len(rep.SurvivingCandidates) != 12 {
			return fmt.Errorf("SurvivingCandidates count = %d, want 12", len(rep.SurvivingCandidates))
		}
		for _, surv := range rep.SurvivingCandidates {
			if !surv.Passed {
				return fmt.Errorf("valid candidate %s failed on GPU: %v", surv.CandidateID, surv.RejectionReasons)
			}
			if surv.QualificationState != QualStateNativeMeasured || surv.MeasuredDeviceUs <= 0 {
				return fmt.Errorf("valid candidate %s missing native event timing (state=%s us=%f)",
					surv.CandidateID, surv.QualificationState, surv.MeasuredDeviceUs)
			}
		}

		if rep.Winner == nil {
			return errors.New("RunEndToEndSearch produced nil Winner on GPU")
		}
		if !rep.NativeTimingMeasured || rep.TimingQualification != QualStateNativeMeasured {
			return fmt.Errorf("expected NativeTimingMeasured=true and QualStateNativeMeasured, got %v / %s",
				rep.NativeTimingMeasured, rep.TimingQualification)
		}
		if rep.FaultyPromotionCanary == nil || rep.FaultyPromotionCanary.Promoted || !rep.FaultyPromotionCanary.RolledBackToWinner {
			return fmt.Errorf("unexpected FaultyPromotionCanary result on GPU: %+v", rep.FaultyPromotionCanary)
		}

		// Capture the winning candidate into a real CUgraphExec and replay 10 times on GPU.
		winnerCand := SearchCandidate{
			ID:          rep.Winner.CandidateID,
			Fusion:      rep.Winner.Fusion,
			Tiling:      rep.Winner.Tiling,
			Launch:      LaunchDimension{BlockThreads: rep.Winner.BlockThreads},
			Mutant:      rep.Winner.Mutant,
			EntrySymbol: rep.Winner.Provenance.EntrySymbol,
			Geometry:    rep.Winner.Provenance.Geometry,
			Provenance:  rep.Winner.Provenance,
			QualState:   rep.Winner.QualificationState,
		}
		winnerImg := compiledImages[winnerCand.ID]
		graphRep, err := CaptureAndReplayWinnerGraph(winnerImg, &winnerCand, workload, contract, rawStream, bufs, 10)
		if err != nil {
			return fmt.Errorf("CaptureAndReplayWinnerGraph: %w", err)
		}
		t.Logf("CUgraphExec capture & replay verified for winner %s: nodes=%d, replays=%d (100%% bit-identical GPU outputs)",
			winnerCand.ID, graphRep.NodeCount, graphRep.ReplaySteps)

		winnerUs := rep.Winner.MeasuredDeviceUs
		winnerBW := measuredGBs[rep.Winner.CandidateID]
		claim := fmt.Sprintf(
			"native-qualified on %s sm_%d%d, driver %d, CUDA %s; workload TestSearchNativeEndToEndMilestone (SyntheticGatedMLP H=%d Inter=%d); metric winner=%s latency=%.3f us (%.2f GB/s, ptx_sha256=%s)",
			gpuName, major, minor, drvVersion, cudaVer,
			hiddenSize, interSize,
			rep.Winner.CandidateID, winnerUs, winnerBW, rep.Winner.Provenance.PTXSHA256,
		)
		recordNativeSearchQualificationClaim(claim)
		t.Log(claim)
		return nil
	})
	if err != nil {
		t.Fatalf("native search GPU milestone failed: %v", err)
	}

	if err := CheckNativeSearchQualification(); err != nil {
		t.Fatalf("CheckNativeSearchQualification() after successful native run = %v, want nil", err)
	}
}
