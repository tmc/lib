package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

func logNVCCVersion(t *testing.T) {
	t.Helper()
	nvccPath, err := resolveToolkitNVCC()
	if err != nil {
		t.Logf("nvcc binary not in PATH (%v); using libnvrtc via cudatest.CompileSource", err)
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, nvccPath, "--version").CombinedOutput()
	if err != nil {
		t.Fatalf("nvcc --version failed: %v\n%s", err, string(out))
	}
	t.Logf("nvcc provenance (%s):\n%s", nvccPath, strings.TrimSpace(string(out)))
}

func TestNativeGPUKernelsAndGraphCapture(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}

	logNVCCVersion(t)

	dev, owner := cudatest.RequireOwned(context.Background(), t)
	name, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	t.Logf("GPU device: %s (compute capability sm_%d%d)", name, major, minor)

	var modCleaner compiledModuleCleaner
	kernelsCM, err := cudatest.CompileSource(KernelsCUSource(), major, minor)
	if err != nil {
		t.Fatalf("CompileSource(kernels.cu) for sm_%d%d failed: %v", major, minor, ReleaseErrorCloser(err))
	}
	t.Cleanup(func() {
		if closeErr := modCleaner.Close(kernelsCM); closeErr != nil {
			t.Errorf("close kernelsCM: %v", closeErr)
		}
	})

	verifyCM, err := cudatest.CompileSource(VerifyKernelsCUSource(), major, minor)
	if err != nil {
		t.Fatalf("CompileSource(verify_kernels.cu) for sm_%d%d failed: %v", major, minor, ReleaseErrorCloser(err))
	}
	t.Cleanup(func() {
		if closeErr := modCleaner.Close(verifyCM); closeErr != nil {
			t.Errorf("close verifyCM: %v", closeErr)
		}
	})

	kernelsImage, err := extractCompiledModuleBytes(kernelsCM)
	if err != nil {
		t.Fatalf("extractCompiledModuleBytes(kernels.cu): %v", err)
	}
	verifyImage, err := extractCompiledModuleBytes(verifyCM)
	if err != nil {
		t.Fatalf("extractCompiledModuleBytes(verify_kernels.cu): %v", err)
	}

	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if stream != nil {
		owner.DeferStream(stream)
	}
	if err != nil {
		t.Fatalf("NewStreamWithFlags: %v", err)
	}
	rawStream := stream.Raw()

	err = dev.WithContext(func() (retErr error) {
		modKernels, loadKernelsErr := driver.ModuleLoadData(kernelsImage)
		if loadKernelsErr != nil {
			return fmt.Errorf("ModuleLoadData(kernels.cu): %w", loadKernelsErr)
		}
		defer func() {
			if closeErr := modKernels.Close(); closeErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("close kernels module: %w", closeErr))
			}
		}()

		modVerify, loadVerifyErr := driver.ModuleLoadData(verifyImage)
		if loadVerifyErr != nil {
			return fmt.Errorf("ModuleLoadData(verify_kernels.cu): %w", loadVerifyErr)
		}
		defer func() {
			if closeErr := modVerify.Close(); closeErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("close verify module: %w", closeErr))
			}
		}()

		kernelFns := make(map[string]driver.Function)
		for _, kName := range KernelNames() {
			fn, fnErr := modKernels.Function(kName)
			if fnErr != nil {
				return fmt.Errorf("resolve kernel %q: %w", kName, fnErr)
			}
			kernelFns[kName] = fn
		}
		for _, kName := range VerifyKernelNames() {
			fn, fnErr := modVerify.Function(kName)
			if fnErr != nil {
				return fmt.Errorf("resolve verify kernel %q: %w", kName, fnErr)
			}
			kernelFns[kName] = fn
		}

		// 1. Execute mk_gemv_bf16_vec8 via CUgraphExec stream capture + multi-step replay
		// and verify bit-exact match against SimulateVec8GEMV.
		if err := verifyNativeGemvAndGraphReplay(t, kernelFns["mk_gemv_bf16_vec8"], rawStream); err != nil {
			return err
		}

		// 2. Execute mk_fused_gate_up_swiglu_bf16 and verify bit-exact match against SimulateFusedGateUpSwiGLU.
		if err := verifyNativeFusedGateUpSwiGLU(t, kernelFns["mk_fused_gate_up_swiglu_bf16"], rawStream); err != nil {
			return err
		}

		// 3. Execute mk_flash_decode_tiled and verify bit-exact match against SlidingRingKV.AttendTiledOnlineSoftmax.
		if err := verifyNativeFlashDecodeTiled(t, kernelFns["mk_flash_decode_tiled"], rawStream); err != nil {
			return err
		}

		// 4. Execute mk_spec_verify_accept and verify bit-exact match against WholeStepSpecController.ExecuteStep.
		if err := verifyNativeSpecVerifyAccept(t, kernelFns["mk_spec_verify_accept"], rawStream); err != nil {
			return err
		}

		return nil
	})
	if err != nil {
		t.Fatalf("native GPU execution failed: %v", err)
	}
}

func verifyNativeGemvAndGraphReplay(t *testing.T, fn driver.Function, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		nRows = 16
		kCols = 64
	)

	wHost := make([]uint16, nRows*kCols)
	xHost1 := make([]uint16, kCols)
	xHost2 := make([]uint16, kCols)
	for i := range wHost {
		wHost[i] = EncodeBF16(float32((i%13)-6) * 0.125)
	}
	for i := range xHost1 {
		xHost1[i] = EncodeBF16(float32((i%9)-4) * 0.25)
		xHost2[i] = EncodeBF16(float32(((i+3)%11)-5) * 0.25)
	}

	stepState, err := NewDeviceStepState(4)
	if err != nil {
		return err
	}
	if err := stepState.InitDeviceBuffers(driverDeviceBackend{}); err != nil {
		return err
	}
	graphCtrl, err := NewGraphCaptureController(stepState, uintptr(stream), true)
	if err != nil {
		relErr := stepState.Release()
		return errors.Join(err, relErr)
	}
	defer func() {
		if relErr := graphCtrl.Release(); relErr != nil {
			retErr = errors.Join(retErr, relErr)
		}
	}()

	dW, err := driver.MemAlloc[uint16](len(wHost))
	if err != nil {
		return fmt.Errorf("alloc dW: %w", err)
	}
	defer func() {
		if freeErr := dW.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dX, err := driver.MemAlloc[uint16](len(xHost1))
	if err != nil {
		return fmt.Errorf("alloc dX: %w", err)
	}
	defer func() {
		if freeErr := dX.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dY, err := driver.MemAlloc[uint16](nRows)
	if err != nil {
		return fmt.Errorf("alloc dY: %w", err)
	}
	defer func() {
		if freeErr := dY.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	if err := dW.CopyFromHost(wHost); err != nil {
		return fmt.Errorf("copy dW: %w", err)
	}
	if err := dX.CopyFromHost(xHost1); err != nil {
		return fmt.Errorf("copy dX step 1: %w", err)
	}

	// Capture CUgraphExec once over mk_gemv_bf16_vec8 and replay for step 1.
	err = graphCtrl.ExecuteStep(
		0,
		[]int32{10},
		[]string{"mk_gemv_bf16_vec8"},
		func(captureStream uintptr) error {
			return LaunchGemvBF16Vec8(fn, driver.Stream(captureStream), dW, dX, dY, nRows, kCols, driver.DevicePtr(stepState.DFault))
		},
		nil,
	)
	if err != nil {
		return fmt.Errorf("capture + replay step 1: %w", err)
	}

	yGot1 := make([]uint16, nRows)
	if err := dY.CopyToHost(yGot1); err != nil {
		return fmt.Errorf("read dY step 1: %w", err)
	}
	yWant1, err := SimulateVec8GEMV(wHost, xHost1, nRows, kCols)
	if err != nil {
		return err
	}
	for i := 0; i < nRows; i++ {
		if yGot1[i] != yWant1[i] {
			return fmt.Errorf("mk_gemv_bf16_vec8 step 1 row %d: got 0x%04x (%g) != want 0x%04x (%g)",
				i, yGot1[i], DecodeBF16(yGot1[i]), yWant1[i], DecodeBF16(yWant1[i]))
		}
	}

	// Replay the same instantiated CUgraphExec for step 2 with updated dX and step inputs (0 recaptures).
	if err := dX.CopyFromHostAsync(xHost2, stream); err != nil {
		return fmt.Errorf("copy dX step 2: %w", err)
	}
	if err := graphCtrl.ReplayStepGraph(1, []int32{11}, nil); err != nil {
		return fmt.Errorf("replay step 2: %w", err)
	}
	if graphCtrl.CaptureCount != 1 || graphCtrl.ReplayCount != 2 {
		return fmt.Errorf("unexpected graph counts: captures=%d replays=%d", graphCtrl.CaptureCount, graphCtrl.ReplayCount)
	}

	yGot2 := make([]uint16, nRows)
	if err := dY.CopyToHost(yGot2); err != nil {
		return fmt.Errorf("read dY step 2: %w", err)
	}
	yWant2, err := SimulateVec8GEMV(wHost, xHost2, nRows, kCols)
	if err != nil {
		return err
	}
	for i := 0; i < nRows; i++ {
		if yGot2[i] != yWant2[i] {
			return fmt.Errorf("mk_gemv_bf16_vec8 step 2 row %d: got 0x%04x (%g) != want 0x%04x (%g)",
				i, yGot2[i], DecodeBF16(yGot2[i]), yWant2[i], DecodeBF16(yWant2[i]))
		}
	}
	t.Logf("mk_gemv_bf16_vec8 bit-exact match verified across CUgraphExec capture=%d replays=%d (nodes=%d)",
		graphCtrl.CaptureCount, graphCtrl.ReplayCount, graphCtrl.DeviceNodeCount)
	return nil
}

func verifyNativeFusedGateUpSwiGLU(t *testing.T, fn driver.Function, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		interDim = 16
		kCols    = 64
	)
	wGate := make([]uint16, interDim*kCols)
	wUp := make([]uint16, interDim*kCols)
	xHost := make([]uint16, kCols)
	for i := range wGate {
		wGate[i] = EncodeBF16(float32((i%7)-3) * 0.0625)
		wUp[i] = EncodeBF16(float32(((i+2)%9)-4) * 0.125)
	}
	for i := range xHost {
		xHost[i] = EncodeBF16(float32((i%5)-2) * 0.25)
	}

	dWGate, err := driver.MemAlloc[uint16](len(wGate))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dWGate.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dWUp, err := driver.MemAlloc[uint16](len(wUp))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dWUp.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dX, err := driver.MemAlloc[uint16](len(xHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dX.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dY, err := driver.MemAlloc[uint16](interDim)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dY.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dFault, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dFault.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	if err := dFault.MemsetD32(0, 1); err != nil {
		return err
	}

	if err := dWGate.CopyFromHost(wGate); err != nil {
		return err
	}
	if err := dWUp.CopyFromHost(wUp); err != nil {
		return err
	}
	if err := dX.CopyFromHost(xHost); err != nil {
		return err
	}

	if err := LaunchFusedGateUpSwiGLUBF16(fn, stream, dWGate, dWUp, dX, dY, interDim, kCols, dFault); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	yGot := make([]uint16, interDim)
	if err := dY.CopyToHost(yGot); err != nil {
		return err
	}
	yWant, err := SimulateFusedGateUpSwiGLU(wGate, wUp, xHost, interDim, kCols)
	if err != nil {
		return err
	}
	for i := 0; i < interDim; i++ {
		if yGot[i] != yWant[i] {
			return fmt.Errorf("mk_fused_gate_up_swiglu_bf16 row %d: got 0x%04x (%g) != want 0x%04x (%g)",
				i, yGot[i], DecodeBF16(yGot[i]), yWant[i], DecodeBF16(yWant[i]))
		}
	}
	t.Logf("mk_fused_gate_up_swiglu_bf16 bit-exact match verified (%d elements)", interDim)
	return nil
}

func verifyNativeFlashDecodeTiled(t *testing.T, fn driver.Function, stream driver.Stream) (retErr error) {
	t.Helper()
	const (
		windowSize = 128
		seqLen     = 96 // spans 2 tiles of VerifyFlashTileKV=64
		numQHeads  = 4
		numKVHeads = 2
		headDim    = 16
	)

	kv, err := NewSlidingRingKV(windowSize, numKVHeads, headDim)
	if err != nil {
		return err
	}
	kvDim := numKVHeads * headDim
	for pos := 0; pos < seqLen; pos++ {
		kTok := make([]float32, kvDim)
		vTok := make([]float32, kvDim)
		for i := 0; i < kvDim; i++ {
			kTok[i] = 0.0
			vTok[i] = float32((i%4)+1) * 0.5
		}
		if err := kv.WriteToken(pos, kTok, vTok); err != nil {
			return err
		}
	}

	qHost := make([]float32, numQHeads*headDim)
	for i := range qHost {
		qHost[i] = float32((i%5)-2) * 0.25
	}

	smScale := float32(1.0 / math.Sqrt(float64(headDim)))
	wantOut, err := kv.AttendTiledOnlineSoftmax(qHost, seqLen-1, smScale)
	if err != nil {
		return err
	}

	dQ, err := driver.MemAlloc[float32](len(qHost))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dQ.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dK, err := driver.MemAlloc[float32](len(kv.K))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dK.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dV, err := driver.MemAlloc[float32](len(kv.V))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dV.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dOut, err := driver.MemAlloc[float32](len(wantOut))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dOut.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dFault, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dFault.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	if err := dFault.MemsetD32(0, 1); err != nil {
		return err
	}

	if err := dQ.CopyFromHost(qHost); err != nil {
		return err
	}
	if err := dK.CopyFromHost(kv.K); err != nil {
		return err
	}
	if err := dV.CopyFromHost(kv.V); err != nil {
		return err
	}

	if err := LaunchFlashDecodeTiled(fn, stream, dQ, dK, dV, dOut, 1, seqLen, windowSize, windowSize, numQHeads, numKVHeads, headDim, smScale, dFault); err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	gotOut := make([]float32, len(wantOut))
	if err := dOut.CopyToHost(gotOut); err != nil {
		return err
	}
	for i := range wantOut {
		if math.Float32bits(gotOut[i]) != math.Float32bits(wantOut[i]) {
			return fmt.Errorf("mk_flash_decode_tiled idx %d: got 0x%08x (%g) != want 0x%08x (%g)",
				i, math.Float32bits(gotOut[i]), gotOut[i], math.Float32bits(wantOut[i]), wantOut[i])
		}
	}
	t.Logf("mk_flash_decode_tiled bit-exact match verified (%d elements across 2 KV tiles)", len(wantOut))
	return nil
}

func verifyNativeSpecVerifyAccept(t *testing.T, fn driver.Function, stream driver.Stream) (retErr error) {
	t.Helper()
	topo, err := PresetTopology("small")
	if err != nil {
		return err
	}
	const draftK = 4
	ctrl, err := NewWholeStepSpecControllerFromTopology(topo, draftK, 256, 512)
	if err != nil {
		return err
	}

	vocabSize := topo.VocabSize
	draftTokens := []int32{12, 34, 56, 78}
	// Accept first 2 draft tokens, reject at k=2 (target picks 99).
	targetChoices := []int32{12, 34, 99, 78, 41}
	targetLogits := make([]float32, (draftK+1)*vocabSize)
	for row := 0; row <= draftK; row++ {
		for v := 0; v < vocabSize; v++ {
			targetLogits[row*vocabSize+v] = -5.0 + float32(v)*0.0001
		}
		targetLogits[row*vocabSize+int(targetChoices[row])] = 25.0
	}

	const initialPos int32 = 17
	ctrl.CommittedPos = int(initialPos)
	wantRes, err := ctrl.ExecuteStep(draftTokens, targetLogits, make([]int32, ctrl.NumLayers))
	if err != nil {
		return err
	}

	dTargetLogits, err := driver.MemAlloc[float32](len(targetLogits))
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dTargetLogits.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dDraftTokens, err := driver.MemAlloc[int32](draftK)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dDraftTokens.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dVerifyArgmax, err := driver.MemAlloc[int32](draftK + 1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dVerifyArgmax.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dCommitted, err := driver.MemAlloc[int32](draftK + 1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dCommitted.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dAccepted, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dAccepted.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dBonus, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dBonus.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dTapRow, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dTapRow.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dPosIO, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dPosIO.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()

	dFault, err := driver.MemAlloc[int32](1)
	if err != nil {
		return err
	}
	defer func() {
		if freeErr := dFault.Free(); freeErr != nil {
			retErr = errors.Join(retErr, freeErr)
		}
	}()
	if err := dFault.MemsetD32(0, 1); err != nil {
		return err
	}

	if err := dTargetLogits.CopyFromHost(targetLogits); err != nil {
		return err
	}
	if err := dDraftTokens.CopyFromHost(draftTokens); err != nil {
		return err
	}
	if err := dPosIO.CopyFromHost([]int32{initialPos}); err != nil {
		return err
	}

	err = LaunchSpecVerifyAccept(
		fn,
		stream,
		dTargetLogits,
		dDraftTokens,
		dVerifyArgmax,
		dCommitted,
		dAccepted,
		dBonus,
		dTapRow,
		dPosIO,
		draftK,
		int32(vocabSize),
		dFault,
	)
	if err != nil {
		return err
	}
	if err := stream.Synchronize(); err != nil {
		return err
	}

	gotArgmax := make([]int32, draftK+1)
	gotCommitted := make([]int32, draftK+1)
	gotAccepted := []int32{0}
	gotBonus := []int32{0}
	gotTapRow := []int32{0}
	gotPos := []int32{0}

	if err := dVerifyArgmax.CopyToHost(gotArgmax); err != nil {
		return err
	}
	if err := dCommitted.CopyToHost(gotCommitted); err != nil {
		return err
	}
	if err := dAccepted.CopyToHost(gotAccepted); err != nil {
		return err
	}
	if err := dBonus.CopyToHost(gotBonus); err != nil {
		return err
	}
	if err := dTapRow.CopyToHost(gotTapRow); err != nil {
		return err
	}
	if err := dPosIO.CopyToHost(gotPos); err != nil {
		return err
	}

	if int(gotAccepted[0]) != wantRes.AcceptedCount {
		return fmt.Errorf("mk_spec_verify_accept accepted_count=%d, want %d", gotAccepted[0], wantRes.AcceptedCount)
	}
	if gotBonus[0] != wantRes.BonusToken {
		return fmt.Errorf("mk_spec_verify_accept bonus_token=%d, want %d", gotBonus[0], wantRes.BonusToken)
	}
	if int(gotTapRow[0]) != wantRes.SelectedTapRow {
		return fmt.Errorf("mk_spec_verify_accept selected_tap_row=%d, want %d", gotTapRow[0], wantRes.SelectedTapRow)
	}
	if int(gotPos[0]) != wantRes.CommittedPosAfter {
		return fmt.Errorf("mk_spec_verify_accept committed_pos=%d, want %d", gotPos[0], wantRes.CommittedPosAfter)
	}
	gotCommittedActive := gotCommitted[:int(gotAccepted[0])+1]
	if !reflect.DeepEqual(gotCommittedActive, wantRes.CommittedTokens) {
		return fmt.Errorf("mk_spec_verify_accept committed_tokens=%v, want %v", gotCommittedActive, wantRes.CommittedTokens)
	}
	t.Logf("mk_spec_verify_accept bit-exact match verified: accepted=%d bonus=%d committed=%v pos=%d",
		gotAccepted[0], gotBonus[0], gotCommittedActive, gotPos[0])
	return nil
}

func TestLayerExecutorAndRunCLI(t *testing.T) {
	// Test both the built-in "small" preset (ScoreSigmoid + MoE + hybrid sliding/full attention)
	// and a synthetic ScoreSoftmax + GELU hybrid topology so both router score kinds and
	// activation kinds are verified end-to-end.
	smallTopo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	// Keep VocabSize compact for fast unit test execution while preserving all structural ratios.
	smallTopo.VocabSize = 128

	softmaxTopo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	softmaxTopo.VocabSize = 128
	softmaxTopo.Activation = ActGELU
	softmaxTopo.MoE.Score = ScoreSoftmax

	cases := []struct {
		name string
		topo *Topology
	}{
		{name: "SmallHybridSigmoidSiLU", topo: smallTopo},
		{name: "SmallHybridSoftmaxGELU", topo: softmaxTopo},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// 1. Greedy executor (specK = 0)
			greedyExec, err := NewLayerExecutor(tc.topo, 0)
			if err != nil {
				t.Fatalf("NewLayerExecutor(greedy): %v", err)
			}
			defer func() {
				if relErr := greedyExec.Release(); relErr != nil {
					t.Errorf("greedyExec.Release: %v", relErr)
				}
			}()

			prompt := []int32{1, 2, 3, 4}
			const maxTokens = 8

			greedyReport, err := greedyExec.Generate(prompt, maxTokens)
			if err != nil {
				t.Fatalf("greedy Generate: %v", err)
			}
			if len(greedyReport.GeneratedTokens) != maxTokens {
				t.Fatalf("greedy generated %d tokens, want %d", len(greedyReport.GeneratedTokens), maxTokens)
			}
			if greedyReport.GraphCaptureState != GraphCaptured {
				t.Fatalf("greedy graph state = %q, want %q", greedyReport.GraphCaptureState, GraphCaptured)
			}
			if greedyReport.GraphCaptures != 1 || greedyReport.GraphReplays != maxTokens {
				t.Fatalf("greedy captures=%d replays=%d, want 1 and %d", greedyReport.GraphCaptures, greedyReport.GraphReplays, maxTokens)
			}
			if greedyReport.GraphLaunchesStep != 1 {
				t.Fatalf("greedy launches/step = %d, want 1", greedyReport.GraphLaunchesStep)
			}

			// 2. Speculative executor (specK = 4) must produce the exact same token sequence!
			specExec, err := NewLayerExecutor(tc.topo, 4)
			if err != nil {
				t.Fatalf("NewLayerExecutor(specK=4): %v", err)
			}
			defer func() {
				if relErr := specExec.Release(); relErr != nil {
					t.Errorf("specExec.Release: %v", relErr)
				}
			}()

			specReport, err := specExec.Generate(prompt, maxTokens)
			if err != nil {
				t.Fatalf("speculative Generate: %v", err)
			}
			if !reflect.DeepEqual(specReport.GeneratedTokens, greedyReport.GeneratedTokens) {
				t.Fatalf("speculative tokens %v != greedy tokens %v", specReport.GeneratedTokens, greedyReport.GeneratedTokens)
			}
			if specReport.AcceptanceRate <= 0 || specReport.TotalDecodeSteps >= maxTokens {
				t.Fatalf("expected positive speculative acceptance rate and step reduction, got α=%.4f steps=%d",
					specReport.AcceptanceRate, specReport.TotalDecodeSteps)
			}
			if specReport.GraphCaptureState != GraphCaptured {
				t.Fatalf("speculative graph state = %q, want %q", specReport.GraphCaptureState, GraphCaptured)
			}
			if specReport.GraphCaptures != 1 {
				t.Fatalf("speculative graph captures = %d, want 1", specReport.GraphCaptures)
			}
			if specReport.GraphLaunchesStep != 1 {
				t.Fatalf("speculative graph launches/step = %d, want 1", specReport.GraphLaunchesStep)
			}
			for _, st := range specReport.Steps {
				if st.GraphLaunches != 1 {
					t.Fatalf("step %d launches = %d, want 1", st.StepIndex, st.GraphLaunches)
				}
			}
			t.Logf("%s: greedy == speculative tokens %v (steps=%d, α=%.4f)",
				tc.name, specReport.GeneratedTokens, specReport.TotalDecodeSteps, specReport.AcceptanceRate)
		})
	}

	// 3. Test GraphCaptureController state transitions directly.
	stepState, err := NewDeviceStepState(5)
	if err != nil {
		t.Fatalf("NewDeviceStepState: %v", err)
	}
	ctrl, err := NewGraphCaptureController(stepState, 0, false)
	if err != nil {
		t.Fatalf("NewGraphCaptureController: %v", err)
	}
	if ctrl.State != GraphUncaptured {
		t.Fatalf("initial state = %q, want %q", ctrl.State, GraphUncaptured)
	}
	if err := ctrl.ReplayStepGraph(0, []int32{1}, nil); err == nil {
		t.Fatalf("expected error replaying before capture")
	}
	if err := ctrl.CaptureStepGraph([]string{"node_a", "node_b"}, nil); err != nil {
		t.Fatalf("CaptureStepGraph: %v", err)
	}
	if ctrl.State != GraphCaptured || ctrl.DeviceNodeCount != 2 {
		t.Fatalf("after capture: state=%q nodes=%d", ctrl.State, ctrl.DeviceNodeCount)
	}
	if err := ctrl.ReplayStepGraph(4, []int32{7, 8}, nil); err != nil {
		t.Fatalf("ReplayStepGraph: %v", err)
	}
	if stepState.HostPos != 4 || stepState.HostTokenIn[0] != 7 || stepState.HostTokenIn[1] != 8 {
		t.Fatalf("unexpected stepState after replay: pos=%d tokens=%v", stepState.HostPos, stepState.HostTokenIn)
	}
	if err := ctrl.Release(); err != nil {
		t.Fatalf("ctrl.Release: %v", err)
	}
	if ctrl.State != GraphUncaptured {
		t.Fatalf("after Release: state=%q, want %q", ctrl.State, GraphUncaptured)
	}

	// 4. Test CLI `mk run -preset small -prompt-tokens 1,2,3,4 -max-tokens 8 -spec-k 4` (text + JSON).
	var outBuf, errBuf bytes.Buffer
	code := run([]string{"run", "-preset", "small", "-prompt-tokens", "1,2,3,4", "-max-tokens", "8", "-spec-k", "4"}, &outBuf, &errBuf)
	if code != 0 {
		t.Fatalf("mk run failed with exit code %d (stderr: %s)", code, errBuf.String())
	}
	textOut := outBuf.String()
	for _, wantSub := range []string{
		"Generated Tokens:",
		"Acceptance Rate α:",
		"Graph Capture State: captured",
		"Graph Launches/Step: 1",
	} {
		if !strings.Contains(textOut, wantSub) {
			t.Fatalf("mk run output missing %q:\n%s", wantSub, textOut)
		}
	}

	outBuf.Reset()
	errBuf.Reset()
	code = run([]string{"run", "-preset", "small", "-prompt-tokens", "1,2,3,4", "-max-tokens", "8", "-spec-k", "4", "-json"}, &outBuf, &errBuf)
	if code != 0 {
		t.Fatalf("mk run -json failed with exit code %d (stderr: %s)", code, errBuf.String())
	}
	var cliReport InferenceRunReport
	if err := json.Unmarshal(outBuf.Bytes(), &cliReport); err != nil {
		t.Fatalf("unmarshal mk run JSON: %v", err)
	}
	if len(cliReport.GeneratedTokens) != 8 || cliReport.GraphLaunchesStep != 1 {
		t.Fatalf("unexpected JSON report: %+v", cliReport)
	}
}
