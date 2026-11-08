package main

import (
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// afmoeNativePrepareSuiteModule compiles a CUDA source string for dev's compute
// capability via cudatest.CompileSource and loads the resulting PTX image into
// dev, registering cleanup on t.
func afmoeNativePrepareSuiteModule(t *testing.T, dev *cuda.Device, name, src string) driver.Module {
	t.Helper()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("%s compute capability: %v", name, err)
	}
	cm, err := cudatest.CompileSource(src, major, minor)
	if err != nil {
		t.Fatalf("%s compile: %v", name, releaseErrorOwner(err))
	}
	ptx := append([]byte(cm.PTX()), 0)
	var mod driver.Module
	if err := dev.WithContext(func() error {
		var loadErr error
		mod, loadErr = driver.ModuleLoadData(ptx)
		return loadErr
	}); err != nil {
		if mod != 0 {
			if cerr := dev.WithContext(mod.Close); cerr != nil {
				t.Errorf("%s cleanup after failed load: %v", name, cerr)
			}
		}
		t.Fatalf("%s load PTX: %v", name, err)
	}
	t.Cleanup(func() {
		if mod != 0 {
			if err := dev.WithContext(mod.Close); err != nil {
				t.Errorf("%s close module: %v", name, err)
			}
		}
	})
	return mod
}

func afmoeNativeLogToolchainProvenance(t *testing.T, dev *cuda.Device) {
	t.Helper()
	if os.Getenv("GPU_LOCK_HELD") != "1" && os.Getenv("GPU_LOCK_DISABLED") == "" {
		t.Fatal("GPU_LOCK_HELD=1 is required when running native AFMoE GPU tests")
	}
	maj, minVer, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	nvccPath, lookErr := exec.LookPath("nvcc")
	if lookErr == nil {
		out, cmdErr := exec.Command(nvccPath, "--version").CombinedOutput()
		if cmdErr == nil {
			t.Logf("native GPU=%q arch=sm_%d%d nvcc=%s (%s)", name, maj, minVer, nvccPath, strings.TrimSpace(string(out)))
			return
		}
	}
	t.Logf("native GPU=%q arch=sm_%d%d (nvrtc JIT)", name, maj, minVer)
}

// TestAFMoENativeUnifiedSuite compiles, loads, and executes the 5 new AFMoE
// CUDA kernel modules (afmoe_tensorcore.cu, afmoe_verify.cu, afmoe_dspark.cu,
// afmoe_kv_ring.cu, and afmoe_spec_graph.cu) when LLAMA_AFMOE_NATIVE_TEST=1.
func TestAFMoENativeUnifiedSuite(t *testing.T) {
	if os.Getenv("LLAMA_AFMOE_NATIVE_TEST") != "1" {
		t.Skip("set LLAMA_AFMOE_NATIVE_TEST=1 to run native GPU tests")
	}
	dev := newAFMoENativeDevice(t)
	afmoeNativeLogToolchainProvenance(t, dev)
	emit := afmoeNativeEmit(dev)

	t.Run("tensorcore_gemv_and_mma", func(t *testing.T) {
		mod := afmoeNativePrepareSuiteModule(t, dev, "afmoe_tensorcore.cu", afmoeTensorCoreCUDA)
		var kernels *AfmoeTensorCoreKernels
		if err := dev.WithContext(func() error {
			var err error
			kernels, err = ResolveAfmoeTensorCoreKernels(mod.Function)
			return err
		}); err != nil {
			t.Fatal(err)
		}

		const rows, cols = 16, 64
		wHost := make([]float32, rows*cols)
		xHost := make([]float32, cols)
		for i := range wHost {
			wHost[i] = afmoeBF16(float32((i%13)-6) * 0.125)
		}
		for i := range xHost {
			xHost[i] = afmoeBF16(float32((i%7)-3) * 0.25)
		}
		wDev := deviceWeight{buf: afmoeNativeUpload(t, dev, roundBF16(wHost)), dtype: weightBF16}
		xDev := afmoeNativeUpload(t, dev, xHost)
		outDev := afmoeNativeUpload(t, dev, make([]float32, rows))

		if err := kernels.EmitGemvBF16Vec8(wDev, xDev, outDev, rows, cols, true, emit); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		wantVec8, err := SimulateVec8GemvBF16(wHost, xHost, rows, cols, true)
		if err != nil {
			t.Fatal(err)
		}
		afmoeNativeSameBits(t, "gemv_bf16_vec8", afmoeNativeDownload(t, outDev), wantVec8)

		e4m3, scales := QuantizeF32ToMXFP8(wHost)
		wE4M3Dev := afmoeNativeUpload(t, dev, e4m3)
		scalesDev := afmoeNativeUpload(t, dev, scales)
		outMXDev := afmoeNativeUpload(t, dev, make([]float32, rows))
		if err := kernels.EmitGemvMXFP8Vec16(wE4M3Dev, scalesDev, xDev, outMXDev, rows, cols, true, emit); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		wantMX, err := SimulateVec16GemvMXFP8(e4m3, scales, xHost, rows, cols, true)
		if err != nil {
			t.Fatal(err)
		}
		afmoeNativeSameBits(t, "gemv_mxfp8_vec16", afmoeNativeDownload(t, outMXDev), wantMX)
	})

	t.Run("verify_mqa_and_taps", func(t *testing.T) {
		mod := afmoeNativePrepareSuiteModule(t, dev, "afmoe_verify.cu", afmoeVerifyCUDA)
		vm, err := prepareAfmoeVerifyModule(mod, dev.WithContext, mod.Function, func(*driver.Module) error { return nil })
		if err != nil {
			t.Fatal(err)
		}
		const tokens, hidden = 2, 16
		layerHiddenHost := make([]float32, tokens*hidden)
		for i := range layerHiddenHost {
			layerHiddenHost[i] = afmoeBF16(float32(i + 1))
		}
		xDev := afmoeNativeUpload(t, dev, layerHiddenHost)
		tapOutDev := afmoeNativeUpload(t, dev, make([]float32, tokens*3*hidden))
		if err := vm.emitTapHiddenConcat(xDev, tapOutDev, tokens, hidden, 1, 3, emit); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		gotTap := afmoeNativeDownload(t, tapOutDev)
		for tok := range tokens {
			base := tok*3*hidden + hidden
			afmoeNativeSameBits(t, "tap_concat_slot1", gotTap[base:base+hidden], layerHiddenHost[tok*hidden:(tok+1)*hidden])
		}
	})

	t.Run("dspark_drafter_kernels", func(t *testing.T) {
		mod := afmoeNativePrepareSuiteModule(t, dev, "afmoe_dspark.cu", afmoeDSparkCU)
		var fuseFn, swigluFn, argmaxFn driver.Function
		if err := dev.WithContext(func() error {
			var err error
			if fuseFn, err = mod.Function("afmoe_dspark_fuse_taps_bf16"); err != nil {
				return err
			}
			if swigluFn, err = mod.Function("afmoe_dspark_swiglu_gemv_bf16"); err != nil {
				return err
			}
			argmaxFn, err = mod.Function("afmoe_dspark_argmax_logit_bf16")
			return err
		}); err != nil {
			t.Fatal(err)
		}
		if fuseFn == 0 || swigluFn == 0 || argmaxFn == 0 {
			t.Fatal("zero D-Spark kernel function handle")
		}

		logitsHost := []float32{-1.0, 2.5, 7.25, 3.0, 7.25, 0.5}
		logitsDev := afmoeNativeUpload(t, dev, logitsHost)
		draftDev := afmoeNativeUpload(t, dev, []int32{-1, -1})
		if err := emit(
			cudalaunch.Kernel(argmaxFn).Grid(1, 1, 1).Block(256, 1, 1),
			logitsDev, draftDev, int32(0), int32(2), int32(len(logitsHost)),
		); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		if got := afmoeNativeDownload(t, draftDev)[0]; got != 2 {
			t.Fatalf("dspark argmax = %d, want 2 (lowest index on tie)", got)
		}
	})

	t.Run("kv_ring_and_online_softmax", func(t *testing.T) {
		mod := afmoeNativePrepareSuiteModule(t, dev, "afmoe_kv_ring.cu", afmoeKVRingCUDA)
		var ringMod *afmoeKVRingModule
		if err := dev.WithContext(func() error {
			var err error
			ringMod, err = lookupAfmoeKVRingModule(mod, mod.Function, func(*driver.Module) error { return nil })
			return err
		}); err != nil {
			t.Fatal(err)
		}
		ringMod.run = dev.WithContext

		const windowCap, draftTokens, kvWidth = 4, 2, 8
		initK := make([]float32, windowCap*kvWidth)
		initV := make([]float32, windowCap*kvWidth)
		for i := range initK {
			initK[i] = float32(i + 1)
			initV[i] = float32(-(i + 1))
		}
		newK := make([]float32, draftTokens*kvWidth)
		newV := make([]float32, draftTokens*kvWidth)
		for i := range newK {
			newK[i] = float32(100 + i)
			newV[i] = float32(200 + i)
		}
		ringKDev := afmoeNativeUpload(t, dev, initK)
		ringVDev := afmoeNativeUpload(t, dev, initV)
		undoKDev := afmoeNativeUpload(t, dev, make([]float32, draftTokens*kvWidth))
		undoVDev := afmoeNativeUpload(t, dev, make([]float32, draftTokens*kvWidth))
		newKDev := afmoeNativeUpload(t, dev, newK)
		newVDev := afmoeNativeUpload(t, dev, newV)

		if err := ringMod.emitWriteWithUndo(ringKDev, ringVDev, undoKDev, undoVDev, newKDev, newVDev, 4, draftTokens, windowCap, kvWidth, emit); err != nil {
			t.Fatal(err)
		}
		if err := ringMod.emitRollbackUndo(ringKDev, ringVDev, undoKDev, undoVDev, 4, 1, draftTokens, windowCap, kvWidth, emit); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		gotK := afmoeNativeDownload(t, ringKDev)
		// Slot 0 (pos 4) kept newK[0..kvWidth); slot 1 (pos 5) was rolled back to initK[kvWidth..2*kvWidth).
		afmoeNativeSameBits(t, "ring_slot0_committed", gotK[:kvWidth], newK[:kvWidth])
		afmoeNativeSameBits(t, "ring_slot1_restored", gotK[kvWidth:2*kvWidth], initK[kvWidth:2*kvWidth])
	})

	t.Run("whole_step_spec_graph_kernels", func(t *testing.T) {
		mod := afmoeNativePrepareSuiteModule(t, dev, "afmoe_spec_graph.cu", afmoeSpecGraphCUDA)
		var specKernels AfmoeSpecGraphKernels
		if err := dev.WithContext(func() error {
			var err error
			specKernels, err = ResolveAfmoeSpecGraphKernels(mod.Function)
			return err
		}); err != nil {
			t.Fatal(err)
		}

		const vocab, hidden, draftCount = 16, 8, 2
		verifyToks := draftCount + 1
		tapWidth := 3 * hidden
		logitsF32 := make([]float32, verifyToks*vocab)
		// Token 0 argmax -> 5 (matches draft[0]=5); Token 1 argmax -> 9 (rejects draft[1]=6).
		logitsF32[0*vocab+5] = 10.0
		logitsF32[1*vocab+9] = 10.0
		logitsF32[2*vocab+3] = 10.0

		verifyTaps := make([]float32, verifyToks*tapWidth)
		for tok := range verifyToks {
			for d := range tapWidth {
				verifyTaps[tok*tapWidth+d] = float32((tok+1)*100 + d)
			}
		}
		logitsBF16 := make([]uint16, len(logitsF32))
		for i, v := range logitsF32 {
			logitsBF16[i] = safetensors.Float32ToBFloat16(v)
		}

		state := &AfmoeWholeStepState{
			VocabSize:        vocab,
			HiddenSize:       hidden,
			DraftCount:       draftCount,
			NumDenseLayers:   1,
			NumMoELayers:     2,
			MaxSeqLen:        64,
			MaxOutputTokens:  16,
			StepMeta:         afmoeNativeUpload(t, dev, []int32{4, 10, 0, 0}),
			DraftTokens:      afmoeNativeUpload(t, dev, []int32{5, 6}),
			VerifyLogitsF32:  afmoeNativeUpload(t, dev, logitsF32),
			VerifyLogitsBF16: afmoeNativeUpload(t, dev, logitsBF16),
			TargetArgmax:     afmoeNativeUpload(t, dev, make([]int32, verifyToks)),
			VerifyTaps:       afmoeNativeUpload(t, dev, verifyTaps),
			ActiveTap:        afmoeNativeUpload(t, dev, make([]float32, tapWidth)),
			OutputTokens:     afmoeNativeUpload(t, dev, make([]int32, 16)),
			OutputLen:        afmoeNativeUpload(t, dev, []int32{0}),
			LayerFaults:      afmoeNativeUpload(t, dev, []int32{0, 0}),
			StickyFault:      afmoeNativeUpload(t, dev, []int32{0, 0, 0}),
			Halted:           afmoeNativeUpload(t, dev, []int32{0}),
			EOSTokens:        afmoeNativeUpload(t, dev, []int32{15}),
		}

		builder := &AfmoeWholeStepGraphBuilder{
			Kernels: specKernels,
			State:   state,
		}
		if err := builder.EmitWholeStep(emit); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)

		meta := afmoeNativeDownload(t, state.StepMeta)
		if meta[0] != 9 || meta[1] != 12 || meta[2] != 2 || meta[3] != 1 {
			t.Fatalf("StepMeta = %v, want [9 12 2 1]", meta)
		}
		outLen := afmoeNativeDownload(t, state.OutputLen)[0]
		outToks := afmoeNativeDownload(t, state.OutputTokens)[:outLen]
		if outLen != 2 || outToks[0] != 5 || outToks[1] != 9 {
			t.Fatalf("OutputTokens = %v (len %d), want [5 9]", outToks, outLen)
		}
		gotActiveTap := afmoeNativeDownload(t, state.ActiveTap)
		wantActiveTap := verifyTaps[1*tapWidth : 2*tapWidth]
		if math.Float32bits(gotActiveTap[0]) != math.Float32bits(wantActiveTap[0]) {
			t.Fatalf("ActiveTap[0] = %g, want %g", gotActiveTap[0], wantActiveTap[0])
		}
	})

	t.Run("tcgen05_and_tma_compile_and_resolve", func(t *testing.T) {
		mod := afmoeNativePrepareSuiteModule(t, dev, "afmoe_tcgen05.cu", AfmoeTCGen05CUDA())
		for _, fnName := range AfmoeTCGen05KernelNames() {
			if err := dev.WithContext(func() error {
				_, err := mod.Function(fnName)
				return err
			}); err != nil {
				t.Fatalf("resolve %s: %v", fnName, err)
			}
		}
	})

	t.Run("nvlink_ep4_compile_and_resolve", func(t *testing.T) {
		mod := afmoeNativePrepareSuiteModule(t, dev, "afmoe_nvlink_ep.cu", afmoeNVLinkEPCUDA)
		if err := dev.WithContext(func() error {
			_, err := ResolveAfmoeNVLinkEPKernels(mod.Function)
			return err
		}); err != nil {
			t.Fatalf("resolve afmoe_nvlink_ep.cu kernels: %v", err)
		}
	})
}
