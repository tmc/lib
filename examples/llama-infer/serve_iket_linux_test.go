//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

const baselineServeCUSHA256 = "04c96b2445eb6e3a786aa0e67e2a3646fafcf40a88258ed87768a2255356cf9e"

func uninstrumentedServeCU(src string) (string, error) {
	const startMarker = "#if !defined(LLAMA_SERVE_IKET) && !defined(CUDAPROFILE_DISABLE)\n"
	const endMarker = "#line 19\n"
	i := strings.Index(src, startMarker)
	j := strings.Index(src, endMarker)
	if i < 0 || j < 0 || j < i {
		return "", errors.New("missing CUDAPROFILE_DISABLE header block in serve.cu")
	}
	out := src[:i] + src[j+len(endMarker):]
	replacements := [][2]string{
		{" SERVE_IKET_BEGIN(SERVE_IKET_EMBED_LOOKUP)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_RMSNORM)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_ROPE_KV_STORE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTENTION)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_SWIGLU)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_ARGMAX_REDUCE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_PREFILL_ATTENTION)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTN_COMBINE)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_QUANT_BF16_TO_FP8)", ""},
		{" SERVE_IKET_BEGIN(SERVE_IKET_SCALE_LOGITS_FP8)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_LOAD_SUM_SQ)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_BLOCK_REDUCE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_SCALE_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_QK_ROTATE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_V_CACHE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_Q_SETUP)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_MERGE_WRITE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_Q_FRAG_SETUP)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_KV_CP_ASYNC_MMA)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_EPILOGUE_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_AMAX_REDUCE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_SILU_COMPUTE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_PACK_STORE)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_VOCAB_SCAN)", ""},
		{" SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE)", ""},
		{" SERVE_IKET_SUB_END()", ""},
		{" SERVE_IKET_END()", ""},
	}
	for _, r := range replacements {
		out = strings.ReplaceAll(out, r[0], r[1])
	}
	return out, nil
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func TestServeCUDisabledByteIdentical(t *testing.T) {
	baselineSrc, err := uninstrumentedServeCU(serveKernelsCUDA)
	if err != nil {
		t.Fatal(err)
	}
	if got := sha256Hex([]byte(baselineSrc)); got != baselineServeCUSHA256 {
		t.Fatalf("reconstructed baseline serve.cu sha256 = %s, want %s (4a16af9d1)", got, baselineServeCUSHA256)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()

	baselineCompiled, err := nvrtcx.Compile(
		baselineSrc,
		nvrtcx.WithName("llama_serve.cu"),
		nvrtcx.WithDeviceArch(dev),
	)
	if err != nil {
		t.Fatalf("compile uninstrumented baseline serve.cu: %v", err)
	}
	defaultCompiled, err := nvrtcx.Compile(
		serveKernelsCUDA,
		nvrtcx.WithName("llama_serve.cu"),
		nvrtcx.WithDeviceArch(dev),
	)
	if err != nil {
		t.Fatalf("compile default serve.cu (no defines): %v", err)
	}
	disabledCompiled, err := compileServeKernels(dev, true)
	if err != nil {
		t.Fatalf("compile serve.cu with -DCUDAPROFILE_DISABLE: %v", err)
	}
	enabledCompiled, err := compileServeKernels(dev, false)
	if err != nil {
		t.Fatalf("compile serve.cu with IKET enabled: %v", err)
	}

	basePTX := []byte(baselineCompiled.PTX())
	defPTX := []byte(defaultCompiled.PTX())
	disPTX := []byte(disabledCompiled.PTX())
	enPTX := []byte(enabledCompiled.PTX())

	baseHash := sha256Hex(basePTX)
	defHash := sha256Hex(defPTX)
	disHash := sha256Hex(disPTX)
	enHash := sha256Hex(enPTX)

	t.Logf("baseline (4a16af9d1) PTX: %d bytes, sha256=%s", len(basePTX), baseHash)
	t.Logf("default (no defines) PTX: %d bytes, sha256=%s", len(defPTX), defHash)
	t.Logf("-DCUDAPROFILE_DISABLE PTX: %d bytes, sha256=%s", len(disPTX), disHash)
	t.Logf("IKET-enabled         PTX: %d bytes, sha256=%s", len(enPTX), enHash)

	if !bytes.Equal(basePTX, defPTX) {
		t.Fatalf("default (no defines) PTX differs from uninstrumented 4a16af9d1 baseline (sha256 %s != %s)", defHash, baseHash)
	}
	if !bytes.Equal(basePTX, disPTX) {
		t.Fatalf("-DCUDAPROFILE_DISABLE PTX differs from uninstrumented 4a16af9d1 baseline (sha256 %s != %s)", disHash, baseHash)
	}
	if len(baselineCompiled.CUBIN()) > 0 || len(disabledCompiled.CUBIN()) > 0 {
		baseCUBIN := baselineCompiled.CUBIN()
		defCUBIN := defaultCompiled.CUBIN()
		disCUBIN := disabledCompiled.CUBIN()
		t.Logf("baseline CUBIN: %d bytes (sha256=%s), default CUBIN: %d bytes (sha256=%s), -DCUDAPROFILE_DISABLE CUBIN: %d bytes (sha256=%s)",
			len(baseCUBIN), sha256Hex(baseCUBIN), len(defCUBIN), sha256Hex(defCUBIN), len(disCUBIN), sha256Hex(disCUBIN))
		if !bytes.Equal(baseCUBIN, defCUBIN) {
			t.Fatalf("default (no defines) CUBIN differs from baseline CUBIN")
		}
		if !bytes.Equal(baseCUBIN, disCUBIN) {
			t.Fatalf("-DCUDAPROFILE_DISABLE CUBIN differs from baseline CUBIN")
		}
	}
	if bytes.Equal(basePTX, enPTX) {
		t.Fatal("IKET-enabled PTX is identical to baseline PTX; expected IKET instrumentation")
	}
	if !bytes.Contains(enPTX, []byte("serve_iket_prof")) || !bytes.Contains(enPTX, []byte("%globaltimer")) {
		t.Fatal("IKET-enabled PTX is missing serve_iket_prof or globaltimer")
	}
}

func TestServeIKETRejectsInvertedStageSpan(t *testing.T) {
	tr := &iket.Trace{
		StringTable: []string{"decode_attention"},
		LocationTable: []iket.Location{
			{SMID: 3, CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				KernelName: "llama_serve_decode",
				GridDimX:   8,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{
						RangeNameIdx: 0,
						RangeScope:   iket.ScopeIntraWarp,
						RangeType:    iket.RangePushPop,
						StartTs:      5000,
						EndTs:        4900, // inverted: end < start
						WarpLocIdxs:  []int{0},
					},
				},
			},
		},
	}
	cal := &iket.ClockCalibration{
		HostBaseNs:   1_700_000_000_000_000_000,
		DeviceBaseNs: 1000,
		Scale:        1.0,
	}
	_, _, err := serveIKETToOTLP(
		"4bf92f3577b34da6a3ce929d0e0e4736",
		"00f067aa0ba902b7",
		tr,
		cal,
		nil,
	)
	if err == nil {
		t.Fatal("serveIKETToOTLP succeeded on inverted stage span, want ErrInvertedStageSpan")
	}
	if !errors.Is(err, iket.ErrInvertedStageSpan) || !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("serveIKETToOTLP err = %v, want ErrInvertedStageSpan", err)
	}
	t.Logf("inverted-span control rejected as expected: %v", err)
}

func TestServeIKETSegmentTraceByGridIDAndHeaderFlags(t *testing.T) {
	// Verify defaultServeIKETDeepConfig sets iket.FlagSubStages in header[60:64]
	// and iket.Decode accepts it without zeroing header[60:64].
	deepCfg := defaultServeIKETDeepConfig()
	if deepCfg.Flags&iket.FlagSubStages == 0 {
		t.Fatalf("defaultServeIKETDeepConfig().Flags = %#x, want FlagSubStages set", deepCfg.Flags)
	}

	// Verify segmentTraceIntoExpectedOps partitions delayed/out-of-order CTAs
	// by %gridid (PayloadI64) rather than misattributing a tail CTA of input_norm
	// (gridID=101) to post_attention_norm (gridID=104).
	ops := []*serveExpectedOp{
		{opName: "input_norm", coarseStage: "rmsnorm", groupIdx: 0},
		{opName: "qkv_gemm", isGEMM: true, groupIdx: 1},
		{opName: "rope_kv_store", coarseStage: "rope_kv_store", groupIdx: 1},
		{opName: "o_gemm", isGEMM: true, groupIdx: 2},
		{opName: "post_attention_norm", coarseStage: "rmsnorm", groupIdx: 2},
	}
	tr := &iket.Trace{
		StringTable: []string{"rmsnorm", "rope_kv_store", "rmsnorm.load_sum_sq"},
		LocationTable: []iket.Location{
			{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
			{SMID: 1, CTAID: [3]int{1, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				KernelName: "llama_serve_step",
				GridDimX:   2,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  256,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					// CTA 0 of input_norm (gridID=101)
					{RangeNameIdx: 0, StartTs: 1000, EndTs: 1500, WarpLocIdxs: []int{0}, PayloadType: iket.PayloadI64, PayloadVal: "101"},
					// Substage of CTA 1 of input_norm (gridID=101)
					{RangeNameIdx: 2, StartTs: 2650, EndTs: 2750, WarpLocIdxs: []int{1}, PayloadType: iket.PayloadI64, PayloadVal: "101"},
					// Delayed tail CTA 1 of input_norm (gridID=101) starting after rope_kv_store
					{RangeNameIdx: 0, StartTs: 2600, EndTs: 2800, WarpLocIdxs: []int{1}, PayloadType: iket.PayloadI64, PayloadVal: "101"},
					// rope_kv_store (gridID=102)
					{RangeNameIdx: 1, StartTs: 2000, EndTs: 2500, WarpLocIdxs: []int{0}, PayloadType: iket.PayloadI64, PayloadVal: "102"},
					// post_attention_norm (gridID=104)
					{RangeNameIdx: 0, StartTs: 4000, EndTs: 4500, WarpLocIdxs: []int{0}, PayloadType: iket.PayloadI64, PayloadVal: "104"},
				},
			},
		},
	}
	if err := segmentTraceIntoExpectedOps(tr, ops); err != nil {
		t.Fatalf("segmentTraceIntoExpectedOps: %v", err)
	}
	if len(ops[0].ranges) != 3 {
		t.Fatalf("input_norm (gridID=101) ranges = %d, want 3 (2 coarse + 1 substage)", len(ops[0].ranges))
	}
	if len(ops[2].ranges) != 1 {
		t.Fatalf("rope_kv_store (gridID=102) ranges = %d, want 1", len(ops[2].ranges))
	}
	if len(ops[4].ranges) != 1 {
		t.Fatalf("post_attention_norm (gridID=104) ranges = %d, want 1", len(ops[4].ranges))
	}
}

func TestServeCausalStitchAndClockCalibration(t *testing.T) {
	// 1. Host-deterministic positive control (sleep bracket recovery within uncertainty_ns)
	// and mutant verification (perturbing offset_ns by 10 us fails the stitch test).
	const (
		trueOffsetNs int64  = 500_000_000_000
		bestRTTNs    uint64 = 1200 // -> uncertainty_ns = 600 + 1 = 601 ns
	)
	samples := make([]iket.ClockSample, 32)
	for i := range samples {
		devTick := uint64(1_000_000_000 + i*100_000)
		rtt := uint64(2400 + (i%5)*200)
		if i == 11 {
			rtt = bestRTTNs
		}
		midHost := uint64(int64(devTick) + trueOffsetNs)
		samples[i] = iket.ClockSample{
			HostBeforeNs: midHost - rtt/2,
			DeviceTick:   devTick,
			HostAfterNs:  midHost + rtt/2,
		}
	}
	cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 1, MaxDriftPpm: 0.001})
	if err != nil {
		t.Fatalf("CalibrateFromSamples: %v", err)
	}
	if cal.UncertaintyNs != 601 {
		t.Fatalf("cal.UncertaintyNs = %d, want 601", cal.UncertaintyNs)
	}

	// Positive control: known host sleep (500 us) between two device timestamp kernels
	// is recovered within uncertainty_ns.
	const (
		hostSleepStartNs uint64 = 501_005_000_000
		hostSleepEndNs   uint64 = 501_005_500_000 // 500 us sleep
	)
	devTickBeforeSleep := uint64(int64(hostSleepStartNs) - trueOffsetNs - 200)
	devTickAfterSleep := uint64(int64(hostSleepEndNs) - trueOffsetNs + 200)
	bracketRes, err := cal.VerifySleepBracket(hostSleepStartNs, hostSleepEndNs, devTickBeforeSleep, devTickAfterSleep)
	if err != nil {
		t.Fatalf("VerifySleepBracket positive control failed: %v", err)
	}
	t.Logf("positive control sleep bracket: host_sleep=%d ns device_gap=%d ns residual=%d ns uncertainty=%d ns",
		bracketRes.HostSleepNs, bracketRes.DeviceSpanNs, bracketRes.ResidualNs, bracketRes.UncertaintyNs)

	// Unresolved gap check: a 350 ns launch gap (< 601 ns uncertainty) must be marked unresolved.
	gap := cal.ResolveHostToDeviceGap(hostSleepStartNs, hostSleepStartNs+350)
	if !gap.Unresolved || gap.DurationNs != 0 {
		t.Fatalf("expected 350 ns gap (< %d ns uncertainty) to be unresolved, got %+v", cal.UncertaintyNs, gap)
	}

	// Mutant control: perturb offset_ns by -10 us and +10 us and verify the causal stitch fails.
	for _, deltaNs := range []int64{-10_000, +10_000} {
		perturbed := cal.WithOffsetPerturbation(deltaNs)
		if _, err := perturbed.VerifySleepBracket(hostSleepStartNs, hostSleepEndNs, devTickBeforeSleep, devTickAfterSleep); !errors.Is(err, iket.ErrCausalStitchViolation) {
			t.Fatalf("VerifySleepBracket with offset_ns perturbed by %d ns = %v, want ErrCausalStitchViolation", deltaNs, err)
		}
		stitch := &iket.CausalStepStitch{
			WaveID:          7,
			RequestIDs:      []string{"req-1"},
			StepExternalID:  42,
			HostStartNs:     hostSleepStartNs,
			HostLaunchEndNs: hostSleepStartNs + 1500,
			HostEndNs:       hostSleepStartNs + 8000,
			Calibration:     perturbed,
			Kernels: []iket.StitchedKernel{
				{
					Name:          "ServeRMSNorm",
					Op:            "input_norm",
					ExternalID:    42,
					DeviceStartNs: perturbed.MapTimestamp(uint64(int64(hostSleepStartNs+2000) - trueOffsetNs)),
					DeviceEndNs:   perturbed.MapTimestamp(uint64(int64(hostSleepStartNs+6000) - trueOffsetNs)),
					StageCount:    1,
					MinStageStart: perturbed.MapTimestamp(uint64(int64(hostSleepStartNs+2100) - trueOffsetNs)),
					MaxStageEnd:   perturbed.MapTimestamp(uint64(int64(hostSleepStartNs+5900) - trueOffsetNs)),
				},
			},
		}
		if err := stitch.Validate(); !errors.Is(err, iket.ErrCausalStitchViolation) {
			t.Fatalf("CausalStepStitch.Validate with offset_ns perturbed by %d ns = %v, want ErrCausalStitchViolation", deltaNs, err)
		}
	}

	// 2. When a CUDA device is available, run the live GPU sleep bracket positive control and mutant check.
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Logf("skipping live GPU sleep bracket portion (CUDA unavailable: %v)", err)
		return
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	defer stream.Close()
	tracker := &cudamem.Tracker{}
	arena := cudamem.NewTrackedArena(dev, tracker)
	defer arena.Free()

	tsBracket, err := newServeTimestampBracket(dev, arena)
	if err != nil {
		t.Fatalf("newServeTimestampBracket: %v", err)
	}
	defer tsBracket.close()

	liveCal, err := calibrateDeviceGlobaltimer(dev, stream, tsBracket)
	if err != nil {
		t.Fatalf("calibrateDeviceGlobaltimer: %v", err)
	}
	if liveCal.UncertaintyNs == 0 || liveCal.Samples < 32 {
		t.Fatalf("unexpected live calibration: %+v", liveCal)
	}

	var devBefore, devAfter, hostBeforeSleep, hostAfterSleep uint64
	err = dev.WithContext(func() error {
		if err := tsBracket.stamp(stream, 0); err != nil {
			return err
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return err
		}
		var err error
		hostBeforeSleep, err = iket.MonotonicNanos()
		if err != nil {
			return err
		}
		time.Sleep(500 * time.Microsecond)
		hostAfterSleep, err = iket.MonotonicNanos()
		if err != nil {
			return err
		}
		if err := tsBracket.stamp(stream, 1); err != nil {
			return err
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return err
		}
		devBefore, devAfter, err = tsBracket.readSpan(dev)
		return err
	})
	if err != nil {
		t.Fatalf("live sleep bracket execution: %v", err)
	}
	liveRes, err := liveCal.VerifySleepBracket(hostBeforeSleep, hostAfterSleep, devBefore, devAfter)
	if err != nil {
		t.Fatalf("live VerifySleepBracket failed: %v", err)
	}
	t.Logf("live GPU sleep bracket: cal_offset=%d ns cal_uncertainty=%d ns min_rtt=%d ns host_sleep=%d ns device_span=%d ns",
		liveCal.OffsetNs, liveCal.UncertaintyNs, liveCal.MinRoundTripNs, liveRes.HostSleepNs, liveRes.DeviceSpanNs)

	// Perturb live calibration by -50 us so the second timestamp kernel appears to start before hostAfterSleep.
	perturbedLive := liveCal.WithOffsetPerturbation(-50_000)
	if _, err := perturbedLive.VerifySleepBracket(hostBeforeSleep, hostAfterSleep, devBefore, devAfter); !errors.Is(err, iket.ErrCausalStitchViolation) {
		t.Fatalf("perturbed live VerifySleepBracket = %v, want ErrCausalStitchViolation", err)
	}
}

func loadOrBuildServeTestModel(t *testing.T) (*cuda.Device, *cudamem.Tracker, *GPUModelWeights, ModelConfig, func()) {
	t.Helper()
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path != "" {
		cfg := Llama3_2_1BConfig(path)
		cfg.Precision = "bf16"
		cfg.MaxSeqLen = 512
		eng, err := GetOrCompileEngine(cfg)
		if err != nil {
			t.Fatalf("GetOrCompileEngine(%q): %v", path, err)
		}
		return eng.dev, eng.memory, eng.weights, eng.mCfg, func() {}
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	tracker := &cudamem.Tracker{}
	arena := cudamem.NewTrackedArena(dev, tracker)
	cfg := ModelConfig{
		HiddenSize:        512,
		IntermediateSize:  1024,
		NumHiddenLayers:   2,
		NumAttentionHeads: 8,
		NumKeyValueHeads:  2,
		VocabSize:         256,
		MaxSeqLen:         256,
		RmsNormEps:        1e-5,
		RopeTheta:         500000.0,
	}
	hd := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * hd
	kvDim := cfg.NumKeyValueHeads * hd
	mkSlice := func(n int, scale float32) WeightSlice {
		host := make([]float32, n)
		for i := range host {
			host[i] = float32(math.Sin(float64(i+1))) * scale
		}
		ws, err := uploadWeights(arena, WeightBF16, host)
		if err != nil {
			t.Fatalf("uploadWeights(%d): %v", n, err)
		}
		return ws
	}
	w := &GPUModelWeights{
		dtype:       WeightBF16,
		arena:       arena,
		EmbedTokens: mkSlice(cfg.VocabSize*cfg.HiddenSize, 0.02),
		Norm:        mkSlice(cfg.HiddenSize, 1.0),
		LMHead:      mkSlice(cfg.VocabSize*cfg.HiddenSize, 0.02),
		Layers:      make([]GPULayerWeights, cfg.NumHiddenLayers),
	}
	for i := range w.Layers {
		w.Layers[i] = GPULayerWeights{
			InputNorm: mkSlice(cfg.HiddenSize, 1.0),
			PostNorm:  mkSlice(cfg.HiddenSize, 1.0),
			WQ:        mkSlice(qDim*cfg.HiddenSize, 0.02),
			WK:        mkSlice(kvDim*cfg.HiddenSize, 0.02),
			WV:        mkSlice(kvDim*cfg.HiddenSize, 0.02),
			WO:        mkSlice(cfg.HiddenSize*qDim, 0.02),
			WGate:     mkSlice(cfg.IntermediateSize*cfg.HiddenSize, 0.02),
			WUp:       mkSlice(cfg.IntermediateSize*cfg.HiddenSize, 0.02),
			WDown:     mkSlice(cfg.HiddenSize*cfg.IntermediateSize, 0.02),
		}
	}
	cleanup := func() {
		_ = arena.Free()
		_ = dev.Close()
	}
	return dev, tracker, w, cfg, cleanup
}

func countTraceStageRanges(tr *iket.Trace) map[string]int {
	counts := make(map[string]int)
	if tr == nil {
		return counts
	}
	for _, l := range tr.Launches {
		for _, r := range l.Ranges {
			if r.RangeNameIdx >= 0 && r.RangeNameIdx < len(tr.StringTable) {
				counts[tr.StringTable[r.RangeNameIdx]]++
			}
		}
	}
	return counts
}

func TestServeIKETDrainAndOTLP(t *testing.T) {
	t.Setenv("LLAMA_SERVE_IKET", "1")
	t.Setenv("LLAMA_SERVE_IKET_SUBSTAGES", "1")
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()

	step, err := newServeStep(dev, tracker, weights, cfg, 4)
	if err != nil {
		t.Fatalf("newServeStep: %v", err)
	}
	defer step.close()

	tsBracket, err := newServeTimestampBracket(dev, step.arena)
	if err != nil {
		t.Fatalf("newServeTimestampBracket: %v", err)
	}
	defer tsBracket.close()

	cal, err := calibrateDeviceGlobaltimer(dev, step.stream, tsBracket)
	if err != nil {
		t.Fatalf("calibrateDeviceGlobaltimer: %v", err)
	}

	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	if os.Getenv("LLAMA_IKET_EXPORT_DIR") != "" {
		traceID = deriveServeHexID(fmt.Sprintf("llama-infer-bf16-1b:%d", time.Now().UnixNano()), 16)
	}
	const sessionSpanID = "00f067aa0ba90200"

	// 1. Run a 16-row prefill step (exercises ServePrefillAttention).
	prefillRows := make([]serveRow, 16)
	for i := range prefillRows {
		prefillRows[i] = serveRow{token: int32(10 + i), slot: 0, pos: i}
	}
	prefillSh, err := step.layout(prefillRows, []int{15})
	if err != nil {
		t.Fatalf("prefill layout: %v", err)
	}
	if _, err := step.run(context.Background(), prefillRows, []int{15}); err != nil {
		t.Fatalf("prefill step.run: %v", err)
	}

	prefillTrace, err := step.drainIKET("llama_serve_prefill_step")
	if err != nil {
		t.Fatalf("drainIKET(prefill): %v", err)
	}
	prefillCounts := countTraceStageRanges(prefillTrace)
	wantPrefillStages := []string{
		"embed_lookup",
		"rmsnorm",
		"rmsnorm.load_sum_sq",
		"rmsnorm.block_reduce",
		"rmsnorm.scale_pack_store",
		"rope_kv_store",
		"rope.qk_rotate_store",
		"rope.v_cache_store",
		"prefill_attention",
		"prefill_attn.q_frag_setup",
		"prefill_attn.kv_cp_async_mma",
		"prefill_attn.epilogue_store",
		"swiglu",
		"swiglu.silu_compute",
		"swiglu.pack_store",
		"argmax_reduce",
		"argmax.vocab_scan",
		"argmax.warp_block_reduce",
	}
	for _, stage := range wantPrefillStages {
		if prefillCounts[stage] == 0 {
			t.Fatalf("prefill trace missing stage %q (counts=%v)", stage, prefillCounts)
		}
	}

	prefillSpans, prefillSummaries, err := step.stepHierarchyToOTLP(
		prefillSh,
		prefillTrace,
		&ServeStepOTLPOptions{
			TraceID:         traceID,
			SessionSpanID:   sessionSpanID,
			EmitSessionSpan: false,
			StepIndex:       0,
			Phase:           "prefill",
			BatchRows:       len(prefillRows),
			Calibration:     cal,
		},
	)
	if err != nil {
		t.Fatalf("stepHierarchyToOTLP(prefill): %v", err)
	}

	// 2. Run a decode step (exercises serve_attention).
	decodeRows := []serveRow{
		{token: 42, slot: 0, pos: 16},
	}
	decodeSh, err := step.layout(decodeRows, []int{0})
	if err != nil {
		t.Fatalf("decode layout: %v", err)
	}
	if _, err := step.run(context.Background(), decodeRows, []int{0}); err != nil {
		t.Fatalf("decode step.run: %v", err)
	}

	decodeTrace, err := step.drainIKET("llama_serve_decode_step")
	if err != nil {
		t.Fatalf("drainIKET(decode): %v", err)
	}
	decodeCounts := countTraceStageRanges(decodeTrace)
	wantDecodeStages := []string{
		"embed_lookup",
		"rmsnorm",
		"rope_kv_store",
		"decode_attention",
		"decode_attn.q_setup",
		"decode_attn.kv_loop_softmax",
		"decode_attn.merge_write",
		"decode_attn_combine",
		"swiglu",
		"argmax_reduce",
	}
	for _, stage := range wantDecodeStages {
		if decodeCounts[stage] == 0 {
			t.Fatalf("decode trace missing stage %q (counts=%v)", stage, decodeCounts)
		}
	}

	decodeSpans, decodeSummaries, err := step.stepHierarchyToOTLP(
		decodeSh,
		decodeTrace,
		&ServeStepOTLPOptions{
			TraceID:         traceID,
			SessionSpanID:   sessionSpanID,
			EmitSessionSpan: false,
			StepIndex:       1,
			Phase:           "decode",
			BatchRows:       len(decodeRows),
			Calibration:     cal,
		},
	)
	if err != nil {
		t.Fatalf("stepHierarchyToOTLP(decode): %v", err)
	}

	sessionSpan := step.buildSessionSpan(
		traceID,
		sessionSpanID,
		prefillSpans[0].Start,
		decodeSpans[0].End,
		&ServeStepOTLPOptions{TraceID: traceID, SessionSpanID: sessionSpanID},
	)
	batchSpans := make([]cudaotlp.Span, 0, 1+len(prefillSpans)+len(decodeSpans))
	batchSpans = append(batchSpans, sessionSpan)
	batchSpans = append(batchSpans, prefillSpans...)
	batchSpans = append(batchSpans, decodeSpans...)

	// Verify 6-level span hierarchy: capture -> prefill/step -> layer -> kernel (custom & GEMM) -> iket_stage (depth 0 & depth 1).
	kindCounts := make(map[string]int)
	depthCounts := make(map[int]int)
	gemmSpans := 0
	for _, sp := range batchSpans {
		if k, ok := sp.Attrs["span_kind"].(string); ok {
			kindCounts[k]++
		}
		if cat, ok := sp.Attrs["kernel.category"].(string); ok && cat == "cublaslt_gemm" {
			gemmSpans++
		}
		if d, ok := sp.Attrs["iket_depth"].(int); ok {
			depthCounts[d]++
		}
	}
	if kindCounts[cudaotlp.SpanKindCapture] != 1 {
		t.Fatalf("capture spans = %d, want 1", kindCounts[cudaotlp.SpanKindCapture])
	}
	if kindCounts[cudaotlp.SpanKindPrefill] != 1 || kindCounts[cudaotlp.SpanKindStep] != 1 {
		t.Fatalf("prefill/step spans = %d/%d, want 1/1", kindCounts[cudaotlp.SpanKindPrefill], kindCounts[cudaotlp.SpanKindStep])
	}
	if kindCounts[cudaotlp.SpanKindLayer] == 0 {
		t.Fatalf("layer spans = 0, want > 0")
	}
	if gemmSpans == 0 {
		t.Fatalf("sandwiched cublaslt_gemm spans = 0, want > 0")
	}
	if depthCounts[0] == 0 || depthCounts[1] == 0 {
		t.Fatalf("iket_depth counts = %v, want both depth 0 and depth 1 > 0", depthCounts)
	}

	// Verify OTLP payload marshaling through P13's single encoder (nvidia/x/cudaotlp).
	payload, err := cudaotlp.MarshalTraces(batchSpans, &cudaotlp.EncodeOptions{
		ServiceName: "llama-infer",
		ScopeName:   "github.com/tmc/lib/examples/llama-infer",
	})
	if err != nil {
		t.Fatalf("cudaotlp.MarshalTraces: %v", err)
	}
	var jsonlBuf bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&jsonlBuf, batchSpans); err != nil {
		t.Fatalf("cudaotlp.WriteSpansJSONL: %v", err)
	}

	t.Logf("prefill IKET: locations=%d launches=%d summaries=%d", len(prefillTrace.LocationTable), len(prefillTrace.Launches), len(prefillSummaries))
	for _, s := range prefillSummaries {
		t.Logf("  prefill stage %-32s ranges=%4d p50=%6d ns p99=%6d ns share=%.4f",
			s.StageName, s.Ranges, s.P50DurNs, s.P99DurNs, s.CriticalPathShare)
	}
	t.Logf("decode IKET: locations=%d launches=%d summaries=%d", len(decodeTrace.LocationTable), len(decodeTrace.Launches), len(decodeSummaries))
	for _, s := range decodeSummaries {
		t.Logf("  decode  stage %-32s ranges=%4d p50=%6d ns p99=%6d ns share=%.4f",
			s.StageName, s.Ranges, s.P50DurNs, s.P99DurNs, s.CriticalPathShare)
	}
	t.Logf("6-level OTLP batch: total_spans=%d kinds=%v gemm_spans=%d depth0=%d depth1=%d proto_bytes=%d jsonl_bytes=%d",
		len(batchSpans), kindCounts, gemmSpans, depthCounts[0], depthCounts[1], len(payload), jsonlBuf.Len())

	// Log 3 sample OTLP child spans as JSON for inspection.
	sampleCount := 0
	for _, sp := range batchSpans {
		if sp.ParentID == "" {
			continue
		}
		raw, err := json.Marshal(sp)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("sample OTLP child span [%d]: %s", sampleCount, string(raw))
		sampleCount++
		if sampleCount >= 3 {
			break
		}
	}

	if exportDir := strings.TrimSpace(os.Getenv("LLAMA_IKET_EXPORT_DIR")); exportDir != "" {
		if err := os.MkdirAll(exportDir, 0o755); err != nil {
			t.Fatalf("MkdirAll(%q): %v", exportDir, err)
		}
		bf16Path := exportDir + "/llama_3_2_1b_bf16_iket.jsonl"
		if err := os.WriteFile(bf16Path, jsonlBuf.Bytes(), 0o644); err != nil {
			t.Fatalf("WriteFile(%q): %v", bf16Path, err)
		}
		t.Logf("wrote BF16 6-level OTel JSONL trace (%d spans, %d bytes) to %s", len(batchSpans), jsonlBuf.Len(), bf16Path)

		// Also run FP8 prefill + decode and export llama_3_2_1b_fp8_iket.jsonl.
		t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
		fp8Step, err := newServeStep(dev, tracker, weights, cfg, 4)
		if err != nil {
			t.Fatalf("newServeStep(fp8): %v", err)
		}
		defer fp8Step.close()

		fp8TraceID := deriveServeHexID(fmt.Sprintf("llama-infer-fp8-1b:%d", time.Now().UnixNano()), 16)
		fp8SessionID := deriveServeHexID("session:"+fp8TraceID, 8)

		fp8PrefillSh, err := fp8Step.layout(prefillRows, []int{15})
		if err != nil {
			t.Fatalf("fp8 prefill layout: %v", err)
		}
		if _, err := fp8Step.run(context.Background(), prefillRows, []int{15}); err != nil {
			t.Fatalf("fp8 prefill run: %v", err)
		}
		fp8PrefillTrace, err := fp8Step.drainIKET("llama_serve_fp8_prefill_step")
		if err != nil {
			t.Fatalf("fp8 drainIKET(prefill): %v", err)
		}
		fp8PrefillSpans, _, err := fp8Step.stepHierarchyToOTLP(
			fp8PrefillSh,
			fp8PrefillTrace,
			&ServeStepOTLPOptions{
				TraceID:         fp8TraceID,
				SessionSpanID:   fp8SessionID,
				EmitSessionSpan: false,
				StepIndex:       0,
				Phase:           "prefill",
				BatchRows:       len(prefillRows),
				Calibration:     cal,
			},
		)
		if err != nil {
			t.Fatalf("fp8 stepHierarchyToOTLP(prefill): %v", err)
		}

		fp8DecodeSh, err := fp8Step.layout(decodeRows, []int{0})
		if err != nil {
			t.Fatalf("fp8 decode layout: %v", err)
		}
		if _, err := fp8Step.run(context.Background(), decodeRows, []int{0}); err != nil {
			t.Fatalf("fp8 decode run: %v", err)
		}
		fp8DecodeTrace, err := fp8Step.drainIKET("llama_serve_fp8_decode_step")
		if err != nil {
			t.Fatalf("fp8 drainIKET(decode): %v", err)
		}
		fp8DecodeCounts := countTraceStageRanges(fp8DecodeTrace)
		for _, wantFP8Stage := range []string{"decode_attention", "quant_bf16_to_fp8", "scale_logits_fp8"} {
			if fp8DecodeCounts[wantFP8Stage] == 0 {
				t.Fatalf("fp8 decode trace missing stage %q (counts=%v)", wantFP8Stage, fp8DecodeCounts)
			}
		}
		fp8DecodeSpans, _, err := fp8Step.stepHierarchyToOTLP(
			fp8DecodeSh,
			fp8DecodeTrace,
			&ServeStepOTLPOptions{
				TraceID:         fp8TraceID,
				SessionSpanID:   fp8SessionID,
				EmitSessionSpan: false,
				StepIndex:       1,
				Phase:           "decode",
				BatchRows:       len(decodeRows),
				Calibration:     cal,
			},
		)
		if err != nil {
			t.Fatalf("fp8 stepHierarchyToOTLP(decode): %v", err)
		}

		fp8SessionSpan := fp8Step.buildSessionSpan(
			fp8TraceID,
			fp8SessionID,
			fp8PrefillSpans[0].Start,
			fp8DecodeSpans[0].End,
			&ServeStepOTLPOptions{TraceID: fp8TraceID, SessionSpanID: fp8SessionID},
		)
		fp8Batch := make([]cudaotlp.Span, 0, 1+len(fp8PrefillSpans)+len(fp8DecodeSpans))
		fp8Batch = append(fp8Batch, fp8SessionSpan)
		fp8Batch = append(fp8Batch, fp8PrefillSpans...)
		fp8Batch = append(fp8Batch, fp8DecodeSpans...)

		var fp8Buf bytes.Buffer
		if err := cudaotlp.WriteSpansJSONL(&fp8Buf, fp8Batch); err != nil {
			t.Fatalf("fp8 WriteSpansJSONL: %v", err)
		}
		fp8Path := exportDir + "/llama_3_2_1b_fp8_iket.jsonl"
		if err := os.WriteFile(fp8Path, fp8Buf.Bytes(), 0o644); err != nil {
			t.Fatalf("WriteFile(%q): %v", fp8Path, err)
		}
		t.Logf("wrote FP8 6-level OTel JSONL trace (%d spans, %d bytes, trace_id=%s) to %s",
			len(fp8Batch), fp8Buf.Len(), fp8TraceID, fp8Path)
	}
}

type gpuContentionStamp struct {
	Host             string   `json:"host"`
	GPUName          string   `json:"gpu_name"`
	DriverVersion    string   `json:"driver_version"`
	PreRunIdle       bool     `json:"pre_run_idle"`
	PostRunIdle      bool     `json:"post_run_idle"`
	OtherComputePIDs []string `json:"other_compute_pids,omitempty"`
}

func sampleGPUContention() gpuContentionStamp {
	host, _ := os.Hostname()
	stamp := gpuContentionStamp{
		Host:        host,
		PreRunIdle:  true,
		PostRunIdle: true,
	}
	myPID := strconv.Itoa(os.Getpid())
	var gpuFlag []string
	if cvd := strings.TrimSpace(os.Getenv("CUDA_VISIBLE_DEVICES")); cvd != "" && !strings.Contains(cvd, ",") {
		gpuFlag = []string{"-i", cvd}
	}
	gpuArgs := append([]string{"--query-gpu=name,driver_version", "--format=csv,noheader"}, gpuFlag...)
	gpuQuery := exec.Command("nvidia-smi", gpuArgs...)
	if out, err := gpuQuery.Output(); err == nil {
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		if len(lines) > 0 {
			parts := strings.Split(lines[0], ",")
			if len(parts) >= 2 {
				stamp.GPUName = strings.TrimSpace(parts[0])
				stamp.DriverVersion = strings.TrimSpace(parts[1])
			}
		}
	}
	appArgs := append([]string{"--query-compute-apps=pid,process_name", "--format=csv,noheader"}, gpuFlag...)
	appQuery := exec.Command("nvidia-smi", appArgs...)
	if out, err := appQuery.Output(); err == nil {
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			fields := strings.Split(line, ",")
			pid := strings.TrimSpace(fields[0])
			if pid != "" && pid != myPID {
				stamp.OtherComputePIDs = append(stamp.OtherComputePIDs, line)
				stamp.PreRunIdle = false
			}
		}
	}
	return stamp
}

func cloneServeStepWithCompileMode(base *serveStep, disableIKET bool, enableRuntimeIKET bool) (*serveStep, error) {
	compiled, err := compileServeKernels(base.dev, disableIKET)
	if err != nil {
		return nil, err
	}
	mod, err := loadCUDAProgram(base.dev, compiled)
	if err != nil {
		return nil, err
	}
	s := &serveStep{
		dev:       base.dev,
		stream:    base.stream,
		mod:       mod,
		cfg:       base.cfg,
		slots:     base.slots,
		arena:     base.arena,
		embed:     base.embed,
		lmHead:    base.lmHead,
		norm:      base.norm,
		layers:    base.layers,
		invFreq:   base.invFreq,
		kCache:    base.kCache,
		vCache:    base.vCache,
		x:         base.x,
		qkv:       base.qkv,
		gu:        base.gu,
		logits:    base.logits,
		partial:   base.partial,
		normX:     base.normX,
		attn:      base.attn,
		act:       base.act,
		fp8:       base.fp8,
		normXFP8:  base.normXFP8,
		attnFP8:   base.attnFP8,
		actFP8:    base.actFP8,
		wScales:   base.wScales,
		xScales:   base.xScales,
		outScales: base.outScales,
		headScale: base.headScale,
		io:        base.io,
		hostIO:    base.hostIO,
		out:       base.out,
		graphs:    map[serveShape]*cudagraph.Exec{},
		eager:     base.eager,
		tiled:     base.tiled,
		lt:        base.lt,
		workspace: base.workspace,
		qkvP:      base.qkvP,
		oP:        base.oP,
		guP:       base.guP,
		downP:     base.downP,
		headP:     base.headP,
	}
	if err := cudalaunch.BindOwned(s.mod, &s.k); err != nil {
		mod.Close()
		return nil, err
	}
	s.attention = s.k.Attention8
	if s.cfg.NumAttentionHeads/s.cfg.NumKeyValueHeads <= 4 {
		s.attention = s.k.Attention4
	}
	if enableRuntimeIKET {
		if err := s.enableIKET(defaultServeIKETConfig()); err != nil {
			mod.Close()
			return nil, err
		}
	}
	return s, nil
}

func isCustomServeOp(name string) bool {
	switch name {
	case "embed", "norm", "rope-store", "attention", "attention-combine", "tile-attention", "attn-quant", "swiglu", "final-norm", "argmax":
		return true
	default:
		return false
	}
}

func TestServeIKETOverheadABBA(t *testing.T) {
	if os.Getenv("LLAMA_SERVE_IKET_ABBA") == "" {
		t.Skip("LLAMA_SERVE_IKET_ABBA is empty")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("GPU_LOCK_HELD must be set when running TestServeIKETOverheadABBA")
	}

	preStamp := sampleGPUContention()
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()

	baseStep, err := newServeStep(dev, tracker, weights, cfg, 4)
	if err != nil {
		t.Fatalf("newServeStep: %v", err)
	}
	defer baseStep.close()

	stepDisabled, err := cloneServeStepWithCompileMode(baseStep, true, false)
	if err != nil {
		t.Fatalf("cloneServeStepWithCompileMode(disabled): %v", err)
	}
	defer stepDisabled.mod.Close()

	stepCoarse, err := cloneServeStepWithCompileMode(baseStep, false, false)
	if err != nil {
		t.Fatalf("cloneServeStepWithCompileMode(coarse): %v", err)
	}
	defer stepCoarse.mod.Close()
	if err := stepCoarse.enableIKETWithOptions(defaultServeIKETConfig(), false); err != nil {
		t.Fatalf("enableIKETWithOptions(coarse): %v", err)
	}

	stepSubStages, err := cloneServeStepWithCompileMode(baseStep, false, false)
	if err != nil {
		t.Fatalf("cloneServeStepWithCompileMode(sub_stages): %v", err)
	}
	defer stepSubStages.mod.Close()
	if err := stepSubStages.enableIKETSubStages(defaultServeIKETDeepConfig()); err != nil {
		t.Fatalf("enableIKETSubStages: %v", err)
	}

	tsBracket, err := newServeTimestampBracket(dev, baseStep.arena)
	if err != nil {
		t.Fatalf("newServeTimestampBracket: %v", err)
	}
	defer tsBracket.close()

	// Seed KV cache with a 64-token prompt on slot 0.
	const ctxLen = 64
	promptRows := make([]serveRow, ctxLen)
	for i := range promptRows {
		promptRows[i] = serveRow{token: int32(100 + i), slot: 0, pos: i}
	}
	if _, err := stepDisabled.run(context.Background(), promptRows, []int{ctxLen - 1}); err != nil {
		t.Fatalf("seed prefill: %v", err)
	}

	measureOpsSpan := func(step *serveStep, sh serveShape, customOnly bool) (uint64, error) {
		ops := step.ops(sh)
		var duration uint64
		err := step.dev.WithContext(func() error {
			if step.iket != nil {
				if err := step.iket.resetAsync(step.stream); err != nil {
					return err
				}
			}
			if err := tsBracket.stamp(step.stream, 0); err != nil {
				return err
			}
			for _, op := range ops {
				if customOnly && !isCustomServeOp(op.name) {
					continue
				}
				if err := op.run(); err != nil {
					return err
				}
			}
			if err := tsBracket.stamp(step.stream, 1); err != nil {
				return err
			}
			if err := step.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			s0, s1, err := tsBracket.readSpan(step.dev)
			if err != nil {
				return err
			}
			if s1 <= s0 {
				return fmt.Errorf("non-positive span: %d..%d", s0, s1)
			}
			duration = s1 - s0
			return nil
		})
		return duration, err
	}

	const pairs = 20
	const warmup = 5

	type workloadSpec struct {
		name       string
		rows       []serveRow
		outs       []int
		customOnly bool
	}
	decodeRows := []serveRow{
		{token: 123, slot: 0, pos: ctxLen},
		{token: 124, slot: 1, pos: 0},
		{token: 125, slot: 2, pos: 0},
		{token: 126, slot: 3, pos: 0},
	}
	decodeOuts := []int{0, 1, 2, 3}

	workloads := []workloadSpec{
		{name: "custom_kernels_decode_4rows", rows: decodeRows, outs: decodeOuts, customOnly: true},
		{name: "custom_kernels_prefill_64rows", rows: promptRows, outs: []int{ctxLen - 1}, customOnly: true},
		{name: "full_step_decode_4rows", rows: decodeRows, outs: decodeOuts, customOnly: false},
		{name: "full_step_prefill_64rows", rows: promptRows, outs: []int{ctxLen - 1}, customOnly: false},
	}

	for _, wl := range workloads {
		if _, err := stepDisabled.run(context.Background(), wl.rows, wl.outs); err != nil {
			t.Fatalf("%s setup: %v", wl.name, err)
		}
		sh, err := stepDisabled.layout(wl.rows, wl.outs)
		if err != nil {
			t.Fatalf("%s layout: %v", wl.name, err)
		}

		for range warmup {
			if _, err := measureOpsSpan(stepDisabled, sh, wl.customOnly); err != nil {
				t.Fatalf("%s warmup disabled: %v", wl.name, err)
			}
			if _, err := measureOpsSpan(stepCoarse, sh, wl.customOnly); err != nil {
				t.Fatalf("%s warmup coarse: %v", wl.name, err)
			}
			if _, err := measureOpsSpan(stepSubStages, sh, wl.customOnly); err != nil {
				t.Fatalf("%s warmup sub_stages: %v", wl.name, err)
			}
		}

		abbaCoarse := make([]iket.ABBASpanBlock, pairs)
		abbaSub := make([]iket.ABBASpanBlock, pairs)
		aa := make([]iket.ABBASpanBlock, pairs)
		for i := range pairs {
			a1, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			b1, err := measureOpsSpan(stepCoarse, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			b2, err := measureOpsSpan(stepCoarse, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			a2, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			abbaCoarse[i] = iket.ABBASpanBlock{Untraced1: a1, Traced1: b1, Traced2: b2, Untraced2: a2}

			sa1, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			sb1, err := measureOpsSpan(stepSubStages, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			sb2, err := measureOpsSpan(stepSubStages, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			sa2, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			abbaSub[i] = iket.ABBASpanBlock{Untraced1: sa1, Traced1: sb1, Traced2: sb2, Untraced2: sa2}

			c1, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			c2, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			c3, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			c4, err := measureOpsSpan(stepDisabled, sh, wl.customOnly)
			if err != nil {
				t.Fatal(err)
			}
			aa[i] = iket.ABBASpanBlock{Untraced1: c1, Traced1: c2, Traced2: c3, Untraced2: c4}
		}

		for _, tc := range []struct {
			mode   string
			blocks []iket.ABBASpanBlock
		}{
			{mode: "off_vs_coarse", blocks: abbaCoarse},
			{mode: "off_vs_substage", blocks: abbaSub},
		} {
			comp, err := iket.CompareOverheadWithAA(tc.mode, tc.blocks, aa, 0)
			if err != nil {
				t.Fatalf("%s CompareOverheadWithAA(%s): %v", wl.name, tc.mode, err)
			}
			t.Logf("ABBA_OVERHEAD workload=%s mode=%s pairs=%d median_untraced_ns=%.1f median_traced_ns=%.1f delta_ns=%+.1f overhead_pct=%+.3f%% slower=%d faster=%d sign_p=%.4g aa_noise_delta_ns=%+.1f aa_noise_pct=%+.3f%% aa_sign_p=%.4g exceeds_aa=%v conclusion=%q",
				wl.name,
				comp.Mode,
				comp.Pairs,
				comp.ABBA.MedianUntracedNs,
				comp.ABBA.MedianTracedNs,
				comp.ABBA.MedianDeltaNs,
				comp.ABBA.OverheadPct,
				comp.ABBA.TracedSlower,
				comp.ABBA.TracedFaster,
				comp.ABBA.SignPValue,
				comp.AAControl.MedianDeltaNs,
				comp.AAControl.OverheadPct,
				comp.AAControl.SignPValue,
				comp.ExceedsAANoiseFloor,
				comp.Conclusion,
			)
		}
	}

	postStamp := sampleGPUContention()
	preStamp.PostRunIdle = postStamp.PreRunIdle
	preStamp.OtherComputePIDs = append(preStamp.OtherComputePIDs, postStamp.OtherComputePIDs...)
	stampJSON, _ := json.Marshal(preStamp)
	t.Logf("CONTENTION_STAMP %s", string(stampJSON))
}
