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
	"path/filepath"
	"slices"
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

const baselineServeCUSHA256 = "2711e2a972206e39545628e04d919b608343aec0204625bcdd7c0b7353bc5854"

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
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_BLOCK_REDUCE, scale)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_SCALE_PACK_STORE, inv)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_Q_SETUP, len)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX, m[0])", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_QUANT_FP8_AMAX_REDUCE, max_v)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_SWIGLU_PACK_STORE, inv)", ""},
		{" SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE, index)", ""},
		{" SERVE_IKET_SUB_END()", ""},
		{" SERVE_IKET_END()", ""},
	}
	for _, r := range replacements {
		out = strings.ReplaceAll(out, r[0], r[1])
	}
	return stripServePDL(out), nil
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
		t.Fatalf("reconstructed baseline serve.cu sha256 = %s, want %s", got, baselineServeCUSHA256)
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

	t.Logf("baseline PTX: %d bytes, sha256=%s", len(basePTX), baseHash)
	t.Logf("default (no defines) PTX: %d bytes, sha256=%s", len(defPTX), defHash)
	t.Logf("-DCUDAPROFILE_DISABLE PTX: %d bytes, sha256=%s", len(disPTX), disHash)
	t.Logf("IKET-enabled         PTX: %d bytes, sha256=%s", len(enPTX), enHash)

	if !bytes.Equal(basePTX, defPTX) {
		t.Fatalf("default (no defines) PTX differs from uninstrumented source baseline (sha256 %s != %s)", defHash, baseHash)
	}
	if !bytes.Equal(basePTX, disPTX) {
		t.Fatalf("-DCUDAPROFILE_DISABLE PTX differs from uninstrumented source baseline (sha256 %s != %s)", disHash, baseHash)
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
		bestRTTNs    uint64 = 1200 // -> uncertainty_ns = 600 (half RTT) + 1 (tick) + 1 (3.1 ms < DefaultMinFitSpanNs drift bound) = 602 ns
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
	if cal.UncertaintyNs != 602 {
		t.Fatalf("cal.UncertaintyNs = %d, want 602", cal.UncertaintyNs)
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

	// VerifySleepBracket bounds each stamp's launch turnaround by 40 us of
	// host time, which a loaded host can exceed. An attempt in which the
	// host itself saw a stamp's launch and synchronize take longer cannot
	// be judged by that bound, so it is retried; the first attempt within
	// it must verify.
	const maxTurnaroundNs = 40_000
	var devBefore, devAfter, hostBeforeSleep, hostAfterSleep uint64
	var turnarounds []uint64
	for attempt := 0; ; attempt++ {
		if attempt == 10 {
			t.Fatalf("live sleep bracket: no attempt of 10 launched and synchronized both stamps within %d ns; turnarounds %v ns", maxTurnaroundNs, turnarounds)
		}
		var launch0, done1 uint64
		err = dev.WithContext(func() error {
			var err error
			if launch0, err = iket.MonotonicNanos(); err != nil {
				return err
			}
			if err := tsBracket.stamp(stream, 0); err != nil {
				return err
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				return err
			}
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
			if done1, err = iket.MonotonicNanos(); err != nil {
				return err
			}
			devBefore, devAfter, err = tsBracket.readSpan(dev)
			return err
		})
		if err != nil {
			t.Fatalf("live sleep bracket execution: %v", err)
		}
		turn := max(hostBeforeSleep-launch0, done1-hostAfterSleep)
		turnarounds = append(turnarounds, turn)
		if turn <= maxTurnaroundNs {
			break
		}
	}
	t.Logf("live sleep bracket: %d attempts, launch turnarounds %v ns", len(turnarounds), turnarounds)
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

// TestServeIKETRecalibration runs decode steps for 12 s with IKET OTLP
// export on and checks that serve recalibrates (at 2 s, then every 5 s), that
// every step's causal stitch passes, and that the bound applied over the
// last 6 s stays near the calibration-time uncertainty rather than growing
// at 100 ppm. It logs what each recalibration cost on the host path.
func TestServeIKETRecalibration(t *testing.T) {
	settings := *defaultServeSettingsSnapshot()
	settings.Tracing.IKETEnabled = true
	settings.Tracing.IKETOTLPOut = filepath.Join(t.TempDir(), "trace.jsonl")
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	step, err := newServeStepWithSettings(dev, tracker, weights, cfg, 4, &settings)
	if err != nil {
		t.Fatalf("newServeStep: %v", err)
	}
	defer step.close()
	if step.iket == nil || step.iket.clocks == nil {
		t.Fatal("IKET session has no clock session")
	}
	base := step.iket.cal.UncertaintyNs
	if step.iket.cal.RawBaseNs == 0 {
		t.Fatal("session calibration has no CLOCK_MONOTONIC_RAW reading")
	}

	prefill := make([]serveRow, 16)
	for i := range prefill {
		prefill[i] = serveRow{token: int32(10 + i), slot: 0, pos: i}
	}
	if _, err := step.run(context.Background(), prefill, []int{15}); err != nil {
		t.Fatalf("prefill step: %v", err)
	}
	rows := []serveRow{{token: 42, slot: 0, pos: 16}}
	deadline := time.Now().Add(12 * time.Second)
	n := 0
	for time.Now().Before(deadline) {
		if _, err := step.run(context.Background(), rows, []int{0}); err != nil {
			t.Fatalf("decode step %d: %v", n, err)
		}
		n++
		time.Sleep(200 * time.Millisecond)
	}
	r := step.iket.recal
	if r.failed != 0 || r.count < 2 || step.iket.clocks.Len() != r.count+1 {
		t.Fatalf("recalibrations %+v, session %d calibrations, want >= 2 after 12 s and none failed", r, step.iket.clocks.Len())
	}
	t.Logf("recalibrations=%d total=%v mean=%v max=%v steps=%d", r.count, r.total, r.total/time.Duration(r.count), r.max, n)

	f, err := os.Open(settings.Tracing.IKETOTLPOut)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaotlp.ReadSpansJSONL(f)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	var us []int64
	for _, s := range spans {
		if s.Name != "llama_infer.step.decode" {
			continue
		}
		u, err := strconv.ParseInt(fmt.Sprint(s.Attrs["step.device_to_host_gap_uncertainty_ns"]), 10, 64)
		if err != nil {
			t.Fatalf("decode span uncertainty %v: %v", s.Attrs["step.device_to_host_gap_uncertainty_ns"], err)
		}
		us = append(us, u)
	}
	if len(us) < n/2 {
		t.Fatalf("%d decode spans for %d steps", len(us), n)
	}
	late := slices.Max(us[len(us)/2:])
	t.Logf("base uncertainty %d ns; step uncertainty first %d ns, max %d ns, max over the last 6 s %d ns, last %d ns", base, us[0], slices.Max(us), late, us[len(us)-1])
	// Budgeting 100 ppm from an anchor up to 5 s back allows 500 us. With
	// the slew measured and the device rate fitted (from 2 s on), the bound
	// is a few times the base.
	if late > int64(base)+50_000 {
		t.Fatalf("max step uncertainty over the last 6 s %d ns, want <= base %d ns + 50 us", late, base)
	}
}

func TestServeIKETDrainAndOTLP(t *testing.T) {
	runServeIKETDrainAndOTLP(t, "", strings.TrimSpace(os.Getenv("LLAMA_IKET_EXPORT_DIR")))
}

func TestServeIKETRegisterPayloadCapture(t *testing.T) {
	if strings.TrimSpace(os.Getenv("LLAMA_MODEL_PATH")) == "" {
		t.Skip("LLAMA_MODEL_PATH is required for native capture")
	}
	dir := strings.TrimSpace(os.Getenv("LLAMA_IKET_EXPORT_DIR"))
	if dir == "" {
		t.Skip("LLAMA_IKET_EXPORT_DIR is required for native capture")
	}
	for _, tc := range []struct{ name, spec string }{
		{"full_on", "level=full;max_spans=0"},
		{"full_off", "level=full;payloads=0;max_spans=0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runServeIKETDrainAndOTLP(t, tc.spec, filepath.Join(dir, tc.name))
		})
	}
}

func runServeIKETDrainAndOTLP(t *testing.T, spec, exportDir string) {
	t.Helper()
	settings := *defaultServeSettingsSnapshot()
	settings.Tracing.IKETEnabled = true
	settings.Tracing.IKETOTLPOut = filepath.Join(t.TempDir(), "trace.jsonl")
	settings.Tracing.IKETSubStages = true
	var traceOpts *IKETTraceOptions
	if spec != "" {
		settings.Tracing.IKETOptions = spec
		parsed, err := traceOptionsFromSettings(&settings)
		if err != nil {
			t.Fatal(err)
		}
		traceOpts = &parsed
	}
	if exportDir != "" {
		if err := os.MkdirAll(exportDir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	capture := func(step *serveStep, name string, sh serveShape, rows []serveRow, outputs []int, tokens []int32) {
		t.Helper()
		if spec == "" {
			return
		}
		if step.runtimeSnapshot == nil || step.runtimeSnapshot.Tracing.IKETOptions != spec {
			t.Fatal("capture runtime snapshot does not carry requested trace options")
		}
		applied, err := traceOptionsFromSettings(step.runtimeSnapshot)
		if err != nil || traceOpts == nil || applied != *traceOpts {
			t.Fatalf("capture options mismatch: %v", err)
		}
		raw, err := step.drainIKETRaw(nil)
		if err != nil {
			t.Fatal(err)
		}
		// Persist before Decode and before the next run resets the ring slot.
		if err := os.WriteFile(filepath.Join(exportDir, name+".iket.raw"), raw, 0o644); err != nil {
			t.Fatal(err)
		}
		input := make([]map[string]any, len(rows))
		for i, row := range rows {
			input[i] = map[string]any{"token": row.token, "slot": row.slot, "pos": row.pos}
		}

		var expected []map[string]any
		for _, op := range step.expectedStepOps(sh) {
			if !op.isGEMM {
				expected = append(expected, map[string]any{"layer": op.layerIndex, "op": op.opName, "kernel": op.kernelName, "stage": op.coarseStage, "grid": op.grid, "block": op.block})
			}
		}
		receipt := map[string]any{"expected_ops": expected, "name": name, "rows": input, "outputs": outputs, "tokens": tokens,
			"config": step.cfg, "iket_config": step.iket.cfg, "trace_options": traceOpts,
			"runtime_settings": step.runtimeSnapshot, "raw_bytes": len(raw), "raw_sha256": sha256Hex(raw)}
		b, err := json.MarshalIndent(receipt, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(exportDir, name+".receipt.json"), append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	if spec != "" && cfg.NumHiddenLayers != 16 {
		t.Fatalf("capture model has %d layers, want16", cfg.NumHiddenLayers)
	}
	persistDecoded := func(step *serveStep, name string, tr *iket.Trace) {
		t.Helper()
		if spec == "" {
			return
		}
		raw, err := os.ReadFile(filepath.Join(exportDir, name+".iket.raw"))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(raw, step.iket.hostDrain) {
			t.Fatal("raw snapshot changed during normal drain")
		}
		data, err := json.Marshal(tr)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(exportDir, name+".decoded.json"), append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	step, err := newServeStepWithSettings(dev, tracker, weights, cfg, 4, &settings)
	if err != nil {
		t.Fatalf("newServeStep: %v", err)
	}
	defer step.close()
	if step.iket == nil || !step.iket.subStages {
		t.Fatal("fixture did not enable IKET substages")
	}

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
	if exportDir != "" {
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
	prefillTokens, err := step.run(context.Background(), prefillRows, []int{15})
	if err != nil {
		t.Fatalf("prefill step.run: %v", err)
	}

	capture(step, "bf16-prefill", prefillSh, prefillRows, []int{15}, prefillTokens)

	prefillTrace, err := step.drainIKET("llama_serve_prefill_step")
	if err != nil {
		t.Fatalf("drainIKET(prefill): %v", err)
	}
	persistDecoded(step, "bf16-prefill", prefillTrace)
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
		&ServeStepOTLPOptions{TraceOpts: traceOpts,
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
	decodeTokens, err := step.run(context.Background(), decodeRows, []int{0})
	if err != nil {
		t.Fatalf("decode step.run: %v", err)
	}

	capture(step, "bf16-decode", decodeSh, decodeRows, []int{0}, decodeTokens)

	decodeTrace, err := step.drainIKET("llama_serve_decode_step")
	if err != nil {
		t.Fatalf("drainIKET(decode): %v", err)
	}
	persistDecoded(step, "bf16-decode", decodeTrace)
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
		&ServeStepOTLPOptions{TraceOpts: traceOpts,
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
		&ServeStepOTLPOptions{TraceOpts: traceOpts, TraceID: traceID, SessionSpanID: sessionSpanID},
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

	if exportDir != "" {
		if err := os.MkdirAll(exportDir, 0o755); err != nil {
			t.Fatalf("MkdirAll(%q): %v", exportDir, err)
		}
		bf16Path := exportDir + "/llama_3_2_1b_bf16_iket.jsonl"
		if err := os.WriteFile(bf16Path, jsonlBuf.Bytes(), 0o644); err != nil {
			t.Fatalf("WriteFile(%q): %v", bf16Path, err)
		}
		t.Logf("wrote BF16 6-level OTel JSONL trace (%d spans, %d bytes) to %s", len(batchSpans), jsonlBuf.Len(), bf16Path)

		// Also run FP8 prefill + decode and export llama_3_2_1b_fp8_iket.jsonl.
		fp8Settings := settings
		fp8Settings.Model.WeightDType = "fp8"
		fp8Step, err := newServeStepWithSettings(dev, tracker, weights, cfg, 4, &fp8Settings)
		if err != nil {
			t.Fatalf("newServeStep(fp8): %v", err)
		}
		defer fp8Step.close()
		if !fp8Step.fp8 || fp8Step.iket == nil || !fp8Step.iket.subStages {
			t.Fatal("fixture did not enable FP8 and IKET substages")
		}

		fp8TraceID := deriveServeHexID(fmt.Sprintf("llama-infer-fp8-1b:%d", time.Now().UnixNano()), 16)
		fp8SessionID := deriveServeHexID("session:"+fp8TraceID, 8)

		fp8PrefillSh, err := fp8Step.layout(prefillRows, []int{15})
		if err != nil {
			t.Fatalf("fp8 prefill layout: %v", err)
		}
		fp8PrefillTokens, err := fp8Step.run(context.Background(), prefillRows, []int{15})
		if err != nil {
			t.Fatalf("fp8 prefill run: %v", err)
		}
		capture(fp8Step, "fp8-prefill", fp8PrefillSh, prefillRows, []int{15}, fp8PrefillTokens)

		fp8PrefillTrace, err := fp8Step.drainIKET("llama_serve_fp8_prefill_step")
		if err != nil {
			t.Fatalf("fp8 drainIKET(prefill): %v", err)
		}
		persistDecoded(fp8Step, "fp8-prefill", fp8PrefillTrace)
		fp8PrefillSpans, _, err := fp8Step.stepHierarchyToOTLP(
			fp8PrefillSh,
			fp8PrefillTrace,
			&ServeStepOTLPOptions{TraceOpts: traceOpts,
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
		fp8DecodeTokens, err := fp8Step.run(context.Background(), decodeRows, []int{0})
		if err != nil {
			t.Fatalf("fp8 decode run: %v", err)
		}
		capture(fp8Step, "fp8-decode", fp8DecodeSh, decodeRows, []int{0}, fp8DecodeTokens)

		fp8DecodeTrace, err := fp8Step.drainIKET("llama_serve_fp8_decode_step")
		if err != nil {
			t.Fatalf("fp8 drainIKET(decode): %v", err)
		}
		persistDecoded(fp8Step, "fp8-decode", fp8DecodeTrace)
		fp8DecodeCounts := countTraceStageRanges(fp8DecodeTrace)
		for _, wantFP8Stage := range []string{"decode_attention", "quant_bf16_to_fp8", "argmax_reduce"} {
			if fp8DecodeCounts[wantFP8Stage] == 0 {
				t.Fatalf("fp8 decode trace missing stage %q (counts=%v)", wantFP8Stage, fp8DecodeCounts)
			}
		}
		if fp8DecodeCounts["scale_logits_fp8"] != 0 {
			t.Fatalf("fp8 decode trace unexpectedly ran scale_logits_fp8: counts=%v", fp8DecodeCounts)
		}
		fp8DecodeSpans, _, err := fp8Step.stepHierarchyToOTLP(
			fp8DecodeSh,
			fp8DecodeTrace,
			&ServeStepOTLPOptions{TraceOpts: traceOpts,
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
			&ServeStepOTLPOptions{TraceOpts: traceOpts, TraceID: fp8TraceID, SessionSpanID: fp8SessionID},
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
	SMClockMHz       string   `json:"sm_clock_mhz,omitempty"`
	MemClockMHz      string   `json:"mem_clock_mhz,omitempty"`
	PowerDrawW       string   `json:"power_draw_w,omitempty"`
	TempC            string   `json:"temp_c,omitempty"`
	UtilPct          string   `json:"util_pct,omitempty"`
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
	gpuArgs := append([]string{"--query-gpu=name,driver_version,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,utilization.gpu", "--format=csv,noheader"}, gpuFlag...)
	gpuQuery := exec.Command("nvidia-smi", gpuArgs...)
	if out, err := gpuQuery.Output(); err == nil {
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		if len(lines) > 0 {
			parts := strings.Split(lines[0], ",")
			if len(parts) >= 2 {
				stamp.GPUName = strings.TrimSpace(parts[0])
				stamp.DriverVersion = strings.TrimSpace(parts[1])
			}
			if len(parts) >= 7 {
				stamp.SMClockMHz = strings.TrimSpace(parts[2])
				stamp.MemClockMHz = strings.TrimSpace(parts[3])
				stamp.PowerDrawW = strings.TrimSpace(parts[4])
				stamp.TempC = strings.TrimSpace(parts[5])
				stamp.UtilPct = strings.TrimSpace(parts[6])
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

func TestValidateSessionSpanCoverageAndHostSpans(t *testing.T) {
	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	sessionID := "00f067aa0ba902b7"
	step := &serveStep{
		cfg: ModelConfig{
			HiddenSize:        4096,
			IntermediateSize:  14336,
			NumHiddenLayers:   32,
			NumAttentionHeads: 32,
			NumKeyValueHeads:  8,
			VocabSize:         128256,
			MaxSeqLen:         2048,
		},
		fp8: true,
	}
	session := step.buildSessionSpan(traceID, sessionID, 1_000_000, 101_000_000, &ServeStepOTLPOptions{
		SessionKind:             "iket_capture",
		SessionSteps:            "prefill(P=32)+decode(M=1)",
		SessionIsRequestLatency: false,
	})
	if got := session.Attrs["session.kind"]; got != "iket_capture" {
		t.Fatalf("session.kind = %v, want iket_capture", got)
	}
	if got := session.Attrs["session.steps"]; got != "prefill(P=32)+decode(M=1)" {
		t.Fatalf("session.steps = %v, want prefill(P=32)+decode(M=1)", got)
	}
	if got := session.Attrs["session.is_request_latency"]; got != false {
		t.Fatalf("session.is_request_latency = %v, want false", got)
	}

	prefill := cudaotlp.Span{
		TraceID:  traceID,
		SpanID:   "1111111111111111",
		ParentID: sessionID,
		Name:     "llama_infer.step.prefill",
		Start:    1_000_000,
		End:      41_000_000,
		Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindPrefill, "cuda.hierarchy_level": "step"},
	}
	decode := cudaotlp.Span{
		TraceID:  traceID,
		SpanID:   "2222222222222222",
		ParentID: sessionID,
		Name:     "llama_infer.step.decode",
		Start:    61_000_000,
		End:      101_000_000,
		Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindStep, "cuda.hierarchy_level": "step"},
	}
	// Without host spans, child coverage is 80 ms / 100 ms = 80% (< 95%) and must fail.
	if cov, _, _, err := validateSessionSpanCoverage([]cudaotlp.Span{session, prefill, decode}, 0.95); err == nil {
		t.Fatalf("validateSessionSpanCoverage succeeded with %.2f%% coverage, want error < 95%%", cov*100)
	}

	// With host spans sized strictly by measured host.wall_duration_ns (9 ms drain + 9 ms layout = 18 ms,
	// leaving 2 ms residual uncovered), coverage is (80 + 18) / 100 = 98.0% (>= 95%).
	drain, layout := buildInterstepHostSpans(traceID, sessionID, prefill.End, 9_000_000, 9_000_000, 1024, 256)
	sessionSpans := []cudaotlp.Span{session, prefill, drain, layout, decode}
	cov, _, _, err := validateSessionSpanCoverage(sessionSpans, 0.95)
	if err != nil {
		t.Fatalf("validateSessionSpanCoverage failed with measured host spans: %v", err)
	}
	if math.Abs(cov-0.98) > 1e-6 {
		t.Fatalf("coverage = %.6f, want 0.98", cov)
	}
	if _, err := cudaotlp.InspectExport(sessionSpans); err != nil {
		t.Fatalf("cudaotlp.InspectExport(sessionSpans) failed: %v", err)
	}

	// Verify stepHierarchyToOTLP across granularity levels (step, layer, kernel, exemplar, all_warps, full).
	synthStep := &serveStep{
		cfg: ModelConfig{
			HiddenSize:        512,
			IntermediateSize:  1024,
			NumHiddenLayers:   2,
			NumAttentionHeads: 8,
			NumKeyValueHeads:  2,
			VocabSize:         256,
			MaxSeqLen:         256,
		},
		fp8: false,
	}
	sh := serveShape{rows: 1, outputs: 1, singles: 1}
	expected := synthStep.expectedStepOps(sh)
	var customOps []*serveExpectedOp
	for _, op := range expected {
		if !op.isGEMM {
			customOps = append(customOps, op)
		}
	}
	stringTable := []string{
		"embed_lookup", "rmsnorm", "rmsnorm.load_sum_sq", "rmsnorm.block_reduce", "rmsnorm.scale_pack_store",
		"rope_kv_store", "rope.qk_rotate_store", "rope.v_cache_store",
		"decode_attention", "decode_attn.q_setup", "decode_attn.kv_loop_softmax", "decode_attn.merge_write",
		"decode_attn_combine", "swiglu", "swiglu.silu_compute", "swiglu.pack_store",
		"argmax_reduce", "argmax.vocab_scan", "argmax.warp_block_reduce",
	}
	strIdx := make(map[string]int, len(stringTable))
	for i, s := range stringTable {
		strIdx[s] = i
	}
	subStageForCoarse := map[string]string{
		"rmsnorm":          "rmsnorm.load_sum_sq",
		"rope_kv_store":    "rope.qk_rotate_store",
		"decode_attention": "decode_attn.kv_loop_softmax",
		"swiglu":           "swiglu.silu_compute",
		"argmax_reduce":    "argmax.vocab_scan",
	}
	locs := make([]iket.Location, 4)
	for w := range locs {
		locs[w] = iket.Location{SMID: w % 2, CTAID: [3]int{w / 2, 0, 0}, WarpID: w}
	}
	var ranges []iket.Range
	curTs := uint64(10_000)
	for _, cop := range customOps {
		cIdx := strIdx[cop.coarseStage]
		subName := subStageForCoarse[cop.coarseStage]
		for w := range locs {
			dur := uint64(1000 + w*200) // warp 3 is the slowest warp (1600 ns)
			ranges = append(ranges, iket.Range{
				RangeID:      len(ranges),
				RangeNameIdx: cIdx,
				RangeScope:   iket.ScopeIntraWarp,
				RangeType:    iket.RangeStartEnd,
				StartTs:      curTs,
				EndTs:        curTs + dur,
				WarpLocIdxs:  []int{w},
				PayloadType:  iket.PayloadI32,
				PayloadVal:   iket.Int64Payload(int64(w + 10)),
			})
			if subName != "" {
				ranges = append(ranges, iket.Range{
					RangeID:      len(ranges),
					RangeNameIdx: strIdx[subName],
					RangeScope:   iket.ScopeIntraWarp,
					RangeType:    iket.RangePushPop,
					StartTs:      curTs + 100,
					EndTs:        curTs + dur - 100,
					WarpLocIdxs:  []int{w},
				})
			}
		}
		curTs += 5_000
	}
	synthTrace := &iket.Trace{
		Meta:          &iket.Meta{Version: 1},
		StringTable:   stringTable,
		LocationTable: locs,
		Launches: []iket.Launch{
			{
				KernelName: "synth_decode",
				GridDimX:   2,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  128,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges:     ranges,
			},
		},
	}

	levelTests := []struct {
		spec         string
		wantSession  int
		wantStep     int
		wantLayer    int
		wantKernel   int
		wantWarp     int
		wantSubStage int
		wantMaxTotal int
		wantPayloads bool
	}{
		{
			spec:         "level=step",
			wantSession:  1,
			wantStep:     1,
			wantLayer:    0,
			wantKernel:   0,
			wantWarp:     0,
			wantSubStage: 0,
		},
		{
			spec:         "level=layer",
			wantSession:  1,
			wantStep:     1,
			wantLayer:    4, // embedding + layer.00 + layer.01 + lm_head
			wantKernel:   0,
			wantWarp:     0,
			wantSubStage: 0,
		},
		{
			spec:         "iket;level=kernel",
			wantSession:  1,
			wantStep:     1,
			wantLayer:    4,
			wantKernel:   len(expected),
			wantWarp:     0,
			wantSubStage: 0,
		},
		{
			spec:         "iket=sub;level=exemplar",
			wantSession:  1,
			wantStep:     1,
			wantLayer:    4,
			wantKernel:   len(expected),
			wantWarp:     len(customOps), // 1 slowest exemplar warp per custom kernel
			wantSubStage: 12,             // 2 layers * 5 custom ops with sub-stages + final_norm + argmax
			wantMaxTotal: DefaultHoneycombMaxSpans,
		},
		{
			spec:         "iket=sub;level=all_warps;layers=0-0",
			wantSession:  1,
			wantStep:     1,
			wantLayer:    4,
			wantKernel:   len(expected),
			wantWarp:     6 * 4, // 6 custom ops in layer 0 * 4 warps
			wantSubStage: 5 * 4, // 5 custom ops with sub-stages in layer 0 * 4 warps
			wantMaxTotal: DefaultHoneycombMaxSpans,
		},
		{
			spec:         "level=full;max_spans=0",
			wantSession:  1,
			wantStep:     1,
			wantLayer:    4,
			wantKernel:   len(expected),
			wantWarp:     len(customOps) * 4,
			wantSubStage: 12 * 4,
			wantPayloads: true,
		},
	}

	for _, tc := range levelTests {
		parsedOpts, err := ParseIKETTraceOptions(tc.spec)
		if err != nil {
			t.Fatalf("ParseIKETTraceOptions(%q): %v", tc.spec, err)
		}
		spans, _, err := synthStep.stepHierarchyToOTLP(sh, synthTrace, &ServeStepOTLPOptions{
			TraceID:         traceID,
			SessionSpanID:   sessionID,
			EmitSessionSpan: true,
			StepIndex:       0,
			Phase:           "decode",
			BatchRows:       1,
			TraceOpts:       &parsedOpts,
		})
		if err != nil {
			t.Fatalf("stepHierarchyToOTLP(%q): %v", tc.spec, err)
		}
		if _, err := cudaotlp.InspectExport(spans); err != nil {
			t.Fatalf("cudaotlp.InspectExport(%q): %v", tc.spec, err)
		}
		if tc.wantMaxTotal > 0 && len(spans) > tc.wantMaxTotal {
			t.Fatalf("spec %q produced %d spans, exceeding limit %d", tc.spec, len(spans), tc.wantMaxTotal)
		}
		byHL, _ := countSpansByHierarchy(spans)
		if byHL["session"] != tc.wantSession || byHL["step"] != tc.wantStep || byHL["layer"] != tc.wantLayer ||
			byHL["kernel"] != tc.wantKernel || byHL["warp"] != tc.wantWarp || byHL["sub_stage"] != tc.wantSubStage {
			t.Fatalf("spec %q hierarchy counts = %v, want session=%d step=%d layer=%d kernel=%d warp=%d sub_stage=%d",
				tc.spec, byHL, tc.wantSession, tc.wantStep, tc.wantLayer, tc.wantKernel, tc.wantWarp, tc.wantSubStage)
		}
		if tc.wantKernel > 0 {
			foundKernelAttrs := false
			for _, sp := range spans {
				if sp.Attrs["kernel.category"] == "custom_cuda" && sp.Attrs["kernel.coarse_stage"] == "rmsnorm" {
					if sp.Attrs["iket.warp_count"] != 4 {
						t.Fatalf("spec %q rmsnorm iket.warp_count = %v, want 4", tc.spec, sp.Attrs["iket.warp_count"])
					}
					if _, ok := sp.Attrs["iket.kernel_total.p50_ns"]; !ok {
						t.Fatalf("spec %q rmsnorm missing iket.kernel_total.p50_ns", tc.spec)
					}
					if _, ok := sp.Attrs["iket.load_gather.p99_ns"]; !ok {
						t.Fatalf("spec %q rmsnorm missing iket.load_gather.p99_ns", tc.spec)
					}
					foundKernelAttrs = true
					break
				}
			}
			if !foundKernelAttrs {
				t.Fatalf("spec %q missing custom_cuda rmsnorm kernel span", tc.spec)
			}
		}
		if tc.wantPayloads {
			foundPayload := false
			for _, sp := range spans {
				if sp.Attrs["iket.payload_val"] != nil {
					foundPayload = true
					break
				}
			}
			if !foundPayload {
				t.Fatalf("spec %q expected register payloads on warp spans", tc.spec)
			}
		}
	}

	// Verify Perfetto sidecar export.
	pfTmp := filepath.Join(t.TempDir(), "synth.pftrace")
	totalWarps, pfBytes, err := writeSessionPerfettoTrace(pfTmp, synthTrace)
	if err != nil {
		t.Fatalf("writeSessionPerfettoTrace: %v", err)
	}
	if totalWarps != len(customOps)*4 || pfBytes == 0 {
		t.Fatalf("writeSessionPerfettoTrace totalWarps=%d pfBytes=%d, want %d and >0", totalWarps, pfBytes, len(customOps)*4)
	}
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
	snapshot := *defaultServeSettingsSnapshot()
	if base.runtimeSnapshot != nil {
		snapshot = *base.runtimeSnapshot
	}
	snapshot.Tracing.IKETEnabled = enableRuntimeIKET
	s := &serveStep{
		runtimeSnapshot: &snapshot,
		prefillRows:     base.prefillRows,
		maxRows:         base.maxRows,
		dev:             base.dev,
		stream:          base.stream,
		mod:             mod,
		cfg:             base.cfg,
		slots:           base.slots,
		arena:           base.arena,
		embed:           base.embed,
		lmHead:          base.lmHead,
		norm:            base.norm,
		layers:          base.layers,
		invFreq:         base.invFreq,
		kCache:          base.kCache,
		vCache:          base.vCache,
		kvLayout:        base.kvLayout,
		x:               base.x,
		qkv:             base.qkv,
		gu:              base.gu,
		logits:          base.logits,
		partial:         base.partial,
		normX:           base.normX,
		attn:            base.attn,
		act:             base.act,
		fp8:             base.fp8,
		scaleLogits:     base.scaleLogits,
		normXFP8:        base.normXFP8,
		attnFP8:         base.attnFP8,
		actFP8:          base.actFP8,
		wScales:         base.wScales,
		xScales:         base.xScales,
		outScales:       base.outScales,
		headScale:       base.headScale,
		io:              base.io,
		hostIO:          base.hostIO,
		out:             base.out,
		graphs:          map[serveCaptureKey]*cudagraph.Exec{},
		eager:           base.eager,
		tiled:           base.tiled,
		lt:              base.lt,
		workspace:       base.workspace,
		qkvP:            base.qkvP,
		oP:              base.oP,
		guP:             base.guP,
		downP:           base.downP,
		headP:           base.headP,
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

func TestServeIKETGEMMTimestampAttributionControls(t *testing.T) {
	step := &serveStep{
		cfg: ModelConfig{
			HiddenSize:        512,
			IntermediateSize:  1024,
			NumHiddenLayers:   1,
			NumAttentionHeads: 8,
			NumKeyValueHeads:  2,
			VocabSize:         256,
			MaxSeqLen:         256,
		},
		layers: make([]serveLayer, 1),
	}
	sh := serveShape{rows: 1, outputs: 1, singles: 1}

	// 1. Negative control: feature off -> coverage reports 0 and "off", never missing or "complete".
	offCov := step.iketGraphAttributionCoverage(nil, nil)
	if offCov.Enabled || offCov.GraphLaunchesSeen != 0 || offCov.GraphLaunchesTimed != 0 || offCov.GEMMNodesSeen != 0 || offCov.GEMMNodesTimed != 0 || offCov.Completeness != "off" {
		t.Fatalf("off coverage = %+v, want enabled=false counts=0 completeness=off", offCov)
	}
	offSession := step.buildSessionSpan("4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba90200", 1000, 2000, nil)
	if got := offSession.Attrs["iket.graph_launches_seen"]; got != int64(0) {
		t.Fatalf("off session iket.graph_launches_seen = %v, want 0", got)
	}
	if got := offSession.Attrs["iket.graph_launches_timed"]; got != int64(0) {
		t.Fatalf("off session iket.graph_launches_timed = %v, want 0", got)
	}
	if got := offSession.Attrs["iket.graph_attribution_completeness"]; got != "off" {
		t.Fatalf("off session iket.graph_attribution_completeness = %v, want off", got)
	}

	// 2. Negative control: feature enabled, nothing recorded -> completeness is "unrecorded", never "complete".
	step.iket = &serveIKET{
		gemmTimestamps:    true,
		graphLaunchesSeen: 3,
		gemmNodesSeen:     15,
	}
	unrecCov := step.iketGraphAttributionCoverage(nil, nil)
	if unrecCov.Completeness != "unrecorded" || unrecCov.GraphLaunchesTimed != 0 || unrecCov.GEMMNodesTimed != 0 {
		t.Fatalf("unrecorded coverage = %+v, want completeness=unrecorded timed=0", unrecCov)
	}

	// Build a synthetic 1-layer decode trace with 8 custom kernels and 5 sandwiched GEMMs.
	stageNames := []string{
		"embed_lookup",
		"rmsnorm",
		"rope_kv_store",
		"decode_attention",
		"decode_attn_combine",
		"swiglu",
		"argmax_reduce",
	}
	customSchedule := []struct {
		stageIdx int
		start    uint64
		end      uint64
	}{
		{0, 1000, 1200}, // ServeEmbed
		{1, 1300, 1500}, // ServeRMSNorm (input_norm) -> followed by qkv_gemm
		{2, 2600, 2800}, // ServeRoPEStore
		{3, 2900, 3400}, // ServeAttention8
		{4, 3500, 3700}, // ServeAttentionCombine -> followed by o_gemm
		{1, 4800, 5000}, // ServeRMSNorm (post_attention_norm) -> followed by gate_up_gemm
		{5, 6500, 6800}, // ServeSwiGLU -> followed by down_gemm
		{1, 8000, 8200}, // ServeRMSNorm (final_norm) -> followed by lm_head_gemm
		{6, 9500, 9800}, // ServeArgmax
	}
	var ranges []iket.Range
	for _, sc := range customSchedule {
		ranges = append(ranges, iket.Range{
			RangeNameIdx: sc.stageIdx,
			RangeScope:   iket.ScopeIntraWarp,
			RangeType:    iket.RangePushPop,
			StartTs:      sc.start,
			EndTs:        sc.end,
			WarpLocIdxs:  []int{0},
		})
	}
	tr := &iket.Trace{
		StringTable:   stageNames,
		LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
		Launches: []iket.Launch{
			{
				KernelName: "llama_serve_decode_step",
				GridDimX:   4,
				GridDimY:   2,
				GridDimZ:   1,
				BlockDimX:  1024,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges:     ranges,
			},
		},
	}

	// 3. Negative control: inverted direct GEMM timestamp pair must fail with ErrInvertedStageSpan.
	opsInverted := step.expectedStepOps(sh)
	err := segmentTraceIntoExpectedOpsWithGEMMTicks(tr, opsInverted, [][2]uint64{
		{1600, 1550},
	})
	if !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("segmentTraceIntoExpectedOpsWithGEMMTicks(inverted) err = %v, want ErrInvertedStageSpan", err)
	}

	// 4. Positive control: direct 1-thread %globaltimer GEMM ticks give exact per-GEMM durations
	// (excluding stream launch slack around each GEMM) and report completeness="complete".
	directGEMMTicks := [][2]uint64{
		{1600, 2500}, // qkv_gemm: 900 ns (vs 1100 ns bracketed 1500..2600)
		{3800, 4700}, // o_gemm: 900 ns (vs 1100 ns bracketed 3700..4800)
		{5100, 6400}, // gate_up_gemm: 1300 ns (vs 1500 ns bracketed 5000..6500)
		{6900, 7900}, // down_gemm: 1000 ns (vs 1200 ns bracketed 6800..8000)
		{8300, 9400}, // lm_head_gemm: 1100 ns (vs 1300 ns bracketed 8200..9500)
	}
	wantGEMMDurNs := []int64{900, 900, 1300, 1000, 1100}
	step.iket = &serveIKET{
		gemmTimestamps:     true,
		lastGEMMTicks:      directGEMMTicks,
		graphLaunchesSeen:  2,
		graphLaunchesTimed: 2,
		gemmNodesSeen:      10,
		gemmNodesTimed:     10,
	}
	cal := &iket.ClockCalibration{
		HostBaseNs:   1_000_000_000,
		DeviceBaseNs: 1000,
		Scale:        1.0,
	}
	spans, _, err := step.stepHierarchyToOTLP(sh, tr, &ServeStepOTLPOptions{
		TraceID:         "4bf92f3577b34da6a3ce929d0e0e4736",
		SessionSpanID:   "00f067aa0ba90200",
		EmitSessionSpan: true,
		StepIndex:       0,
		Phase:           "decode",
		BatchRows:       1,
		Calibration:     cal,
	})
	if err != nil {
		t.Fatalf("stepHierarchyToOTLP: %v", err)
	}

	var gotGEMMDurNs []int64
	var stepSpan *cudaotlp.Span
	for i := range spans {
		sp := &spans[i]
		if sp.Attrs["span_kind"] == cudaotlp.SpanKindStep {
			stepSpan = sp
		}
		if sp.Attrs["kernel.category"] == "cublaslt_gemm" {
			if src := sp.Attrs["gemm.timing_source"]; src != "globaltimer_node" {
				t.Fatalf("gemm span %s timing_source = %v, want globaltimer_node", sp.Name, src)
			}
			dur, _ := sp.Attrs["gemm.duration_ns"].(int64)
			gotGEMMDurNs = append(gotGEMMDurNs, dur)
		}
	}
	if len(gotGEMMDurNs) != len(wantGEMMDurNs) {
		t.Fatalf("gemm span count = %d, want %d", len(gotGEMMDurNs), len(wantGEMMDurNs))
	}
	for i := range wantGEMMDurNs {
		if gotGEMMDurNs[i] != wantGEMMDurNs[i] {
			t.Fatalf("gemm[%d] duration_ns = %d, want %d", i, gotGEMMDurNs[i], wantGEMMDurNs[i])
		}
	}
	if stepSpan == nil {
		t.Fatal("missing step span")
	}
	if got := stepSpan.Attrs["iket.graph_attribution_completeness"]; got != "complete" {
		t.Fatalf("step iket.graph_attribution_completeness = %v, want complete", got)
	}
	if got := stepSpan.Attrs["iket.gemm_timing_source"]; got != "globaltimer_node" {
		t.Fatalf("step iket.gemm_timing_source = %v, want globaltimer_node", got)
	}
	if got := stepSpan.Attrs["iket.graph_launches_seen"]; got != int64(2) {
		t.Fatalf("step iket.graph_launches_seen = %v, want 2", got)
	}
	if got := stepSpan.Attrs["iket.graph_launches_timed"]; got != int64(2) {
		t.Fatalf("step iket.graph_launches_timed = %v, want 2", got)
	}
}

const serveSpinHelperCUDA = `
extern "C" __global__ void ServeSpinGlobaltimer(unsigned long long wait_ns, unsigned long long* sink) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        } while ((t1 - t0) < wait_ns);
        if (sink != 0) {
            *sink = t1 - t0;
        }
    }
}
`

func TestServeIKETGraphReplayGEMMTimestampsGPU(t *testing.T) {
	settings := *defaultServeSettingsSnapshot()
	settings.Tracing.IKETEnabled = true
	settings.Tracing.IKETOTLPOut = filepath.Join(t.TempDir(), "trace.jsonl")
	settings.Tracing.IKETSubStages = true
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()

	// Upgrade synthetic test model to 16 layers when LLAMA_MODEL_PATH is unset so
	// we qualify a full 16-layer decode step (65 cuBLASLt GEMM nodes) under replay.
	if os.Getenv("LLAMA_MODEL_PATH") == "" && cfg.NumHiddenLayers < 16 {
		cfg.NumHiddenLayers = 16
		baseLayer := weights.Layers[0]
		weights.Layers = make([]GPULayerWeights, 16)
		for i := range weights.Layers {
			weights.Layers[i] = baseLayer
		}
	}

	step, err := newServeStepWithSettings(dev, tracker, weights, cfg, 4, &settings)
	if err != nil {
		t.Fatalf("newServeStep: %v", err)
	}
	defer step.close()
	if step.iket == nil || !step.iket.subStages {
		t.Fatal("fixture did not enable IKET substages")
	}

	tsBracket, err := newServeTimestampBracket(dev, step.arena)
	if err != nil {
		t.Fatalf("newServeTimestampBracket: %v", err)
	}
	defer tsBracket.close()

	// 1. Positive control: 3 spin kernels of known fixed durations (50 us, 100 us, 150 us)
	// timed eagerly and under CUDA Graph replay using the 1-thread %globaltimer timestamp
	// kernel. Each spin kernel records its own %globaltimer duration, the control each
	// bracket is checked against (see checkSpinBracket).
	spinCompiled, err := nvrtcx.Compile(
		serveSpinHelperCUDA,
		nvrtcx.WithName("serve_spin_helper.cu"),
		nvrtcx.WithDeviceArch(dev),
	)
	if err != nil {
		t.Fatalf("compile ServeSpinGlobaltimer: %v", err)
	}
	spinMod, err := loadCUDAProgram(dev, spinCompiled)
	if err != nil {
		t.Fatalf("load ServeSpinGlobaltimer: %v", err)
	}
	defer spinMod.Close()
	spinFn, err := spinMod.Function("ServeSpinGlobaltimer")
	if err != nil {
		t.Fatalf("bind ServeSpinGlobaltimer: %v", err)
	}
	targetDurs := []uint64{50_000, 100_000, 150_000}
	spinSinks := cudamem.AllocIn[uint64](step.arena, "serve-spin-sinks", len(targetDurs))
	if err := step.arena.Err(); err != nil {
		t.Fatalf("alloc spinSinks: %v", err)
	}
	eagerDurs := make([]uint64, len(targetDurs))
	replayDurs := make([]uint64, len(targetDurs))
	eagerSpins := make([]uint64, len(targetDurs))
	replaySpins := make([]uint64, len(targetDurs))

	err = dev.WithContext(func() error {
		if err := step.iket.resetAsync(step.stream); err != nil {
			return err
		}
		for i, waitNs := range targetDurs {
			if err := step.iket.stampGEMMTick(step.stream, int32(2*i)); err != nil {
				return err
			}
			if err := cudalaunch.OwnedKernel(spinFn).On(step.stream).Grid(1, 1, 1).Block(1, 1, 1).Launch(waitNs, spinSinks.Slice(i, i+1)); err != nil {
				return err
			}
			if err := step.iket.stampGEMMTick(step.stream, int32(2*i+1)); err != nil {
				return err
			}
		}
		if err := step.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		if err := step.iket.devGEMMTicks.CopyToHost(step.iket.hostGEMMTicksDrain); err != nil {
			return err
		}
		for i := range targetDurs {
			eagerDurs[i] = step.iket.hostGEMMTicksDrain[2*i+1] - step.iket.hostGEMMTicksDrain[2*i]
		}
		if err := spinSinks.CopyToHost(eagerSpins); err != nil {
			return err
		}

		var capErr error
		g, cerr := cudagraph.CaptureWithMode(step.stream, 1 /* StreamCaptureModeThreadLocal */, func() {
			for i, waitNs := range targetDurs {
				if err := step.iket.stampGEMMTick(step.stream, int32(2*i)); err != nil {
					capErr = err
					return
				}
				if err := cudalaunch.OwnedKernel(spinFn).On(step.stream).Grid(1, 1, 1).Block(1, 1, 1).Launch(waitNs, spinSinks.Slice(i, i+1)); err != nil {
					capErr = err
					return
				}
				if err := step.iket.stampGEMMTick(step.stream, int32(2*i+1)); err != nil {
					capErr = err
					return
				}
			}
		})
		if g != nil {
			defer g.Destroy()
		}
		if err := errors.Join(capErr, cerr); err != nil {
			return err
		}
		exec, err := g.Instantiate()
		if err != nil {
			return err
		}
		defer exec.Destroy()

		for rep := range 3 {
			if err := step.iket.resetAsync(step.stream); err != nil {
				return err
			}
			if err := exec.Launch(step.stream); err != nil {
				return fmt.Errorf("spin replay %d: %w", rep, err)
			}
		}
		if err := step.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		if err := step.iket.devGEMMTicks.CopyToHost(step.iket.hostGEMMTicksDrain); err != nil {
			return err
		}
		for i := range targetDurs {
			replayDurs[i] = step.iket.hostGEMMTicksDrain[2*i+1] - step.iket.hostGEMMTicksDrain[2*i]
		}
		return spinSinks.CopyToHost(replaySpins)
	})
	if err != nil {
		t.Fatalf("spin positive control: %v", err)
	}
	for i, want := range targetDurs {
		t.Logf("SPIN_POSITIVE_CONTROL node=%d target_ns=%d eager_ns=%d eager_spin_ns=%d replay_ns=%d replay_spin_ns=%d",
			i, want, eagerDurs[i], eagerSpins[i], replayDurs[i], replaySpins[i])
		if err := checkSpinBracket(want, eagerSpins[i], eagerDurs[i], false); err != nil {
			t.Errorf("spin node %d eager: %v", i, err)
		}
		if err := checkSpinBracket(want, replaySpins[i], replayDurs[i], true); err != nil {
			t.Errorf("spin node %d replay: %v", i, err)
		}
	}
	if t.Failed() {
		t.FailNow()
	}

	// 2. Negative control: disable IKET and verify coverage reports 0 and "off".
	if err := step.disableIKET(); err != nil {
		t.Fatalf("disableIKET: %v", err)
	}
	offCov := step.iketGraphAttributionCoverage(nil, nil)
	if offCov.Enabled || offCov.GraphLaunchesSeen != 0 || offCov.GraphLaunchesTimed != 0 || offCov.Completeness != "off" {
		t.Fatalf("disabled coverage = %+v, want 0 and off", offCov)
	}
	if err := step.enableIKETSubStages(defaultServeIKETDeepConfig()); err != nil {
		t.Fatalf("re-enableIKETSubStages: %v", err)
	}

	cal, err := calibrateDeviceGlobaltimer(dev, step.stream, tsBracket)
	if err != nil {
		t.Fatalf("calibrateDeviceGlobaltimer: %v", err)
	}

	// 3. 16-layer decode step under CUDA Graph replay.
	prefillRows := make([]serveRow, 16)
	for i := range prefillRows {
		prefillRows[i] = serveRow{token: int32(10 + i), slot: 0, pos: i}
	}
	if _, err := step.run(context.Background(), prefillRows, []int{15}); err != nil {
		t.Fatalf("prefill run: %v", err)
	}
	decodeRows := []serveRow{{token: 42, slot: 0, pos: 16}}
	decodeSh, err := step.layout(decodeRows, []int{0})
	if err != nil {
		t.Fatalf("decode layout: %v", err)
	}
	// Run twice so the second launch is a pure CUDA Graph replay.
	for rep := range 2 {
		decodeRows[0].pos = 16 + rep
		if _, err := step.run(context.Background(), decodeRows, []int{0}); err != nil {
			t.Fatalf("decode run %d: %v", rep, err)
		}
	}
	tr, err := step.drainIKET("llama_serve_decode_replay")
	if err != nil {
		t.Fatalf("drainIKET: %v", err)
	}
	spans, _, err := step.stepHierarchyToOTLP(decodeSh, tr, &ServeStepOTLPOptions{
		TraceID:         "4bf92f3577b34da6a3ce929d0e0e4736",
		SessionSpanID:   "00f067aa0ba90200",
		EmitSessionSpan: true,
		StepIndex:       2,
		Phase:           "decode",
		BatchRows:       1,
		Calibration:     cal,
	})
	if err != nil {
		t.Fatalf("stepHierarchyToOTLP: %v", err)
	}

	wantGEMMs := 4*len(step.layers) + 1
	gotDirectGEMMs := 0
	var stepDurNs, customNs, gemmNs int64
	for _, sp := range spans {
		if sp.Attrs["span_kind"] == cudaotlp.SpanKindStep {
			stepDurNs, _ = sp.Attrs["step.duration_ns"].(int64)
			customNs, _ = sp.Attrs["step.custom_kernel_ns"].(int64)
			gemmNs, _ = sp.Attrs["step.gemm_ns"].(int64)
			if got := sp.Attrs["iket.graph_attribution_completeness"]; got != "complete" {
				t.Fatalf("step iket.graph_attribution_completeness = %v, want complete", got)
			}
		}
		if sp.Attrs["kernel.category"] == "cublaslt_gemm" {
			if src := sp.Attrs["gemm.timing_source"]; src != "globaltimer_node" {
				t.Fatalf("gemm span %s timing_source = %v, want globaltimer_node", sp.Name, src)
			}
			gotDirectGEMMs++
		}
	}
	if gotDirectGEMMs != wantGEMMs {
		t.Fatalf("direct globaltimer GEMM spans = %d, want %d", gotDirectGEMMs, wantGEMMs)
	}
	accountedShare := float64(customNs+gemmNs) / float64(max(stepDurNs, 1))
	t.Logf("GRAPH_REPLAY_ATTRIBUTION layers=%d gemms=%d step_dur_ns=%d custom_ns=%d gemm_ns=%d accounted_share=%.4f residual_ns=%d",
		len(step.layers), gotDirectGEMMs, stepDurNs, customNs, gemmNs, accountedShare, stepDurNs-(customNs+gemmNs))
	if accountedShare < 0.50 || accountedShare > 1.15 {
		t.Fatalf("accountedShare (custom+gemm)/step = %.4f, want within [0.50, 1.15]", accountedShare)
	}

	// 4. ABBA overhead of the 1-thread %globaltimer GEMM timestamp nodes under CUDA Graph replay.
	measureGraphReplaySpan := func(withGEMMTimestamps bool) (uint64, error) {
		step.setIKETGEMMTimestamps(withGEMMTimestamps)
		var dur uint64
		err := step.dev.WithContext(func() error {
			exec, err := step.graph(decodeSh)
			if err != nil {
				return err
			}
			if err := step.iket.resetAsync(step.stream); err != nil {
				return err
			}
			if err := tsBracket.stamp(step.stream, 0); err != nil {
				return err
			}
			if err := exec.Launch(step.stream); err != nil {
				return err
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
				return fmt.Errorf("non-positive replay span %d..%d", s0, s1)
			}
			dur = s1 - s0
			return nil
		})
		return dur, err
	}

	// Capture both graphs once outside the timed loop so we measure pure graph replay overhead.
	var execOff, execOn *cudagraph.Exec
	err = step.dev.WithContext(func() error {
		step.setIKETGEMMTimestamps(false)
		var err error
		execOff, err = step.graph(decodeSh)
		if err != nil {
			return err
		}
		delete(step.graphs, step.captureKey(decodeSh))
		step.iket.gemmTimestamps = true
		execOn, err = step.graph(decodeSh)
		if err != nil {
			execOff.Destroy()
			return err
		}
		delete(step.graphs, step.captureKey(decodeSh))
		return nil
	})
	if err != nil {
		t.Fatalf("capture ABBA graphs: %v", err)
	}
	defer execOff.Destroy()
	defer execOn.Destroy()
	_ = measureGraphReplaySpan

	launchCaptured := func(exec *cudagraph.Exec) (uint64, error) {
		var dur uint64
		err := step.dev.WithContext(func() error {
			if err := step.iket.resetAsync(step.stream); err != nil {
				return err
			}
			if err := tsBracket.stamp(step.stream, 0); err != nil {
				return err
			}
			if err := exec.Launch(step.stream); err != nil {
				return err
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
			dur = s1 - s0
			return nil
		})
		return dur, err
	}

	for range 5 {
		if _, err := launchCaptured(execOff); err != nil {
			t.Fatal(err)
		}
		if _, err := launchCaptured(execOn); err != nil {
			t.Fatal(err)
		}
	}
	const pairs = 20
	abba := make([]iket.ABBASpanBlock, pairs)
	aa := make([]iket.ABBASpanBlock, pairs)
	for i := range pairs {
		a1, err := launchCaptured(execOff)
		if err != nil {
			t.Fatal(err)
		}
		b1, err := launchCaptured(execOn)
		if err != nil {
			t.Fatal(err)
		}
		b2, err := launchCaptured(execOn)
		if err != nil {
			t.Fatal(err)
		}
		a2, err := launchCaptured(execOff)
		if err != nil {
			t.Fatal(err)
		}
		abba[i] = iket.ABBASpanBlock{Untraced1: a1, Traced1: b1, Traced2: b2, Untraced2: a2}

		c1, err := launchCaptured(execOff)
		if err != nil {
			t.Fatal(err)
		}
		c2, err := launchCaptured(execOff)
		if err != nil {
			t.Fatal(err)
		}
		c3, err := launchCaptured(execOff)
		if err != nil {
			t.Fatal(err)
		}
		c4, err := launchCaptured(execOff)
		if err != nil {
			t.Fatal(err)
		}
		aa[i] = iket.ABBASpanBlock{Untraced1: c1, Traced1: c2, Traced2: c3, Untraced2: c4}
	}
	rep, err := iket.MeasureIKETInstrumentationOverhead(abba, aa)
	if err != nil {
		t.Fatalf("MeasureIKETInstrumentationOverhead: %v", err)
	}
	t.Logf("ABBA_GEMM_TIMESTAMP_NODES pairs=%d gemm_nodes=%d ts_nodes=%d median_off_ns=%.1f median_on_ns=%.1f delta_ns=%+.1f overhead_pct=%+.3f%% slower=%d faster=%d sign_p=%.4f aa_noise_delta_ns=%+.1f aa_noise_pct=%+.3f%%",
		rep.Pairs, wantGEMMs, 2*wantGEMMs, rep.MedianUntracedNs, rep.MedianTracedNs, rep.MedianDeltaNs, rep.OverheadPct,
		rep.TracedSlower, rep.TracedFaster, rep.SignPValue, rep.NoiseFloorDeltaNs, rep.NoiseFloorPct)
}
