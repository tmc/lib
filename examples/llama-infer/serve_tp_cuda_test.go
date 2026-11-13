//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

func isAncestorPIDOnLinux(targetPID int) bool {
	if targetPID <= 0 {
		return false
	}
	pid := os.Getpid()
	for range 64 {
		if pid == targetPID {
			return true
		}
		if pid <= 1 {
			break
		}
		data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
		if err != nil {
			return false
		}
		s := string(data)
		rparen := strings.LastIndexByte(s, ')')
		if rparen < 0 || rparen+2 >= len(s) {
			return false
		}
		fields := strings.Fields(s[rparen+2:])
		if len(fields) < 2 {
			return false
		}
		ppid, err := strconv.Atoi(fields[1])
		if err != nil {
			return false
		}
		pid = ppid
	}
	return false
}

func verifyDualGPULocksIfMultiGPU(t *testing.T) {
	t.Helper()
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	count, err := cuda.DeviceCount()
	if err != nil {
		t.Fatalf("cuda.DeviceCount: %v", err)
	}
	if os.Getenv("LLAMA_TP2_DEVICES") == "2" && count < 2 {
		t.Fatalf("LLAMA_TP2_DEVICES=2 requires >= 2 visible CUDA devices, got %d", count)
	}
	if count < 2 {
		return
	}
	outerDir, innerDir, err := resolveDualGPULockDirs(os.Getenv)
	if err != nil {
		t.Fatal(err)
	}
	if err := verifyDualGPULockOwners(outerDir, innerDir, isAncestorPIDOnLinux); err != nil {
		t.Fatal(err)
	}
}

func requireNativeTPTestDevice(t *testing.T) *cuda.Device {
	t.Helper()
	required := os.Getenv("LLAMA_TP2_NATIVE_REQUIRED") == "1" || os.Getenv("LLAMA_NATIVE_TESTS") == "1" || os.Getenv("CUDA_NATIVE_TESTS") == "1"
	if !required {
		t.Skip("skipping native TP=2 test; set LLAMA_TP2_NATIVE_REQUIRED=1 or LLAMA_NATIVE_TESTS=1 to run")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited GPU lock (GPU_LOCK_HELD): %v", err)
	}
	verifyDualGPULocksIfMultiGPU(t)
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	return dev
}

func buildTPTestWeights(t *testing.T, dev *cuda.Device, tracker *cudamem.Tracker, cfg ModelConfig) *GPUModelWeights {
	t.Helper()
	if tracker == nil {
		tracker = &cudamem.Tracker{}
	}
	arena := cudamem.NewTrackedArena(dev, tracker)
	hd := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * hd
	kvDim := cfg.NumKeyValueHeads * hd
	seed := 0
	mkSlice := func(n int, scale float32) WeightSlice {
		seed++
		host := make([]float32, n)
		s := uint64(seed) * 0x9e3779b97f4a7c15
		for i := range host {
			z := uint64(i) + s
			z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
			z = (z ^ (z >> 27)) * 0x94d049bb133111eb
			z = z ^ (z >> 31)
			u := float64(z&0xffffff)/float64(0x800000) - 1.0
			host[i] = float32(u) * scale
		}
		var ws WeightSlice
		if err := dev.WithContext(func() error {
			var uerr error
			ws, uerr = uploadWeights(arena, WeightBF16, host)
			return uerr
		}); err != nil {
			t.Fatalf("uploadWeights(%d): %v", n, err)
		}
		return ws
	}
	w := &GPUModelWeights{
		dtype:       WeightBF16,
		arena:       arena,
		EmbedTokens: mkSlice(cfg.VocabSize*cfg.HiddenSize, 0.05),
		Norm:        mkSlice(cfg.HiddenSize, 1.0),
		LMHead:      mkSlice(cfg.VocabSize*cfg.HiddenSize, 0.25),
		Layers:      make([]GPULayerWeights, cfg.NumHiddenLayers),
	}
	for i := range w.Layers {
		w.Layers[i] = GPULayerWeights{
			InputNorm: mkSlice(cfg.HiddenSize, 1.0),
			PostNorm:  mkSlice(cfg.HiddenSize, 1.0),
			WQ:        mkSlice(qDim*cfg.HiddenSize, 0.11),
			WK:        mkSlice(kvDim*cfg.HiddenSize, 0.11),
			WV:        mkSlice(kvDim*cfg.HiddenSize, 0.11),
			WO:        mkSlice(cfg.HiddenSize*qDim, 0.11),
			WGate:     mkSlice(cfg.IntermediateSize*cfg.HiddenSize, 0.11),
			WUp:       mkSlice(cfg.IntermediateSize*cfg.HiddenSize, 0.11),
			WDown:     mkSlice(cfg.HiddenSize*cfg.IntermediateSize, 0.11),
		}
	}
	return w
}

func logitDistributionStats(logits []float32) (minVal, maxVal, top2Margin float64) {
	if len(logits) == 0 {
		return 0, 0, 0
	}
	minVal = float64(logits[0])
	maxVal = float64(logits[0])
	top1 := -math.MaxFloat64
	top2 := -math.MaxFloat64
	for _, v := range logits {
		fv := float64(v)
		if fv < minVal {
			minVal = fv
		}
		if fv > maxVal {
			maxVal = fv
		}
		if fv > top1 {
			top2 = top1
			top1 = fv
		} else if fv > top2 {
			top2 = fv
		}
	}
	return minVal, maxVal, top1 - top2
}

// TestServeTP2Parity verifies that single-process TP=2 serving execution
// (across 2 physical GPUs when visible, or 2 streams on 1 GPU in fallback
// mode) matches TP=1 logits within BF16 rounding and produces 100% identical
// greedy tokens across prefill, single-slot decode, and 2-slot batched decode,
// while freeing unsharded GPU 0 weights before uploading Rank 0's shard and
// failing loudly on a Rank 1 WO weight-corruption negative control.
func TestServeTP2Parity(t *testing.T) {
	dev0 := requireNativeTPTestDevice(t)

	cfg := ModelConfig{
		VocabSize:         256,
		HiddenSize:        512,
		IntermediateSize:  1024,
		NumHiddenLayers:   2,
		NumAttentionHeads: 8,
		NumKeyValueHeads:  2,
		MaxSeqLen:         64,
		RmsNormEps:        1e-5,
		RopeTheta:         500000.0,
	}
	w1 := buildTPTestWeights(t, dev0, nil, cfg)
	defer w1.Free()

	step1, err := newServeStep(dev0, nil, w1, cfg, 4)
	if err != nil {
		t.Fatalf("newServeStep(TP=1): %v", err)
	}
	defer step1.close()
	if err := step1.setScaleLogits(true); err != nil {
		t.Fatalf("step1.setScaleLogits: %v", err)
	}

	dev0Tracker := &cudamem.Tracker{}
	w2 := buildTPTestWeights(t, dev0, dev0Tracker, cfg)
	defer w2.Free()
	unshardedBytes := dev0Tracker.Reset()
	var freeBefore, totalBytes uint
	_ = dev0.WithContext(func() error {
		freeBefore, totalBytes, _ = driver.MemGetInfo()
		return nil
	})

	tp2, err := newServeTPStep(dev0, nil, dev0Tracker, w2, cfg, 4, defaultServeSettingsSnapshot(), false)
	if err != nil {
		t.Fatalf("newServeTPStep(TP=2): %v", err)
	}
	defer tp2.closeAll()
	step2 := tp2.ranks[0]
	if err := step2.setScaleLogits(true); err != nil {
		t.Fatalf("step2.setScaleLogits: %v", err)
	}

	// Verify that newServeTPStep freed w2 on GPU 0 BEFORE uploading Rank 0's
	// shard and marked w2 as TP-sharded so stale single-GPU forward paths refuse.
	var freeAfter uint
	_ = dev0.WithContext(func() error {
		freeAfter, _, _ = driver.MemGetInfo()
		return nil
	})
	curAfter, peakDuring := dev0Tracker.Snapshot()
	t.Logf("dev0 TP=2 startup memory: unsharded=%dB rank0Steady=%dB rank0Peak=%dB (sumIfUnfreed=%dB) memGetInfoFreeBefore=%dB memGetInfoFreeAfter=%dB total=%dB",
		unshardedBytes, curAfter, peakDuring, unshardedBytes+curAfter, freeBefore, freeAfter, totalBytes)
	if w2.arena != nil {
		t.Fatal("newServeTPStep left w2.arena non-nil")
	}
	if !w2.tpSharded {
		t.Fatal("newServeTPStep did not mark w2.tpSharded")
	}
	if w2.WeightBytes() != 0 {
		t.Fatalf("w2.WeightBytes() after newServeTPStep = %d, want 0", w2.WeightBytes())
	}
	if err := w2.checkForward(); !errors.Is(err, errTPServeOnly) {
		t.Fatalf("w2.checkForward() = %v, want %v", err, errTPServeOnly)
	}
	if peakDuring >= unshardedBytes+curAfter {
		t.Fatalf("dev0 peak memory %d >= unsharded (%d) + rank0 steady (%d); unsharded weights were not freed before uploading rank 0",
			peakDuring, unshardedBytes, curAfter)
	}

	// Verify that temporary unpacked QKV / GateUp staging slices were freed on both ranks.
	for r := range 2 {
		for i, l := range tp2.weights[r].Layers {
			if l.WQ.Ptr() != 0 || l.WK.Ptr() != 0 || l.WV.Ptr() != 0 || l.WGate.Ptr() != 0 || l.WUp.Ptr() != 0 {
				t.Fatalf("rank %d layer %d retained unpacked QKV/GateUp staging slices after step init", r, i)
			}
			if l.WO.Ptr() == 0 || l.WDown.Ptr() == 0 {
				t.Fatalf("rank %d layer %d missing persistent WO/WDown slices", r, i)
			}
		}
	}

	ctx := context.Background()
	promptTokens := []int32{3, 7, 11, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71}
	promptRows := make([]serveRow, len(promptTokens))
	for i, tok := range promptTokens {
		promptRows[i] = serveRow{token: tok, slot: 0, pos: i}
	}
	outputs := []int{len(promptRows) - 1}

	lastRowOff := (len(promptRows) - 1) * cfg.HiddenSize
	tok1, err := step1.run(ctx, promptRows, outputs)
	if err != nil {
		t.Fatalf("step1 prefill: %v", err)
	}
	logits1 := make([]float32, cfg.VocabSize)
	if err := step1.logits.Slice(0, cfg.VocabSize).CopyToHost(logits1); err != nil {
		t.Fatalf("copy TP=1 prefill logits: %v", err)
	}
	x1 := make([]float32, cfg.HiddenSize)
	if err := step1.x.Slice(lastRowOff, lastRowOff+cfg.HiddenSize).CopyToHost(x1); err != nil {
		t.Fatalf("copy TP=1 prefill hidden x: %v", err)
	}

	// Measure TP=1 A/A spread: sequential 1-row prefill on slot 3 vs 16-row batched prefill on slot 0.
	for i, tok := range promptTokens {
		var outIdx []int
		if i == len(promptTokens)-1 {
			outIdx = []int{0}
		}
		if _, err := step1.run(ctx, []serveRow{{token: tok, slot: 3, pos: i}}, outIdx); err != nil {
			t.Fatalf("step1 A/A sequential prefill pos %d: %v", i, err)
		}
	}
	logits1AA := make([]float32, cfg.VocabSize)
	if err := step1.logits.Slice(0, cfg.VocabSize).CopyToHost(logits1AA); err != nil {
		t.Fatalf("copy TP=1 A/A logits: %v", err)
	}
	x1AA := make([]float32, cfg.HiddenSize)
	if err := step1.x.Slice(0, cfg.HiddenSize).CopyToHost(x1AA); err != nil {
		t.Fatalf("copy TP=1 A/A hidden x: %v", err)
	}
	var aaSpread, xAASpread float64
	for i := range cfg.VocabSize {
		if d := math.Abs(float64(logits1[i] - logits1AA[i])); d > aaSpread {
			aaSpread = d
		}
	}
	for i := range cfg.HiddenSize {
		if d := math.Abs(float64(x1[i] - x1AA[i])); d > xAASpread {
			xAASpread = d
		}
	}
	logitMin, logitMax, top2Margin := logitDistributionStats(logits1)
	tol := math.Max(0.05, 2*aaSpread)

	tok2, err := step2.run(ctx, promptRows, outputs)
	if err != nil {
		t.Fatalf("step2 prefill: %v", err)
	}
	logits2 := make([]float32, cfg.VocabSize)
	if err := step2.logits.Slice(0, cfg.VocabSize).CopyToHost(logits2); err != nil {
		t.Fatalf("copy TP=2 prefill logits: %v", err)
	}
	x2 := make([]float32, cfg.HiddenSize)
	if err := step2.x.Slice(lastRowOff, lastRowOff+cfg.HiddenSize).CopyToHost(x2); err != nil {
		t.Fatalf("copy TP=2 prefill hidden x: %v", err)
	}
	var maxDiff, sumSqDiff, xMaxDiff float64
	var nonZeroLogits, xNonZero int
	for i := range cfg.VocabSize {
		d := math.Abs(float64(logits1[i] - logits2[i]))
		if d > 0 {
			nonZeroLogits++
		}
		sumSqDiff += d * d
		if d > maxDiff {
			maxDiff = d
		}
	}
	for i := range cfg.HiddenSize {
		d := math.Abs(float64(x1[i] - x2[i]))
		if d > 0 {
			xNonZero++
		}
		if d > xMaxDiff {
			xMaxDiff = d
		}
	}
	l2Diff := math.Sqrt(sumSqDiff / float64(cfg.VocabSize))
	t.Logf("prefill TP=1 vs TP=2: maxDiff=%.6f (%.6e, nonZero=%d/%d, rms=%.6e) xMaxDiff=%.6e (xNonZero=%d/%d) tol=%.6f aaSpread=%.6f (xAASpread=%.6e) logitRange=[%.4f, %.4f] top2Margin=%.6f peerEnabled=%v tok1=%d tok2=%d",
		maxDiff, maxDiff, nonZeroLogits, cfg.VocabSize, l2Diff, xMaxDiff, xNonZero, cfg.HiddenSize, tol, aaSpread, xAASpread, logitMin, logitMax, top2Margin, tp2.allReduce.PeerEnabled(), tok1[0], tok2[0])
	if maxDiff > tol {
		t.Fatalf("prefill logit maxDiff = %g, want <= %g (tok1=%v tok2=%v)", maxDiff, tol, tok1, tok2)
	}
	if len(tok1) != 1 || len(tok2) != 1 || tok1[0] != tok2[0] {
		t.Fatalf("prefill greedy token mismatch: TP=1 %v vs TP=2 %v (maxDiff=%g)", tok1, tok2, maxDiff)
	}

	// Single-sequence decode (batch == 1) for 4 steps.
	var decodeMaxDiff float64
	nextTok0 := tok1[0]
	for pos := len(promptRows); pos < len(promptRows)+4; pos++ {
		decRows := []serveRow{{token: nextTok0, slot: 0, pos: pos}}
		d1, err := step1.run(ctx, decRows, []int{0})
		if err != nil {
			t.Fatalf("step1 decode pos %d: %v", pos, err)
		}
		d2, err := step2.run(ctx, decRows, []int{0})
		if err != nil {
			t.Fatalf("step2 decode pos %d: %v", pos, err)
		}
		if err := step1.logits.Slice(0, cfg.VocabSize).CopyToHost(logits1); err != nil {
			t.Fatalf("copy TP=1 decode logits: %v", err)
		}
		if err := step2.logits.Slice(0, cfg.VocabSize).CopyToHost(logits2); err != nil {
			t.Fatalf("copy TP=2 decode logits: %v", err)
		}
		var stepDiff float64
		for i := range cfg.VocabSize {
			d := math.Abs(float64(logits1[i] - logits2[i]))
			if d > stepDiff {
				stepDiff = d
			}
		}
		if stepDiff > decodeMaxDiff {
			decodeMaxDiff = stepDiff
		}
		if stepDiff > tol {
			t.Fatalf("decode pos %d logit maxDiff = %g, want <= %g", pos, stepDiff, tol)
		}
		if d1[0] != d2[0] {
			t.Fatalf("decode pos %d token mismatch: TP=1 %d vs TP=2 %d (stepDiff=%g)", pos, d1[0], d2[0], stepDiff)
		}
		nextTok0 = d1[0]
	}

	// Prefill slot 1 and run 2-sequence batched decode (batch == 2).
	slot1Prompt := []serveRow{
		{token: 5, slot: 1, pos: 0},
		{token: 13, slot: 1, pos: 1},
		{token: 17, slot: 1, pos: 2},
		{token: 29, slot: 1, pos: 3},
	}
	s1Tok1, err := step1.run(ctx, slot1Prompt, []int{len(slot1Prompt) - 1})
	if err != nil {
		t.Fatalf("step1 slot1 prefill: %v", err)
	}
	s1Tok2, err := step2.run(ctx, slot1Prompt, []int{len(slot1Prompt) - 1})
	if err != nil {
		t.Fatalf("step2 slot1 prefill: %v", err)
	}
	if s1Tok1[0] != s1Tok2[0] {
		t.Fatalf("slot1 prefill token mismatch: TP=1 %d vs TP=2 %d", s1Tok1[0], s1Tok2[0])
	}
	batchRows := []serveRow{
		{token: nextTok0, slot: 0, pos: len(promptRows) + 4},
		{token: s1Tok1[0], slot: 1, pos: len(slot1Prompt)},
	}
	b1, err := step1.run(ctx, batchRows, []int{0, 1})
	if err != nil {
		t.Fatalf("step1 batch=2 decode: %v", err)
	}
	b2, err := step2.run(ctx, batchRows, []int{0, 1})
	if err != nil {
		t.Fatalf("step2 batch=2 decode: %v", err)
	}
	batchLogits1 := make([]float32, 2*cfg.VocabSize)
	batchLogits2 := make([]float32, 2*cfg.VocabSize)
	if err := step1.logits.Slice(0, 2*cfg.VocabSize).CopyToHost(batchLogits1); err != nil {
		t.Fatalf("copy TP=1 batch=2 logits: %v", err)
	}
	if err := step2.logits.Slice(0, 2*cfg.VocabSize).CopyToHost(batchLogits2); err != nil {
		t.Fatalf("copy TP=2 batch=2 logits: %v", err)
	}
	var batchDiff float64
	for i := range batchLogits1 {
		if d := math.Abs(float64(batchLogits1[i] - batchLogits2[i])); d > batchDiff {
			batchDiff = d
		}
	}
	if batchDiff > tol {
		t.Fatalf("batch=2 decode logit maxDiff = %g, want <= %g", batchDiff, tol)
	}
	if len(b1) != 2 || len(b2) != 2 || b1[0] != b2[0] || b1[1] != b2[1] {
		t.Fatalf("batch=2 decode token mismatch: TP=1 %v vs TP=2 %v (batchDiff=%g)", b1, b2, batchDiff)
	}

	// Negative control: corrupt Rank 1's layer 0 WO weights on device and verify
	// that TP=2 logits diverge significantly from TP=1.
	corruptWO := make([]uint16, tp2.weights[1].Layers[0].WO.Len())
	for i := range corruptWO {
		corruptWO[i] = tpFloat32ToBF16(2.5)
	}
	if err := tp2.group.Device(1).WithContext(func() error {
		return tp2.weights[1].Layers[0].WO.half.CopyFromHost(corruptWO)
	}); err != nil {
		t.Fatalf("corrupt rank 1 WO weights: %v", err)
	}
	if _, err := step2.run(ctx, []serveRow{{token: 9, slot: 2, pos: 0}}, []int{0}); err != nil {
		t.Fatalf("corrupted step2 run: %v", err)
	}
	if _, err := step1.run(ctx, []serveRow{{token: 9, slot: 2, pos: 0}}, []int{0}); err != nil {
		t.Fatalf("baseline step1 run: %v", err)
	}
	if err := step1.logits.Slice(0, cfg.VocabSize).CopyToHost(logits1); err != nil {
		t.Fatalf("copy TP=1 slot2 logits: %v", err)
	}
	if err := step2.logits.Slice(0, cfg.VocabSize).CopyToHost(logits2); err != nil {
		t.Fatalf("copy corrupted TP=2 slot2 logits: %v", err)
	}
	var mutantDiff float64
	for i := range cfg.VocabSize {
		d := math.Abs(float64(logits1[i] - logits2[i]))
		if d > mutantDiff {
			mutantDiff = d
		}
	}
	t.Logf("decode/batch/mutant TP=1 vs TP=2: decodeMaxDiff=%.6f (%.6e) batch2MaxDiff=%.6f (%.6e) mutantWODiff=%.6f",
		decodeMaxDiff, decodeMaxDiff, batchDiff, batchDiff, mutantDiff)
	if mutantDiff <= 0.5 {
		t.Fatalf("Rank 1 WO corruption negative control unexpectedly matched TP=1: maxDiff=%g", mutantDiff)
	}
}

func TestServeTPSettingsSyncAndValidation(t *testing.T) {
	shardedCfg := ModelConfig{
		HiddenSize:        1024,
		IntermediateSize:  2048,
		NumHiddenLayers:   2,
		NumAttentionHeads: 16,
		NumKeyValueHeads:  4,
	}
	r0 := &serveStep{serveShared: serveShared{cfg: shardedCfg}}
	r1 := &serveStep{serveShared: serveShared{cfg: shardedCfg}}
	tp := &serveTPStep{
		ranks:      [2]*serveStep{r0, r1},
		shardedCfg: shardedCfg,
	}

	snap := *defaultServeSettingsSnapshot()
	snap.Prefill.UntiledAttention = false
	snap.Prefill.Eager = false
	snap.Tracing.HostTiming = true
	tp.syncSettings(&snap)

	if !r0.tiled || !r1.tiled {
		t.Fatalf("expected tiled=true on both ranks, got r0=%v r1=%v", r0.tiled, r1.tiled)
	}
	if !r0.eager || !r1.eager {
		t.Fatalf("expected eager=true on both ranks in TP=2 mode, got r0=%v r1=%v", r0.eager, r1.eager)
	}
	if !r0.hostTiming || !r1.hostTiming {
		t.Fatalf("expected hostTiming=true on both ranks, got r0=%v r1=%v", r0.hostTiming, r1.hostTiming)
	}

	snap2 := snap
	snap2.Prefill.UntiledAttention = true
	tp.syncSettings(&snap2)
	if r0.tiled || r1.tiled {
		t.Fatalf("expected tiled=false on both ranks after UntiledAttention=true, got r0=%v r1=%v", r0.tiled, r1.tiled)
	}

	badIKET := snap
	badIKET.Tracing.IKETEnabled = true
	if err := tp.validateSettings(&badIKET); err == nil {
		t.Fatal("validateSettings accepted IKETEnabled=true with TP=2")
	}
	badDesc := snap
	badDesc.Server.ServeDescriptors = true
	if err := tp.validateSettings(&badDesc); err == nil {
		t.Fatal("validateSettings accepted ServeDescriptors=true with TP=2")
	}
	badPrefix := snap
	badPrefix.Model.PagedPrefix = true
	if err := tp.validateSettings(&badPrefix); err == nil {
		t.Fatal("validateSettings accepted PagedPrefix=true with TP=2")
	}
	badServePrefixCache := snap
	badServePrefixCache.Prefill.PrefixCache = true
	if err := tp.validateSettings(&badServePrefixCache); err == nil {
		t.Fatal("validateSettings accepted Prefill.PrefixCache=true with TP=2")
	}
}
