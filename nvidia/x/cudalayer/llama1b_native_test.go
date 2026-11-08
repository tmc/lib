package cudalayer

import (
	"context"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cudaspec"
)

func TestNativeLlamaDecodeMegakernel(t *testing.T) {
	dev := openNativeCudalayerGate(t)

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("ComputeCapability: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	for _, dtype := range []DecodeWeightDType{WeightDTypeBF16, WeightDTypeFP8} {
		t.Run(string(dtype), func(t *testing.T) {
			cfg := smallLlamaTestConfig(dtype)
			weights, err := NewSyntheticLlamaModelWeights(cfg, 42)
			if err != nil {
				t.Fatalf("NewSyntheticLlamaModelWeights(%s): %v", dtype, err)
			}
			refStep, err := NewLlamaCPUReference(cfg, weights)
			if err != nil {
				t.Fatalf("NewLlamaCPUReference(%s): %v", dtype, err)
			}

			gpuRunner, err := NewLlamaDecodeMegakernelGPU(ctx, dev, cfg, weights)
			if err != nil {
				t.Fatalf("NewLlamaDecodeMegakernelGPU(%s): %v", dtype, err)
			}
			defer func() { _ = gpuRunner.Close() }()

			// Verify DecodeMegakernelRunner interface satisfaction.
			var _ DecodeMegakernelRunner = gpuRunner

			// 1. Multi-step M=1 greedy decode parity across 3 sequential positions.
			promptTokens := []int32{5, 12, 29}
			var curTok int32
			for pos, tok := range promptTokens {
				cpuNext, cpuLogits, err := refStep.StepDecode(tok, pos)
				if err != nil {
					t.Fatalf("refStep.StepDecode(pos=%d): %v", pos, err)
				}
				_, gpuRes, gpuLogits, err := gpuRunner.StepVerifyWithIKET(ctx, tok, nil, pos)
				if err != nil {
					t.Fatalf("gpuRunner.StepVerifyWithIKET(pos=%d): %v", pos, err)
				}
				if gpuRes.NextTokenID != cpuNext {
					t.Fatalf("pos=%d greedy NextTokenID = %d, want %d", pos, gpuRes.NextTokenID, cpuNext)
				}
				maxDiff := maxAbsFloat32SliceDiff(gpuLogits, cpuLogits)
				if maxDiff > 1e-4 {
					t.Fatalf("pos=%d max logit diff = %g, want <= 1e-4", pos, maxDiff)
				}
				curTok = cpuNext
			}

			// Capture M=1 GPU logits at pos=3 for 0-ULP comparison against M=4 token 0.
			_, _, m1LogitsAtPos3, err := gpuRunner.StepVerifyWithIKET(ctx, curTok, nil, len(promptTokens))
			if err != nil {
				t.Fatalf("gpuRunner.StepVerifyWithIKET(M=1 at pos=3): %v", err)
			}

			// Compute the next 4 ground-truth greedy tokens on CPU starting from pos=3, curTok.
			refSeq, err := NewLlamaCPUReference(cfg, weights)
			if err != nil {
				t.Fatalf("NewLlamaCPUReference(seq): %v", err)
			}
			for pos, tok := range promptTokens {
				if _, _, err := refSeq.StepDecode(tok, pos); err != nil {
					t.Fatalf("refSeq warmup pos=%d: %v", pos, err)
				}
			}
			greedyTargets := make([]int32, 4)
			tok := curTok
			for m := 0; m < 4; m++ {
				next, _, err := refSeq.StepDecode(tok, len(promptTokens)+m)
				if err != nil {
					t.Fatalf("refSeq greedy step %d: %v", m, err)
				}
				greedyTargets[m] = next
				tok = next
			}

			// 2. M = K + 1 = 4 multi-token speculative verification paired with cudaspec.NgramDrafter.
			drafter := cudaspec.NewNgramDrafter(3)
			observedSpan := []int32{
				promptTokens[1], promptTokens[2], curTok,
				greedyTargets[0], greedyTargets[1], greedyTargets[2],
			}
			drafter.Feed(observedSpan)
			drafted := drafter.Draft([]int32{promptTokens[1], promptTokens[2], curTok}, 3)
			if len(drafted) != 3 {
				t.Fatalf("len(drafted) = %d, want 3 (drafted=%v)", len(drafted), drafted)
			}

			cpuVerify, err := refStep.StepVerify(curTok, drafted, len(promptTokens))
			if err != nil {
				t.Fatalf("refStep.StepVerify: %v", err)
			}

			trace, verifyRes, m4Logits, err := gpuRunner.StepVerifyWithIKET(ctx, curTok, drafted, len(promptTokens))
			if err != nil {
				t.Fatalf("gpuRunner.StepVerifyWithIKET(M=4 all-accept): %v", err)
			}
			if verifyRes.AcceptedCount != 4 || verifyRes.AcceptedCount != cpuVerify.AcceptedCount {
				t.Fatalf("all-accept AcceptedCount = %d (cpu=%d), want 4", verifyRes.AcceptedCount, cpuVerify.AcceptedCount)
			}
			if !slices.Equal(verifyRes.TargetTokens, greedyTargets) {
				t.Fatalf("TargetTokens = %v, want %v", verifyRes.TargetTokens, greedyTargets)
			}
			if !slices.Equal(verifyRes.AcceptedTokens, cpuVerify.AcceptedTokens) {
				t.Fatalf("AcceptedTokens = %v, want %v", verifyRes.AcceptedTokens, cpuVerify.AcceptedTokens)
			}
			if verifyRes.NextTokenID != greedyTargets[3] {
				t.Fatalf("NextTokenID (bonus) = %d, want %d", verifyRes.NextTokenID, greedyTargets[3])
			}
			if verifyRes.NewPos != len(promptTokens)+4 {
				t.Fatalf("NewPos = %d, want %d", verifyRes.NewPos, len(promptTokens)+4)
			}
			// Verify 0-ULP bit-identical logits for token m=0 between M=4 and M=1.
			for v := 0; v < cfg.VocabSize; v++ {
				if math.Float32bits(m4Logits[v]) != math.Float32bits(m1LogitsAtPos3[v]) {
					t.Fatalf("M=4 vs M=1 token 0 logit[%d] = %g (0x%08x), want %g (0x%08x) (0 ULP)",
						v, m4Logits[v], math.Float32bits(m4Logits[v]), m1LogitsAtPos3[v], math.Float32bits(m1LogitsAtPos3[v]))
				}
			}

			// Verify SpeculateWithNgram helper end-to-end at pos=3.
			drafter2 := cudaspec.NewNgramDrafter(3)
			drafter2.Feed(observedSpan)
			specRes, err := gpuRunner.SpeculateWithNgram(ctx, drafter2, promptTokens[1:], curTok, 3, len(promptTokens))
			if err != nil {
				t.Fatalf("SpeculateWithNgram: %v", err)
			}
			if specRes.AcceptedCount != 4 || !slices.Equal(specRes.TargetTokens, greedyTargets) {
				t.Fatalf("SpeculateWithNgram = %+v, want AcceptedCount=4 TargetTokens=%v", specRes, greedyTargets)
			}

			// 3. Rejection control: corrupt drafted[1] so draft token 1 mismatches target[1].
			corruptDrafts := []int32{
				greedyTargets[0],
				(greedyTargets[1] + 1) % int32(cfg.VocabSize),
				greedyTargets[2],
			}
			rejectRes, err := gpuRunner.StepVerify(ctx, curTok, corruptDrafts, len(promptTokens))
			if err != nil {
				t.Fatalf("gpuRunner.StepVerify(M=4 reject at 1): %v", err)
			}
			if rejectRes.AcceptedCount != 2 {
				t.Fatalf("reject-at-1 AcceptedCount = %d, want 2 (res=%+v)", rejectRes.AcceptedCount, rejectRes)
			}
			if !slices.Equal(rejectRes.AcceptedTokens, greedyTargets[:1]) {
				t.Fatalf("reject-at-1 AcceptedTokens = %v, want %v", rejectRes.AcceptedTokens, greedyTargets[:1])
			}
			if rejectRes.NextTokenID != greedyTargets[1] {
				t.Fatalf("reject-at-1 NextTokenID (correction) = %d, want %d", rejectRes.NextTokenID, greedyTargets[1])
			}
			if rejectRes.NewPos != len(promptTokens)+2 {
				t.Fatalf("reject-at-1 NewPos = %d, want %d", rejectRes.NewPos, len(promptTokens)+2)
			}

			// 4. Verify 5-stage IKET ranges (rmsnorm_qkv -> rope -> attn -> o_proj -> mlp) and 0 DAG violations.
			wantRegions := LlamaMegakernelIKETRegions()
			wantEventsPerStage := cfg.NumHiddenLayers
			summaries, err := trace.SummarizeRegions()
			if err != nil {
				t.Fatalf("SummarizeRegions: %v", err)
			}
			byRegion := make(map[string]iket.RegionSummary, len(summaries))
			for _, s := range summaries {
				byRegion[s.Name] = s
			}
			for _, name := range wantRegions {
				s, ok := byRegion[name]
				if !ok {
					t.Fatalf("region %q missing from GPU SummarizeRegions: %+v", name, summaries)
				}
				if s.Ranges != wantEventsPerStage {
					t.Fatalf("region %q Ranges = %d, want %d", name, s.Ranges, wantEventsPerStage)
				}
				if s.TotalDurNs == 0 {
					t.Fatalf("region %q TotalDurNs = 0, want positive %%globaltimer duration", name)
				}
			}
			if done, ok := byRegion[MarkerTokenDone]; !ok || done.Markers != 1+len(drafted) {
				t.Fatalf("marker %q summary = %+v, want Markers=%d", MarkerTokenDone, done, 1+len(drafted))
			}

			dag, err := LlamaMegakernelIKETDAG()
			if err != nil {
				t.Fatalf("LlamaMegakernelIKETDAG: %v", err)
			}
			edgeSums, viols, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
				Scope:         iket.ScopeBlock,
				PairByPayload: true,
				ToleranceNs:   trace.TimerResolutionNs,
			})
			if err != nil {
				t.Fatalf("CheckTraceWithOptions: %v", err)
			}
			if len(viols) != 0 {
				t.Fatalf("CheckTraceWithOptions reported %d violations, want 0: %+v", len(viols), viols)
			}
			for i, es := range edgeSums {
				if es.Count != wantEventsPerStage || es.Violations != 0 {
					t.Fatalf("edgeSums[%d] (%s->%s) = %+v, want Count=%d Violations=0",
						i, es.Source, es.Target, es, wantEventsPerStage)
				}
			}

			// 5. Refused + Planted controls verified via cudaliveness.Assert.
			_, refusedNilWeightsErr := NewLlamaDecodeMegakernelGPU(ctx, dev, cfg, nil)
			_, refusedBadPosErr := gpuRunner.StepVerify(ctx, curTok, nil, -1)

			// Planted 1: disable_causal_mask=true leaks future KV into token m=0.
			gpuRunner.SetDisableCausalMaskForTest(true)
			_, _, leakLogits, err := gpuRunner.StepVerifyWithIKET(ctx, curTok, drafted, len(promptTokens))
			gpuRunner.SetDisableCausalMaskForTest(false)
			if err != nil {
				t.Fatalf("StepVerifyWithIKET(disable_causal_mask): %v", err)
			}
			causalLeakCaught := 0
			if maxAbsFloat32SliceDiff(leakLogits[:cfg.VocabSize], m1LogitsAtPos3) > 1e-4 {
				causalLeakCaught = 1
			}

			// Planted 2: corrupt lm_head_w to force argmax away from greedyTargets[0].
			forcedTok := int((greedyTargets[0] + 7) % int32(cfg.VocabSize))
			restoreLMHead, err := gpuRunner.CorruptLMHeadForTest(forcedTok, 4.0)
			if err != nil {
				t.Fatalf("CorruptLMHeadForTest: %v", err)
			}
			corruptTok, err := gpuRunner.StepDecode(ctx, curTok, len(promptTokens))
			if err != nil {
				t.Fatalf("StepDecode(corrupt lm_head): %v", err)
			}
			if err := restoreLMHead(); err != nil {
				t.Fatalf("restoreLMHead: %v", err)
			}
			lmHeadCaught := 0
			if corruptTok != greedyTargets[0] {
				lmHeadCaught = 1
			}

			// Planted 3: corrupt final_norm_w and verify output logits diverge from clean logits.
			_, _, cleanLogits, err := gpuRunner.StepVerifyWithIKET(ctx, curTok, nil, len(promptTokens))
			if err != nil {
				t.Fatalf("StepVerifyWithIKET(clean): %v", err)
			}
			badNorm := make([]float32, cfg.HiddenSize)
			for i := range badNorm {
				badNorm[i] = -5.0
			}
			restoreNorm, err := gpuRunner.CorruptFinalNormForTest(badNorm)
			if err != nil {
				t.Fatalf("CorruptFinalNormForTest: %v", err)
			}
			_, _, badLogits, err := gpuRunner.StepVerifyWithIKET(ctx, curTok, nil, len(promptTokens))
			if err != nil {
				t.Fatalf("StepVerifyWithIKET(corrupt final_norm): %v", err)
			}
			if err := restoreNorm(); err != nil {
				t.Fatalf("restoreNorm: %v", err)
			}
			normCaught := 0
			if maxAbsFloat32SliceDiff(cleanLogits, badLogits) > 1e-2 {
				normCaught = 1
			}

			// Planted 4: invert attn -> o_proj timestamps for payload=1 in the GPU IKET trace.
			inverted := cloneIKETTrace(trace)
			attnIdx := slices.Index(inverted.StringTable, RegionAttn)
			oProjIdx := slices.Index(inverted.StringTable, RegionOProj)
			var attnRange, oProjRange *iket.Range
			for i := range inverted.Launches[0].Ranges {
				r := &inverted.Launches[0].Ranges[i]
				if r.PayloadVal == "1" && r.RangeNameIdx == attnIdx {
					attnRange = r
				}
				if r.PayloadVal == "1" && r.RangeNameIdx == oProjIdx {
					oProjRange = r
				}
			}
			if attnRange == nil || oProjRange == nil {
				t.Fatal("failed to locate attn and o_proj ranges for payload=1")
			}
			oProjRange.StartTs = attnRange.StartTs
			oProjRange.EndTs = attnRange.StartTs + 1
			attnRange.StartTs = oProjRange.EndTs + trace.TimerResolutionNs + 100
			if attnRange.EndTs <= attnRange.StartTs {
				attnRange.EndTs = attnRange.StartTs + 100
			}
			_, invViols, err := dag.CheckTraceWithOptions(inverted, iket.DAGCheckOptions{
				Scope:         iket.ScopeBlock,
				PairByPayload: true,
				ToleranceNs:   trace.TimerResolutionNs,
			})
			if err != nil {
				t.Fatalf("inverted CheckTraceWithOptions: %v", err)
			}
			iketCaught := 0
			for _, v := range invViols {
				if v.Kind == iket.ViolationOrdering && v.Source == RegionAttn && v.Target == RegionOProj && v.PayloadVal == "1" {
					iketCaught = 1
					break
				}
			}

			if err := cudaliveness.Assert(
				cudaliveness.Refused{Site: "NewLlamaDecodeMegakernelGPU nil weights", Rejected: refusedNilWeightsErr != nil, Ran: true},
				cudaliveness.Refused{Site: "StepVerify negative pos", Rejected: refusedBadPosErr != nil, Ran: true},
				cudaliveness.Planted{Site: "GPU disable_causal_mask leaks future KV into token m=0", Reported: causalLeakCaught, Ran: true},
				cudaliveness.Planted{Site: "corrupted GPU lm_head_w shifts greedy argmax", Reported: lmHeadCaught, Ran: true},
				cudaliveness.Planted{Site: "corrupted GPU final_norm_w shifts output logits", Reported: normCaught, Ran: true},
				cudaliveness.Planted{Site: "inverted GPU megakernel attn->o_proj for payload=1", Reported: iketCaught, Ran: true},
			); err != nil {
				t.Fatal(err)
			}

			t.Logf("Native LlamaDecodeMegakernel(%s) verified on sm_%d%d: M=4 Accepted=%d %s",
				dtype, major, minor, verifyRes.AcceptedCount, FormatStageBreakdown(summaries))
		})
	}
}

func TestNativeLlama1BFullModelBenchmark(t *testing.T) {
	dev := openNativeCudalayerGate(t)

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("ComputeCapability: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	// Determine reference HBM bandwidth ceiling for the current GPU architecture.
	refBW := GB10MeasuredLDCSGBps
	gpuLabel := "GB10/sm_121a"
	productName := "NVIDIA GB10"
	if major == 8 && minor == 9 {
		refBW = L4MeasuredLDCSGBps
		gpuLabel = "L4/sm_89"
		productName = "NVIDIA L4"
	}
	ceiling, err := cudaroofline.LookupDeviceCeiling(productName, cudaroofline.DeviceResident)
	if err != nil {
		t.Fatalf("LookupDeviceCeiling(%q): %v", productName, err)
	}
	roofModel := cudaroofline.NewModelWithCeiling(ceiling)

	const (
		benchSeqLen = 364
		warmupIters = 3
		benchIters  = 10
	)

	var (
		tpotM1ByDType = make(map[DecodeWeightDType]float64)
		stepM4ByDType = make(map[DecodeWeightDType]float64)
	)

	for _, dtype := range []DecodeWeightDType{WeightDTypeBF16, WeightDTypeFP8} {
		t.Run(string(dtype), func(t *testing.T) {
			cfg := Llama32_1BConfig()
			cfg.WeightDType = dtype
			cfg.MaxSeqLen = 512
			// Scale cooperative CTAs across all SMs (58 CTAs on L4, 48 CTAs on GB10).
			cfg.GridCTAs = 48
			cfg.ThreadsPerCTA = 256

			roofM1, err := cfg.Roofline(benchSeqLen, 1, refBW)
			if err != nil {
				t.Fatalf("Roofline(%s M=1): %v", dtype, err)
			}
			roofM4, err := cfg.Roofline(benchSeqLen, 4, refBW)
			if err != nil {
				t.Fatalf("Roofline(%s M=4): %v", dtype, err)
			}

			runner, err := NewLlamaDecodeMegakernelGPUBenchmark(ctx, dev, cfg)
			if err != nil {
				t.Fatalf("NewLlamaDecodeMegakernelGPUBenchmark(%s): %v", dtype, err)
			}
			defer func() { _ = runner.Close() }()

			// 1. Warmup and benchmark M=1 single-token decode at context length S=364 (pos=363).
			posM1 := benchSeqLen - 1
			for i := 0; i < warmupIters; i++ {
				if _, err := runner.StepDecode(ctx, 11, posM1); err != nil {
					t.Fatalf("warmup StepDecode(%s): %v", dtype, err)
				}
			}
			startM1 := time.Now()
			var lastTok int32
			for i := 0; i < benchIters; i++ {
				lastTok, err = runner.StepDecode(ctx, 11, posM1)
				if err != nil {
					t.Fatalf("bench StepDecode(%s): %v", dtype, err)
				}
			}
			elapsedM1 := time.Since(startM1)
			tpotM1Ms := float64(elapsedM1.Nanoseconds()) / float64(benchIters) / 1e6
			bwM1GBps := float64(roofM1.TotalHBMBytes) / (tpotM1Ms * 1e6)
			pctRoofM1 := (bwM1GBps / refBW) * 100.0

			// 2. Warmup and benchmark M=4 (K=3) multi-token speculative verification at S=364 (pos=360..363).
			posM4 := benchSeqLen - 4
			drafts := []int32{lastTok, lastTok, lastTok}
			for i := 0; i < warmupIters; i++ {
				if _, err := runner.StepVerify(ctx, 11, drafts, posM4); err != nil {
					t.Fatalf("warmup StepVerify(%s M=4): %v", dtype, err)
				}
			}
			startM4 := time.Now()
			var vrM4 VerifyStepResult
			for i := 0; i < benchIters; i++ {
				vrM4, err = runner.StepVerify(ctx, 11, drafts, posM4)
				if err != nil {
					t.Fatalf("bench StepVerify(%s M=4): %v", dtype, err)
				}
			}
			elapsedM4 := time.Since(startM4)
			stepM4Ms := float64(elapsedM4.Nanoseconds()) / float64(benchIters) / 1e6
			effTPOTM4AllAcceptMs := stepM4Ms / 4.0
			effTokPerSecM4AllAccept := 1000.0 / effTPOTM4AllAcceptMs
			effBWM4AllAcceptGBps := float64(roofM1.TotalHBMBytes*4) / (stepM4Ms * 1e6)

			// 3. Collect full 16-layer IKET stage breakdown at S=364, M=4.
			trace, vrIKET, logits, err := runner.StepVerifyWithIKET(ctx, 11, drafts, posM4)
			if err != nil {
				t.Fatalf("StepVerifyWithIKET(%s 1B): %v", dtype, err)
			}
			for i := 0; i < min(64, len(logits)); i++ {
				if math.IsNaN(float64(logits[i])) || math.IsInf(float64(logits[i]), 0) {
					t.Fatalf("logits[%d] = %v, want finite", i, logits[i])
				}
			}
			summaries, err := trace.SummarizeRegions()
			if err != nil {
				t.Fatalf("SummarizeRegions(%s 1B): %v", dtype, err)
			}
			dag, err := LlamaMegakernelIKETDAG()
			if err != nil {
				t.Fatalf("LlamaMegakernelIKETDAG: %v", err)
			}
			edgeSums, viols, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
				Scope:         iket.ScopeBlock,
				PairByPayload: true,
				ToleranceNs:   trace.TimerResolutionNs,
			})
			if err != nil {
				t.Fatalf("CheckTraceWithOptions(%s 1B): %v", dtype, err)
			}
			if len(viols) != 0 {
				t.Fatalf("1B IKET DAG reported %d violations, want 0: %+v", len(viols), viols)
			}
			wantCount := cfg.NumHiddenLayers
			for i, es := range edgeSums {
				if es.Count != wantCount || es.Violations != 0 {
					t.Fatalf("edgeSums[%d] (%s->%s) = %+v, want Count=%d Violations=0",
						i, es.Source, es.Target, es, wantCount)
				}
			}

			// 4. Liveness controls on the full 1B model.
			_, refusedErr := runner.StepDecode(ctx, 11, cfg.MaxSeqLen+10)
			inverted := cloneIKETTrace(trace)
			attnIdx := slices.Index(inverted.StringTable, RegionAttn)
			oProjIdx := slices.Index(inverted.StringTable, RegionOProj)
			var attnRange, oProjRange *iket.Range
			for i := range inverted.Launches[0].Ranges {
				r := &inverted.Launches[0].Ranges[i]
				if r.PayloadVal == "1" && r.RangeNameIdx == attnIdx {
					attnRange = r
				}
				if r.PayloadVal == "1" && r.RangeNameIdx == oProjIdx {
					oProjRange = r
				}
			}
			if attnRange == nil || oProjRange == nil {
				t.Fatal("failed to locate attn and o_proj ranges for payload=1")
			}
			oProjRange.StartTs = attnRange.StartTs
			oProjRange.EndTs = attnRange.StartTs + 1
			attnRange.StartTs = oProjRange.EndTs + trace.TimerResolutionNs + 100
			if attnRange.EndTs <= attnRange.StartTs {
				attnRange.EndTs = attnRange.StartTs + 100
			}
			_, invViols, err := dag.CheckTraceWithOptions(inverted, iket.DAGCheckOptions{
				Scope:         iket.ScopeBlock,
				PairByPayload: true,
				ToleranceNs:   trace.TimerResolutionNs,
			})
			if err != nil {
				t.Fatalf("inverted CheckTraceWithOptions: %v", err)
			}
			plantedCaught := 0
			for _, v := range invViols {
				if v.Kind == iket.ViolationOrdering && v.Source == RegionAttn && v.Target == RegionOProj && v.PayloadVal == "1" {
					plantedCaught = 1
					break
				}
			}
			if err := cudaliveness.Assert(
				cudaliveness.Refused{Site: "1B StepDecode out-of-range pos", Rejected: refusedErr != nil, Ran: true},
				cudaliveness.Planted{Site: "1B inverted GPU attn->o_proj for payload=1", Reported: plantedCaught, Ran: true},
			); err != nil {
				t.Fatal(err)
			}

			tpotM1ByDType[dtype] = tpotM1Ms
			stepM4ByDType[dtype] = stepM4Ms

			coldCheck, err := roofModel.CheckColdBenchmark(cudaroofline.ColdCheckInput{
				Name:              runner.entry,
				BytesPerIter:      roofM1.TotalHBMBytes,
				DistinctBuffers:   cfg.NumHiddenLayers,
				WorkingSetBytes:   roofM1.TotalHBMBytes,
				DurationPerIterNs: tpotM1Ms * 1e6,
			})
			if err != nil {
				t.Fatalf("CheckColdBenchmark(%s): %v", dtype, err)
			}

			t.Logf("Llama-3.2-1B (%s, entry=%s, grid=%dx%d, %s, sm_%d%d, S=%d): HBM/step=%.2f MB roofline_M1=%.3f ms (%.1f GB/s) | M=1 measured=%.3f ms/tok (%.1f tok/s, %.1f GB/s = %.1f%% of __ldcs) | ColdCheck: %s | M=4 step=%.3f ms -> effective TPOT(M=4)=%.3f ms/tok (%.1f tok/s, %.1f GB/s effective, roofline_M4=%.3f ms/tok) | Accepted=%d | IKET: %s",
				dtype, runner.entry, runner.cfg.GridCTAs, runner.cfg.ThreadsPerCTA, gpuLabel, major, minor, benchSeqLen,
				float64(roofM1.TotalHBMBytes)/1e6,
				roofM1.SingleTokenTPOTMs, refBW,
				tpotM1Ms, 1000.0/tpotM1Ms, bwM1GBps, pctRoofM1,
				coldCheck.Format,
				stepM4Ms, effTPOTM4AllAcceptMs, effTokPerSecM4AllAccept, effBWM4AllAcceptGBps, roofM4.VerifyEffectiveTPOTMs,
				vrIKET.AcceptedCount,
				FormatStageBreakdown(summaries),
			)
			_ = vrM4
		})
	}

	if bf16M1, ok1 := tpotM1ByDType[WeightDTypeBF16]; ok1 {
		if fp8M1, ok2 := tpotM1ByDType[WeightDTypeFP8]; ok2 && fp8M1 > 0 {
			bf16M4 := stepM4ByDType[WeightDTypeBF16]
			fp8M4 := stepM4ByDType[WeightDTypeFP8]
			t.Logf("Llama-3.2-1B (%s, sm_%d%d, S=%d) measured fp8/bf16 speedup ratio: M=1 %.3fx (bf16=%.3f ms/tok vs fp8=%.3f ms/tok) | M=4 %.3fx (bf16=%.3f ms/step vs fp8=%.3f ms/step)",
				gpuLabel, major, minor, benchSeqLen,
				bf16M1/fp8M1, bf16M1, fp8M1,
				bf16M4/fp8M4, bf16M4, fp8M4,
			)
		}
	}
}
