package attn

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	nnspec "github.com/tmc/lib/nvidia/x/nn/spec"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestLlama32_1BRoofline(t *testing.T) {
	cfg := Llama32_1BConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Llama32_1BConfig.Validate: %v", err)
	}
	if cfg.WeightDType != WeightDTypeBF16 {
		t.Fatalf("default WeightDType = %q, want %q", cfg.WeightDType, WeightDTypeBF16)
	}

	const (
		contextLen     = 364
		wantLayerBytes = 121_643_008
		wantAllLayers  = 1_946_288_128
		wantLMHead     = 525_336_576
		wantFinalNorm  = 4_096
		wantBF16Weight = 2_471_628_800
		wantKVBytes    = 11_927_552
		wantBF16Total  = 2_483_556_352
		wantFP8Weight  = 1_235_881_984
		wantFP8Total   = 1_247_809_536
	)

	// The read rates are the measured device-resident ceilings cudaroofline
	// records for each product.
	l4ReadGBps := measuredReadGBps(t, "NVIDIA L4")
	gb10ReadGBps := measuredReadGBps(t, "NVIDIA GB10")

	// 1. L4 bf16 single-token roofline (c=1, S=364, M=1).
	l4BF16, err := cfg.Roofline(contextLen, 1, l4ReadGBps)
	if err != nil {
		t.Fatalf("Roofline(L4 bf16): %v", err)
	}
	if l4BF16.LayerWeightBytes != wantLayerBytes {
		t.Fatalf("LayerWeightBytes = %d, want %d", l4BF16.LayerWeightBytes, wantLayerBytes)
	}
	if l4BF16.AllLayersWeightBytes != wantAllLayers {
		t.Fatalf("AllLayersWeightBytes = %d, want %d", l4BF16.AllLayersWeightBytes, wantAllLayers)
	}
	if l4BF16.LMHeadWeightBytes != wantLMHead {
		t.Fatalf("LMHeadWeightBytes = %d, want %d", l4BF16.LMHeadWeightBytes, wantLMHead)
	}
	if l4BF16.FinalNormBytes != wantFinalNorm {
		t.Fatalf("FinalNormBytes = %d, want %d", l4BF16.FinalNormBytes, wantFinalNorm)
	}
	if l4BF16.TotalWeightBytes != wantBF16Weight {
		t.Fatalf("TotalWeightBytes = %d, want %d", l4BF16.TotalWeightBytes, wantBF16Weight)
	}
	if l4BF16.KVCacheBytes != wantKVBytes {
		t.Fatalf("KVCacheBytes = %d, want %d", l4BF16.KVCacheBytes, wantKVBytes)
	}
	if l4BF16.TotalHBMBytes != wantBF16Total {
		t.Fatalf("TotalHBMBytes = %d, want %d", l4BF16.TotalHBMBytes, wantBF16Total)
	}
	if math.Abs(l4BF16.SingleTokenTPOTMs-9.4937) > 1e-3 {
		t.Fatalf("L4 SingleTokenTPOTMs = %.4f, want 9.4937", l4BF16.SingleTokenTPOTMs)
	}
	if math.Abs(l4BF16.SingleTokenTokPerSec-105.3328) > 1e-2 {
		t.Fatalf("L4 SingleTokenTokPerSec = %.4f, want 105.3328", l4BF16.SingleTokenTokPerSec)
	}

	// 2. GB10 bf16 single-token roofline (c=1, S=364, M=1).
	gb10BF16, err := cfg.Roofline(contextLen, 1, gb10ReadGBps)
	if err != nil {
		t.Fatalf("Roofline(GB10 bf16): %v", err)
	}
	if math.Abs(gb10BF16.SingleTokenTPOTMs-10.3654) > 1e-3 {
		t.Fatalf("GB10 SingleTokenTPOTMs = %.4f, want 10.3654", gb10BF16.SingleTokenTPOTMs)
	}
	if math.Abs(gb10BF16.SingleTokenTokPerSec-96.4746) > 1e-2 {
		t.Fatalf("GB10 SingleTokenTokPerSec = %.4f, want 96.4746", gb10BF16.SingleTokenTokPerSec)
	}

	// 3. M=K+1=4 multi-token speculative verification amortization.
	l4M4, err := cfg.Roofline(contextLen, 4, l4ReadGBps)
	if err != nil {
		t.Fatalf("Roofline(L4 bf16 M=4): %v", err)
	}
	if math.Abs(l4M4.VerifyEffectiveTPOTMs-l4BF16.SingleTokenTPOTMs/4.0) > 1e-6 {
		t.Fatalf("VerifyEffectiveTPOTMs = %.6f, want %.6f", l4M4.VerifyEffectiveTPOTMs, l4BF16.SingleTokenTPOTMs/4.0)
	}
	if math.Abs(l4M4.VerifyEffectiveTokPerSec-l4BF16.SingleTokenTokPerSec*4.0) > 1e-4 {
		t.Fatalf("VerifyEffectiveTokPerSec = %.4f, want %.4f", l4M4.VerifyEffectiveTokPerSec, l4BF16.SingleTokenTokPerSec*4.0)
	}

	// 4. FP8 (e4m3) weight mode roofline strictly labelled "fp8".
	fp8Cfg := cfg
	fp8Cfg.WeightDType = WeightDTypeFP8
	l4FP8, err := fp8Cfg.Roofline(contextLen, 1, l4ReadGBps)
	if err != nil {
		t.Fatalf("Roofline(L4 fp8): %v", err)
	}
	if l4FP8.WeightDType != WeightDTypeFP8 {
		t.Fatalf("l4FP8.WeightDType = %q, want %q", l4FP8.WeightDType, WeightDTypeFP8)
	}
	if l4FP8.TotalWeightBytes != wantFP8Weight {
		t.Fatalf("fp8 TotalWeightBytes = %d, want %d", l4FP8.TotalWeightBytes, wantFP8Weight)
	}
	if l4FP8.TotalHBMBytes != wantFP8Total {
		t.Fatalf("fp8 TotalHBMBytes = %d, want %d", l4FP8.TotalHBMBytes, wantFP8Total)
	}
	if math.Abs(l4FP8.SingleTokenTPOTMs-4.7699) > 1e-3 {
		t.Fatalf("L4 fp8 SingleTokenTPOTMs = %.4f, want 4.7699", l4FP8.SingleTokenTPOTMs)
	}

	// 5. Refusal controls on invalid configs and parameters.
	badCases := []struct {
		name string
		fn   func() error
	}{
		{"zero hidden", func() error {
			c := cfg
			c.HiddenSize = 0
			return c.Validate()
		}},
		{"unaligned hidden", func() error {
			c := cfg
			c.HiddenSize = 24
			return c.Validate()
		}},
		{"odd head dim", func() error {
			c := cfg
			c.HeadDim = 33
			return c.Validate()
		}},
		{"head dim above 128", func() error {
			c := cfg
			c.HeadDim = 256
			return c.Validate()
		}},
		{"bad kv heads", func() error {
			c := cfg
			c.NumKeyValueHeads = 7
			return c.Validate()
		}},
		{"bad dtype", func() error {
			c := cfg
			c.WeightDType = "int3"
			return c.Validate()
		}},
		{"bad threads per CTA", func() error {
			c := cfg
			c.ThreadsPerCTA = 96
			return c.Validate()
		}},
		{"negative seqLen", func() error {
			_, err := cfg.Roofline(-1, 1, l4ReadGBps)
			return err
		}},
		{"zero verifyM", func() error {
			_, err := cfg.Roofline(contextLen, 0, l4ReadGBps)
			return err
		}},
		{"excess verifyM", func() error {
			_, err := cfg.Roofline(contextLen, 32, l4ReadGBps)
			return err
		}},
		{"zero hbmBandwidthGBps", func() error {
			_, err := cfg.Roofline(contextLen, 1, 0)
			return err
		}},
	}
	for _, tc := range badCases {
		if err := tc.fn(); err == nil {
			t.Fatalf("case %q: expected error, got nil", tc.name)
		}
	}
}

func smallLlamaTestConfig(dtype DecodeWeightDType) LlamaDecodeConfig {
	return LlamaDecodeConfig{
		HiddenSize:        64,
		IntermediateSize:  128,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           16,
		VocabSize:         96,
		MaxSeqLen:         64,
		PageSize:          16,
		RMSNormEps:        1e-5,
		RoPETheta:         500000.0,
		RoPEScaling: LlamaRoPEScaling{
			Factor:         32.0,
			LowFreqFactor:  1.0,
			HighFreqFactor: 4.0,
			OrigMaxPos:     8192,
		},
		TieWordEmbeddings: true,
		WeightDType:       dtype,
		FP8Scale:          1.0,
		GridCTAs:          2,
		ThreadsPerCTA:     64,
	}
}

func TestLlamaDecodeMegakernelHostEmuParityAndIKET(t *testing.T) {
	cfg := smallLlamaTestConfig(WeightDTypeBF16)

	src, entry, err := LlamaDecodeMegakernelSource(cfg)
	if err != nil {
		t.Fatalf("LlamaDecodeMegakernelSource: %v", err)
	}
	if entry != "Llama1BDecodeMegakernel" {
		t.Fatalf("entry = %q, want Llama1BDecodeMegakernel", entry)
	}
	fp8Src, fp8Entry, err := LlamaDecodeMegakernelSource(smallLlamaTestConfig(WeightDTypeFP8))
	if err != nil {
		t.Fatalf("LlamaDecodeMegakernelSource(fp8): %v", err)
	}
	if fp8Entry != "llama1b_decode_megakernel_fp8" {
		t.Fatalf("fp8 entry = %q, want llama1b_decode_megakernel_fp8", fp8Entry)
	}
	if !strings.Contains(fp8Src, "cvt.rn.f16x2.e4m3x2") {
		t.Fatalf("fp8 megakernel source missing hardware cvt.rn.f16x2.e4m3x2 conversion")
	}
	for _, want := range []string{
		`#include "cudaprofile.cuh"`,
		`#include "iket.cuh"`,
		"iket_range_start",
		"iket_range_end",
		"iket_mark",
		"spec_verify_greedy",
		"mk_spec_verify_greedy_i32",
		"disable_causal_mask",
	} {
		if !strings.Contains(src, want) {
			t.Fatalf("megakernel source missing %q", want)
		}
	}

	weights, err := NewSyntheticLlamaModelWeights(cfg, 42)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaModelWeights: %v", err)
	}
	refStep, err := NewLlamaCPUReference(cfg, weights)
	if err != nil {
		t.Fatalf("NewLlamaCPUReference: %v", err)
	}

	// 1. Multi-step M=1 greedy decode parity across 3 sequential positions.
	promptTokens := []int32{5, 12, 29}
	var kCache, vCache []float32
	var curTok int32
	for pos, tok := range promptTokens {
		cpuNext, cpuLogits, err := refStep.StepDecode(tok, pos)
		if err != nil {
			t.Fatalf("refStep.StepDecode(pos=%d): %v", pos, err)
		}
		var gpuRes VerifyStepResult
		var gpuLogits []float32
		_, gpuRes, gpuLogits, kCache, vCache, err = TraceLlamaDecodeMegakernelHostEmu(
			context.Background(), cfg, weights, tok, nil, pos, kCache, vCache,
		)
		if errors.Is(err, nnhostemu.ErrNoCompiler) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatalf("TraceLlamaDecodeMegakernelHostEmu(pos=%d): %v", pos, err)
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

	// Capture M=1 logits at pos=3 for 0-ULP comparison against M=4 token 0.
	_, _, m1LogitsAtPos3, _, _, err := TraceLlamaDecodeMegakernelHostEmu(
		context.Background(), cfg, weights, curTok, nil, len(promptTokens), slices.Clone(kCache), slices.Clone(vCache),
	)
	if err != nil {
		t.Fatalf("TraceLlamaDecodeMegakernelHostEmu(M=1 at pos=3): %v", err)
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

	// 2. M = K + 1 = 4 multi-token speculative verification paired with nnspec.NgramDrafter.
	drafter := nnspec.NewNgramDrafter(3)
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

	trace, verifyRes, m4Logits, _, _, err := TraceLlamaDecodeMegakernelHostEmu(
		context.Background(), cfg, weights, curTok, drafted, len(promptTokens), slices.Clone(kCache), slices.Clone(vCache),
	)
	if err != nil {
		t.Fatalf("TraceLlamaDecodeMegakernelHostEmu(M=4 all-accept): %v", err)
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

	// 3. Rejection control: corrupt drafted[1] so draft token 1 mismatches target[1].
	corruptDrafts := []int32{
		greedyTargets[0],
		(greedyTargets[1] + 1) % int32(cfg.VocabSize),
		greedyTargets[2],
	}
	_, rejectRes, _, _, _, err := TraceLlamaDecodeMegakernelHostEmu(
		context.Background(), cfg, weights, curTok, corruptDrafts, len(promptTokens), slices.Clone(kCache), slices.Clone(vCache),
	)
	if err != nil {
		t.Fatalf("TraceLlamaDecodeMegakernelHostEmu(M=4 reject at 1): %v", err)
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
			t.Fatalf("region %q missing from SummarizeRegions: %+v", name, summaries)
		}
		if s.Ranges != wantEventsPerStage {
			t.Fatalf("region %q Ranges = %d, want %d", name, s.Ranges, wantEventsPerStage)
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

	// 5. Refused + Planted controls (including disable_causal_mask leakage) verified via cudatest.Assert.
	_, _, _, _, _, refusedErr := TraceLlamaDecodeMegakernelHostEmu(
		context.Background(), cfg, weights, 0, nil, -1, nil, nil,
	)

	_, _, leakLogits, _, _, err := traceLlamaDecodeMegakernelHostEmu(
		context.Background(), cfg, weights, curTok, drafted, len(promptTokens), slices.Clone(kCache), slices.Clone(vCache), hostEmuOptions{disableCausalMask: true},
	)
	if err != nil {
		t.Fatalf("traceLlamaDecodeMegakernelHostEmu(disable_causal_mask=true): %v", err)
	}
	causalLeakCaught := 0
	if maxAbsFloat32SliceDiff(leakLogits[:cfg.VocabSize], m1LogitsAtPos3) > 1e-4 {
		causalLeakCaught = 1
	}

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
		t.Fatal("failed to find attn and o_proj ranges for payload=1")
	}
	oProjRange.StartTs = attnRange.StartTs
	oProjRange.EndTs = attnRange.StartTs + 1
	attnRange.StartTs = oProjRange.EndTs + 10
	if attnRange.EndTs <= attnRange.StartTs {
		attnRange.EndTs = attnRange.StartTs + 10
	}
	_, invViols, err := dag.CheckTraceWithOptions(inverted, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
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
	if err := cudatest.Assert(
		cudatest.Refused{Site: "TraceLlamaDecodeMegakernelHostEmu negative basePos", Rejected: refusedErr != nil, Ran: true},
		cudatest.Planted{Site: "disable_causal_mask leaks future KV into token m=0", Reported: causalLeakCaught, Ran: true},
		cudatest.Planted{Site: "inverted megakernel attn->o_proj for payload=1", Reported: plantedCaught, Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}

func TestLlamaDecodeMegakernelFP8HostEmu(t *testing.T) {
	cfg := smallLlamaTestConfig(WeightDTypeFP8)
	weights, err := NewSyntheticLlamaModelWeights(cfg, 99)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaModelWeights(fp8): %v", err)
	}
	ref, err := NewLlamaCPUReference(cfg, weights)
	if err != nil {
		t.Fatalf("NewLlamaCPUReference(fp8): %v", err)
	}

	tokens := []int32{3, 17, 44}
	var kCache, vCache []float32
	for pos, tok := range tokens {
		cpuNext, cpuLogits, err := ref.StepDecode(tok, pos)
		if err != nil {
			t.Fatalf("fp8 StepDecode(pos=%d): %v", pos, err)
		}
		var trace *iket.Trace
		var gpuRes VerifyStepResult
		var gpuLogits []float32
		trace, gpuRes, gpuLogits, kCache, vCache, err = TraceLlamaDecodeMegakernelHostEmu(
			context.Background(), cfg, weights, tok, nil, pos, kCache, vCache,
		)
		if errors.Is(err, nnhostemu.ErrNoCompiler) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatalf("fp8 TraceLlamaDecodeMegakernelHostEmu(pos=%d): %v", pos, err)
		}
		if gpuRes.NextTokenID != cpuNext {
			t.Fatalf("fp8 pos=%d NextTokenID = %d, want %d", pos, gpuRes.NextTokenID, cpuNext)
		}
		maxDiff := maxAbsFloat32SliceDiff(gpuLogits, cpuLogits)
		if maxDiff > 1e-4 {
			t.Fatalf("fp8 pos=%d max logit diff = %g, want <= 1e-4", pos, maxDiff)
		}
		dag, err := LlamaMegakernelIKETDAG()
		if err != nil {
			t.Fatalf("LlamaMegakernelIKETDAG: %v", err)
		}
		_, viols, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
			Scope:         iket.ScopeBlock,
			PairByPayload: true,
		})
		if err != nil || len(viols) != 0 {
			t.Fatalf("fp8 pos=%d IKET DAG check: err=%v viols=%+v", pos, err, viols)
		}
	}
}

func TestLlamaDecodeMegakernelClosedGateControl(t *testing.T) {
	closedEnv := func(string) string { return "" }
	if err := checkLlamaNativeGateEnv(closedEnv); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed gate err = %v, want %v", err, cuda.ErrHardwarePending)
	}

	spoofedEnv := func(k string) string {
		switch k {
		case "CUDALAYER_NATIVE_TEST":
			return "1"
		case "GPU_LOCK_HELD":
			return "1"
		default:
			return ""
		}
	}
	if err := checkLlamaNativeGateEnv(spoofedEnv); !errors.Is(err, lock.ErrNotInherited) {
		t.Fatalf("spoofed GPU_LOCK_HELD=1 err = %v, want %v", err, lock.ErrNotInherited)
	}
}

func checkLlamaNativeGateEnv(getenv func(string) string) error {
	if getenv("CUDALAYER_NATIVE_TEST") != "1" && getenv("CUDA_LAYER_NATIVE") != "1" {
		return cuda.ErrHardwarePending
	}
	_, err := lock.Inherited(getenv)
	return err
}

func maxAbsFloat32SliceDiff(a, b []float32) float64 {
	var maxDiff float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	return maxDiff
}

// TestLlamaDecodeMegakernelLaunchBounds checks that a block wider than 256
// threads, which can need more registers than the SM has, is compiled with
// a launch bound of its width and one block per SM, and that a block of up
// to 256, which fits at any register count, is left unbounded.
func TestLlamaDecodeMegakernelLaunchBounds(t *testing.T) {
	canonical := Llama32_1BConfig()
	unset := canonical
	unset.ThreadsPerCTA = 0
	wide := canonical
	wide.ThreadsPerCTA = 512
	widest := canonical
	widest.ThreadsPerCTA = 1024
	tests := []struct {
		name  string
		cfg   LlamaDecodeConfig
		block int
		bound bool
	}{
		{"canonical", canonical, 256, false},
		{"unset", unset, 128, false},
		{"small", smallLlamaTestConfig(WeightDTypeFP8), 64, false},
		{"wide", wide, 512, true},
		{"widest", widest, 1024, true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			src, entry, err := LlamaDecodeMegakernelSource(test.cfg)
			if err != nil {
				t.Fatal(err)
			}
			if got := test.cfg.withDefaults().ThreadsPerCTA; got != test.block {
				t.Fatalf("launch block = %d, want %d", got, test.block)
			}
			want := fmt.Sprintf(`extern "C" __global__ void %s(`, entry)
			if test.bound {
				want = fmt.Sprintf(`extern "C" __global__ void __launch_bounds__(%d, 1) %s(`, test.block, entry)
			}
			n := strings.Count(src, "__launch_bounds__")
			if !strings.Contains(src, want) || n != map[bool]int{false: 0, true: 1}[test.bound] {
				t.Errorf("source has %d __launch_bounds__ and no %q", n, want)
			}
		})
	}
}

// measuredReadGBps returns the device-resident memory ceiling cudaroofline
// records for product, which must be a measurement.
func measuredReadGBps(t *testing.T, product string) float64 {
	t.Helper()
	c, err := diag.LookupDeviceCeiling(product, diag.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	if c.MemoryProvenance != diag.Measured {
		t.Fatalf("%s memory ceiling is %s, want measured", product, c.MemoryProvenance)
	}
	return c.PeakMemoryGBps
}

func TestLlama1BMegakernelTileReadySource(t *testing.T) {
	base := Llama32_1BConfig()

	// Refusal control: TileReadySysScope without TileReadySync must fail validation.
	bad := base
	bad.TileReadySysScope = true
	if err := bad.Validate(); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("TileReadySysScope without TileReadySync: err = %v, want %v", err, ErrInvalidConfig)
	}

	// Default config preserves grid-sync mode and zero spin limit.
	defSrc, _, err := LlamaDecodeMegakernelSource(base)
	if err != nil {
		t.Fatalf("LlamaDecodeMegakernelSource(default): %v", err)
	}
	for _, want := range []string{
		"#define MEGA_TILE_READY_SYNC 0",
		"#define MEGA_TILE_SYS false",
		"#define MEGA_SPIN_LIMIT 0ull",
	} {
		if !strings.Contains(defSrc, want) {
			t.Fatalf("default source missing %q", want)
		}
	}

	// Tile-ready GPU scope with default spin limit.
	gpuCfg := base
	gpuCfg.TileReadySync = true
	gpuSrc, _, err := LlamaDecodeMegakernelSource(gpuCfg)
	if err != nil {
		t.Fatalf("LlamaDecodeMegakernelSource(tile-ready gpu): %v", err)
	}
	for _, want := range []string{
		"#define MEGA_TILE_READY_SYNC 1",
		"#define MEGA_TILE_SYS false",
		fmt.Sprintf("#define MEGA_SPIN_LIMIT %dull", DefaultSpinLimit),
		"fence.acq_rel.gpu;",
		"fence.acq_rel.sys;",
		"ld.acquire.gpu.global.u64",
		"ld.acquire.sys.global.u64",
		"atomicMax(slot, (unsigned long long)epoch << 32);",
		"atomicAdd(slot, (unsigned long long)n);",
		"STEPDESC_ABORT_SPIN_EXHAUSTED",
		"STEPDESC_ABORT_DEADLINE",
		"eg_wait_ge<SYS>(slot, want, eg_now_ns() + MEGA_SYNC_BUDGET_NS, abort, MEGA_SPIN_LIMIT)",
		"mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM",
		"mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM",
		"mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD",
		"mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD",
		"mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_QKV",
		"mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_ROPE",
		"mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_ATTN",
		"mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_OPROJ",
		"mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_GATE_UP",
		"mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_DOWN",
	} {
		if !strings.Contains(gpuSrc, want) {
			t.Fatalf("tile-ready gpu source missing %q", want)
		}
	}
	for _, forbidden := range []string{
		"while (true)",
		"while (1)",
		"for (;;)",
		"for ( ; ; )",
	} {
		if strings.Contains(gpuSrc, forbidden) {
			t.Fatalf("tile-ready source contains unbounded spin loop %q", forbidden)
		}
	}

	// Tile-ready SYS scope with explicit spin limit.
	sysCfg := base
	sysCfg.TileReadySync = true
	sysCfg.TileReadySysScope = true
	sysCfg.SpinLimit = 1024
	sysSrc, _, err := LlamaDecodeMegakernelSource(sysCfg)
	if err != nil {
		t.Fatalf("LlamaDecodeMegakernelSource(tile-ready sys): %v", err)
	}
	for _, want := range []string{
		"#define MEGA_TILE_READY_SYNC 1",
		"#define MEGA_TILE_SYS true",
		"#define MEGA_SPIN_LIMIT 1024ull",
	} {
		if !strings.Contains(sysSrc, want) {
			t.Fatalf("tile-ready sys source missing %q", want)
		}
	}
}

func TestLlama1BMegakernelTileReadyHostEmu(t *testing.T) {
	if _, err := nnhostemu.Compiler(); err != nil {
		t.Skip(err)
	}

	cfg := smallLlamaTestConfig(WeightDTypeBF16)
	cfg.TileReadySync = true
	cfg.SpinLimit = 4096

	weights, err := NewSyntheticLlamaModelWeights(cfg, 42)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaModelWeights: %v", err)
	}
	ref, err := NewLlamaCPUReference(cfg, weights)
	if err != nil {
		t.Fatalf("NewLlamaCPUReference: %v", err)
	}

	// 1. M=1 greedy parity and IKET DAG verification with tile-ready sync.
	cpuNext, cpuLogits, err := ref.StepDecode(5, 0)
	if err != nil {
		t.Fatalf("ref.StepDecode: %v", err)
	}
	trace, res, gotLogits, _, _, err := TraceLlamaDecodeMegakernelHostEmu(
		context.Background(), cfg, weights, 5, nil, 0, nil, nil,
	)
	if err != nil {
		t.Fatalf("TraceLlamaDecodeMegakernelHostEmu(tile-ready): %v", err)
	}
	if res.NextTokenID != cpuNext {
		t.Fatalf("tile-ready NextTokenID = %d, want %d", res.NextTokenID, cpuNext)
	}
	if d := maxAbsFloat32SliceDiff(gotLogits, cpuLogits); d > 1e-4 {
		t.Fatalf("tile-ready max logit diff = %g, want <= 1e-4", d)
	}
	dag, err := LlamaMegakernelIKETDAG()
	if err != nil {
		t.Fatalf("LlamaMegakernelIKETDAG: %v", err)
	}
	if _, viols, err := dag.CheckTraceWithOptions(trace, iket.DAGCheckOptions{
		Scope:         iket.ScopeBlock,
		PairByPayload: true,
	}); err != nil || len(viols) != 0 {
		t.Fatalf("tile-ready IKET DAG check: err=%v viols=%+v", err, viols)
	}

	// 2. Bounded spin-abort control: with 2 CTAs on sequential hostemu and
	// SpinLimit=64, CTA 0 must abort with ErrSpinExhausted rather than hang.
	spinCfg := cfg
	spinCfg.SpinLimit = 64
	_, abortRes, abortLogits, _, _, err := traceLlamaDecodeMegakernelHostEmu(
		context.Background(), spinCfg, weights, 5, nil, 0, nil, nil, hostEmuOptions{gridCTAs: 2},
	)
	var ae *AbortError
	if !errors.As(err, &ae) || ae.Cause != mega.AbortSpinExhausted {
		t.Fatalf("spin-abort err = %v, want *AbortError with cause %d", err, mega.AbortSpinExhausted)
	}
	if !errors.Is(err, ErrSpinExhausted) {
		t.Fatalf("errors.Is(%v, ErrSpinExhausted) = false, want true", err)
	}
	if ae.Barrier != "embed" || ae.Layer != -1 || ae.Epoch != 1 || ae.Arrived != 1 || !slices.Equal(ae.Missing, []BarrierCTA{{1, 0}}) {
		t.Fatalf("spin-abort details = %+v, want barrier=embed layer=-1 epoch=1 arrived=1 missing=[{1 0}]", ae)
	}
	if abortRes.AcceptedCount != 0 || abortRes.NewPos != 0 {
		t.Fatalf("after spin-abort AcceptedCount=%d NewPos=%d, want 0, 0", abortRes.AcceptedCount, abortRes.NewPos)
	}
	for i, v := range abortLogits {
		if v != 0 {
			t.Fatalf("after spin-abort logits[%d] = %g, want 0", i, v)
		}
	}
}
