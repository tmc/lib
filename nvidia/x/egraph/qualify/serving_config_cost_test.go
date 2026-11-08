package qualify

import (
	"math"
	"testing"
)

func TestServingConfigCostModelLevels(t *testing.T) {
	spec := HardwareSpecParams{
		Device:               "NVIDIA GB10",
		PeakBandwidthGBs:     273.0,
		PeakTFLOPS:           62.0,
		L2CacheBytes:         24 << 20,
		VRAMBytes:            16 << 30,
		NumLayers:            16,
		HiddenSize:           2048,
		IntermediateSize:     8192,
		NumAttentionHeads:    32,
		NumKeyValueHeads:     8,
		HeadDim:              64,
		VocabSize:            128256,
		WeightBytesPerParam:  2.0,
		MeanISL:              256,
		MeanOSL:              128,
		ActiveBatch:          8,
		SpecAcceptanceAlpha:  0.75,
		MaxGapRatioThreshold: 0.12,
	}

	cm := NewServingConfigCostModel(spec)

	err := cm.SetMicrobenchmarks(OpMicrobenchmarks{
		MeasuredCeiling: Ceiling{
			Device:       "NVIDIA GB10",
			BandwidthGBs: 239.6,
			FLOPS:        51.4e12,
		},
		ReferenceBatch:        8,
		RMSNormNsPerLayer:     14_000,
		QKVGemmNsPerLayer:     82_000,
		RoPEAttnNsPerLayer:    68_000,
		OProjGemmNsPerLayer:   54_000,
		MLPGateUpSwiGLUNs:     210_000,
		MLPDownGemmNs:         105_000,
		LMHeadGemmNs:          1_420_000,
		GraphReplayOverheadNs: 18_000,
		EagerLaunchOverheadNs: 4_200,
	})
	if err != nil {
		t.Fatalf("SetMicrobenchmarks: %v", err)
	}

	cfgOptimal := ServingConfigTuple{
		Name:             "cfg_optimal_graph_spec2",
		BatchCap:         8,
		PrefillChunkSize: 512,
		KVPageSize:       16,
		GraphBuckets:     []int{1, 2, 4, 8, 16, 24, 32},
		SpecDecodeK:      2,
	}
	cfgPaddedGap := ServingConfigTuple{
		Name:             "cfg_coarse_buckets_gap",
		BatchCap:         8,
		PrefillChunkSize: 256,
		KVPageSize:       16,
		GraphBuckets:     []int{1, 64}, // 24 rows pads to 64 (62.5% waste)
		SpecDecodeK:      2,
	}
	cfgUncaptured := ServingConfigTuple{
		Name:             "cfg_uncaptured_eager",
		BatchCap:         8,
		PrefillChunkSize: 256,
		KVPageSize:       8,
		GraphBuckets:     []int{1, 2, 4, 8}, // 24 rows exceeds max bucket 8 -> eager fallback
		SpecDecodeK:      2,
	}

	// Score cfgOptimal at Level 1 and Level 2, then record Level 3 E2E within 3% of Level 2.
	s1Opt, err := cm.Score(cfgOptimal, EstimateLevelHardwareSpec)
	if err != nil {
		t.Fatalf("Score(L1, cfgOptimal): %v", err)
	}
	s2Opt, err := cm.Score(cfgOptimal, EstimateLevelMeasuredMicrobench)
	if err != nil {
		t.Fatalf("Score(L2, cfgOptimal): %v", err)
	}
	cm.RecordE2E(cfgOptimal, E2EMeasurement{
		DecodeStepNs:   s2Opt.DecodeStepNs * 1.03,
		PrefillChunkNs: s2Opt.PrefillChunkNs * 1.02,
	})
	s3Opt, err := cm.Score(cfgOptimal, EstimateLevelMeasuredE2E)
	if err != nil {
		t.Fatalf("Score(L3, cfgOptimal): %v", err)
	}

	// Verify Level 2 is closer to Level 3 than Level 1 is.
	l1Err := math.Abs(s1Opt.DecodeStepNs - s3Opt.DecodeStepNs)
	l2Err := math.Abs(s2Opt.DecodeStepNs - s3Opt.DecodeStepNs)
	if !(l2Err < l1Err) {
		t.Errorf("expected L2 error (%.0f ns) < L1 error (%.0f ns) vs L3 E2E (%.0f ns)",
			l2Err, l1Err, s3Opt.DecodeStepNs)
	}
	if s3Opt.AgentTargetFlagged {
		t.Errorf("well-matched cfgOptimal (gap %.2f%%) should not be flagged as agent target",
			s3Opt.MicroToE2EGapRatio*100)
	}

	// Record a large E2E gap (+34%) on cfgPaddedGap and (+28%) on cfgUncaptured, and verify
	// both are flagged as agent targets with actionable diagnoses.
	s2Gap, err := cm.Score(cfgPaddedGap, EstimateLevelMeasuredMicrobench)
	if err != nil {
		t.Fatalf("Score(L2, cfgPaddedGap): %v", err)
	}
	cm.RecordE2E(cfgPaddedGap, E2EMeasurement{
		DecodeStepNs:   s2Gap.DecodeStepNs * 1.34,
		PrefillChunkNs: s2Gap.PrefillChunkNs * 1.15,
	})
	s3Gap, err := cm.Score(cfgPaddedGap, EstimateLevelMeasuredE2E)
	if err != nil {
		t.Fatalf("Score(L3, cfgPaddedGap): %v", err)
	}
	if !s3Gap.AgentTargetFlagged {
		t.Fatalf("expected cfgPaddedGap (gap=%.2f%%) to be flagged as agent target", s3Gap.MicroToE2EGapRatio*100)
	}
	if s3Gap.DominantGapSource != "cuda_graph_bucket_padding_waste" || s3Gap.RecommendedAgentAction == "" {
		t.Errorf("unexpected gap classification for cfgPaddedGap: source=%q action=%q",
			s3Gap.DominantGapSource, s3Gap.RecommendedAgentAction)
	}

	s2Uncap, err := cm.Score(cfgUncaptured, EstimateLevelMeasuredMicrobench)
	if err != nil {
		t.Fatalf("Score(L2, cfgUncaptured): %v", err)
	}
	cm.RecordE2E(cfgUncaptured, E2EMeasurement{
		DecodeStepNs:   s2Uncap.DecodeStepNs * 1.28,
		PrefillChunkNs: s2Uncap.PrefillChunkNs * 1.10,
	})
	s3Uncap, err := cm.Score(cfgUncaptured, EstimateLevelMeasuredE2E)
	if err != nil {
		t.Fatalf("Score(L3, cfgUncaptured): %v", err)
	}
	if !s3Uncap.AgentTargetFlagged || s3Uncap.DominantGapSource != "uncaptured_eager_stream_launch_bubble" {
		t.Errorf("expected uncaptured_eager_stream_launch_bubble for cfgUncaptured, got flagged=%v source=%q",
			s3Uncap.AgentTargetFlagged, s3Uncap.DominantGapSource)
	}

	ranked, err := cm.RankConfigs([]ServingConfigTuple{cfgUncaptured, cfgPaddedGap, cfgOptimal}, EstimateLevelMeasuredE2E)
	if err != nil {
		t.Fatalf("RankConfigs: %v", err)
	}
	if ranked[0].Config.Name != cfgOptimal.Name {
		t.Errorf("RankConfigs[0] = %s, want %s", ranked[0].Config.Name, cfgOptimal.Name)
	}
	for i, r := range ranked {
		t.Logf("rank %d | %s | level=%s | decode_ms=%.2f | tpot_ms=%.2f | tok/s=%.1f | gap=%+.1f%% | target=%v (%s)",
			i+1, r.Config.Name, r.Level, r.DecodeStepNs/1e6, r.EffectiveTPOTMs, r.EstimatedTokPerSec,
			r.MicroToE2EGapRatio*100, r.AgentTargetFlagged, r.DominantGapSource)
	}
}
