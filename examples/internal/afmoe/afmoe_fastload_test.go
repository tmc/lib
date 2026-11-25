package afmoe

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

func TestAfmoeRankFilteredTensorPlan(t *testing.T) {
	// 1. Verify AfmoeStagingRing 64 KiB page alignment and deterministic FIFO reuse.
	ring, err := NewAfmoeStagingRing(4, 128<<10)
	if err != nil {
		t.Fatalf("NewAfmoeStagingRing: %v", err)
	}
	if ring.NumBuffers() != 4 || ring.BufSize() != 128<<10 || ring.TotalPinnedBytes() != 4*(128<<10) {
		t.Fatalf("unexpected ring geometry: buffers=%d size=%d total=%d", ring.NumBuffers(), ring.BufSize(), ring.TotalPinnedBytes())
	}
	for i, slot := range ring.Slots() {
		if slot.Index != i || len(slot.Buf) != 128<<10 {
			t.Fatalf("slot %d: index=%d len=%d", i, slot.Index, len(slot.Buf))
		}
		if slot.AlignedAddr%uintptr(AfmoeC2CPageAlignBytes) != 0 {
			t.Fatalf("slot %d address %#x is not 64 KiB (%#x) aligned", i, slot.AlignedAddr, AfmoeC2CPageAlignBytes)
		}
	}
	for cycle := range 10 {
		s, aerr := ring.Acquire()
		if aerr != nil {
			t.Fatalf("Acquire %d: %v", cycle, aerr)
		}
		ring.Release(s)
	}
	if ring.AcquireCount() != 10 || ring.ReuseCount() != 6 {
		t.Fatalf("staging ring telemetry: acquires=%d reuses=%d, want 10 and 6", ring.AcquireCount(), ring.ReuseCount())
	}

	// 2. Verify EP=1 vs EP=4 rank filtering on a parameterized 128-expert AFMoE config.
	cfg := NewTrinityMiniConfig()
	moeLayers := cfg.NumHiddenLayers - cfg.NumDenseLayers

	planEP1, err := PlanAfmoeRankTensorSpecs(cfg, nil, 0, 1, false)
	if err != nil {
		t.Fatalf("PlanAfmoeRankTensorSpecs(EP=1): %v", err)
	}
	wantRoutedEP1 := moeLayers * 128 * 3
	if len(planEP1.RoutedSpecs) != wantRoutedEP1 || planEP1.SkippedRoutedTensors != 0 || planEP1.SkippedPeerExpertBytes != 0 {
		t.Fatalf("EP=1 routed=%d (want %d), skipped=%d, skippedBytes=%d", len(planEP1.RoutedSpecs), wantRoutedEP1, planEP1.SkippedRoutedTensors, planEP1.SkippedPeerExpertBytes)
	}

	wantRoutedEP4 := moeLayers * 32 * 3
	wantSkippedEP4 := moeLayers * 96 * 3
	seenExperts := make(map[int]bool, 128)
	for rank := range afmoeEP4Degree {
		planRank, err := PlanAfmoeRankTensorSpecs(cfg, nil, rank, afmoeEP4Degree, false)
		if err != nil {
			t.Fatalf("PlanAfmoeRankTensorSpecs(EP=4, rank=%d): %v", rank, err)
		}
		if planRank.ExpertStart != rank*32 || planRank.ExpertEnd != (rank+1)*32 || planRank.RankRoutedExperts != 32 {
			t.Fatalf("rank %d expert range [%d, %d) count=%d, want [%d, %d) count=32",
				rank, planRank.ExpertStart, planRank.ExpertEnd, planRank.RankRoutedExperts, rank*32, (rank+1)*32)
		}
		if len(planRank.RoutedSpecs) != wantRoutedEP4 {
			t.Fatalf("rank %d RoutedSpecs=%d, want %d (32 experts/layer * 3 projections * %d MoE layers)",
				rank, len(planRank.RoutedSpecs), wantRoutedEP4, moeLayers)
		}
		if planRank.SkippedRoutedTensors != wantSkippedEP4 || planRank.SkippedPeerExpertBytes <= 0 {
			t.Fatalf("rank %d SkippedRoutedTensors=%d (want %d), SkippedPeerExpertBytes=%d",
				rank, planRank.SkippedRoutedTensors, wantSkippedEP4, planRank.SkippedPeerExpertBytes)
		}
		if len(planRank.ReplicatedSpecs) != len(planEP1.ReplicatedSpecs) {
			t.Fatalf("rank %d ReplicatedSpecs=%d, want %d", rank, len(planRank.ReplicatedSpecs), len(planEP1.ReplicatedSpecs))
		}
		for _, ts := range planRank.Tensors {
			if ts.IsRouted {
				if ts.ExpertID < rank*32 || ts.ExpertID >= (rank+1)*32 {
					t.Fatalf("rank %d included out-of-range expert %d in tensor %s", rank, ts.ExpertID, ts.Name)
				}
				seenExperts[ts.ExpertID] = true
			}
		}
	}
	if len(seenExperts) != 128 {
		t.Fatalf("union of 4 EP ranks covered %d experts, want 128", len(seenExperts))
	}

	// 3. Verify MXFP8 plan includes companion .weight_scale (U8, [N, K/32]) for every 2D matrix
	// and D-Spark drafter tensors when includeDSpark == true.
	qcfg := &AfmoeQuantConfig{
		QuantMethod: "mxfp8",
		BlockSize:   mxfp8BlockSize,
		DataFormat:  "e4m3",
		ScaleFormat: "e8m0",
	}
	planMX, err := PlanAfmoeRankTensorSpecs(cfg, qcfg, 2, afmoeEP4Degree, true)
	if err != nil {
		t.Fatalf("PlanAfmoeRankTensorSpecs(mxfp8+dspark): %v", err)
	}
	if !planMX.IncludeDSpark || len(planMX.DSparkSpecs) == 0 {
		t.Fatalf("expected D-Spark specs in planMX, got %d", len(planMX.DSparkSpecs))
	}

	hasFusion := false
	hasLayer0 := false
	hasNorm := false
	for _, ds := range planMX.DSparkSpecs {
		switch {
		case ds.Name == "dspark.fusion_proj.weight":
			hasFusion = true
		case strings.HasPrefix(ds.Name, "dspark.layers.0."):
			hasLayer0 = true
		case ds.Name == "dspark.norm.weight":
			hasNorm = true
		}
	}
	if !hasFusion || !hasLayer0 || !hasNorm {
		t.Fatalf("missing required D-Spark tensor groups: fusion=%v layers.0=%v norm=%v", hasFusion, hasLayer0, hasNorm)
	}

	num2D := 0
	for _, ls := range planMX.LogicalSpecs {
		if len(ls.Shape) == 2 {
			num2D++
		}
	}
	if len(planMX.ScaleSpecs) != num2D {
		t.Fatalf("MXFP8 ScaleSpecs=%d, want %d (one .weight_scale per 2D matrix)", len(planMX.ScaleSpecs), num2D)
	}
	if len(planMX.Tensors) != len(planMX.LogicalSpecs)+num2D {
		t.Fatalf("MXFP8 physical Tensors=%d, want %d", len(planMX.Tensors), len(planMX.LogicalSpecs)+num2D)
	}

	specMap := make(map[string]AfmoeRankTensorSpec, len(planMX.Tensors))
	for _, ts := range planMX.Tensors {
		specMap[ts.Name] = ts
	}
	for _, ls := range planMX.LogicalSpecs {
		if len(ls.Shape) != 2 {
			continue
		}
		scaleName := ls.Name + "_scale"
		if !strings.HasSuffix(scaleName, ".weight_scale") {
			t.Fatalf("expected .weight_scale suffix for %s", scaleName)
		}
		st, ok := specMap[scaleName]
		if !ok {
			t.Fatalf("missing companion scale tensor %s for %s", scaleName, ls.Name)
		}
		wantShape := []int{ls.Shape[0], ls.Shape[1] / mxfp8BlockSize}
		if !st.IsScale || st.Dtype != safetensors.U8 || st.DeviceType != weightMXFP8Scale || !slices.Equal(st.Shape, wantShape) {
			t.Fatalf("scale tensor %s: got shape=%v dtype=%s dev=%s, want shape=%v U8 weightMXFP8Scale",
				scaleName, st.Shape, st.Dtype, st.DeviceType, wantShape)
		}
	}
}

// syntheticAfmoeEP4FastloadCheckpoint writes a multi-shard FP32 AFMoE checkpoint
// with 128 routed experts (1 dense layer, 2 MoE layers, width 32) and optional
// D-Spark drafter weights so that both BF16 and MXFP8 exports can be tested
// across all 4 EP ranks in a few milliseconds.
func syntheticAfmoeEP4FastloadCheckpoint(t *testing.T, includeDSpark bool) (string, *afmoeConfig) {
	t.Helper()
	dir := t.TempDir()
	cfg := &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			HiddenSize:        32,
			IntermediateSize:  32,
			NumHiddenLayers:   3,
			NumAttentionHeads: 1,
			NumKeyValueHeads:  1,
			ExplicitHeadDim:   32,
			VocabSize:         32,
			MaxSeqLen:         512,
			RmsNormEps:        1e-5,
			RopeTheta:         10000,
		},
		DType:                  "float32",
		LayerTypes:             []string{"sliding_attention", "sliding_attention", "full_attention"},
		SlidingWindow:          128,
		GlobalAttnEveryNLayers: 3,
		NumDenseLayers:         1,
		MoEIntermediateSize:    32,
		NumExperts:             128,
		NumExpertsPerTok:       8,
		NumSharedExperts:       1,
		NumExpertGroups:        1,
		NumLimitedGroups:       1,
		NGroup:                 1,
		TopKGroup:              1,
		MupEnabled:             true,
		RouteNorm:              true,
		RouteScale:             2.826,
		ScoreFunc:              "sigmoid",
		HiddenAct:              "silu",
	}

	rawCfg := map[string]any{
		"model_type":                 cfg.ModelType,
		"dtype":                      cfg.DType,
		"hidden_size":                cfg.HiddenSize,
		"intermediate_size":          cfg.IntermediateSize,
		"num_hidden_layers":          cfg.NumHiddenLayers,
		"num_attention_heads":        cfg.NumAttentionHeads,
		"num_key_value_heads":        cfg.NumKeyValueHeads,
		"head_dim":                   cfg.ExplicitHeadDim,
		"vocab_size":                 cfg.VocabSize,
		"max_position_embeddings":    cfg.MaxSeqLen,
		"rms_norm_eps":               cfg.RmsNormEps,
		"rope_theta":                 cfg.RopeTheta,
		"layer_types":                cfg.LayerTypes,
		"sliding_window":             cfg.SlidingWindow,
		"global_attn_every_n_layers": cfg.GlobalAttnEveryNLayers,
		"num_dense_layers":           cfg.NumDenseLayers,
		"moe_intermediate_size":      cfg.MoEIntermediateSize,
		"num_experts":                cfg.NumExperts,
		"num_experts_per_tok":        cfg.NumExpertsPerTok,
		"num_shared_experts":         cfg.NumSharedExperts,
		"num_expert_groups":          cfg.NumExpertGroups,
		"num_limited_groups":         cfg.NumLimitedGroups,
		"n_group":                    cfg.NGroup,
		"topk_group":                 cfg.TopKGroup,
		"mup_enabled":                cfg.MupEnabled,
		"route_norm":                 cfg.RouteNorm,
		"route_scale":                cfg.RouteScale,
		"score_func":                 cfg.ScoreFunc,
		"hidden_act":                 cfg.HiddenAct,
		"tie_word_embeddings":        false,
		"attention_dropout":          0,
	}
	cfgJSON, err := json.MarshalIndent(rawCfg, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgJSON, 0o644); err != nil {
		t.Fatal(err)
	}

	specs := cfg.tensors()
	if includeDSpark {
		specs = append(specs, AfmoeDSparkTensorSpecs(cfg)...)
		sortAfmoeTensors(specs)
	}

	const numShards = 4
	shards := make([][]safetensors.Tensor, numShards)
	weightMap := make(map[string]string, len(specs))

	for idx, spec := range specs {
		n := 1
		for _, d := range spec.Shape {
			n *= d
		}
		vals := make([]float32, n)
		for i := range vals {
			phase := float64((idx*41 + i*17) % 101)
			vals[i] = float32(math.Sin(phase+0.3)*1.5 + 0.125)
		}
		data, err := safetensors.EncodeFloat32(safetensors.F32, vals)
		if err != nil {
			t.Fatal(err)
		}
		shardIdx := idx % numShards
		shardName := fmt.Sprintf("model-%05d-of-%05d.safetensors", shardIdx+1, numShards)
		shards[shardIdx] = append(shards[shardIdx], safetensors.Tensor{
			Name:  spec.Name,
			Dtype: safetensors.F32,
			Shape: slices.Clone(spec.Shape),
			Data:  data,
		})
		weightMap[spec.Name] = shardName
	}

	for s := range numShards {
		shardName := fmt.Sprintf("model-%05d-of-%05d.safetensors", s+1, numShards)
		if err := safetensors.WriteFile(filepath.Join(dir, shardName), shards[s], nil); err != nil {
			t.Fatal(err)
		}
	}
	idxJSON, err := json.MarshalIndent(map[string]any{"weight_map": weightMap}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, safetensors.IndexFile), idxJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, cfg
}

func TestAfmoeParallelStreamBF16AndMXFP8(t *testing.T) {
	srcDir, cfg := syntheticAfmoeEP4FastloadCheckpoint(t, false)
	allSpecs := cfg.tensors()

	// 1. Export multi-shard BF16 checkpoint and stream across numWorkers=4 for all 4 EP ranks.
	bf16Dir := filepath.Join(t.TempDir(), "bf16-sharded")
	bf16Manifest, err := ExportAfmoeCheckpoint(srcDir, bf16Dir, AfmoeFormatBF16, 256<<10)
	if err != nil {
		t.Fatalf("ExportAfmoeCheckpoint(bf16): %v", err)
	}
	if bf16Manifest.ShardCount < 2 {
		t.Fatalf("expected multi-shard BF16 export, got %d shards", bf16Manifest.ShardCount)
	}

	bf16Ck, err := safetensors.OpenSharded(bf16Dir)
	if err != nil {
		t.Fatalf("OpenSharded(bf16): %v", err)
	}
	t.Cleanup(func() {
		if cerr := bf16Ck.Close(); cerr != nil {
			t.Error(cerr)
		}
	})

	// Single-threaded baseline for the full EP=1 BF16 checkpoint.
	refDevBF16 := newAfmoeExportDevice()
	refWeightsBF16, err := streamAfmoeWeightsWith(bf16Ck, allSpecs, make([]byte, 4096), refDevBF16.alloc, refDevBF16.write)
	if err != nil {
		t.Fatalf("streamAfmoeWeightsWith(bf16 ref): %v", err)
	}
	t.Cleanup(func() {
		if ferr := refWeightsBF16.Free(); ferr != nil {
			t.Error(ferr)
		}
	})
	var totalEP1BF16Bytes int64
	for _, tw := range refWeightsBF16.Tensors {
		totalEP1BF16Bytes += int64(len(afmoeExportBufBytes(tw)))
	}

	bf16Cfg := *cfg
	bf16Cfg.DType = "bfloat16"
	for rank := range afmoeEP4Degree {
		plan, err := PlanAfmoeRankTensorSpecs(&bf16Cfg, nil, rank, afmoeEP4Degree, false)
		if err != nil {
			t.Fatalf("PlanAfmoeRankTensorSpecs(bf16, rank=%d): %v", rank, err)
		}
		ring, err := NewAfmoeStagingRing(2, 64<<10)
		if err != nil {
			t.Fatalf("NewAfmoeStagingRing: %v", err)
		}
		rankDev := newAfmoeExportDevice()
		rankWeights, stats, err := StreamAfmoeRankWeightsParallel(bf16Ck, plan, ring, 4, rankDev.alloc, rankDev.write)
		if err != nil {
			t.Fatalf("StreamAfmoeRankWeightsParallel(bf16, rank=%d): %v", rank, err)
		}
		if stats.NumWorkers != 4 || stats.TensorsStreamed != len(plan.Tensors) || stats.StagingReuseCount <= 0 || stats.ThroughputGBps <= 0 {
			t.Fatalf("rank %d unexpected BF16 stats: %+v", rank, stats)
		}
		if stats.TotalBytesUploaded != plan.PlannedUploadBytes {
			t.Fatalf("rank %d uploaded=%d, want planned=%d", rank, stats.TotalBytesUploaded, plan.PlannedUploadBytes)
		}

		// Verify ~3.5x reduction in per-rank bytes uploaded vs EP=1 total bytes.
		reduction := float64(totalEP1BF16Bytes) / float64(stats.TotalBytesUploaded)
		if reduction < 3.2 || reduction > 3.8 {
			t.Fatalf("rank %d BF16 byte reduction = %.2fx (%d -> %d), want ~3.5x",
				rank, reduction, totalEP1BF16Bytes, stats.TotalBytesUploaded)
		}

		// Verify bit-exact parity for every tensor against single-threaded streamAfmoeWeightsWith.
		for _, ts := range plan.Tensors {
			gotW, ok := rankWeights.Tensors[ts.Name]
			if !ok {
				t.Fatalf("rank %d missing BF16 tensor %s", rank, ts.Name)
			}
			wantW, ok := refWeightsBF16.Tensors[ts.Name]
			if !ok {
				t.Fatalf("reference missing BF16 tensor %s", ts.Name)
			}
			if gotW.dtype != wantW.dtype {
				t.Fatalf("rank %d tensor %s dtype=%s, want %s", rank, ts.Name, gotW.dtype, wantW.dtype)
			}
			if !bytes.Equal(afmoeExportBufBytes(gotW), afmoeExportBufBytes(wantW)) {
				t.Fatalf("rank %d tensor %s uploaded bytes differ from single-threaded reference", rank, ts.Name)
			}
		}
		if err := rankWeights.Free(); err != nil {
			t.Fatalf("rankWeights.Free(bf16, rank=%d): %v", rank, err)
		}
	}

	// 2. Export multi-shard MXFP8 checkpoint and stream across numWorkers=4 for all 4 EP ranks.
	mxfp8Dir := filepath.Join(t.TempDir(), "mxfp8-sharded")
	mxfp8Manifest, err := ExportAfmoeCheckpoint(srcDir, mxfp8Dir, AfmoeFormatMXFP8, 128<<10)
	if err != nil {
		t.Fatalf("ExportAfmoeCheckpoint(mxfp8): %v", err)
	}
	if mxfp8Manifest.ShardCount < 2 {
		t.Fatalf("expected multi-shard MXFP8 export, got %d shards", mxfp8Manifest.ShardCount)
	}

	mxfp8Ck, err := safetensors.OpenSharded(mxfp8Dir)
	if err != nil {
		t.Fatalf("OpenSharded(mxfp8): %v", err)
	}
	t.Cleanup(func() {
		if cerr := mxfp8Ck.Close(); cerr != nil {
			t.Error(cerr)
		}
	})

	// Single-threaded baseline for the full EP=1 MXFP8 checkpoint.
	refDevMX := newAfmoeExportDevice()
	refWeightsMX, err := StreamAfmoeCheckpointConverted(mxfp8Ck, allSpecs, AfmoeFormatMXFP8, make([]byte, 4096), refDevMX.alloc, refDevMX.write)
	if err != nil {
		t.Fatalf("StreamAfmoeCheckpointConverted(mxfp8 ref): %v", err)
	}
	t.Cleanup(func() {
		if ferr := refWeightsMX.Free(); ferr != nil {
			t.Error(ferr)
		}
	})
	var totalEP1MXBytes int64
	for _, tw := range refWeightsMX.Tensors {
		totalEP1MXBytes += int64(len(afmoeExportBufBytes(tw)))
	}

	qcfg := &AfmoeQuantConfig{
		QuantMethod: "mxfp8",
		BlockSize:   mxfp8BlockSize,
		DataFormat:  "e4m3",
		ScaleFormat: "e8m0",
	}
	for rank := range afmoeEP4Degree {
		plan, err := PlanAfmoeRankTensorSpecs(cfg, qcfg, rank, afmoeEP4Degree, false)
		if err != nil {
			t.Fatalf("PlanAfmoeRankTensorSpecs(mxfp8, rank=%d): %v", rank, err)
		}
		ring, err := NewAfmoeStagingRing(2, 64<<10)
		if err != nil {
			t.Fatalf("NewAfmoeStagingRing: %v", err)
		}
		rankDev := newAfmoeExportDevice()
		rankWeights, stats, err := StreamAfmoeRankWeightsParallel(mxfp8Ck, plan, ring, 4, rankDev.alloc, rankDev.write)
		if err != nil {
			t.Fatalf("StreamAfmoeRankWeightsParallel(mxfp8, rank=%d): %v", rank, err)
		}
		if stats.ScaleTensorsStreamed != len(plan.ScaleSpecs) || stats.ScaleTensorsStreamed == 0 {
			t.Fatalf("rank %d MXFP8 scale tensors streamed=%d, want %d", rank, stats.ScaleTensorsStreamed, len(plan.ScaleSpecs))
		}
		if stats.StagingReuseCount <= 0 || stats.SkippedPeerExpertBytes <= 0 {
			t.Fatalf("rank %d MXFP8 telemetry invalid: %+v", rank, stats)
		}

		// Verify ~3.5x reduction in per-rank bytes uploaded vs EP=1 MXFP8 total bytes.
		reduction := float64(totalEP1MXBytes) / float64(stats.TotalBytesUploaded)
		if reduction < 3.2 || reduction > 3.8 {
			t.Fatalf("rank %d MXFP8 byte reduction = %.2fx (%d -> %d), want ~3.5x",
				rank, reduction, totalEP1MXBytes, stats.TotalBytesUploaded)
		}

		// Verify bit-exact parity for every F8_E4M3 data tensor, U8 .weight_scale tensor, and F32 norm/bias.
		for _, ts := range plan.Tensors {
			gotW, ok := rankWeights.Tensors[ts.Name]
			if !ok {
				t.Fatalf("rank %d missing MXFP8 tensor %s", rank, ts.Name)
			}
			wantW, ok := refWeightsMX.Tensors[ts.Name]
			if !ok {
				t.Fatalf("reference missing MXFP8 tensor %s", ts.Name)
			}
			if gotW.dtype != wantW.dtype {
				t.Fatalf("rank %d tensor %s dtype=%s, want %s", rank, ts.Name, gotW.dtype, wantW.dtype)
			}
			if !bytes.Equal(afmoeExportBufBytes(gotW), afmoeExportBufBytes(wantW)) {
				t.Fatalf("rank %d MXFP8 tensor %s uploaded bytes differ from single-threaded reference", rank, ts.Name)
			}
		}
		if err := rankWeights.Free(); err != nil {
			t.Fatalf("rankWeights.Free(mxfp8, rank=%d): %v", rank, err)
		}
	}
}

func TestAfmoeParallelStreamPreflightAndFailStopOwnership(t *testing.T) {
	ck, toySpecs := afmoeToyCheckpoint(t)
	basePlan := &AfmoeRankTensorPlan{
		EPRank:      0,
		EPDegree:    1,
		QuantMethod: "bfloat16",
		Tensors: []AfmoeRankTensorSpec{
			{Name: toySpecs[0].Name, Shape: slices.Clone(toySpecs[0].Shape), Dtype: safetensors.BF16, DeviceType: weightBF16},
			{Name: toySpecs[1].Name, Shape: slices.Clone(toySpecs[1].Shape), Dtype: safetensors.BF16, DeviceType: weightF32},
		},
	}

	// 1. Preflight rejection on shape mismatch must perform 0 device allocations.
	t.Run("preflight_shape_mismatch_zero_allocs", func(t *testing.T) {
		badPlan := *basePlan
		badPlan.Tensors = slices.Clone(basePlan.Tensors)
		badPlan.Tensors[1].Shape = []int{99}

		ring, err := NewAfmoeStagingRing(2, 64)
		if err != nil {
			t.Fatal(err)
		}
		dev := newAfmoeExportDevice()
		w, _, err := StreamAfmoeRankWeightsParallel(ck, &badPlan, ring, 2, dev.alloc, dev.write)
		if err == nil || w != nil {
			t.Fatalf("expected preflight shape rejection, got w=%v err=%v", w, err)
		}
		if len(dev.buffers) != 0 {
			t.Fatalf("allocated %d buffers before preflight completed", len(dev.buffers))
		}
	})

	// 2. Preflight rejection on dtype mismatch must perform 0 device allocations.
	t.Run("preflight_dtype_mismatch_zero_allocs", func(t *testing.T) {
		badPlan := *basePlan
		badPlan.QuantMethod = "mxfp8"
		badPlan.Tensors = []AfmoeRankTensorSpec{
			{Name: toySpecs[0].Name, Shape: []int{2, 32}, Dtype: safetensors.F8E4M3, DeviceType: weightMXFP8},
		}

		ring, err := NewAfmoeStagingRing(2, 64)
		if err != nil {
			t.Fatal(err)
		}
		dev := newAfmoeExportDevice()
		w, _, err := StreamAfmoeRankWeightsParallel(ck, &badPlan, ring, 2, dev.alloc, dev.write)
		if err == nil || w != nil {
			t.Fatalf("expected preflight dtype rejection, got w=%v err=%v", w, err)
		}
		if len(dev.buffers) != 0 {
			t.Fatalf("allocated %d buffers before preflight completed", len(dev.buffers))
		}
	})

	// 3. Cleanup on write error releases all cleanly allocated buffers and returns nil owner.
	t.Run("write_failure_cleans_all_allocated_buffers", func(t *testing.T) {
		ring, err := NewAfmoeStagingRing(2, 64)
		if err != nil {
			t.Fatal(err)
		}
		dev := newAfmoeExportDevice()
		dev.writeFail = 1
		w, _, err := StreamAfmoeRankWeightsParallel(ck, basePlan, ring, 1, dev.alloc, dev.write)
		if !errors.Is(err, errAfmoeTest) || w != nil {
			t.Fatalf("write failure cleanup: w=%v err=%v", w, err)
		}
		if len(dev.buffers) == 0 || len(dev.freed) != len(dev.buffers) {
			t.Fatalf("expected all %d allocated buffers freed, got freed=%v", len(dev.buffers), dev.freed)
		}
	})

	// 4. Detection of truncated or extra section payloads after header inspection.
	for _, tc := range []struct {
		name string
		data int
		size int64
	}{
		{"truncated_after_open", 8, 12},
		{"extra_section", 14, 14},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ring, err := NewAfmoeStagingRing(1, 8)
			if err != nil {
				t.Fatal(err)
			}
			dev := newAfmoeExportDevice()
			singlePlan := *basePlan
			singlePlan.Tensors = basePlan.Tensors[:1]
			changed := afmoeChangedReader{ck, make([]byte, tc.data), tc.size}
			w, _, err := StreamAfmoeRankWeightsParallel(changed, &singlePlan, ring, 1, dev.alloc, dev.write)
			if err == nil || w != nil || !slices.Equal(dev.freed, []string{"b0"}) {
				t.Fatalf("payload mutation (%s): w=%v err=%v freed=%v", tc.name, w, err, dev.freed)
			}
		})
	}

	// 5. Retention of failed-free buffer owner on allocation or mid-upload failure so caller can retry Free().
	t.Run("retains_failed_free_owner_for_retry", func(t *testing.T) {
		ring, err := NewAfmoeStagingRing(2, 8)
		if err != nil {
			t.Fatal(err)
		}
		bufOK := &afmoeTestBuffer{data: make([]byte, 12)}
		bufSticky := &afmoeTestBuffer{data: make([]byte, 12), failFree: true}

		allocCalls := 0
		writeCalls := 0
		w, _, err := StreamAfmoeRankWeightsParallel(
			ck,
			basePlan,
			ring,
			1,
			func(n int, dtype weightDType) (deviceWeight, error) {
				allocCalls++
				if allocCalls == 1 {
					return deviceWeight{buf: bufOK, dtype: dtype}, nil
				}
				return deviceWeight{buf: bufSticky, dtype: dtype}, nil
			},
			func(_ deviceBuffer, off int, b []byte) error {
				writeCalls++
				if writeCalls == 3 {
					return errAfmoeTest
				}
				return nil
			},
		)
		if !errors.Is(err, errAfmoeTest) {
			t.Fatalf("expected errAfmoeTest, got %v", err)
		}
		if w == nil || len(w.Tensors) != 1 {
			t.Fatalf("expected retained owner with 1 unfreed tensor, got w=%v", w)
		}
		if bufOK.freed != 1 {
			t.Fatalf("expected cleanly freeable buffer to be freed once, got %d", bufOK.freed)
		}
		// Retry Free() on the retained owner: bufSticky now succeeds and w.Tensors is emptied.
		if err := w.Free(); err != nil || bufSticky.freed != 1 || len(w.Tensors) != 0 {
			t.Fatalf("retry Free() failed: err=%v freed=%d remaining=%d", err, bufSticky.freed, len(w.Tensors))
		}
	})
}

var _ driver.DevicePtr
