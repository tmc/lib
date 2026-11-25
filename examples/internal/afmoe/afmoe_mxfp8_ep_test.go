package afmoe

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

func TestAfmoeExtendedConfigAndFootprint(t *testing.T) {
	// 1. Verify Trinity-Mini parses via parseAfmoeConfigAny and matches tensors().
	miniBytes := afmoeMiniFixture(t)
	miniCfg, miniQuant, err := parseAfmoeConfigAny(miniBytes)
	if err != nil {
		t.Fatalf("parseAfmoeConfigAny(Trinity-Mini): %v", err)
	}
	if miniQuant != nil {
		t.Fatalf("expected nil quant config for BF16 Trinity-Mini, got %+v", miniQuant)
	}
	if miniCfg.ScaleProfile() != AfmoeProfileMini {
		t.Fatalf("mini profile = %q, want %q", miniCfg.ScaleProfile(), AfmoeProfileMini)
	}
	if got, want := miniCfg.PreNormTapLayers(), [3]int{29, 30, 31}; got != want {
		t.Fatalf("mini pre-norm taps = %v, want %v", got, want)
	}

	miniFP := EstimateAfmoeFootprint(miniCfg, "bfloat16", 1)
	var miniTensorParams int64
	for _, spec := range miniCfg.tensors() {
		n := int64(1)
		for _, d := range spec.Shape {
			n *= int64(d)
		}
		miniTensorParams += n
	}
	if miniFP.TotalParameters != miniTensorParams {
		t.Fatalf("mini footprint params = %d, tensors() sum = %d", miniFP.TotalParameters, miniTensorParams)
	}
	if miniFP.BF16TotalBytes != miniTensorParams*2 {
		t.Fatalf("mini BF16 bytes = %d, want %d", miniFP.BF16TotalBytes, miniTensorParams*2)
	}

	// 2. Verify scaled AFMoE configurations across hidden/intermediate sizes and dtypes.
	for _, tc := range []struct {
		name        string
		layers      int
		hidden      int
		inter       int
		moeInter    int
		heads       int
		kvHeads     int
		dtype       string
		quantMethod string
		blockSize   int
	}{
		{"extended-h6144-mxfp8", 48, 6144, 18432, 2048, 64, 8, "bfloat16", "mxfp8", 32},
		{"extended-h5120-mxfp8", 40, 5120, 15360, 2048, 40, 8, "mxfp8", "mxfp8", 32},
		{"extended-h4096-fp8", 36, 4096, 12288, 1536, 32, 4, "fp8", "fp8", 0},
		{"extended-h6144-bf16", 48, 6144, 18432, 2048, 64, 8, "bfloat16", "", 0},
		{"extended-h6144-f32", 48, 6144, 18432, 2048, 64, 8, "float32", "", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var obj map[string]any
			if err := json.Unmarshal(miniBytes, &obj); err != nil {
				t.Fatal(err)
			}
			obj["hidden_size"] = tc.hidden
			obj["intermediate_size"] = tc.inter
			obj["moe_intermediate_size"] = tc.moeInter
			obj["num_hidden_layers"] = tc.layers
			obj["num_attention_heads"] = tc.heads
			obj["num_key_value_heads"] = tc.kvHeads
			obj["dtype"] = tc.dtype
			delete(obj, "layer_types") // test automatic layer pattern synthesis
			if tc.quantMethod != "" {
				qmap := map[string]any{"quant_method": tc.quantMethod}
				if tc.blockSize > 0 {
					qmap["block_size"] = tc.blockSize
				}
				obj["quantization_config"] = qmap
			}
			raw, err := json.Marshal(obj)
			if err != nil {
				t.Fatal(err)
			}
			cfg, qcfg, err := ParseAfmoeConfigAny(raw)
			if err != nil {
				t.Fatalf("ParseAfmoeConfigAny failed: %v", err)
			}
			if !cfg.ScaleProfile().IsExtended() {
				t.Fatalf("expected extended profile, got %q", cfg.ScaleProfile())
			}
			wantTaps := [3]int{tc.layers - 3, tc.layers - 2, tc.layers - 1}
			if got := cfg.PreNormTapLayers(); got != wantTaps {
				t.Fatalf("pre-norm taps = %v, want %v", got, wantTaps)
			}
			if len(cfg.LayerTypes) != tc.layers || cfg.LayerTypes[tc.layers-1] != "full_attention" || cfg.LayerTypes[tc.layers-2] != "sliding_attention" {
				t.Fatalf("unexpected attention layout: %v", cfg.LayerTypes)
			}
			if tc.quantMethod != "" {
				if qcfg == nil || qcfg.QuantMethod != tc.quantMethod {
					t.Fatalf("quant config = %+v, want method %q", qcfg, tc.quantMethod)
				}
				if tc.quantMethod == "mxfp8" && qcfg.BlockSize != mxfp8BlockSize {
					t.Fatalf("mxfp8 block size = %d, want %d", qcfg.BlockSize, mxfp8BlockSize)
				}
			}
		})
	}

	// 3. Verify footprint math on a multi-hundred-GB synthetic AFMoE configuration:
	// BF16 exceeds a single 288 GiB device budget, while MXFP8 and EP4 fit within budget.
	extCfg := NewAfmoeExtendedConfig(48, 6144, 18432, 2048, 64, 8, "mxfp8")
	var extTensorParams int64
	for _, spec := range extCfg.tensors() {
		n := int64(1)
		for _, d := range spec.Shape {
			n *= int64(d)
		}
		extTensorParams += n
	}

	fpBF16 := EstimateAfmoeFootprint(extCfg, "bfloat16", 1)
	if fpBF16.TotalParameters != extTensorParams {
		t.Fatalf("extended total params = %d, tensors() sum = %d", fpBF16.TotalParameters, extTensorParams)
	}
	if fpBF16.FitsSingleGB300 {
		t.Fatalf("BF16 (%d bytes) should not fit on a single 288 GiB budget (%d bytes)", fpBF16.WeightTotalBytes, gb300HBMBytes)
	}

	fpMXFP8EP1 := EstimateAfmoeFootprint(extCfg, "mxfp8", 1)
	if !fpMXFP8EP1.FitsSingleGB300 {
		t.Fatalf("MXFP8 (%d bytes) must fit on a single 288 GiB budget (%d bytes)", fpMXFP8EP1.TotalBytesPerRank, gb300HBMBytes)
	}

	fpMXFP8EP4 := EstimateAfmoeFootprint(extCfg, "mxfp8", 4)
	if !fpMXFP8EP4.FitsPerRankGB300 {
		t.Fatalf("MXFP8 EP4 (%d bytes/rank) must fit within per-rank budget", fpMXFP8EP4.TotalBytesPerRank)
	}
	if fpMXFP8EP4.WeightBytesPerRank >= fpMXFP8EP1.WeightTotalBytes/2 {
		t.Fatalf("MXFP8 EP4 per-rank weight bytes = %d, expected < half of single-rank %d", fpMXFP8EP4.WeightBytesPerRank, fpMXFP8EP1.WeightTotalBytes)
	}

	// 4. Reject invalid configurations.
	for _, badCase := range []struct {
		name   string
		mutate func(map[string]any)
	}{
		{"invalid_layers", func(m map[string]any) { m["num_hidden_layers"] = 35 }},
		{"invalid_dtype", func(m map[string]any) { m["dtype"] = "int4" }},
		{"invalid_quant_method", func(m map[string]any) {
			m["quantization_config"] = map[string]any{"quant_method": "awq", "block_size": 32}
		}},
		{"invalid_mxfp8_block_size", func(m map[string]any) {
			m["quantization_config"] = map[string]any{"quant_method": "mxfp8", "block_size": 64}
		}},
		{"invalid_unaligned_hidden", func(m map[string]any) {
			m["num_hidden_layers"] = 36
			m["hidden_size"] = 2500
		}},
	} {
		t.Run("reject_"+badCase.name, func(t *testing.T) {
			var obj map[string]any
			if err := json.Unmarshal(miniBytes, &obj); err != nil {
				t.Fatal(err)
			}
			badCase.mutate(obj)
			raw, err := json.Marshal(obj)
			if err != nil {
				t.Fatal(err)
			}
			if _, _, err := parseAfmoeConfigAny(raw); err == nil {
				t.Fatalf("expected error for %s, got nil", badCase.name)
			}
		})
	}
}

func TestAfmoeMXFP8QuantizationAndLinear(t *testing.T) {
	// 1. FP8 E4M3 scalar encoding/decoding edge cases.
	if got := decodeFP8E4M3(encodeFP8E4M3(0)); got != 0 || math.Signbit(float64(got)) {
		t.Fatalf("+0 roundtrip = %v (signbit=%v)", got, math.Signbit(float64(got)))
	}
	negZero := float32(math.Copysign(0, -1))
	if got := decodeFP8E4M3(encodeFP8E4M3(negZero)); got != 0 || !math.Signbit(float64(got)) {
		t.Fatalf("-0 roundtrip = %v (signbit=%v)", got, math.Signbit(float64(got)))
	}
	if !math.IsNaN(float64(decodeFP8E4M3(encodeFP8E4M3(float32(math.NaN()))))) {
		t.Fatal("NaN did not roundtrip through FP8 E4M3")
	}
	if got := decodeFP8E4M3(encodeFP8E4M3(1000.0)); got != fp8E4M3MaxFinite {
		t.Fatalf("saturated +1000 = %v, want %v", got, fp8E4M3MaxFinite)
	}
	if got := decodeFP8E4M3(encodeFP8E4M3(-1000.0)); got != -fp8E4M3MaxFinite {
		t.Fatalf("saturated -1000 = %v, want %v", got, -fp8E4M3MaxFinite)
	}
	// Exact E4M3 representable values must round-trip without error.
	for _, exact := range []float32{1.0 / 512.0, 0.015625, 0.5, 1.0, 1.5, -2.25, 64.0, -256.0, 448.0} {
		got := decodeFP8E4M3(encodeFP8E4M3(exact))
		if got != exact {
			t.Fatalf("E4M3 exact value %v roundtripped to %v", exact, got)
		}
	}

	// 2. Block-32 OCP MXFP8 quantization and dequantization from BF16 and F32.
	rng := rand.New(rand.NewPCG(42, 1001))
	const totalElems = 512
	srcBF16 := make([]uint16, totalElems)
	srcF32 := make([]float32, totalElems)
	for i := range totalElems {
		blockScale := float32(math.Pow(2, float64((i/mxfp8BlockSize)-8)))
		val := float32(rng.NormFloat64()) * blockScale
		u := safetensors.Float32ToBFloat16(val)
		srcBF16[i] = u
		srcF32[i] = safetensors.BFloat16ToFloat32(u)
	}

	qBF16, sBF16 := QuantizeBF16ToMXFP8(srcBF16)
	qF32, sF32 := QuantizeF32ToMXFP8(srcF32)
	if !slices.Equal(qBF16, qF32) || !slices.Equal(sBF16, sF32) {
		t.Fatal("QuantizeBF16ToMXFP8 and QuantizeF32ToMXFP8 diverged on identical BF16 inputs")
	}
	if len(sBF16) != totalElems/mxfp8BlockSize {
		t.Fatalf("scale count = %d, want %d", len(sBF16), totalElems/mxfp8BlockSize)
	}

	deq := make([]float32, totalElems)
	DequantizeMXFP8ToF32(qBF16, sBF16, deq)

	var dot, normA, normB float64
	for i := range totalElems {
		a, b := float64(srcF32[i]), float64(deq[i])
		dot += a * b
		normA += a * a
		normB += b * b
	}
	cosine := dot / (math.Sqrt(normA) * math.Sqrt(normB))
	if cosine < 0.999 {
		t.Fatalf("MXFP8 dequantize cosine similarity = %.6f, want >= 0.999", cosine)
	}

	// 3. MXFP8LinearCPU vs BF16 reference linear projection.
	const rows, cols = 64, 128
	weightsBF16 := make([]uint16, rows*cols)
	weightsF32 := make([]float32, rows*cols)
	for i := range weightsBF16 {
		v := float32(rng.NormFloat64() * 0.25)
		weightsBF16[i] = safetensors.Float32ToBFloat16(v)
		weightsF32[i] = safetensors.BFloat16ToFloat32(weightsBF16[i])
	}
	x := make([]float32, cols)
	for c := range cols {
		x[c] = afmoeRoundBF16(float32(rng.NormFloat64() * 0.5))
	}

	wE4M3, wScales := QuantizeBF16ToMXFP8(weightsBF16)
	gotLinear := MXFP8LinearCPU(x, wE4M3, wScales, rows, cols)
	if len(gotLinear) != rows {
		t.Fatalf("MXFP8LinearCPU output len = %d, want %d", len(gotLinear), rows)
	}

	wantLinear := make([]float32, rows)
	var linDot, linNormGot, linNormWant float64
	for r := range rows {
		var sum float32
		for c := range cols {
			sum += weightsF32[r*cols+c] * x[c]
		}
		wantLinear[r] = afmoeRoundBF16(sum)
		if gotLinear[r] != afmoeRoundBF16(gotLinear[r]) {
			t.Fatalf("row %d output %v is not BF16-rounded", r, gotLinear[r])
		}
		g, w := float64(gotLinear[r]), float64(wantLinear[r])
		linDot += g * w
		linNormGot += g * g
		linNormWant += w * w
	}
	linCos := linDot / (math.Sqrt(linNormGot) * math.Sqrt(linNormWant))
	if linCos < 0.999 {
		t.Fatalf("MXFP8LinearCPU vs BF16 linear cosine similarity = %.6f, want >= 0.999", linCos)
	}
}

func TestAfmoeEP4ShardPlanAndBitIdenticalMoE(t *testing.T) {
	// 1. Verify PlanAfmoeEP4Shards on a 32-layer AFMoE config (128 experts -> 32/rank).
	cfg := NewTrinityMiniConfig()
	plan, err := PlanAfmoeEP4Shards(cfg)
	if err != nil {
		t.Fatalf("PlanAfmoeEP4Shards: %v", err)
	}
	if plan.Topology.EPDegree != 4 || plan.Topology.TotalExperts != 128 || plan.Topology.ExpertsPerRank != 32 {
		t.Fatalf("unexpected topology: %+v", plan.Topology)
	}
	if plan.PreNormTaps != [3]int{29, 30, 31} {
		t.Fatalf("plan pre-norm taps = %v, want [29 30 31]", plan.PreNormTaps)
	}
	if len(plan.CommSchedule) != 32 {
		t.Fatalf("comm schedule steps = %d, want 32 (16 dispatch + 16 combine)", len(plan.CommSchedule))
	}

	moeLayers := cfg.NumHiddenLayers - cfg.NumDenseLayers
	wantRoutedPerRank := moeLayers * 32 * 3
	routedUnion := make(map[string]afmoeTensor)
	for r := range 4 {
		shard := plan.Ranks[r]
		if shard.Rank != r || shard.ExpertStart != r*32 || shard.ExpertEnd != (r+1)*32 {
			t.Fatalf("rank %d range = [%d, %d), want [%d, %d)", r, shard.ExpertStart, shard.ExpertEnd, r*32, (r+1)*32)
		}
		if len(shard.RoutedTensors) != wantRoutedPerRank {
			t.Fatalf("rank %d routed tensors = %d, want %d", r, len(shard.RoutedTensors), wantRoutedPerRank)
		}
		for _, rt := range shard.RoutedTensors {
			if _, dup := routedUnion[rt.Name]; dup {
				t.Fatalf("duplicate routed tensor %s across ranks", rt.Name)
			}
			routedUnion[rt.Name] = rt
		}
	}

	// Reconstruct full tensor list from replicated + 4 routed shards and compare to cfg.tensors().
	reconstructed := slices.Clone(plan.Ranks[0].ReplicatedTensors)
	for _, rt := range routedUnion {
		reconstructed = append(reconstructed, rt)
	}
	sortAfmoeTensors(reconstructed)
	expectedAll := cfg.tensors()
	if len(reconstructed) != len(expectedAll) {
		t.Fatalf("reconstructed tensor count = %d, want %d", len(reconstructed), len(expectedAll))
	}
	for i := range expectedAll {
		if reconstructed[i].Name != expectedAll[i].Name || !slices.Equal(reconstructed[i].Shape, expectedAll[i].Shape) {
			t.Fatalf("tensor %d mismatch: got %+v, want %+v", i, reconstructed[i], expectedAll[i])
		}
	}

	// Verify ExpertOwnerRank mapping for all 128 experts.
	for e := range 128 {
		r, local, err := plan.ExpertOwnerRank(e)
		if err != nil || r != e/32 || local != e%32 {
			t.Fatalf("ExpertOwnerRank(%d) = (%d, %d, %v), want (%d, %d, nil)", e, r, local, err, e/32, e%32)
		}
	}

	// 2. Prove bit-identical MoE outputs between EP=1 (all 128 experts on 1 rank)
	// and EP=4 (32 experts per rank across 4 NVLink ranks) over a multi-token batch.
	rng := rand.New(rand.NewPCG(7, 206))
	const (
		hidden    = 32
		moeInter  = 16
		batchSize = 16
		topK      = 8
	)

	makeExpert := func() afmoeExpertFullF32 {
		n := hidden * moeInter
		e := afmoeExpertFullF32{
			GateProj: make([]float32, n),
			UpProj:   make([]float32, n),
			DownProj: make([]float32, n),
			Hidden:   hidden,
			Inter:    moeInter,
		}
		for i := range n {
			e.GateProj[i] = afmoeRoundBF16(float32(rng.NormFloat64() * 0.2))
			e.UpProj[i] = afmoeRoundBF16(float32(rng.NormFloat64() * 0.2))
			e.DownProj[i] = afmoeRoundBF16(float32(rng.NormFloat64() * 0.2))
		}
		return e
	}

	allExperts := make([]afmoeExpertFullF32, 128)
	for e := range allExperts {
		allExperts[e] = makeExpert()
	}
	sharedExpert := makeExpert()

	tokens := make([][]float32, batchSize)
	routes := make([][]afmoeRouteChoice, batchSize)
	for tIdx := range batchSize {
		tok := make([]float32, hidden)
		for j := range hidden {
			tok[j] = afmoeRoundBF16(float32(rng.NormFloat64() * 0.5))
		}
		tokens[tIdx] = tok

		logits := make([]float32, 128)
		bias := make([]float32, 128)
		for e := range 128 {
			logits[e] = afmoeRoundBF16(float32(rng.NormFloat64()))
			bias[e] = afmoeRoundBF16(float32(rng.NormFloat64() * 0.1))
		}
		ids, weights, err := afmoeRoute(logits, bias, topK, true, 1e-20, 2.826)
		if err != nil {
			t.Fatalf("afmoeRoute token %d: %v", tIdx, err)
		}
		choices := make([]afmoeRouteChoice, topK)
		for s := range topK {
			choices[s] = afmoeRouteChoice{ExpertID: ids[s], Weight: weights[s]}
		}
		routes[tIdx] = choices
	}

	// Single-rank EP=1 reference computed directly from allExperts[0..127].
	ep1Direct := make([][]float32, batchSize)
	for tIdx, tok := range tokens {
		sharedOut, err := sharedExpert.forwardBF16(tok)
		if err != nil {
			t.Fatal(err)
		}
		routedOuts := make([][]float32, topK)
		ids := make([]int, topK)
		weights := make([]float32, topK)
		for s, ch := range routes[tIdx] {
			ids[s] = ch.ExpertID
			weights[s] = ch.Weight
			out, err := allExperts[ch.ExpertID].forwardBF16(tok)
			if err != nil {
				t.Fatal(err)
			}
			routedOuts[s] = out
		}
		weighted, err := afmoeWeightedExperts(routedOuts, weights)
		if err != nil {
			t.Fatal(err)
		}
		combined, err := afmoeCombineExperts(sharedOut, weighted, ids, false)
		if err != nil {
			t.Fatal(err)
		}
		ep1Direct[tIdx] = combined
	}

	// Multi-rank EP=4 execution via AfmoeEP4Dispatcher and DispatchAndCombineEP4CPU.
	dispatcher, err := NewAfmoeEP4Dispatcher(plan, allExperts, sharedExpert)
	if err != nil {
		t.Fatalf("NewAfmoeEP4Dispatcher: %v", err)
	}
	ep4Out, stats, err := dispatcher.DispatchAndCombine(tokens, routes)
	if err != nil {
		t.Fatalf("DispatchAndCombineEP4CPU: %v", err)
	}
	if stats.TotalDispatchedAssignments != batchSize*topK {
		t.Fatalf("dispatched assignments = %d, want %d", stats.TotalDispatchedAssignments, batchSize*topK)
	}
	if stats.CrossRankAssignments == 0 || stats.NVLinkDispatchBytes == 0 || stats.NVLinkCombineBytes == 0 {
		t.Fatalf("expected non-zero cross-rank NVLink traffic, got %+v", stats)
	}
	for r := range 4 {
		if stats.ExpertHitsPerRank[r] == 0 {
			t.Fatalf("rank %d received 0 expert hits across batch: %+v", r, stats)
		}
	}

	// Verify bit-for-bit equality between EP=1 direct and EP=4 across every token and element.
	for tIdx := range batchSize {
		for j := range hidden {
			gotBits := math.Float32bits(ep4Out[tIdx][j])
			wantBits := math.Float32bits(ep1Direct[tIdx][j])
			if gotBits != wantBits {
				t.Fatalf("token %d elem %d mismatch: EP4=%v (0x%08x), EP1=%v (0x%08x)",
					tIdx, j, ep4Out[tIdx][j], gotBits, ep1Direct[tIdx][j], wantBits)
			}
		}
	}

	// Also verify DispatchAndCombineEP1CPU matches bit-for-bit.
	ep1HelperOut, err := DispatchAndCombineEP1CPU(tokens, routes, allExperts, sharedExpert)
	if err != nil {
		t.Fatal(err)
	}
	for tIdx := range batchSize {
		for j := range hidden {
			if math.Float32bits(ep1HelperOut[tIdx][j]) != math.Float32bits(ep4Out[tIdx][j]) {
				t.Fatalf("fmt=%s", fmt.Sprintf("EP1 helper mismatch at (%d,%d)", tIdx, j))
			}
		}
	}
}
