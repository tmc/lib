package afmoe

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// afmoe200B is a planning fixture: an AFMoE configuration of about 202B
// parameters (56 layers, 128 experts of width 2304, top-8 routing). No
// checkpoint of this shape is loaded anywhere.
func afmoe200B(dtype string) *afmoeConfig {
	cfg := &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			HiddenSize:        4096,
			IntermediateSize:  12288,
			NumHiddenLayers:   56,
			NumAttentionHeads: 32,
			NumKeyValueHeads:  8,
			ExplicitHeadDim:   128,
			VocabSize:         200192,
			MaxSeqLen:         131072,
			RopeTheta:         10000,
			RmsNormEps:        1e-5,
		},
		DType:                  dtype,
		SlidingWindow:          2048,
		GlobalAttnEveryNLayers: 4,
		NumDenseLayers:         2,
		MoEIntermediateSize:    2304,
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
	cfg.LayerTypes = makeAfmoeLayerTypes(cfg.NumHiddenLayers, cfg.GlobalAttnEveryNLayers)
	return cfg
}

func TestAfmoeMXFP4Config(t *testing.T) {
	raw, err := json.Marshal(afmoe200B("mxfp4"))
	if err != nil {
		t.Fatal(err)
	}
	_, q, err := ParseAfmoeConfigAny(raw)
	if err != nil {
		t.Fatalf("ParseAfmoeConfigAny(mxfp4): %v", err)
	}
	want := AfmoeQuantConfig{QuantMethod: "mxfp4", BlockSize: 32, DataFormat: "e2m1", ScaleFormat: "e8m0"}
	if q == nil || *q != want {
		t.Fatalf("quant config = %+v, want %+v", q, want)
	}

	for _, tt := range []struct {
		name  string
		quant map[string]any
		ok    bool
	}{
		{"defaults", map[string]any{"quant_method": "mxfp4"}, true},
		{"block 32", map[string]any{"quant_method": "mxfp4", "block_size": 32}, true},
		{"block 64", map[string]any{"quant_method": "mxfp4", "block_size": 64}, false},
	} {
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		m["quantization_config"] = tt.quant
		b, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		_, q, err := ParseAfmoeConfigAny(b)
		if (err == nil) != tt.ok {
			t.Errorf("%s: err = %v, want ok %v", tt.name, err, tt.ok)
		}
		if tt.ok && (q == nil || q.DataFormat != "e2m1" || q.ScaleFormat != "e8m0") {
			t.Errorf("%s: quant config = %+v", tt.name, q)
		}
	}
}

func TestAfmoeMXFP4Footprint(t *testing.T) {
	cfg := afmoe200B("mxfp4")
	var params int64
	for _, s := range cfg.tensors() {
		n := int64(1)
		for _, d := range s.Shape {
			n *= int64(d)
		}
		params += n
	}
	fp8 := EstimateAfmoeFootprint(cfg, "mxfp8", 1)
	fp4 := EstimateAfmoeFootprint(cfg, "mxfp4", 1)
	if fp4.TotalParameters != params {
		t.Fatalf("TotalParameters = %d, tensors sum %d", fp4.TotalParameters, params)
	}
	// Routed experts are all MXFP4: 16 data bytes and 1 scale byte per 32.
	routed := fp4.WeightTotalBytes - fp4.ReplicatedBytes
	if want := fp4.RoutedParameters / 32 * 17; routed != want {
		t.Errorf("routed MXFP4 bytes = %d, want %d (17 per 32 weights)", routed, want)
	}
	if routed8 := fp8.WeightTotalBytes - fp8.ReplicatedBytes; routed8 != fp8.RoutedParameters/32*33 {
		t.Errorf("routed MXFP8 bytes = %d, want %d", routed8, fp8.RoutedParameters/32*33)
	}
}

func TestPlanAfmoeResidency(t *testing.T) {
	// GB10: 128 GiB of unified memory; 273 GB/s is the datasheet peak.
	const capacity, gbps = 128 << 30, 273.0
	cfg := afmoe200B("mxfp4")
	for _, tt := range []struct {
		quant          string
		resident       int
		all, withPages bool
	}{
		{"bfloat16", 0, false, false},
		{"mxfp8", 0, false, false},
		{"mxfp8", 32, false, true},
		{"mxfp4", 0, true, true},
	} {
		p, err := PlanAfmoeResidency(cfg, tt.quant, 4096, tt.resident, capacity, gbps)
		if err != nil {
			t.Fatalf("%s/%d: %v", tt.quant, tt.resident, err)
		}
		if p.FitsAllResident != tt.all || p.FitsWithPaging != tt.withPages {
			t.Errorf("%s/%d: fits all %v, with paging %v (%.1f GiB); want %v, %v",
				tt.quant, tt.resident, p.FitsAllResident, p.FitsWithPaging, float64(p.ResidentBytes)/(1<<30), tt.all, tt.withPages)
		}
		paged := tt.resident != 0 && tt.resident < cfg.NumExperts
		if (p.PagedExpertBytes > 0) != paged || (p.StagingBytes > 0) != paged {
			t.Errorf("%s/%d: paged bytes %d, staging %d, want paging %v", tt.quant, tt.resident, p.PagedExpertBytes, p.StagingBytes, paged)
		}
		if p.ResidentBytes != p.ResidentWeightBytes+p.KVCacheBytes+p.StagingBytes {
			t.Errorf("%s/%d: resident bytes %d do not sum", tt.quant, tt.resident, p.ResidentBytes)
		}
		t.Logf("%s resident=%d: %.1f GiB resident, ceiling %.1f tok/s", tt.quant, p.ResidentExpertsPerLayer, float64(p.ResidentBytes)/(1<<30), p.DecodeTokPerSecCeiling)
	}

	// The ceiling halves when the bandwidth halves.
	a, _ := PlanAfmoeResidency(cfg, "mxfp4", 4096, 0, capacity, gbps)
	b, _ := PlanAfmoeResidency(cfg, "mxfp4", 4096, 0, capacity, gbps/2)
	if math.Abs(a.DecodeTokPerSecCeiling-2*b.DecodeTokPerSecCeiling) > 1e-9 {
		t.Errorf("ceilings %g and %g are not 2:1", a.DecodeTokPerSecCeiling, b.DecodeTokPerSecCeiling)
	}

	for _, bad := range []struct {
		resident int
		capacity int64
	}{{-1, capacity}, {129, capacity}, {0, 0}} {
		if _, err := PlanAfmoeResidency(cfg, "mxfp4", 4096, bad.resident, bad.capacity, gbps); err == nil {
			t.Errorf("resident %d capacity %d: no error", bad.resident, bad.capacity)
		}
	}
}

func TestAfmoeMXFP4MoE(t *testing.T) {
	const hidden, inter, experts, topK = 64, 32, 16, 4
	rng := rand.New(rand.NewPCG(99, 2026))
	normal := func(n int, scale float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = afmoeRoundBF16(float32(rng.NormFloat64() * scale))
		}
		return s
	}
	expert := func() afmoeExpertFullF32 {
		n := hidden * inter
		return afmoeExpertFullF32{GateProj: normal(n, 0.25), UpProj: normal(n, 0.25), DownProj: normal(n, 0.25), Hidden: hidden, Inter: inter}
	}
	quantize := func(e afmoeExpertFullF32) afmoeMXFP4Expert {
		q, err := quantizeAfmoeExpertMXFP4(e)
		if err != nil {
			t.Fatal(err)
		}
		return q
	}

	bf16 := make([]afmoeExpertFullF32, experts)
	m := &afmoeMXFP4MoE{
		Hidden: hidden, TopK: topK, RouteNorm: true, RouteEps: 1e-20, RouteScale: 2.826,
		RouterGate: normal(experts*hidden, 0.2),
		ExpertBias: normal(experts, 0.05),
		Experts:    make([]afmoeMXFP4Expert, experts),
	}
	for i := range bf16 {
		bf16[i] = expert()
		m.Experts[i] = quantize(bf16[i])
	}
	shared := expert()
	m.Shared = quantize(shared)
	x := normal(hidden, 0.5)

	got, ids, err := m.forward(x)
	if err != nil {
		t.Fatalf("forward: %v", err)
	}

	// BF16 reference: same routing, unquantized experts.
	logits := make([]float32, experts)
	for e := range experts {
		var sum float32
		for c, w := range m.RouterGate[e*hidden : (e+1)*hidden] {
			sum += w * x[c]
		}
		logits[e] = afmoeRoundBF16(sum)
	}
	wantIDs, weights, err := afmoeRoute(logits, m.ExpertBias, topK, true, 1e-20, 2.826)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, wantIDs) {
		t.Fatalf("routed to %v, want %v", ids, wantIDs)
	}
	ref, err := shared.forwardBF16(x)
	if err != nil {
		t.Fatal(err)
	}
	outs := make([][]float32, topK)
	for i, id := range wantIDs {
		if outs[i], err = bf16[id].forwardBF16(x); err != nil {
			t.Fatal(err)
		}
	}
	weighted, err := afmoeWeightedExperts(outs, weights)
	if err != nil {
		t.Fatal(err)
	}
	if ref, err = afmoeCombineExperts(ref, weighted, wantIDs, false); err != nil {
		t.Fatal(err)
	}
	var dot, gg, rr float64
	for i := range ref {
		dot += float64(got[i]) * float64(ref[i])
		gg += float64(got[i]) * float64(got[i])
		rr += float64(ref[i]) * float64(ref[i])
	}
	if cos := dot / math.Sqrt(gg*rr); cos < 0.96 {
		t.Errorf("MXFP4 MoE vs BF16 reference cosine = %.4f, want >= 0.96", cos)
	}

	// A NaN scale (0xff) in a routed expert's first block must fail, not
	// produce output.
	bad := *m
	bad.Experts = slices.Clone(m.Experts)
	gate := slices.Clone(bad.Experts[ids[0]].Gate)
	gate[16] = 0xff
	bad.Experts[ids[0]].Gate = gate
	if _, _, err := bad.forward(x); err == nil {
		t.Error("forward with a NaN block scale: no error")
	}
	for _, k := range []int{0, experts + 1} {
		bad := *m
		bad.TopK = k
		if _, _, err := bad.forward(x); err == nil {
			t.Errorf("TopK %d: no error", k)
		}
	}
	if _, err := quantizeAfmoeExpertMXFP4(afmoeExpertFullF32{Hidden: 48, Inter: 32}); err == nil {
		t.Error("hidden 48: no error")
	}
}
