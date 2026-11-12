package main

import (
	"fmt"
	"strings"
)

func ExampleParseTopologyJSON() {
	const raw = `{
		"hidden_size": 512,
		"intermediate_size": 2048,
		"num_hidden_layers": 8,
		"num_attention_heads": 8,
		"num_key_value_heads": 2,
		"head_dim": 64,
		"vocab_size": 16384,
		"sliding_window": 1024,
		"global_attn_every_n_layers": 4,
		"num_experts": 16,
		"num_experts_per_tok": 2,
		"moe_intermediate_size": 512,
		"num_dense_layers": 2,
		"score_func": "sigmoid",
		"route_norm": true
	}`

	topo, err := ParseTopologyJSON(strings.NewReader(raw))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("layers=%d sliding=%d full=%d dense=%d moe=%d taps=%v\n",
		topo.NumLayers,
		topo.NumSlidingLayers(),
		topo.NumFullLayers(),
		topo.NumDenseLayers(),
		topo.NumMoELayers(),
		topo.DefaultTapLayers(),
	)
	// Output:
	// layers=8 sliding=6 full=2 dense=2 moe=6 taps=[5 6 7]
}

func ExampleTopology_EstimateFootprint() {
	topo, err := PresetTopology("small")
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	rep := topo.EstimateFootprint(DTypeMXFP8, 4, 1, 2048, 128<<30)
	fmt.Printf("dtype=%s ep=%d routed_smaller=%v kv_hybrid_smaller=%v fits=%v\n",
		rep.DType,
		rep.EPDegree,
		rep.RoutedParamsPerRank == rep.RoutedParamsTotal/4,
		rep.KVCacheBytes < rep.KVCacheDenseEqBytes,
		rep.FitsInHBM,
	)
	// Output:
	// dtype=mxfp8 ep=4 routed_smaller=true kv_hybrid_smaller=true fits=true
}

func ExampleRunEndToEndSearch() {
	cfg := DefaultSearchPipelineConfig()
	cfg.TargetArch = "sm_121a" // GB10, the only sm_121 product
	rep, err := RunEndToEndSearch(cfg)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("enumerated=%d pruned=%d rejected_mutants=%d survivors=%d winner=%s canary_rollback=%v\n",
		rep.TotalEnumerated,
		rep.PrunedCount,
		len(rep.RejectedCandidates),
		len(rep.SurvivingCandidates),
		rep.Winner.CandidateID,
		rep.FaultyPromotionCanary != nil && rep.FaultyPromotionCanary.RolledBackToWinner,
	)
	// Output:
	// enumerated=15 pruned=4 rejected_mutants=3 survivors=8 winner=cand_12_fused_norm_gu_vec8_4row_t128 canary_rollback=true
}

func ExampleClassifyBatchBucket() {
	for _, b := range []int{1, 3, 8, 12, 24} {
		fmt.Printf("M=%d -> %s (rep=%d)\n", b, ClassifyBatchBucket(b), RepresentativeBatchForBucket(ClassifyBatchBucket(b)))
	}
	// Output:
	// M=1 -> B1 (rep=1)
	// M=3 -> B2_4 (rep=4)
	// M=8 -> B5_8 (rep=8)
	// M=12 -> B9_16 (rep=16)
	// M=24 -> B17_PLUS (rep=32)
}
