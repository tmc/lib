package stepplan_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
	"github.com/tmc/lib/nvidia/x/egraph/tensorparallel"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

type nativeTraceStatus string

const (
	traceVerified nativeTraceStatus = "PASS"
	traceNotRun   nativeTraceStatus = "NOT_RUN"
)

type inventoryEntry struct {
	ID                    string
	Name                  string
	Description           string
	IRSummary             string
	WhereDecided          []string
	HandWrittenOracle     string
	NativeTraceStatus     nativeTraceStatus
	NativeTraceProvenance string
	NativeTraceReason     string
}

type inventorySummary struct {
	Total                  int
	ExpressivenessVerified int
	NativeTraceVerified    int
	NativeTraceNotRun      int
}

func summarizeInventory(entries []inventoryEntry) inventorySummary {
	var s inventorySummary
	s.Total = len(entries)
	for _, e := range entries {
		if e.HandWrittenOracle != "" {
			s.ExpressivenessVerified++
		}
		switch e.NativeTraceStatus {
		case traceVerified:
			s.NativeTraceVerified++
		default:
			s.NativeTraceNotRun++
		}
	}
	return s
}

const lane58L4Provenance = "NVIDIA L4 (sm_89), Driver 580.178.04, CUDA 12.9, Llama-3.2-1B-Instruct BF16 (48 embedded step records: 27 eager/graph_capture + 21 graph_hit in testdata/lane58_l4_recorded_steps.jsonl)"

func configInventory() []inventoryEntry {
	return []inventoryEntry{
		{
			ID:          "C01",
			Name:        "default-bf16",
			Description: "Single-GPU BF16 serving defaults (PrefillChunk=512, MaxPrefill=2048 idle, MaxDecode=64, MaxOutputs=128, Tile=16, CUDA Graph per serveShape)",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, mixed(decode(M), prefill(chunk<=512)))`,
			WhereDecided: []string{
				"examples/llama-infer/serve_cuda.go:25-33",
				"examples/llama-infer/serve_cuda.go:845-1002",
				"examples/llama-infer/serve_cuda.go:1290-1435",
				"examples/llama-infer/serve_plan_cache.go:19-37",
				"examples/llama-infer/serve_backend_cuda.go:349-456",
				"examples/internal/continuousbatch/scheduler.go:14-49,179-265",
			},
			HandWrittenOracle:     "serve_cuda.go:ops(sh)",
			NativeTraceStatus:     traceVerified,
			NativeTraceProvenance: lane58L4Provenance,
			NativeTraceReason:     "verified across 48 embedded L4 step records (27 eager/graph_capture + 21 graph_hit) with 0 launch-count mismatches",
		},
		{
			ID:          "C02",
			Name:        "default-fp8",
			Description: "Single-GPU FP8 serving weights with optional ServeScaleLogitsFP8 and splits=1",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, mixed(decode(M), prefill(chunk<=512))) [dtype=fp8]`,
			WhereDecided: []string{
				"examples/llama-infer/serve_cuda.go:748-753",
				"examples/llama-infer/serve_cuda.go:1303-1435",
				"examples/llama-infer/fp8_kv_cuda.go:1-120",
			},
			HandWrittenOracle: "serve_cuda.go:ops(sh) [s.fp8=true]",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "recorded L4 serving step logs are BF16 only; no FP8 step JSONL trace recorded yet",
		},
		{
			ID:          "C03",
			Name:        "lane59-admission-budget",
			Description: "ITL-aware prompt admission policy with live theta StepBudgetNS, StepBudgetMult, PromptRowsCap, and BurstCoalesceNS",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, mixed(decode(M), prefill(chunk<=theta.PromptRowsCap)))`,
			WhereDecided: []string{
				"examples/llama-infer/serve_cuda.go:26-27",
				"examples/llama-infer/serve_backend_cuda.go:349-413",
				"examples/internal/continuousbatch/scheduler.go:179-265",
			},
			HandWrittenOracle: "serve_cuda.go:ops(sh) + ThetaRef->DeadlineNs",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "Phase 2 native sweep pending GPU run; only 512-cap default is in recorded L4 traces",
		},
		{
			ID:          "C04",
			Name:        "lane61-burst-prefill",
			Description: "Burst prefill with idle M=0 IdlePrefillRows=4096 and populated WarmSet graph pre-capture",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, mixed(decode(M), prefill(idle<=4096))) + WarmSet`,
			WhereDecided: []string{
				"examples/llama-infer/serve_cuda.go:26-29",
				"examples/llama-infer/serve_cuda.go:850-852",
				"examples/llama-infer/serve_cuda.go:1613-1639",
			},
			HandWrittenOracle: "serve_cuda.go:ops(sh) + WarmSet graph-hit lowering across 512..4096",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "4096-row + H3 warm-set native sweep pending GPU run",
		},
		{
			ID:          "C05",
			Name:        "lane67-A0",
			Description: "SLO scheduler baseline arm A0 (unpartitioned TotalSMs, current mixed defaults)",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, mixed(decode(M), prefill(P)))`,
			WhereDecided: []string{
				"examples/llama-infer/serve_cuda.go:25-33,845-1002",
			},
			HandWrittenOracle:     "serve_cuda.go:ops(sh)",
			NativeTraceStatus:     traceVerified,
			NativeTraceProvenance: lane58L4Provenance,
			NativeTraceReason:     "identical execution configuration to C01 verified on recorded L4 traces (0 mismatches)",
		},
		{
			ID:          "C06",
			Name:        "lane67-A1",
			Description: "Hand-tuned policy arm A1 (WarmSet + live theta admission caps)",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, mixed(decode(M), prefill(chunk))) + WarmSet + ThetaRef`,
			WhereDecided: []string{
				"examples/llama-infer/serve_cuda.go:25-33,1290-1435",
				"examples/internal/continuousbatch/scheduler.go:179-265",
			},
			HandWrittenOracle: "serve_cuda.go:ops(sh) + WarmSet + ThetaRef",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "no native A1 serving step trace recorded yet",
		},
		{
			ID:          "C07",
			Name:        "lane67-A2",
			Description: "Temporal planner arm A2 without spatial SM split: seq(decode, prefill) substeps",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, seq(decode(M), prefill(chunk)))`,
			WhereDecided: []string{
				"examples/llama-infer/serve_backend_cuda.go:415-456",
			},
			HandWrittenOracle: "two consecutive serve_cuda.go:ops(sh) substeps (decode substep 0 + prefill substep 1)",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "sequential substep arm A2 has no native step trace yet",
		},
		{
			ID:          "C08",
			Name:        "lane67-A3",
			Description: "Spatial green-context SM split arm A3 (e.g. 25/75 or 50/50 concurrent streams)",
			IRSummary:   `place("gpu0", tp=1, ep=1, dp=1, par(part(k), decode(M), part(N-k), prefill(chunk)))`,
			WhereDecided: []string{
				"examples/llama-infer/serve_cuda.go:539-555",
				"nvidia/x/cudagreen",
				"nvidia/x/rankgroup",
			},
			HandWrittenOracle: "two concurrent green-context stream descriptors (streams 0, 1 with SMs k, N-k) + per-stream ops(sh)",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "spatial green-context split arm A3 has no native step trace yet",
		},
		{
			ID:          "C09",
			Name:        "lane55-mixed-x2",
			Description: "2xL4 data-parallel DP=2 independent mixed engines",
			IRSummary:   `place("rack2xl4", tp=1, ep=1, dp=2, mixed(decode(M), prefill(chunk)))`,
			WhereDecided: []string{
				"examples/llama-infer/cluster_node.go:1-120",
			},
			HandWrittenOracle: "ActiveRanks=0b11, RankTokens=[n0,n1], per-DP-rank serve_cuda.go:ops(sh)",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "2xL4 native serving run not executed yet",
		},
		{
			ID:          "C10",
			Name:        "lane55-prefill-decode",
			Description: "2xL4 static disaggregated prefill GPU 0 -> P2P KV transfer -> decode GPU 1",
			IRSummary:   `seq(kvxfer(place("prefill0",1,1,1,prefill(r)), "prefill0","decode1", bytes), place("decode1",1,1,1,decode_slot(r)))`,
			WhereDecided: []string{
				"examples/llama-infer/cluster_node.go:1-120",
				"nvidia/x/cudafabric",
				"nvidia/x/rankgroup",
			},
			HandWrittenOracle: "prefill ops(sh) on rank 0 -> kvxfer peer copy -> decode ops(sh) on rank 1",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "2xL4 disaggregated serving run not executed yet",
		},
		{
			ID:          "C11",
			Name:        "lane55-dynamic",
			Description: "2xL4 queue-depth-driven transition between mixed-x2 and disaggregated prefill+decode via theta.PDRoleThresholdRef",
			IRSummary:   `place("rack2xl4", tp=1, ep=1, dp=2, ...) + ThetaRef.PDRoleThresholdRef`,
			WhereDecided: []string{
				"examples/llama-infer/cluster_node.go:1-120",
				"nvidia/x/cudafabric",
			},
			HandWrittenOracle: "theta-switched mixed-x2 vs kvxfer disaggregated descriptors and launch sequences",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "2xL4 dynamic role-switch run not executed yet",
		},
		{
			ID:          "C12",
			Name:        "lane14-tp2-unfused",
			Description: "TP=2 over rankgroup.Group with explicit AllReduce after OProj and FFN (FuseNone)",
			IRSummary:   `place("tp2", tp=2, ep=1, dp=1, shard_allreduce(2, shard("tp", 2, "none", layer_block)))`,
			WhereDecided: []string{
				"examples/nvidia/llama-infer/tp.go:117-166,626-703",
				"examples/nvidia/llama-infer/main.go:478-513",
				"nvidia/x/egraph/tensorparallel/tensorparallel.go:172-251",
			},
			HandWrittenOracle: "examples/nvidia/llama-infer/tp.go:tpDecoder.step() [FuseNone]",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "tpDecoder lives in examples/nvidia/llama-infer and is not wired into examples/llama-infer step JSONL logger",
		},
		{
			ID:          "C13",
			Name:        "lane14-tp2-fused",
			Description: "TP=2 single-device FuseReduceAdd epilogue with memset+barrier ordering",
			IRSummary:   `place("tp2", tp=2, ep=1, dp=1, shard("tp", 2, "red.add", layer_block))`,
			WhereDecided: []string{
				"examples/nvidia/llama-infer/tp.go:118-120,629-696",
				"nvidia/x/egraph/tensorparallel/tensorparallel.go:57-85,324-350",
			},
			HandWrittenOracle: "examples/nvidia/llama-infer/tp.go:tpDecoder.step() [FuseReduceAdd]",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "no recorded serving step JSONL trace on disk for TP=2 FuseReduceAdd",
		},
		{
			ID:          "C14",
			Name:        "ep-moe",
			Description: "Expert-parallel MoE layer (EP>1) with route, layout, optional side-stream shared expert, alltoall dispatch, grouped expert GEMMs, and alltoall combine",
			IRSummary:   `place("ep", tp=1, ep=E, dp=1, ep_combine(E, shard("ep", E, "none", ep_dispatch(E, moe_layer))))`,
			WhereDecided: []string{
				"nvidia/x/egraph/expertparallel/plan.go:235-267",
			},
			HandWrittenOracle: "nvidia/x/egraph/expertparallel/plan.go:Plan.Stages() and Plan.Collectives()",
			NativeTraceStatus: traceNotRun,
			NativeTraceReason: "no recorded MoE serving step JSONL trace on disk",
		},
	}
}

func buildInventoryPlan(id string, model stepplan.ModelDims) (*stepplan.Plan, error) {
	if model == (stepplan.ModelDims{}) {
		model = stepplan.DefaultLlama1BModelDims()
	}

	defaultBuckets := []stepplan.BucketKey{
		{DecodeRows: 1, PromptRows: 0, PaddedRows: 1, OutputRows: 1, SingleRows: 1, Tiles: false},
		{DecodeRows: 4, PromptRows: 0, PaddedRows: 4, OutputRows: 4, SingleRows: 4, Tiles: false},
		{DecodeRows: 0, PromptRows: 390, PaddedRows: 416, OutputRows: 1, SingleRows: 0, Tiles: true},
		{DecodeRows: 1, PromptRows: 511, PaddedRows: 512, OutputRows: 2, SingleRows: 1, Tiles: true},
		{DecodeRows: 64, PromptRows: 0, PaddedRows: 64, OutputRows: 64, SingleRows: 64, Tiles: false},
	}

	cfg := stepplan.PlanConfig{
		ConfigID:  id,
		Model:     model,
		Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleMixed, PrefillChunk: 512, IdlePrefillRows: 2048, CUDAGraph: true},
		Partition: stepplan.PartitionSpec{TotalSMs: 58, DecodeSMs: 58, PrefillSMs: 0},
		Placement: stepplan.PlacementSpec{Group: "gpu0", Ranks: 1, TP: 1, EP: 1, DP: 1},
		Buckets:   defaultBuckets,
		WarmSet:   defaultBuckets,
	}

	switch id {
	case "C01":
		cfg.Name = "default-bf16"
		cfg.Model.DType = "bf16"
	case "C02":
		cfg.Name = "default-fp8"
		cfg.Model.DType = "fp8"
		cfg.Model.ScaleLogits = true
	case "C03":
		cfg.Name = "lane59-admission-budget"
		cfg.Theta = stepplan.ThetaRef{
			StepBudgetNSRef:    "theta.step_budget_ns",
			StepBudgetMultRef:  "theta.step_budget_mult",
			PromptRowsCapRef:   "theta.prompt_rows_per_step",
			BurstCoalesceNSRef: "theta.burst_coalesce_ns",
		}
	case "C04":
		cfg.Name = "lane61-burst-prefill"
		cfg.Schedule.IdlePrefillRows = 4096
		burstBuckets := append([]stepplan.BucketKey(nil), defaultBuckets...)
		for _, w := range []int{1024, 2048, 4096} {
			burstBuckets = append(burstBuckets, stepplan.BucketKey{
				DecodeRows: 0, PromptRows: w, PaddedRows: stepdesc.PadRows(w), OutputRows: 1, SingleRows: 0, Tiles: true,
			})
		}
		cfg.Buckets = burstBuckets
		cfg.WarmSet = burstBuckets
	case "C05":
		cfg.Name = "lane67-A0"
		cfg.Model.DType = "bf16"
	case "C06":
		cfg.Name = "lane67-A1"
		cfg.Schedule.IdlePrefillRows = 4096
		cfg.Theta = stepplan.ThetaRef{
			StepBudgetNSRef:   "theta.step_budget_ns",
			PromptRowsCapRef:  "theta.prompt_rows_per_step",
			IdlePrefillCapRef: "theta.idle_prefill_rows",
		}
	case "C07":
		cfg.Name = "lane67-A2"
		cfg.Schedule.Kind = stepplan.ScheduleSeqDecodePrefill
	case "C08":
		cfg.Name = "lane67-A3"
		cfg.Schedule.Kind = stepplan.ScheduleParSplit
		cfg.Partition = stepplan.PartitionSpec{TotalSMs: 56, DecodeSMs: 14, PrefillSMs: 42, GreenContext: true}
	case "C09":
		cfg.Name = "lane55-mixed-x2"
		cfg.Placement = stepplan.PlacementSpec{Group: "rack2xl4", Ranks: 2, TP: 1, EP: 1, DP: 2}
	case "C10":
		cfg.Name = "lane55-prefill-decode"
		kvBytes := 2 * cfg.Model.Layers * cfg.Model.KVHeads * cfg.Model.HeadDim * 2
		cfg.Placement = stepplan.PlacementSpec{
			Group:         "rack2xl4",
			Ranks:         2,
			TP:            1,
			EP:            1,
			DP:            1,
			Disaggregated: true,
			PrefillGroup:  "prefill0",
			DecodeGroup:   "decode1",
			KVBytesPerRow: kvBytes,
		}
	case "C11":
		cfg.Name = "lane55-dynamic"
		kvBytes := 2 * cfg.Model.Layers * cfg.Model.KVHeads * cfg.Model.HeadDim * 2
		cfg.Placement = stepplan.PlacementSpec{
			Group:         "rack2xl4",
			Ranks:         2,
			TP:            1,
			EP:            1,
			DP:            2,
			PrefillGroup:  "prefill0",
			DecodeGroup:   "decode1",
			KVBytesPerRow: kvBytes,
		}
		cfg.Theta = stepplan.ThetaRef{
			StepBudgetNSRef:    "theta.step_budget_ns",
			PDRoleThresholdRef: "theta.pd_role_queue_threshold",
		}
	case "C12":
		cfg.Name = "lane14-tp2-unfused"
		cfg.Schedule.CUDAGraph = false
		cfg.Placement = stepplan.PlacementSpec{Group: "tp2", Ranks: 2, TP: 2, EP: 1, DP: 1, Fusion: tensorparallel.FuseNone}
		cfg.Buckets = []stepplan.BucketKey{{DecodeRows: 1, PromptRows: 0, PaddedRows: 1, OutputRows: 1, SingleRows: 1, Tiles: false}}
		cfg.WarmSet = nil
	case "C13":
		cfg.Name = "lane14-tp2-fused"
		cfg.Schedule.CUDAGraph = false
		cfg.Placement = stepplan.PlacementSpec{Group: "tp2", Ranks: 2, TP: 2, EP: 1, DP: 1, Fusion: tensorparallel.FuseReduceAdd}
		cfg.Buckets = []stepplan.BucketKey{{DecodeRows: 1, PromptRows: 0, PaddedRows: 1, OutputRows: 1, SingleRows: 1, Tiles: false}}
		cfg.WarmSet = nil
	case "C14":
		cfg.Name = "ep-moe"
		cfg.Schedule.CUDAGraph = false
		if cfg.Model.Experts == 0 {
			cfg.Model.Experts = 32
		}
		if cfg.Model.TopK == 0 {
			cfg.Model.TopK = 4
		}
		if cfg.Model.SharedInter == 0 {
			cfg.Model.SharedInter = 256
		}
		if cfg.Model.Hidden > 512 {
			cfg.Model.Layers = 2
			cfg.Model.Hidden = 128
			cfg.Model.Intermediate = 256
			cfg.Model.Heads = 4
			cfg.Model.KVHeads = 2
			cfg.Model.HeadDim = 32
		}
		cfg.Placement = stepplan.PlacementSpec{Group: "ep2", Ranks: 2, TP: 1, EP: 2, DP: 1}
		cfg.Buckets = []stepplan.BucketKey{{DecodeRows: 8, PromptRows: 0, PaddedRows: 8, OutputRows: 8, SingleRows: 8, Tiles: false}}
		cfg.WarmSet = nil
	default:
		return nil, fmt.Errorf("stepplan_test: unknown inventory config %q", id)
	}

	return stepplan.LowerPlan(cfg)
}

func lowerStepOps(plan *stepplan.Plan, step stepplan.StepInput) ([]stepplan.LaunchOp, error) {
	_, subOps, err := stepplan.LowerStep(plan, step)
	if err != nil {
		return nil, err
	}
	var flat []stepplan.LaunchOp
	for _, ops := range subOps {
		flat = append(flat, ops...)
	}
	return flat, nil
}
