// Package paretobench analyzes multi-engine LLM inference benchmarks across
// cost, latency, and throughput, computes exact 3D and 2D Pareto frontiers,
// verifies preregistered hypotheses, and renders local-only teardown artifacts.
//
// Benchmark measurements from servebench/v1 records ([ReadServebench]) and
// inferbenchsglang records ([ReadSGLangRecord]) are normalized into [Point]
// values carrying hardware economics ([CostPer1MOutputTokens]), provenance
// labels ([EvidenceMeasured], [EvidenceCited], [EvidenceGenerated],
// [EvidenceDerived]), and contention state.
//
// [Analyze] excludes invalid, contended, and non-finite points from frontier
// computation, applies an optional [SLO], and returns the exact non-dominated
// sets for 3D (cost, TTFT p99, throughput) and its two 2D projections
// ([ProjCostVsTTFT] and [ProjCostVsThroughput]).
//
// Preregistered comparisons are sealed before inspection with [SealPlan],
// verified fail-closed with [VerifyPlan], and scored by [Evaluate]. [Evaluate]
// enforces strict apples-to-apples comparability on model, dtype, GPU, and
// workload hash, and rejects contended arms rather than comparing unequal runs.
//
// [WriteSVG], [WriteMarkdown], and [WriteJSON] emit deterministic local-only
// artifacts with no external dependencies.
//
// Basic usage:
//
//	rate := paretobench.HardwareRate{
//		SKU:        "NVIDIA-H100-80GB",
//		GPUCount:   1,
//		HourlyUSD:  3.50,
//		RateSource: "on-demand-list",
//	}
//	cost, err := paretobench.CostPer1MOutputTokens(rate, 1000)
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Printf("$%.2f / 1M output tokens\n", cost)
package paretobench
