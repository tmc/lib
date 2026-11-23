package paretobench_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/examples/internal/paretobench"
)

func ExampleCostPer1MOutputTokens() {
	rate := paretobench.HardwareRate{
		SKU:        "NVIDIA-H100-80GB",
		GPUCount:   1,
		HourlyUSD:  3.60,
		RateSource: "example-rate",
		TDPWatts:   700,
	}
	cost, err := paretobench.CostPer1MOutputTokens(rate, 1000)
	if err != nil {
		log.Fatal(err)
	}
	joules, err := paretobench.JoulesPerOutputToken(rate, 1000)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("$%.2f / 1M output tokens\n", cost)
	fmt.Printf("%.2f J / output token\n", joules)
	// Output:
	// $1.00 / 1M output tokens
	// 0.70 J / output token
}

func Example() {
	rate := paretobench.HardwareRate{
		SKU:        "NVIDIA-H100-80GB",
		GPUCount:   1,
		HourlyUSD:  3.60,
		RateSource: "example-rate",
	}
	plan, err := paretobench.SealPlan(paretobench.CampaignPlan{
		Title:        "Example 2-Engine Teardown",
		Model:        "meta-llama/Meta-Llama-3-8B-Instruct",
		DType:        "bf16",
		GPU:          "NVIDIA-H100-80GB",
		WorkloadHash: "workload-abc123",
		Rate:         rate,
		SLO:          &paretobench.SLO{MaxTTFTP99MS: 200},
		Hypotheses: []paretobench.Hypothesis{
			{
				ID:        "H1",
				Claim:     "sglang lowers cost per 1M output tokens by at least 1.20x vs vllm",
				EngineA:   "sglang",
				EngineB:   "vllm",
				Metric:    paretobench.MetricCostPer1MTok,
				Direction: paretobench.DirectionLower,
				MinRatio:  1.20,
			},
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	sglangCost, err := paretobench.CostPer1MOutputTokens(rate, 1000)
	if err != nil {
		log.Fatal(err)
	}
	vllmCost, err := paretobench.CostPer1MOutputTokens(rate, 800)
	if err != nil {
		log.Fatal(err)
	}

	points := []paretobench.Point{
		{
			Engine: "sglang", Concurrency: 16,
			Model: plan.Model, DType: plan.DType, GPU: plan.GPU, WorkloadHash: plan.WorkloadHash,
			TTFTP50MS: 60, TTFTP99MS: 90, TPOTP99MS: 14,
			OutputTokPerS: 1000, CostPer1MTokUSD: sglangCost,
			Valid: true, EvidenceLabel: paretobench.EvidenceGenerated,
		},
		{
			Engine: "vllm", Concurrency: 16,
			Model: plan.Model, DType: plan.DType, GPU: plan.GPU, WorkloadHash: plan.WorkloadHash,
			TTFTP50MS: 75, TTFTP99MS: 110, TPOTP99MS: 18,
			OutputTokPerS: 800, CostPer1MTokUSD: vllmCost,
			Valid: true, EvidenceLabel: paretobench.EvidenceGenerated,
		},
	}

	report, err := paretobench.Evaluate(plan, points)
	if err != nil {
		log.Fatal(err)
	}
	f := report.Analysis.Frontier3D[0]
	r := report.Results[0]
	fmt.Printf("frontier: %d (%s c=%d $%.2f/1M)\n", len(report.Analysis.Frontier3D), f.Engine, f.Concurrency, f.CostPer1MTokUSD)
	fmt.Printf("%s: %s (%.3fx)\n", r.Hypothesis.ID, r.Verdict, r.ObservedRatio)
	// Output:
	// frontier: 1 (sglang c=16 $1.00/1M)
	// H1: SUPPORTED (1.250x)
}
