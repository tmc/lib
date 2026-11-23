package paretobench

import (
	"bytes"
	"encoding/json"
	"encoding/xml"
	"io"
	"math"
	"strings"
	"testing"
)

func testRate() HardwareRate {
	return HardwareRate{
		SKU:        "NVIDIA-H100-80GB",
		GPUCount:   1,
		HourlyUSD:  3.60,
		RateSource: "unit-test-rate",
		TDPWatts:   700,
	}
}

func makeTestPoint(t *testing.T, engine string, conc int, ttftP99, outTokPerS float64) Point {
	t.Helper()
	rate := testRate()
	cost, err := CostPer1MOutputTokens(rate, outTokPerS)
	if err != nil {
		t.Fatalf("CostPer1MOutputTokens: %v", err)
	}
	return Point{
		Engine:          engine,
		ConfigLabel:     engine + "-v1",
		Concurrency:     conc,
		Model:           "meta-llama/Meta-Llama-3-8B-Instruct",
		DType:           "bf16",
		GPU:             rate.SKU,
		Driver:          "570.124.06",
		WorkloadHash:    "wk-deadbeef",
		PromptSetHash:   "ps-1234",
		TTFTP50MS:       ttftP99 * 0.6,
		TTFTP99MS:       ttftP99,
		TPOTP99MS:       16.0,
		OutputTokPerS:   outTokPerS,
		GoodputReqPerS:  outTokPerS / 128.0,
		CostPer1MTokUSD: cost,
		Valid:           true,
		EvidenceLabel:   EvidenceMeasured,
	}
}

func testSealedPlan(t *testing.T) CampaignPlan {
	t.Helper()
	plan, err := SealPlan(CampaignPlan{
		Title:        "3-Engine Llama-3-8B Pareto Teardown",
		Model:        "meta-llama/Meta-Llama-3-8B-Instruct",
		DType:        "bf16",
		GPU:          "NVIDIA-H100-80GB",
		WorkloadHash: "wk-deadbeef",
		Rate:         testRate(),
		SLO:          &SLO{MaxTTFTP99MS: 250, MaxTPOTP99MS: 40},
		Hypotheses: []Hypothesis{
			{
				ID:        "H1",
				Claim:     "sglang lowers cost/1M tokens >= 1.20x vs vllm",
				EngineA:   "sglang",
				EngineB:   "vllm",
				Metric:    MetricCostPer1MTok,
				Direction: DirectionLower,
				MinRatio:  1.20,
			},
			{
				ID:           "H2",
				Claim:        "sglang achieves >= 1.20x higher output throughput vs vllm under 200ms TTFT p99",
				EngineA:      "sglang",
				EngineB:      "vllm",
				Metric:       MetricOutputTokPerS,
				Direction:    DirectionHigher,
				MinRatio:     1.20,
				MaxTTFTP99MS: 200,
			},
			{
				ID:        "H3",
				Claim:     "llama-infer achieves >= 2.00x lower TTFT p99 vs sglang",
				EngineA:   "llama-infer",
				EngineB:   "sglang",
				Metric:    MetricTTFTP99MS,
				Direction: DirectionLower,
				MinRatio:  2.00,
			},
		},
	})
	if err != nil {
		t.Fatalf("SealPlan: %v", err)
	}
	return plan
}

func TestHardwareRateAndCost(t *testing.T) {
	rate := testRate()
	if err := rate.Validate(); err != nil {
		t.Fatalf("valid rate failed: %v", err)
	}
	cost, err := CostPer1MOutputTokens(rate, 1000)
	if err != nil {
		t.Fatalf("CostPer1MOutputTokens: %v", err)
	}
	if math.Abs(cost-1.0) > 1e-12 {
		t.Fatalf("cost = %v, want 1.0", cost)
	}
	j, err := JoulesPerOutputToken(rate, 1000)
	if err != nil {
		t.Fatalf("JoulesPerOutputToken: %v", err)
	}
	if math.Abs(j-0.7) > 1e-12 {
		t.Fatalf("joules = %v, want 0.7", j)
	}

	badRates := []struct {
		name string
		rate HardwareRate
	}{
		{"empty_sku", HardwareRate{GPUCount: 1, HourlyUSD: 3.5, RateSource: "src"}},
		{"zero_gpu", HardwareRate{SKU: "H100", GPUCount: 0, HourlyUSD: 3.5, RateSource: "src"}},
		{"neg_gpu", HardwareRate{SKU: "H100", GPUCount: -1, HourlyUSD: 3.5, RateSource: "src"}},
		{"zero_usd", HardwareRate{SKU: "H100", GPUCount: 1, HourlyUSD: 0, RateSource: "src"}},
		{"neg_usd", HardwareRate{SKU: "H100", GPUCount: 1, HourlyUSD: -2, RateSource: "src"}},
		{"nan_usd", HardwareRate{SKU: "H100", GPUCount: 1, HourlyUSD: math.NaN(), RateSource: "src"}},
		{"inf_usd", HardwareRate{SKU: "H100", GPUCount: 1, HourlyUSD: math.Inf(1), RateSource: "src"}},
		{"empty_source", HardwareRate{SKU: "H100", GPUCount: 1, HourlyUSD: 3.5}},
		{"neg_tdp", HardwareRate{SKU: "H100", GPUCount: 1, HourlyUSD: 3.5, RateSource: "src", TDPWatts: -1}},
		{"nan_tdp", HardwareRate{SKU: "H100", GPUCount: 1, HourlyUSD: 3.5, RateSource: "src", TDPWatts: math.NaN()}},
	}
	for _, tc := range badRates {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.rate.Validate(); err == nil {
				t.Fatalf("expected error for %+v", tc.rate)
			}
			if _, err := CostPer1MOutputTokens(tc.rate, 500); err == nil {
				t.Fatalf("expected cost error for %+v", tc.rate)
			}
		})
	}

	badToks := []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)}
	for _, tok := range badToks {
		if _, err := CostPer1MOutputTokens(rate, tok); err == nil {
			t.Fatalf("expected error for throughput %v", tok)
		}
		if _, err := JoulesPerOutputToken(rate, tok); err == nil {
			t.Fatalf("expected joules error for throughput %v", tok)
		}
	}

	noTDP := rate
	noTDP.TDPWatts = 0
	if _, err := JoulesPerOutputToken(noTDP, 500); err == nil {
		t.Fatal("expected error when TDPWatts == 0")
	}
}

func TestReadServebench(t *testing.T) {
	const fixture = `{
		"schema": "servebench/v1",
		"engine": {"name": "vllm", "version": "0.8.4", "commit": "abcdef1234567890"},
		"model": {"id": "meta-llama/Meta-Llama-3-8B-Instruct", "dtype": "bf16"},
		"gpu": {"index": 0, "name": "NVIDIA-H100-80GB", "driver": "570.124.06"},
		"system_info": {"gpu_name": "NVIDIA-H100-80GB", "driver_version": "570.124.06", "host_cpu_contended": false},
		"workload": {"api": "chat", "sha256": "wk-deadbeef"},
		"gpu_samples": [{"when": "before", "apps": [{"pid": 100, "name": "vllm", "engine": true}]}],
		"contention_timeline": {"samples": 20, "duration_ms": 2000},
		"contended": false,
		"points": [
			{
				"concurrency": 1,
				"prompt_set_sha256": "ps-c1",
				"valid": true,
				"summary": {
					"output_throughput": 250.0,
					"goodput": 2.0,
					"ttft": {"p50": 0.032, "p99": 0.045},
					"tpot": {"p50": 0.008, "p99": 0.011}
				}
			},
			{
				"concurrency": 64,
				"prompt_set_sha256": "ps-c64",
				"valid": false,
				"invalid": "3 of 64 requests failed",
				"summary": null
			}
		]
	}`

	pts, err := ReadServebench(strings.NewReader(fixture), "", testRate(), EvidenceMeasured)
	if err != nil {
		t.Fatalf("ReadServebench: %v", err)
	}
	if len(pts) != 2 {
		t.Fatalf("len(pts) = %d, want 2", len(pts))
	}
	p0 := pts[0]
	if p0.Engine != "vllm" || p0.ConfigLabel != "0.8.4@abcdef123456" {
		t.Fatalf("unexpected engine/config: %q / %q", p0.Engine, p0.ConfigLabel)
	}
	if math.Abs(p0.TTFTP50MS-32.0) > 1e-9 || math.Abs(p0.TTFTP99MS-45.0) > 1e-9 || math.Abs(p0.TPOTP99MS-11.0) > 1e-9 {
		t.Fatalf("expected ms conversion: ttft50=%v ttft99=%v tpot99=%v", p0.TTFTP50MS, p0.TTFTP99MS, p0.TPOTP99MS)
	}
	if math.Abs(p0.CostPer1MTokUSD-4.0) > 1e-9 {
		t.Fatalf("cost = %v, want 4.0", p0.CostPer1MTokUSD)
	}
	if p0.Contended || !p0.Valid || p0.EvidenceLabel != EvidenceMeasured {
		t.Fatalf("unexpected validity/contention: %+v", p0)
	}
	p1 := pts[1]
	if p1.Valid || !strings.Contains(p1.InvalidReason, "failed") {
		t.Fatalf("expected second point invalid, got %+v", p1)
	}

	// Verify every contention signal marks points Contended=true.
	contentionCases := []struct {
		name string
		raw  string
	}{
		{
			"contended_flag",
			`{"schema":"servebench/v1","engine":{"name":"vllm"},"model":{"id":"m","dtype":"bf16"},"gpu":{"name":"H100"},"workload":{"sha256":"w"},"contended":true,"points":[{"concurrency":1,"valid":true,"summary":{"output_throughput":100,"ttft":{"p50":0.02,"p99":0.05},"tpot":{"p99":0.01}}}]}`,
		},
		{
			"contended_by",
			`{"schema":"servebench/v1","engine":{"name":"vllm"},"model":{"id":"m","dtype":"bf16"},"gpu":{"name":"H100"},"workload":{"sha256":"w"},"contended_by":[{"pid":99,"name":"train.py"}],"points":[{"concurrency":1,"valid":true,"summary":{"output_throughput":100,"ttft":{"p50":0.02,"p99":0.05},"tpot":{"p99":0.01}}}]}`,
		},
		{
			"unattributed",
			`{"schema":"servebench/v1","engine":{"name":"vllm"},"model":{"id":"m","dtype":"bf16"},"gpu":{"name":"H100"},"workload":{"sha256":"w"},"unattributed":true,"points":[{"concurrency":1,"valid":true,"summary":{"output_throughput":100,"ttft":{"p50":0.02,"p99":0.05},"tpot":{"p99":0.01}}}]}`,
		},
		{
			"timeline_gpu_interval",
			`{"schema":"servebench/v1","engine":{"name":"vllm"},"model":{"id":"m","dtype":"bf16"},"gpu":{"name":"H100"},"workload":{"sha256":"w"},"contention_timeline":{"samples":10,"duration_ms":1000,"gpu_intervals":[{"start_ms":10,"end_ms":200,"pid":42,"command":"python"}]},"points":[{"concurrency":1,"valid":true,"summary":{"output_throughput":100,"ttft":{"p50":0.02,"p99":0.05},"tpot":{"p99":0.01}}}]}`,
		},
		{
			"timeline_cpu_interval",
			`{"schema":"servebench/v1","engine":{"name":"vllm"},"model":{"id":"m","dtype":"bf16"},"gpu":{"name":"H100"},"workload":{"sha256":"w"},"contention_timeline":{"samples":10,"duration_ms":1000,"cpu_intervals":[{"start_ms":10,"end_ms":200,"pid":43,"command":"cc1plus"}]},"points":[{"concurrency":1,"valid":true,"summary":{"output_throughput":100,"ttft":{"p50":0.02,"p99":0.05},"tpot":{"p99":0.01}}}]}`,
		},
		{
			"system_info_host_cpu",
			`{"schema":"servebench/v1","engine":{"name":"vllm"},"model":{"id":"m","dtype":"bf16"},"system_info":{"gpu_name":"H100","host_cpu_contended":true},"workload":{"sha256":"w"},"points":[{"concurrency":1,"valid":true,"summary":{"output_throughput":100,"ttft":{"p50":0.02,"p99":0.05},"tpot":{"p99":0.01}}}]}`,
		},
		{
			"gpu_sample_foreign_app",
			`{"schema":"servebench/v1","engine":{"name":"vllm"},"model":{"id":"m","dtype":"bf16"},"gpu":{"name":"H100"},"workload":{"sha256":"w"},"gpu_samples":[{"apps":[{"pid":77,"name":"foreign","engine":false}]}],"points":[{"concurrency":1,"valid":true,"summary":{"output_throughput":100,"ttft":{"p50":0.02,"p99":0.05},"tpot":{"p99":0.01}}}]}`,
		},
	}
	for _, tc := range contentionCases {
		t.Run(tc.name, func(t *testing.T) {
			pts, err := ReadServebench(strings.NewReader(tc.raw), "vllm", testRate(), EvidenceMeasured)
			if err != nil {
				t.Fatalf("ReadServebench: %v", err)
			}
			if len(pts) != 1 || !pts[0].Contended {
				t.Fatalf("expected Contended=true for %s, got %+v", tc.name, pts)
			}
		})
	}

	if _, err := ReadServebench(strings.NewReader(`{"schema":"other/v0"}`), "vllm", testRate(), EvidenceMeasured); err == nil {
		t.Fatal("expected error for bad schema")
	}
	if _, err := ReadServebench(strings.NewReader(fixture), "vllm", testRate(), "BOGUS"); err == nil {
		t.Fatal("expected error for bad evidence label")
	}
}

func TestReadSGLangRecord(t *testing.T) {
	const fixture = `{
		"arm": "sglang",
		"sglang_version": "0.5.18",
		"model": "meta-llama/Meta-Llama-3-8B-Instruct",
		"revision": "rev1",
		"flags": ["--dtype", "bf16", "--mem-fraction-static=0.88"],
		"workload": "sharegpt-512",
		"workload_sha256": "wk-deadbeef",
		"points": [
			{
				"concurrency": 1,
				"effective_concurrency": 1,
				"prompt_set_sha256": "ps-1",
				"duration_ns": 1000000000,
				"summary": {
					"ttft_p50_ms": 24.5,
					"ttft_p99_ms": 38.0,
					"tpot_p50_ms": 6.2,
					"tpot_p99_ms": 8.1,
					"output_tok_per_s": 500.0
				}
			},
			{
				"concurrency": 16,
				"effective_concurrency": 16,
				"prompt_set_sha256": "ps-16",
				"duration_ns": 2000000000,
				"summary": {
					"ttft_p50_ms": 65.0,
					"ttft_p99_ms": 120.0,
					"tpot_p50_ms": 11.0,
					"tpot_p99_ms": 15.5,
					"output_tok_per_s": 2000.0
				}
			}
		]
	}`

	pts, err := ReadSGLangRecord(strings.NewReader(fixture), testRate(), EvidenceMeasured)
	if err != nil {
		t.Fatalf("ReadSGLangRecord: %v", err)
	}
	if len(pts) != 2 {
		t.Fatalf("len(pts) = %d, want 2", len(pts))
	}
	if pts[0].Engine != "sglang" || pts[0].DType != "bf16" || pts[0].GPU != "NVIDIA-H100-80GB" {
		t.Fatalf("unexpected metadata: %+v", pts[0])
	}
	if pts[0].TTFTP99MS != 38.0 || pts[0].TPOTP99MS != 8.1 {
		t.Fatalf("sglang latencies must stay in ms: %+v", pts[0])
	}
	if math.Abs(pts[0].CostPer1MTokUSD-2.0) > 1e-9 || math.Abs(pts[1].CostPer1MTokUSD-0.5) > 1e-9 {
		t.Fatalf("unexpected costs: %v, %v", pts[0].CostPer1MTokUSD, pts[1].CostPer1MTokUSD)
	}
	if _, err := ReadSGLangRecord(strings.NewReader(`{}`), testRate(), EvidenceMeasured); err == nil {
		t.Fatal("expected error for empty sglang record")
	}
}

func TestParetoThreeEnginesAndSLO(t *testing.T) {
	points := []Point{
		// llama-infer: lowest latency at c=1, higher cost; dominated at c=16
		makeTestPoint(t, "llama-infer", 1, 30, 150),
		makeTestPoint(t, "llama-infer", 16, 150, 700),
		// vllm: mid latency/cost, plus c=64 exceeding 250ms SLO
		makeTestPoint(t, "vllm", 1, 45, 200),
		makeTestPoint(t, "vllm", 16, 140, 1000),
		makeTestPoint(t, "vllm", 64, 340, 1600), // violates SLO
		// sglang: strong cost & throughput at c=16 and c=32
		makeTestPoint(t, "sglang", 1, 35, 220),
		makeTestPoint(t, "sglang", 16, 110, 1400),
		makeTestPoint(t, "sglang", 32, 210, 1800),
	}

	slo := &SLO{MaxTTFTP99MS: 250}
	analysis, err := Analyze(points, slo)
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if len(analysis.ValidPoints) != 8 {
		t.Fatalf("ValidPoints = %d, want 8", len(analysis.ValidPoints))
	}
	if len(analysis.SLOFeasible) != 7 {
		t.Fatalf("SLOFeasible = %d, want 7 (vllm c=64 excluded)", len(analysis.SLOFeasible))
	}
	if len(analysis.RejectedPoints) != 0 {
		t.Fatalf("RejectedPoints = %d, want 0", len(analysis.RejectedPoints))
	}

	// Expected 3D frontier (all SLO-feasible non-dominated points):
	// llama-infer c=1 (30ms, 150 tok/s) -> best TTFT
	// sglang c=1 (35ms, 220 tok/s) -> beats vllm c=1 on all 3 axes
	// sglang c=16 (110ms, 1400 tok/s) -> beats llama-infer c=16 and vllm c=16 on all 3 axes
	// sglang c=32 (210ms, 1800 tok/s) -> best throughput & cost
	want3D := []string{"sglang:32", "sglang:16", "sglang:1", "llama-infer:1"}
	got3D := pointIDs(analysis.Frontier3D)
	if strings.Join(got3D, ",") != strings.Join(want3D, ",") {
		t.Fatalf("Frontier3D = %v, want %v", got3D, want3D)
	}

	// Verify 2D Cost vs TTFT frontier is sorted by ascending TTFT and strictly decreasing Cost.
	for i := 1; i < len(analysis.FrontierCostVsTTFT); i++ {
		prev, cur := analysis.FrontierCostVsTTFT[i-1], analysis.FrontierCostVsTTFT[i]
		if cur.TTFTP99MS < prev.TTFTP99MS || cur.CostPer1MTokUSD >= prev.CostPer1MTokUSD {
			t.Fatalf("non-monotone CostVsTTFT frontier: %+v then %+v", prev, cur)
		}
	}

	// On a single SKU, cost = const / throughput, so the single highest-throughput
	// SLO-feasible point (sglang c=32) dominates all others on Cost vs Throughput.
	if len(analysis.FrontierCostVsThroughput) != 1 || analysis.FrontierCostVsThroughput[0].Engine != "sglang" || analysis.FrontierCostVsThroughput[0].Concurrency != 32 {
		t.Fatalf("FrontierCostVsThroughput = %v, want [sglang:32]", pointIDs(analysis.FrontierCostVsThroughput))
	}

	// Verify DominatedBy integrity: every recorded dominator truly dominates the target.
	for idx, doms := range analysis.DominatedBy {
		if len(doms) == 0 {
			t.Fatalf("empty DominatedBy entry for %d", idx)
		}
		for _, d := range doms {
			if !Dominates(analysis.SLOFeasible[d], analysis.SLOFeasible[idx]) {
				t.Fatalf("DominatedBy[%d] claims %d dominates it, but Dominates is false", idx, d)
			}
		}
	}
}

func TestEvaluateSealedPlanAndVerdicts(t *testing.T) {
	plan := testSealedPlan(t)
	if len(plan.PlanSHA256) != 64 {
		t.Fatalf("unexpected plan_sha256 length: %q", plan.PlanSHA256)
	}
	if err := VerifyPlan(plan); err != nil {
		t.Fatalf("VerifyPlan failed on freshly sealed plan: %v", err)
	}

	points := []Point{
		makeTestPoint(t, "llama-infer", 1, 30, 150),
		makeTestPoint(t, "vllm", 16, 140, 1000),
		makeTestPoint(t, "sglang", 1, 35, 220),
		makeTestPoint(t, "sglang", 16, 110, 1400),
		makeTestPoint(t, "sglang", 32, 210, 1800),
	}

	rep, err := Evaluate(plan, points)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	if !rep.CampaignValid {
		t.Fatalf("expected CampaignValid=true, comp=%v cont=%v", rep.ComparabilityErrors, rep.ContentionErrors)
	}
	if len(rep.Results) != 3 {
		t.Fatalf("len(Results) = %d, want 3", len(rep.Results))
	}
	// H1: sglang best cost (1800 tok/s => $0.5556) vs vllm best cost (1000 tok/s => $1.00) => 1.80x >= 1.20x => SUPPORTED
	if rep.Results[0].Verdict != VerdictSupported {
		t.Fatalf("H1 verdict = %s (%s), want SUPPORTED", rep.Results[0].Verdict, rep.Results[0].Reason)
	}
	// H2: under 200ms TTFT p99, sglang c=16 (1400 tok/s) vs vllm c=16 (1000 tok/s) => 1.40x >= 1.20x => SUPPORTED
	if rep.Results[1].Verdict != VerdictSupported {
		t.Fatalf("H2 verdict = %s (%s), want SUPPORTED", rep.Results[1].Verdict, rep.Results[1].Reason)
	}
	if rep.Results[1].PointA == nil || rep.Results[1].PointA.Concurrency != 16 {
		t.Fatalf("H2 should have respected MaxTTFTP99MS=200 and selected sglang c=16, got %+v", rep.Results[1].PointA)
	}
	// H3: llama-infer best TTFT (30ms) vs sglang best TTFT (35ms) => 35/30 = 1.167x < 2.00x => FALSIFIED
	if rep.Results[2].Verdict != VerdictFalsified {
		t.Fatalf("H3 verdict = %s (%s), want FALSIFIED", rep.Results[2].Verdict, rep.Results[2].Reason)
	}

	// Missing engine => INCONCLUSIVE.
	noLlama := points[1:]
	repInc, err := Evaluate(plan, noLlama)
	if err != nil {
		t.Fatalf("Evaluate missing engine: %v", err)
	}
	if repInc.Results[2].Verdict != VerdictInconclusive {
		t.Fatalf("H3 verdict without llama-infer = %s, want INCONCLUSIVE", repInc.Results[2].Verdict)
	}
}

func TestRenderSVGMarkdownJSON(t *testing.T) {
	plan := testSealedPlan(t)
	points := []Point{
		makeTestPoint(t, "llama-infer", 1, 30, 150),
		makeTestPoint(t, "vllm", 16, 140, 1000),
		makeTestPoint(t, "sglang", 1, 35, 220),
		makeTestPoint(t, "sglang", 16, 110, 1400),
		makeTestPoint(t, "sglang", 32, 210, 1800),
	}
	rep, err := Evaluate(plan, points)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}

	for _, proj := range []Projection{ProjCostVsTTFT, ProjCostVsThroughput} {
		var svg1, svg2 bytes.Buffer
		title := "Pareto <Cost & Latency> — " + string(proj)
		if err := WriteSVG(&svg1, rep.Analysis, proj, title); err != nil {
			t.Fatalf("WriteSVG(%s): %v", proj, err)
		}
		if err := WriteSVG(&svg2, rep.Analysis, proj, title); err != nil {
			t.Fatalf("WriteSVG(%s) second: %v", proj, err)
		}
		if !bytes.Equal(svg1.Bytes(), svg2.Bytes()) {
			t.Fatalf("WriteSVG(%s) output is non-deterministic", proj)
		}
		assertValidXML(t, svg1.Bytes())
		if !strings.Contains(svg1.String(), "Pareto frontier") {
			t.Fatalf("SVG(%s) missing legend", proj)
		}
	}

	// Empty analysis SVG must also be valid XML.
	var emptySVG bytes.Buffer
	if err := WriteSVG(&emptySVG, Analysis{}, ProjCostVsTTFT, "Empty"); err != nil {
		t.Fatalf("WriteSVG empty: %v", err)
	}
	assertValidXML(t, emptySVG.Bytes())

	// Unsupported projection fails cleanly.
	if err := WriteSVG(&bytes.Buffer{}, rep.Analysis, Projection("bogus"), "Bad"); err == nil {
		t.Fatal("expected error for unsupported projection")
	}

	// Markdown check.
	var md bytes.Buffer
	if err := WriteMarkdown(&md, rep); err != nil {
		t.Fatalf("WriteMarkdown: %v", err)
	}
	for _, want := range []string{
		"# 3-Engine Llama-3-8B Pareto Teardown",
		plan.PlanSHA256,
		"**SUPPORTED**",
		"**FALSIFIED**",
		"`MEASURED`",
	} {
		if !strings.Contains(md.String(), want) {
			t.Errorf("markdown missing %q", want)
		}
	}

	// JSON round-trip check.
	var js bytes.Buffer
	if err := WriteJSON(&js, rep); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	var decoded Report
	if err := json.Unmarshal(js.Bytes(), &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if decoded.Plan.PlanSHA256 != rep.Plan.PlanSHA256 || len(decoded.Results) != 3 {
		t.Fatalf("JSON round-trip mismatch: %+v", decoded)
	}
}

// --- Planted-Mutant Tests ---

func TestMutantContendedGPU(t *testing.T) {
	plan := testSealedPlan(t)
	points := []Point{
		makeTestPoint(t, "llama-infer", 1, 30, 150),
		makeTestPoint(t, "vllm", 16, 140, 1000),
		makeTestPoint(t, "sglang", 1, 35, 220),
		makeTestPoint(t, "sglang", 16, 110, 1400),
		makeTestPoint(t, "sglang", 32, 210, 1800),
	}

	// Plant mutant: mark vllm c=16 contended.
	points[1].Contended = true

	rep, err := Evaluate(plan, points)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	if rep.CampaignValid {
		t.Fatal("contended-GPU mutant: expected CampaignValid=false")
	}
	if len(rep.ContentionErrors) == 0 {
		t.Fatal("contended-GPU mutant: expected ContentionErrors to be populated")
	}
	if len(rep.Analysis.RejectedPoints) != 1 || rep.Analysis.RejectedPoints[0].Engine != "vllm" {
		t.Fatalf("contended-GPU mutant: expected vllm in RejectedPoints, got %+v", rep.Analysis.RejectedPoints)
	}
	for _, p := range rep.Analysis.Frontier3D {
		if p.Engine == "vllm" || p.Contended {
			t.Fatalf("contended-GPU mutant: contended point leaked onto Frontier3D: %+v", p)
		}
	}
	for _, p := range rep.Analysis.SLOFeasible {
		if p.Contended {
			t.Fatalf("contended-GPU mutant: contended point leaked into SLOFeasible: %+v", p)
		}
	}
	// H1 and H2 reference vllm => MUST be INVALID.
	if rep.Results[0].Verdict != VerdictInvalid || rep.Results[1].Verdict != VerdictInvalid {
		t.Fatalf("contended-GPU mutant: affected verdicts = (%s, %s), want (INVALID, INVALID)",
			rep.Results[0].Verdict, rep.Results[1].Verdict)
	}
	// H3 only compares clean llama-infer vs clean sglang => unaffected.
	if rep.Results[2].Verdict != VerdictFalsified {
		t.Fatalf("contended-GPU mutant: unaffected H3 verdict = %s, want FALSIFIED", rep.Results[2].Verdict)
	}
}

func TestMutantApplesToOranges(t *testing.T) {
	mutants := []struct {
		name   string
		mutate func(*Point)
		substr string
	}{
		{"dtype_mismatch", func(p *Point) { p.DType = "f32" }, "dtype"},
		{"model_mismatch", func(p *Point) { p.Model = "meta-llama/Meta-Llama-3-70B-Instruct" }, "model"},
		{"gpu_mismatch", func(p *Point) { p.GPU = "NVIDIA-A100-80GB" }, "gpu"},
		{"workload_hash_mismatch", func(p *Point) { p.WorkloadHash = "wk-different" }, "workload_hash"},
	}

	for _, tc := range mutants {
		t.Run(tc.name, func(t *testing.T) {
			plan := testSealedPlan(t)
			points := []Point{
				makeTestPoint(t, "llama-infer", 1, 30, 150),
				makeTestPoint(t, "vllm", 16, 140, 1000),
				makeTestPoint(t, "sglang", 16, 110, 1400),
			}
			// Mutate vllm to break comparability.
			tc.mutate(&points[1])

			rep, err := Evaluate(plan, points)
			if err != nil {
				t.Fatalf("Evaluate: %v", err)
			}
			if rep.CampaignValid {
				t.Fatalf("%s: expected CampaignValid=false", tc.name)
			}
			if len(rep.ComparabilityErrors) == 0 || !strings.Contains(rep.ComparabilityErrors[0], tc.substr) {
				t.Fatalf("%s: expected comparability error mentioning %q, got %v", tc.name, tc.substr, rep.ComparabilityErrors)
			}
			for _, p := range rep.Analysis.Frontier3D {
				if p.Engine == "vllm" {
					t.Fatalf("%s: incomparable point leaked onto Frontier3D", tc.name)
				}
			}
			if rep.Results[0].Verdict != VerdictInvalid || rep.Results[1].Verdict != VerdictInvalid {
				t.Fatalf("%s: affected verdicts = (%s, %s), want (INVALID, INVALID)",
					tc.name, rep.Results[0].Verdict, rep.Results[1].Verdict)
			}
		})
	}
}

func TestMutantPostHocPlanTampering(t *testing.T) {
	base := testSealedPlan(t)
	points := []Point{
		makeTestPoint(t, "vllm", 16, 140, 1000),
		makeTestPoint(t, "sglang", 16, 110, 1400),
	}

	mutants := []struct {
		name   string
		mutate func(*CampaignPlan)
	}{
		{"tamper_min_ratio", func(p *CampaignPlan) { p.Hypotheses[0].MinRatio = 1.01 }},
		{"tamper_direction", func(p *CampaignPlan) { p.Hypotheses[0].Direction = DirectionHigher }},
		{"tamper_metric", func(p *CampaignPlan) { p.Hypotheses[0].Metric = MetricTTFTP99MS }},
		{"tamper_max_ttft", func(p *CampaignPlan) { p.Hypotheses[1].MaxTTFTP99MS = 500 }},
		{"tamper_dtype", func(p *CampaignPlan) { p.DType = "fp16" }},
		{"tamper_hourly_usd", func(p *CampaignPlan) { p.Rate.HourlyUSD = 9.99 }},
		{"strip_sha256", func(p *CampaignPlan) { p.PlanSHA256 = "" }},
	}

	for _, tc := range mutants {
		t.Run(tc.name, func(t *testing.T) {
			tampered := clonePlan(base)
			tc.mutate(&tampered)
			if err := VerifyPlan(tampered); err == nil {
				t.Fatalf("%s: VerifyPlan succeeded on tampered plan", tc.name)
			}
			if _, err := Evaluate(tampered, points); err == nil {
				t.Fatalf("%s: Evaluate succeeded on tampered plan", tc.name)
			}
		})
	}
}

func TestMutantDominanceSignFlip(t *testing.T) {
	base := Point{
		Engine: "a", Concurrency: 1, Valid: true,
		CostPer1MTokUSD: 1.0, TTFTP99MS: 100, OutputTokPerS: 1000,
	}
	higherCost := base
	higherCost.CostPer1MTokUSD = 1.5

	higherTTFT := base
	higherTTFT.TTFTP99MS = 150

	lowerThru := base
	lowerThru.OutputTokPerS = 750

	higherThru := base
	higherThru.OutputTokPerS = 1250

	// Equal points never dominate each other.
	if Dominates(base, base) {
		t.Fatal("identical point must not dominate itself")
	}
	// Higher cost MUST NEVER dominate lower cost.
	if Dominates(higherCost, base) || Dominates2D(higherCost, base, ProjCostVsTTFT) || Dominates2D(higherCost, base, ProjCostVsThroughput) {
		t.Fatal("higher cost must never dominate lower cost")
	}
	if !Dominates(base, higherCost) || !Dominates2D(base, higherCost, ProjCostVsTTFT) || !Dominates2D(base, higherCost, ProjCostVsThroughput) {
		t.Fatal("lower cost must dominate higher cost when other axes tie")
	}
	// Higher TTFT MUST NEVER dominate lower TTFT.
	if Dominates(higherTTFT, base) || Dominates2D(higherTTFT, base, ProjCostVsTTFT) {
		t.Fatal("higher TTFT must never dominate lower TTFT")
	}
	if !Dominates(base, higherTTFT) || !Dominates2D(base, higherTTFT, ProjCostVsTTFT) {
		t.Fatal("lower TTFT must dominate higher TTFT when other axes tie")
	}
	// Higher throughput MUST dominate lower throughput, never the reverse.
	if Dominates(lowerThru, base) || Dominates2D(lowerThru, base, ProjCostVsThroughput) {
		t.Fatal("lower throughput must never dominate higher throughput")
	}
	if !Dominates(higherThru, base) || !Dominates2D(higherThru, base, ProjCostVsThroughput) {
		t.Fatal("higher throughput must dominate lower throughput when other axes tie")
	}
}

func TestMutantInvalidNaNZeroThroughput(t *testing.T) {
	good := makeTestPoint(t, "sglang", 16, 100, 1000)

	badPoints := []Point{
		func() Point { p := good; p.Engine = "bad-invalid"; p.Valid = false; p.InvalidReason = "oom"; return p }(),
		func() Point { p := good; p.Engine = "bad-zero-tok"; p.OutputTokPerS = 0; return p }(),
		func() Point { p := good; p.Engine = "bad-neg-tok"; p.OutputTokPerS = -10; return p }(),
		func() Point { p := good; p.Engine = "bad-nan-tok"; p.OutputTokPerS = math.NaN(); return p }(),
		func() Point { p := good; p.Engine = "bad-inf-tok"; p.OutputTokPerS = math.Inf(1); return p }(),
		func() Point { p := good; p.Engine = "bad-nan-cost"; p.CostPer1MTokUSD = math.NaN(); return p }(),
		func() Point { p := good; p.Engine = "bad-zero-cost"; p.CostPer1MTokUSD = 0; return p }(),
		func() Point { p := good; p.Engine = "bad-zero-ttft"; p.TTFTP99MS = 0; return p }(),
		func() Point { p := good; p.Engine = "bad-inf-ttft"; p.TTFTP99MS = math.Inf(1); return p }(),
		func() Point { p := good; p.Engine = "bad-nan-ttft50"; p.TTFTP50MS = math.NaN(); return p }(),
	}

	for _, bp := range badPoints {
		if Dominates(bp, good) || Dominates(good, bp) {
			t.Fatalf("bad point %s participated in 3D dominance", bp.Engine)
		}
		if Dominates2D(bp, good, ProjCostVsTTFT) || Dominates2D(bp, good, ProjCostVsThroughput) {
			t.Fatalf("bad point %s participated in 2D dominance", bp.Engine)
		}
	}

	all := append([]Point{good}, badPoints...)
	analysis, err := Analyze(all, nil)
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if len(analysis.ValidPoints) != 1 || analysis.ValidPoints[0].Engine != "sglang" {
		t.Fatalf("ValidPoints = %v, want only [sglang]", pointIDs(analysis.ValidPoints))
	}
	if len(analysis.RejectedPoints) != len(badPoints) {
		t.Fatalf("RejectedPoints = %d, want %d", len(analysis.RejectedPoints), len(badPoints))
	}
	if len(analysis.Frontier3D) != 1 || analysis.Frontier3D[0].Engine != "sglang" {
		t.Fatalf("Frontier3D = %v, want [sglang]", pointIDs(analysis.Frontier3D))
	}

	var svg bytes.Buffer
	if err := WriteSVG(&svg, analysis, ProjCostVsTTFT, "NaN Safety Check"); err != nil {
		t.Fatalf("WriteSVG: %v", err)
	}
	assertValidXML(t, svg.Bytes())
}

func pointIDs(pts []Point) []string {
	out := make([]string, len(pts))
	for i, p := range pts {
		out[i] = p.Engine + ":" + itoa(p.Concurrency)
	}
	return out
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	neg := n < 0
	if neg {
		n = -n
	}
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}

func assertValidXML(t *testing.T, data []byte) {
	t.Helper()
	dec := xml.NewDecoder(bytes.NewReader(data))
	for {
		_, err := dec.Token()
		if err == io.EOF {
			return
		}
		if err != nil {
			t.Fatalf("invalid XML: %v\n%s", err, string(data))
		}
	}
}
