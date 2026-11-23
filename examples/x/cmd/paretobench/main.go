// Command paretobench seals preregistered inference benchmark campaign plans,
// analyzes multi-engine benchmark records on local 3D/2D Pareto frontiers, and
// renders local-only teardown artifacts (JSON, Markdown, and SVG).
//
// Usage:
//
//	paretobench plan -in spec.json -out plan.json
//	paretobench analyze -plan plan.json -out DIR -arm engine=format:file [-arm ...]
//	paretobench demo -out DIR
//
// Supported arm formats are "servebench" (servebench/v1 JSON) and "sglang"
// (inferbenchsglang process.json). All output is written locally only.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/examples/internal/paretobench"
)

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "paretobench:", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		return errors.New("usage: paretobench <plan|analyze|demo> [flags]")
	}
	switch args[0] {
	case "plan":
		return runPlan(args[1:], stdout, stderr)
	case "analyze":
		return runAnalyze(args[1:], stdout, stderr)
	case "demo":
		return runDemo(args[1:], stdout, stderr)
	default:
		return fmt.Errorf("unknown subcommand %q (want plan, analyze, or demo)", args[0])
	}
}

func runPlan(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
	fs.SetOutput(stderr)
	inPath := fs.String("in", "", "input campaign plan spec JSON")
	outPath := fs.String("out", "", "output sealed campaign plan JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *inPath == "" || *outPath == "" {
		return errors.New("plan: -in and -out are required")
	}

	raw, err := os.ReadFile(*inPath)
	if err != nil {
		return fmt.Errorf("plan: read %s: %w", *inPath, err)
	}
	var spec paretobench.CampaignPlan
	if err := json.Unmarshal(raw, &spec); err != nil {
		return fmt.Errorf("plan: decode %s: %w", *inPath, err)
	}
	sealed, err := paretobench.SealPlan(spec)
	if err != nil {
		return fmt.Errorf("plan: %w", err)
	}
	if err := writeJSONFile(*outPath, sealed); err != nil {
		return fmt.Errorf("plan: write %s: %w", *outPath, err)
	}
	fmt.Fprintf(stdout, "sealed %s plan_sha256=%s\n", *outPath, sealed.PlanSHA256)
	return nil
}

type armSpec struct {
	engine string
	format string
	file   string
}

type armSpecList []armSpec

func (l *armSpecList) String() string {
	parts := make([]string, len(*l))
	for i, a := range *l {
		parts[i] = fmt.Sprintf("%s=%s:%s", a.engine, a.format, a.file)
	}
	return strings.Join(parts, ",")
}

func (l *armSpecList) Set(s string) error {
	engine, rhs, ok := strings.Cut(s, "=")
	if !ok || strings.TrimSpace(engine) == "" {
		return fmt.Errorf("invalid -arm %q: want engine=format:file", s)
	}
	format, file, ok := strings.Cut(rhs, ":")
	if !ok || strings.TrimSpace(format) == "" || strings.TrimSpace(file) == "" {
		return fmt.Errorf("invalid -arm %q: want engine=format:file", s)
	}
	switch format {
	case "servebench", "sglang":
	default:
		return fmt.Errorf("invalid -arm format %q: want servebench or sglang", format)
	}
	*l = append(*l, armSpec{
		engine: strings.TrimSpace(engine),
		format: strings.TrimSpace(format),
		file:   strings.TrimSpace(file),
	})
	return nil
}

func runAnalyze(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("analyze", flag.ContinueOnError)
	fs.SetOutput(stderr)
	planPath := fs.String("plan", "", "sealed campaign plan JSON")
	outDir := fs.String("out", "", "local output directory for artifacts")
	evidence := fs.String("evidence", paretobench.EvidenceMeasured, "evidence label (MEASURED, CITED, GENERATED, DERIVED)")
	var arms armSpecList
	fs.Var(&arms, "arm", "benchmark arm record as engine=format:file (repeatable)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *planPath == "" || *outDir == "" || len(arms) == 0 {
		return errors.New("analyze: -plan, -out, and at least one -arm are required")
	}

	planRaw, err := os.ReadFile(*planPath)
	if err != nil {
		return fmt.Errorf("analyze: read plan %s: %w", *planPath, err)
	}
	var plan paretobench.CampaignPlan
	if err := json.Unmarshal(planRaw, &plan); err != nil {
		return fmt.Errorf("analyze: decode plan %s: %w", *planPath, err)
	}
	if err := paretobench.VerifyPlan(plan); err != nil {
		return fmt.Errorf("analyze: %w", err)
	}

	var points []paretobench.Point
	for _, arm := range arms {
		f, err := os.Open(arm.file)
		if err != nil {
			return fmt.Errorf("analyze: open %s: %w", arm.file, err)
		}
		var armPoints []paretobench.Point
		switch arm.format {
		case "servebench":
			armPoints, err = paretobench.ReadServebench(f, arm.engine, plan.Rate, *evidence)
		case "sglang":
			armPoints, err = paretobench.ReadSGLangRecord(f, plan.Rate, *evidence)
		}
		f.Close()
		if err != nil {
			return fmt.Errorf("analyze: read %s (%s): %w", arm.file, arm.format, err)
		}
		for i := range armPoints {
			if arm.engine != "" {
				armPoints[i].Engine = arm.engine
			}
			armPoints[i].SourceFile = arm.file
		}
		points = append(points, armPoints...)
	}

	report, err := paretobench.Evaluate(plan, points)
	if err != nil {
		return fmt.Errorf("analyze: %w", err)
	}
	if err := writeReportBundle(*outDir, report); err != nil {
		return fmt.Errorf("analyze: %w", err)
	}
	fmt.Fprintf(stdout, "wrote local teardown to %s (valid=%v frontier3d=%d hypotheses=%d)\n",
		*outDir, report.CampaignValid, len(report.Analysis.Frontier3D), len(report.Results))
	return nil
}

func runDemo(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("demo", flag.ContinueOnError)
	fs.SetOutput(stderr)
	outDir := fs.String("out", "", "local output directory for synthetic GENERATED demo")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *outDir == "" {
		return errors.New("demo: -out is required")
	}

	rate := paretobench.HardwareRate{
		SKU:        "NVIDIA-H100-80GB",
		GPUCount:   1,
		HourlyUSD:  3.60,
		RateSource: "synthetic-demo-rate",
		TDPWatts:   700,
	}
	plan, err := paretobench.SealPlan(paretobench.CampaignPlan{
		Title:        "Synthetic 3-Engine Inference Teardown (GENERATED DEMO)",
		Model:        "meta-llama/Meta-Llama-3-8B-Instruct",
		DType:        "bf16",
		GPU:          rate.SKU,
		WorkloadHash: "demo-synthetic-workload-sha256",
		Rate:         rate,
		SLO:          &paretobench.SLO{MaxTTFTP99MS: 250, MaxTPOTP99MS: 45},
		Hypotheses: []paretobench.Hypothesis{
			{
				ID:        "H1",
				Claim:     "sglang lowers cost/1M output tokens by >= 1.25x vs vllm (GENERATED demo)",
				EngineA:   "sglang",
				EngineB:   "vllm",
				Metric:    paretobench.MetricCostPer1MTok,
				Direction: paretobench.DirectionLower,
				MinRatio:  1.25,
			},
			{
				ID:           "H2",
				Claim:        "sglang increases output throughput by >= 1.20x vs vllm under 200ms TTFT p99 (GENERATED demo)",
				EngineA:      "sglang",
				EngineB:      "vllm",
				Metric:       paretobench.MetricOutputTokPerS,
				Direction:    paretobench.DirectionHigher,
				MinRatio:     1.20,
				MaxTTFTP99MS: 200,
			},
			{
				ID:        "H3",
				Claim:     "llama-infer halves TTFT p99 (>= 2.00x lower) vs sglang (GENERATED demo)",
				EngineA:   "llama-infer",
				EngineB:   "sglang",
				Metric:    paretobench.MetricTTFTP99MS,
				Direction: paretobench.DirectionLower,
				MinRatio:  2.00,
			},
		},
	})
	if err != nil {
		return fmt.Errorf("demo: seal plan: %w", err)
	}

	type sample struct {
		engine string
		cfg    string
		conc   int
		ttft50 float64
		ttft99 float64
		tpot99 float64
		outTok float64
	}
	samples := []sample{
		{"llama-infer", "demo-0.1", 1, 18, 28, 12, 160},
		{"llama-infer", "demo-0.1", 8, 52, 88, 20, 520},
		{"llama-infer", "demo-0.1", 16, 98, 165, 29, 760},
		{"vllm", "demo-0.8", 1, 27, 42, 11, 210},
		{"vllm", "demo-0.8", 8, 60, 105, 17, 780},
		{"vllm", "demo-0.8", 16, 95, 155, 23, 1100},
		{"vllm", "demo-0.8", 64, 210, 340, 38, 1550},
		{"sglang", "demo-0.5", 1, 22, 34, 9, 240},
		{"sglang", "demo-0.5", 8, 48, 82, 14, 1050},
		{"sglang", "demo-0.5", 16, 78, 130, 18, 1520},
		{"sglang", "demo-0.5", 32, 145, 220, 26, 1880},
	}

	points := make([]paretobench.Point, 0, len(samples))
	for _, s := range samples {
		cost, err := paretobench.CostPer1MOutputTokens(rate, s.outTok)
		if err != nil {
			return fmt.Errorf("demo: cost: %w", err)
		}
		points = append(points, paretobench.Point{
			Engine:          s.engine,
			ConfigLabel:     s.cfg,
			Concurrency:     s.conc,
			Model:           plan.Model,
			DType:           plan.DType,
			GPU:             plan.GPU,
			WorkloadHash:    plan.WorkloadHash,
			TTFTP50MS:       s.ttft50,
			TTFTP99MS:       s.ttft99,
			TPOTP99MS:       s.tpot99,
			OutputTokPerS:   s.outTok,
			CostPer1MTokUSD: cost,
			Valid:           true,
			EvidenceLabel:   paretobench.EvidenceGenerated,
			SourceFile:      "synthetic-demo",
		})
	}

	report, err := paretobench.Evaluate(plan, points)
	if err != nil {
		return fmt.Errorf("demo: evaluate: %w", err)
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		return fmt.Errorf("demo: mkdir %s: %w", *outDir, err)
	}
	if err := writeJSONFile(filepath.Join(*outDir, "plan.json"), plan); err != nil {
		return fmt.Errorf("demo: write plan: %w", err)
	}
	if err := writeReportBundle(*outDir, report); err != nil {
		return fmt.Errorf("demo: %w", err)
	}
	fmt.Fprintf(stdout, "wrote GENERATED synthetic demo to %s (plan_sha256=%s)\n", *outDir, plan.PlanSHA256)
	return nil
}

func writeReportBundle(outDir string, report paretobench.Report) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return fmt.Errorf("mkdir %s: %w", outDir, err)
	}

	var jsonBuf bytes.Buffer
	if err := paretobench.WriteJSON(&jsonBuf, report); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "pareto.json"), jsonBuf.Bytes(), 0o644); err != nil {
		return err
	}

	var mdBuf bytes.Buffer
	if err := paretobench.WriteMarkdown(&mdBuf, report); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "report.md"), mdBuf.Bytes(), 0o644); err != nil {
		return err
	}

	var svgTTFT bytes.Buffer
	if err := paretobench.WriteSVG(&svgTTFT, report.Analysis, paretobench.ProjCostVsTTFT, report.Plan.Title+" — Cost vs TTFT p99"); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "pareto-cost-ttft.svg"), svgTTFT.Bytes(), 0o644); err != nil {
		return err
	}

	var svgThru bytes.Buffer
	if err := paretobench.WriteSVG(&svgThru, report.Analysis, paretobench.ProjCostVsThroughput, report.Plan.Title+" — Cost vs Throughput"); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "pareto-cost-throughput.svg"), svgThru.Bytes(), 0o644); err != nil {
		return err
	}
	return nil
}

func writeJSONFile(path string, v any) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	return os.WriteFile(path, b, 0o644)
}
