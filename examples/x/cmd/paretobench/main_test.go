package main

import (
	"bytes"
	"encoding/json"
	"encoding/xml"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/paretobench"
)

func TestPlanAnalyzeAndTamperedExit(t *testing.T) {
	dir := t.TempDir()
	specPath := filepath.Join(dir, "spec.json")
	planPath := filepath.Join(dir, "plan.json")
	vllmPath := filepath.Join(dir, "vllm.json")
	sglangPath := filepath.Join(dir, "sglang.json")
	outDir := filepath.Join(dir, "out")

	spec := paretobench.CampaignPlan{
		Title:        "End-to-End Local Pareto Teardown",
		Model:        "meta-llama/Meta-Llama-3-8B-Instruct",
		DType:        "bf16",
		GPU:          "NVIDIA-H100-80GB",
		WorkloadHash: "wk-e2e-001",
		Rate: paretobench.HardwareRate{
			SKU:        "NVIDIA-H100-80GB",
			GPUCount:   1,
			HourlyUSD:  3.60,
			RateSource: "e2e-test-rate",
			TDPWatts:   700,
		},
		SLO: &paretobench.SLO{MaxTTFTP99MS: 250},
		Hypotheses: []paretobench.Hypothesis{
			{
				ID:        "H1",
				Claim:     "sglang lowers cost/1M output tokens >= 1.25x vs vllm",
				EngineA:   "sglang",
				EngineB:   "vllm",
				Metric:    paretobench.MetricCostPer1MTok,
				Direction: paretobench.DirectionLower,
				MinRatio:  1.25,
			},
			{
				ID:        "H2",
				Claim:     "vllm lowers TTFT p99 >= 1.50x vs sglang",
				EngineA:   "vllm",
				EngineB:   "sglang",
				Metric:    paretobench.MetricTTFTP99MS,
				Direction: paretobench.DirectionLower,
				MinRatio:  1.50,
			},
		},
	}
	if err := writeJSONFile(specPath, spec); err != nil {
		t.Fatal(err)
	}

	const vllmRecord = `{
		"schema": "servebench/v1",
		"engine": {"name": "vllm", "version": "0.8.4"},
		"model": {"id": "meta-llama/Meta-Llama-3-8B-Instruct", "dtype": "bf16"},
		"gpu": {"name": "NVIDIA-H100-80GB", "driver": "570.124.06"},
		"workload": {"sha256": "wk-e2e-001"},
		"contended": false,
		"points": [
			{
				"concurrency": 16,
				"prompt_set_sha256": "ps-16",
				"valid": true,
				"summary": {
					"output_throughput": 1000.0,
					"goodput": 7.8,
					"ttft": {"p50": 0.080, "p99": 0.130},
					"tpot": {"p50": 0.012, "p99": 0.018}
				}
			}
		]
	}`
	if err := os.WriteFile(vllmPath, []byte(vllmRecord), 0o644); err != nil {
		t.Fatal(err)
	}

	const sglangRecord = `{
		"arm": "sglang",
		"sglang_version": "0.5.18",
		"model": "meta-llama/Meta-Llama-3-8B-Instruct",
		"flags": ["--dtype", "bf16"],
		"workload_sha256": "wk-e2e-001",
		"points": [
			{
				"concurrency": 16,
				"effective_concurrency": 16,
				"prompt_set_sha256": "ps-16",
				"summary": {
					"ttft_p50_ms": 62.0,
					"ttft_p99_ms": 105.0,
					"tpot_p50_ms": 10.0,
					"tpot_p99_ms": 14.0,
					"output_tok_per_s": 1500.0
				}
			}
		]
	}`
	if err := os.WriteFile(sglangPath, []byte(sglangRecord), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Seal plan.
	var stdout, stderr bytes.Buffer
	if err := run([]string{"plan", "-in", specPath, "-out", planPath}, &stdout, &stderr); err != nil {
		t.Fatalf("plan failed: %v (stderr=%s)", err, stderr.String())
	}
	if !strings.Contains(stdout.String(), "plan_sha256=") {
		t.Fatalf("expected plan_sha256 output, got %q", stdout.String())
	}

	// 2. Analyze both arms.
	stdout.Reset()
	stderr.Reset()
	if err := run([]string{
		"analyze",
		"-plan", planPath,
		"-out", outDir,
		"-arm", "vllm=servebench:" + vllmPath,
		"-arm", "sglang=sglang:" + sglangPath,
	}, &stdout, &stderr); err != nil {
		t.Fatalf("analyze failed: %v (stderr=%s)", err, stderr.String())
	}

	for _, name := range []string{
		"pareto.json",
		"report.md",
		"pareto-cost-ttft.svg",
		"pareto-cost-throughput.svg",
	} {
		data, err := os.ReadFile(filepath.Join(outDir, name))
		if err != nil {
			t.Fatalf("missing artifact %s: %v", name, err)
		}
		if len(data) == 0 {
			t.Fatalf("empty artifact %s", name)
		}
		if strings.HasSuffix(name, ".svg") {
			assertValidXML(t, data)
		}
	}

	rawJSON, err := os.ReadFile(filepath.Join(outDir, "pareto.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rep paretobench.Report
	if err := json.Unmarshal(rawJSON, &rep); err != nil {
		t.Fatalf("decode pareto.json: %v", err)
	}
	if !rep.CampaignValid {
		t.Fatalf("expected CampaignValid=true, got comp=%v cont=%v", rep.ComparabilityErrors, rep.ContentionErrors)
	}
	if len(rep.Results) != 2 || rep.Results[0].Verdict != paretobench.VerdictSupported || rep.Results[1].Verdict != paretobench.VerdictFalsified {
		t.Fatalf("unexpected verdicts: %+v", rep.Results)
	}

	// 3. Tamper with sealed plan.json and prove CLI exits non-zero.
	planBytes, err := os.ReadFile(planPath)
	if err != nil {
		t.Fatal(err)
	}
	var tampered paretobench.CampaignPlan
	if err := json.Unmarshal(planBytes, &tampered); err != nil {
		t.Fatal(err)
	}
	tampered.Hypotheses[0].MinRatio = 1.01 // post-hoc tampering!
	tamperedPath := filepath.Join(dir, "tampered-plan.json")
	if err := writeJSONFile(tamperedPath, tampered); err != nil {
		t.Fatal(err)
	}

	helperArgs, err := json.Marshal([]string{
		"analyze",
		"-plan", tamperedPath,
		"-out", filepath.Join(dir, "tampered-out"),
		"-arm", "vllm=servebench:" + vllmPath,
	})
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestHelperMainProcess$")
	cmd.Env = append(os.Environ(), "PARETOBENCH_HELPER_ARGS="+string(helperArgs))
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("expected non-zero exit on tampered plan, got exit 0 (output=%s)", string(out))
	}
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() == 0 {
		t.Fatalf("expected non-zero ExitError, got %v", err)
	}
	if !strings.Contains(string(out), "plan_sha256 mismatch") {
		t.Fatalf("expected plan_sha256 mismatch in stderr, got %q", string(out))
	}
}

func TestHelperMainProcess(t *testing.T) {
	raw := os.Getenv("PARETOBENCH_HELPER_ARGS")
	if raw == "" {
		return
	}
	var args []string
	if err := json.Unmarshal([]byte(raw), &args); err != nil {
		t.Fatalf("unmarshal helper args: %v", err)
	}
	os.Args = append([]string{"paretobench"}, args...)
	main()
}

func TestDemoSubcommand(t *testing.T) {
	outDir := filepath.Join(t.TempDir(), "demo-out")
	var stdout, stderr bytes.Buffer
	if err := run([]string{"demo", "-out", outDir}, &stdout, &stderr); err != nil {
		t.Fatalf("demo failed: %v (stderr=%s)", err, stderr.String())
	}

	for _, name := range []string{
		"plan.json",
		"pareto.json",
		"report.md",
		"pareto-cost-ttft.svg",
		"pareto-cost-throughput.svg",
	} {
		data, err := os.ReadFile(filepath.Join(outDir, name))
		if err != nil {
			t.Fatalf("missing demo artifact %s: %v", name, err)
		}
		if strings.HasSuffix(name, ".svg") {
			assertValidXML(t, data)
		}
	}

	raw, err := os.ReadFile(filepath.Join(outDir, "pareto.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rep paretobench.Report
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatal(err)
	}
	if !rep.CampaignValid {
		t.Fatalf("demo campaign invalid: comp=%v cont=%v", rep.ComparabilityErrors, rep.ContentionErrors)
	}
	for _, p := range rep.Analysis.ValidPoints {
		if p.EvidenceLabel != paretobench.EvidenceGenerated {
			t.Fatalf("demo point must be labelled GENERATED, got %q", p.EvidenceLabel)
		}
	}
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
			t.Fatalf("invalid XML: %v", err)
		}
	}
}
