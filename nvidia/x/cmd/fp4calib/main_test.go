// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/nn/ckpt"
	"github.com/tmc/lib/nvidia/x/nn/quant/calibrate"
)

func TestCLIDemoMode(t *testing.T) {
	outDir := filepath.Join(t.TempDir(), "demo-out")
	var stdout, stderr bytes.Buffer
	if err := run([]string{"-mode", "demo", "-out", outDir, "-seed", "7", "-n-seqs", "100"}, &stdout, &stderr); err != nil {
		t.Fatalf("demo mode failed: %v\nstderr: %s", err, stderr.String())
	}
	if !strings.Contains(stdout.String(), "GENERATED") || !strings.Contains(stdout.String(), "DERIVED") || !strings.Contains(stdout.String(), "UNMEASURED") {
		t.Errorf("stdout missing expected evidence labels:\n%s", stdout.String())
	}

	// Verify exported ModelOpt checkpoint round-trips through ckpt.
	cfgData, err := os.ReadFile(filepath.Join(outDir, "modelopt", ckpt.QuantConfigFile))
	if err != nil {
		t.Fatal(err)
	}
	qc, err := ckpt.ParseQuantConfig(cfgData)
	if err != nil {
		t.Fatalf("ParseQuantConfig: %v", err)
	}
	if qc.Quantization.QuantAlgo != "NVFP4" {
		t.Errorf("QuantAlgo = %q, want NVFP4", qc.Quantization.QuantAlgo)
	}
	sf, err := safetensors.Open(filepath.Join(outDir, "modelopt", "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer sf.Close()
	for _, layer := range []string{
		"model.layers.0.mlp.up_proj",
		"model.layers.0.mlp.down_proj",
		"model.layers.1.mlp.up_proj",
		"model.layers.1.mlp.down_proj",
	} {
		if _, err := ckpt.ReadNVFP4Linear(sf, layer); err != nil {
			t.Errorf("ReadNVFP4Linear(%q): %v", layer, err)
		}
	}

	// Verify qualitypair JSONL outputs pass receipt.ScoreFiles.
	baseLogp, err := os.ReadFile(filepath.Join(outDir, "base_mean_logprob.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	candLogp, err := os.ReadFile(filepath.Join(outDir, "cand_mean_logprob.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	qSec, err := (receipt.ScoreFiles{Base: baseLogp, Cand: candLogp}).RunQuality(context.Background(), &receipt.Receipt{
		Quality: &receipt.Quality{
			Eval:               "fp4calib-demo",
			EvalSetSHA256:      receipt.DigestBytes([]byte("demo")),
			Scorer:             "fp4calib/v1",
			Metric:             receipt.MetricMeanLogprob,
			MinN:               receipt.MinQualityN,
			Seed:               1,
			BootstrapResamples: 200,
			BaseScoresSHA256:   receipt.DigestBytes(baseLogp),
			CandScoresSHA256:   receipt.DigestBytes(candLogp),
			MaxDrop:            0.5,
		},
	})
	if err != nil {
		t.Fatalf("receipt.ScoreFiles.RunQuality failed: %v", err)
	}
	if qSec.N != receipt.MinQualityN {
		t.Errorf("qualitypair N = %d, want %d", qSec.N, receipt.MinQualityN)
	}

	// Verify report.json decodes cleanly and feeds -mode report.
	repPath := filepath.Join(outDir, "report.json")
	rawRep, err := os.ReadFile(repPath)
	if err != nil {
		t.Fatal(err)
	}
	var rep calibrate.PipelineReport
	if err := json.Unmarshal(rawRep, &rep); err != nil {
		t.Fatalf("unmarshal report.json: %v", err)
	}
	if len(rep.Comparisons) != 8 {
		t.Errorf("len(Comparisons) = %d, want 8 (4 methods x 2 formats)", len(rep.Comparisons))
	}
	if rep.Latency.EvidenceLabel != calibrate.EvidenceUnmeasured {
		t.Errorf("Latency.EvidenceLabel = %q, want UNMEASURED", rep.Latency.EvidenceLabel)
	}

	var repOut bytes.Buffer
	if err := run([]string{"-mode", "report", "-in", repPath}, &repOut, &stderr); err != nil {
		t.Fatalf("report mode on report.json failed: %v", err)
	}
	if !strings.Contains(repOut.String(), "Calibration Method Comparison") {
		t.Errorf("report stdout missing comparison table:\n%s", repOut.String())
	}
}

func TestCLIExportAndReportSafetensors(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join(dir, "weights.safetensors")

	w0 := make([]float32, 32*64)
	w1 := make([]float32, 64*128)
	for i := range w0 {
		w0[i] = float32(math.Sin(float64(i)*0.11) * 0.5)
	}
	for i := range w1 {
		w1[i] = float32(math.Cos(float64(i)*0.07) * 0.4)
	}
	bf16Bytes, err := safetensors.EncodeFloat32(safetensors.BF16, w0)
	if err != nil {
		t.Fatal(err)
	}
	f32Bytes, err := safetensors.EncodeFloat32(safetensors.F32, w1)
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.WriteFile(inPath, []safetensors.Tensor{
		{Name: "model.layers.0.self_attn.q_proj.weight", Dtype: safetensors.BF16, Shape: []int{32, 64}, Data: bf16Bytes},
		{Name: "model.layers.0.mlp.up_proj.weight", Dtype: safetensors.F32, Shape: []int{64, 128}, Data: f32Bytes},
	}, nil); err != nil {
		t.Fatal(err)
	}

	outDir := filepath.Join(dir, "exported")
	var stdout, stderr bytes.Buffer
	if err := run([]string{"-mode", "export", "-in", inPath, "-out", outDir, "-method", "mse", "-format", "nvfp4"}, &stdout, &stderr); err != nil {
		t.Fatalf("export mode failed: %v\nstderr: %s", err, stderr.String())
	}
	sf, err := safetensors.Open(filepath.Join(outDir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer sf.Close()
	for _, prefix := range []string{"model.layers.0.self_attn.q_proj", "model.layers.0.mlp.up_proj"} {
		if _, err := ckpt.ReadNVFP4Linear(sf, prefix); err != nil {
			t.Errorf("ReadNVFP4Linear(%q): %v", prefix, err)
		}
	}

	// Report mode directly on a safetensors file with -format int4.
	var repOut bytes.Buffer
	if err := run([]string{"-mode", "report", "-in", inPath, "-method", "mse", "-format", "int4"}, &repOut, &stderr); err != nil {
		t.Fatalf("report mode on safetensors failed: %v", err)
	}
	if !strings.Contains(repOut.String(), "| int4 | mse |") {
		t.Errorf("report stdout missing int4/mse row:\n%s", repOut.String())
	}
}

func TestCLINegativeCases(t *testing.T) {
	dir := t.TempDir()
	// Create a safetensors file with non-64-aligned K=32 to test NVFP4 export refusal.
	badST := filepath.Join(dir, "bad_k.safetensors")
	data, err := safetensors.EncodeFloat32(safetensors.F32, make([]float32, 16*32))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.WriteFile(badST, []safetensors.Tensor{
		{Name: "bad.weight", Dtype: safetensors.F32, Shape: []int{16, 32}, Data: data},
	}, nil); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		args []string
	}{
		{"invalid_mode", []string{"-mode", "bogus", "-out", dir}},
		{"invalid_method", []string{"-mode", "demo", "-out", dir, "-method", "bogus"}},
		{"invalid_format", []string{"-mode", "demo", "-out", dir, "-format", "fp2"}},
		{"demo_missing_out", []string{"-mode", "demo"}},
		{"demo_zero_seqs", []string{"-mode", "demo", "-out", dir, "-n-seqs", "0"}},
		{"export_missing_in", []string{"-mode", "export", "-out", dir}},
		{"export_missing_out", []string{"-mode", "export", "-in", badST}},
		{"export_missing_file", []string{"-mode", "export", "-in", filepath.Join(dir, "missing.safetensors"), "-out", dir}},
		{"export_non_64_nvfp4", []string{"-mode", "export", "-in", badST, "-out", filepath.Join(dir, "out1"), "-format", "nvfp4", "-method", "absmax"}},
		{"export_awq_without_stats", []string{"-mode", "export", "-in", badST, "-out", filepath.Join(dir, "out2"), "-format", "int4", "-method", "awq"}},
		{"report_missing_in", []string{"-mode", "report"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			if err := run(tc.args, &out, &errBuf); err == nil {
				t.Fatalf("run(%v) succeeded, want error", tc.args)
			}
		})
	}
}
