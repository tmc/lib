package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestDeltaComparisonOTLP(t *testing.T) {
	report := &DeltaReport{Arms: []*DeltaArm{{Name: "ours", Engine: "ours", DecodeStep: DeltaDecodeStep{WallMS: 2, BusyMS: 1, IdleMS: 1, Ops: map[string]float64{"gemm_qkv": .4, "gemm_o": .6}}}}}
	path := filepath.Join(t.TempDir(), "comparison.jsonl")
	n, _, err := emitDeltaOTLP(report, deltaOptions{otlpEndpoint: path})
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaprof.ReadSpansJSONL(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != n || spans[0].Name != "cudaprof.delta" {
		t.Fatalf("unexpected spans: %v", spans)
	}
	found := false
	for _, span := range spans {
		if span.Name == "cudaprof.delta.op.gemm" {
			found = true
			if span.End-span.Start != 1000000 {
				t.Fatal("GEMM roles not summed")
			}
		}
	}
	if !found {
		t.Fatal("missing GEMM span")
	}
	if _, _, err := emitDeltaOTLP(report, deltaOptions{otlpEndpoint: "https://example.invalid"}); err == nil {
		t.Fatal("accepted URL")
	}
}

func TestDeltaComparisonTrimmedFixture(t *testing.T) {
	dir := t.TempDir()
	captures := materializeTrimmedFixtures(t, dir)
	path := filepath.Join(dir, "delta.jsonl")
	capturePath := filepath.Join(dir, "capture.jsonl")
	var stdout, stderr bytes.Buffer
	if err := runDeltaCommand([]string{"-otlp", path, "-otlp-file", capturePath, captures["ours-c1"], captures["vllm-c1"], captures["sglang-c1"]}, &stdout, &stderr); err != nil {
		t.Fatalf("%v: %s", err, &stderr)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaprof.ReadSpansJSONL(f)
	if err != nil {
		t.Fatal(err)
	}
	arms := 0
	for _, s := range spans {
		if s.Attrs["span_kind"] == "delta_arm" {
			arms++
			if s.Attrs["engine"] == "sglang" && fmt.Sprint(s.Attrs["concurrency"]) != "1" {
				t.Fatalf("sglang concurrency: %v", s.Attrs)
			}
		}
	}
	for _, file := range []string{path, capturePath} {
		f, err := os.Open(file)
		if err != nil {
			t.Fatal(err)
		}
		spans, err := cudaprof.ReadSpansJSONL(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := cudaprof.InspectExport(spans); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		if !strings.Contains(stdout.String(), file) {
			t.Fatalf("missing export path %s in output", file)
		}
	}
	if arms != 3 {
		t.Fatalf("got %d arms", arms)
	}
}

func TestDeltaOTLPCategoriesAndValidity(t *testing.T) {
	ops := map[string]float64{"gemm_qkv": 1, "gemm_o": 1, "lm_head": 1, "matmul_q8": 1, "matmul_f16": 1, "mmq": 1, "cublas": 1, "moe": 1, "indexed_attention": 1, "attention_decode": 1, "kv_cache": 1, "kv_write": 1, "rope": 1, "rmsnorm": 1, "swiglu_act": 1, "sampling": 1, "embedding": 1, "hc": 1}
	report := &DeltaReport{Arms: []*DeltaArm{{Name: "invalid", DecodeStep: DeltaDecodeStep{WallMS: 20, Ops: ops}}}, Validity: DeltaValidity{Captures: []DeltaCaptureValidity{{Arm: "invalid", Valid: false}}}}
	path := filepath.Join(t.TempDir(), "categories.jsonl")
	if _, _, err := emitDeltaOTLP(report, deltaOptions{otlpEndpoint: path}); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaprof.ReadSpansJSONL(f)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]uint64{"gemm": 8000000, "attention": 2000000, "rope_kv": 3000000, "rmsnorm": 1000000, "swiglu": 1000000, "logits": 1000000, "embed": 1000000, "other": 1000000, "idle": 0, "uncaptured": 0}
	for _, span := range spans {
		if span.Name == "cudaprof.delta.arm.invalid" && span.Attrs["valid"] != false {
			t.Fatal("invalid arm exported as valid")
		}
		const prefix = "cudaprof.delta.op."
		if strings.HasPrefix(span.Name, prefix) {
			category := strings.TrimPrefix(span.Name, prefix)
			duration, ok := want[category]
			if !ok || span.End-span.Start != duration {
				t.Fatalf("%s duration %d want %d", category, span.End-span.Start, duration)
			}
			delete(want, category)
		}
	}
	if len(want) != 0 {
		t.Fatalf("missing categories %v", want)
	}
}
