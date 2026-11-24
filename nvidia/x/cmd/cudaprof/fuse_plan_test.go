package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func writeCaptureFile(path string, cap *cudaprof.Capture) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func TestRunFusePlanCommandJSONAndTable(t *testing.T) {
	cap := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "model.layers.7#1", name: "residual_add", duration: 30_000},
		{module: "model.layers.7#1", name: "rmsnorm_bf16", duration: 40_000},
		{module: "model.layers.7#1", name: "fp8_quant", duration: 25_000},
		{module: "model.layers.7#1", name: "cutlass_gemm", duration: 500_000},
		{module: "model.layers.8#1", name: "cast_bf16", duration: 15_000},
		{module: "model.layers.8#1", name: "silu_act", duration: 20_000},
	}, 2)

	path := filepath.Join(t.TempDir(), "capture.pprof")
	if err := writeCaptureFile(path, cap); err != nil {
		t.Fatalf("writeCaptureFile: %v", err)
	}

	// JSON output with -top 1.
	var jbuf bytes.Buffer
	if err := runFusePlanCommand([]string{"-json", "-top", "1", path}, &jbuf); err != nil {
		t.Fatalf("runFusePlanCommand(-json): %v", err)
	}
	var got FusePlanCLIReport
	if err := json.Unmarshal(jbuf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal fuse-plan JSON: %v\n%s", err, jbuf.String())
	}
	if got.CandidateCount != 2 {
		t.Fatalf("CandidateCount = %d, want 2", got.CandidateCount)
	}
	if len(got.Candidates) != 1 {
		t.Fatalf("len(Candidates) = %d, want 1 (capped by -top 1)", len(got.Candidates))
	}
	top := got.Candidates[0]
	if top.Scope != "model.layers.7#1" {
		t.Errorf("top.Scope = %q, want model.layers.7#1", top.Scope)
	}
	if top.DataflowStatus != advise.DataflowAdjacentUnverified {
		t.Errorf("top.DataflowStatus = %q, want %q", top.DataflowStatus, advise.DataflowAdjacentUnverified)
	}
	if top.LaunchReduction != 4 {
		t.Errorf("top.LaunchReduction = %d, want 4", top.LaunchReduction)
	}

	// Table output with -window start:end.
	var tbuf bytes.Buffer
	if err := runFusePlanCommand([]string{"-window", "2000000:10000000", path}, &tbuf); err != nil {
		t.Fatalf("runFusePlanCommand(table): %v", err)
	}
	table := tbuf.String()
	for _, want := range []string{
		"model.layers.7#1",
		"model.layers.8#1",
		advise.DataflowAdjacentUnverified,
		"residual_add -> rmsnorm_bf16 -> fp8_quant",
	} {
		if !strings.Contains(table, want) {
			t.Errorf("table missing %q:\n%s", want, table)
		}
	}
}

func TestRunFusePlanCommandRegisteredAndHelp(t *testing.T) {
	if _, ok := lookupCommand("fuse-plan"); !ok {
		t.Fatalf("fuse-plan command not registered in commands()")
	}
	var buf bytes.Buffer
	if err := runFusePlanCommand([]string{"-h"}, &buf); err != nil {
		t.Fatalf("runFusePlanCommand(-h): %v", err)
	}
	if !strings.Contains(buf.String(), "cudaprof fuse-plan") {
		t.Errorf("help output missing usage:\n%s", buf.String())
	}
}
