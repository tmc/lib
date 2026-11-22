package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func TestE2E_CorrectnessIterationWorkflow(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skipf("hostemu C++ compiler unavailable: %v", err)
	}

	dir := t.TempDir()
	outDir := filepath.Join(dir, "out")

	const hostGo = `package host

type Kernel struct{}

func (Kernel) Launch(x, y, out uintptr) {}

func RunSaxpy(k Kernel, x, y, out uintptr) {
	k.Launch(x, y, out)
}
`
	const commonCUH = `#pragma once
#define SAXPY_N 32
`
	// Deliberately buggy CUDA kernel: corrupts index 5 (+0.25) and index 11 (+1.0).
	const buggyCU = `#include "includes/common.cuh"

__global__ void saxpy(const float* x, const float* y, float* out) {
    int i = threadIdx.x;
    if (i < 32) {
        float v = 2.0f * x[i] + y[i];
        if (i == 5) v += 0.25f;
        if (i == 11) v += 1.0f;
        out[i] = v;
    }
}
`
	// Seed txtar archive with readonly Go host file, writable header, and writable buggy kernel.
	seedArc := &txtar.Archive{
		Comment: []byte("# Seed workspace for saxpy correctness harness\n"),
		Files: []txtar.File{
			{Name: "host/launch.go", Data: []byte(hostGo)},
			{Name: "kernel/includes/common.cuh", Data: []byte(commonCUH)},
			{Name: "kernel/saxpy.cu", Data: []byte(buggyCU)},
		},
	}
	seedPath := filepath.Join(dir, "seed.txtar")
	if err := os.WriteFile(seedPath, txtar.Format(seedArc), 0o644); err != nil {
		t.Fatal(err)
	}

	// Build server-owned JSON fixture spec (structured entry/grid/block/inputs/outputs/tolerances).
	const n = 32
	x := make([]float32, n)
	y := make([]float32, n)
	want := make([]float32, n)
	for i := range n {
		x[i] = float32(i + 1)
		y[i] = float32(i) * 0.5
		want[i] = 2.0*x[i] + y[i]
	}
	fixtureCfg := FixtureConfig{
		FixtureID:  "saxpy-32-frozen",
		KernelPath: "kernel/saxpy.cu",
		Entry:      "saxpy",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Inputs: []FixtureInput{
			{Name: "x", F32: x},
			{Name: "y", F32: y},
		},
		Outputs: []FixtureOutput{{
			Name:      "out",
			WantF32:   want,
			Tolerance: cudakorrect.SliceTolerance{MaxAbs: 1e-5, RelMax: 1e-5},
		}},
	}
	fixtureJSON, err := json.MarshalIndent(fixtureCfg, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	fixturePath := filepath.Join(dir, "fixture.json")
	if err := os.WriteFile(fixturePath, fixtureJSON, 0o644); err != nil {
		t.Fatal(err)
	}

	step := 0
	h, err := newHarness(harnessConfig{
		SeedPath:      seedPath,
		WritablePaths: []string{"kernel/saxpy.cu", "kernel/includes/common.cuh"},
		LockedEntries: []string{"saxpy"},
		FixturePath:   fixturePath,
		OutDir:        outDir,
		RunID:         "20261121-saxpy-mcp-e2e",
		Now: func() time.Time {
			step++
			return time.Date(2026, 11, 21, 15, 0, step, 0, time.UTC)
		},
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}

	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// Verify initial VFS listing and access policies.
	listOut, isErr, raw := callToolJSON[vfsListOutput](t, cs, "vfs_list", map[string]any{})
	if isErr || listOut.Rev != 0 {
		t.Fatalf("vfs_list failed (isErr=%v): %s", isErr, raw)
	}
	modes := make(map[string]txtar.Mode)
	for _, f := range listOut.Files {
		modes[f.Path] = f.Mode
	}
	if modes["host/launch.go"] != txtar.ModeReadOnly {
		t.Errorf("host/launch.go mode = %q, want readonly", modes["host/launch.go"])
	}
	if modes["kernel/includes/common.cuh"] != txtar.ModeWritable {
		t.Errorf("kernel/includes/common.cuh mode = %q, want writable", modes["kernel/includes/common.cuh"])
	}
	if modes["kernel/saxpy.cu"] != txtar.ModeWritable {
		t.Errorf("kernel/saxpy.cu mode = %q, want writable", modes["kernel/saxpy.cu"])
	}

	// 1a. Verify vfs_edit refuses editing readonly Go host file.
	_, isErr, raw = callToolJSON[map[string]any](t, cs, "vfs_edit", map[string]any{
		"path":         "host/launch.go",
		"expected_rev": 0,
		"edits": []map[string]any{{
			"op":           "replace_lines",
			"start_line":   1,
			"end_line":     1,
			"expected_old": "package host",
			"new_text":     "package hacked",
		}},
	})
	if !isErr || !strings.Contains(raw, "vfs.readonly") || !strings.Contains(raw, "writable_paths") {
		t.Fatalf("expected readonly refusal on host/launch.go (isErr=%v): %s", isErr, raw)
	}

	// 1b. Verify vfs_edit refuses stale expected_rev (CAS).
	_, isErr, raw = callToolJSON[map[string]any](t, cs, "vfs_edit", map[string]any{
		"path":         "kernel/saxpy.cu",
		"expected_rev": 99,
		"edits": []map[string]any{{
			"op":           "replace_lines",
			"start_line":   4,
			"end_line":     4,
			"expected_old": "    int i = threadIdx.x;",
			"new_text":     "    int i = blockIdx.x * blockDim.x + threadIdx.x;",
		}},
	})
	if !isErr || !strings.Contains(raw, "revision mismatch") {
		t.Fatalf("expected CAS revision mismatch refusal (isErr=%v): %s", isErr, raw)
	}

	// 1c. Verify vfs_edit refuses mutating locked __global__ signature (even if allow_syntax_error is set).
	_, isErr, raw = callToolJSON[map[string]any](t, cs, "vfs_edit", map[string]any{
		"path":               "kernel/saxpy.cu",
		"expected_rev":       0,
		"allow_syntax_error": true,
		"edits": []map[string]any{{
			"op":           "replace_lines",
			"start_line":   3,
			"end_line":     3,
			"expected_old": "__global__ void saxpy(const float* x, const float* y, float* out) {",
			"new_text":     "__global__ void saxpy(float* x, const float* y, float* out, int extra) {",
		}},
	})
	if !isErr || !strings.Contains(raw, "signature") {
		t.Fatalf("expected CUDA signature lock refusal (isErr=%v): %s", isErr, raw)
	}
	if h.vfs.Rev() != 0 {
		t.Fatalf("vfs rev advanced after refused edits: got %d, want 0", h.vfs.Rev())
	}

	// 2. Run check_correctness on the buggy kernel -> REJECTED with exact mismatch/counterexample + iter-001.txtar.
	chk1, isErr, raw := callToolJSON[checkCorrectnessOutput](t, cs, "check_correctness", map[string]any{
		"label": "buggy-baseline",
	})
	if isErr || chk1.Verdict.Pass {
		t.Fatalf("expected buggy kernel to be rejected (isErr=%v): %s", isErr, raw)
	}
	if chk1.Iteration != 1 {
		t.Errorf("iteration = %d, want 1", chk1.Iteration)
	}
	if chk1.Verdict.Stage != cudakorrect.StageHostEmu || chk1.Verdict.Outcome != hotswap.OutcomeWrongAnswer {
		t.Errorf("verdict = (%s, %s), want (hostemu, wrong_answer)", chk1.Verdict.Stage, chk1.Verdict.Outcome)
	}
	if len(chk1.Verdict.Slices) != 1 || chk1.Verdict.Slices[0].FirstMismatchIndex != 5 || chk1.Verdict.Slices[0].ExactCount != 30 {
		t.Fatalf("unexpected slice metrics: %+v", chk1.Verdict.Slices)
	}
	if chk1.Verdict.Counterexample == nil || chk1.Verdict.Counterexample.Kind != "worst_error_to_tolerance" || chk1.Verdict.Counterexample.Slice != "out" || chk1.Verdict.Counterexample.Index != 11 {
		t.Fatalf("unexpected counterexample: %+v", chk1.Verdict.Counterexample)
	}
	if math.Abs(chk1.Verdict.Counterexample.AbsErr-1.0) > 1e-6 {
		t.Errorf("counterexample abs_err = %g, want 1.0", chk1.Verdict.Counterexample.AbsErr)
	}
	iter1Path := filepath.Join(outDir, "iter-001.txtar")
	if chk1.TxtarPath != iter1Path {
		t.Errorf("txtar_path = %q, want %q", chk1.TxtarPath, iter1Path)
	}
	iter1Bytes, err := os.ReadFile(iter1Path)
	if err != nil {
		t.Fatalf("read iter-001.txtar: %v", err)
	}
	if sha256Hex(iter1Bytes) != chk1.TxtarSHA256 {
		t.Errorf("iter-001.txtar sha256 mismatch: disk=%s reported=%s", sha256Hex(iter1Bytes), chk1.TxtarSHA256)
	}

	// 3. Use vfs_ast_outline + vfs_read(symbol, body) + vfs_edit(replace_symbol_body) to fix the kernel.
	outline, isErr, raw := callToolJSON[vfsASTOutlineOutput](t, cs, "vfs_ast_outline", map[string]any{
		"path": "kernel/saxpy.cu",
	})
	if isErr {
		t.Fatalf("vfs_ast_outline failed: %s", raw)
	}
	var foundSaxpy bool
	for _, n := range outline.Nodes {
		if n.Name == "saxpy" {
			foundSaxpy = true
		}
	}
	if !foundSaxpy {
		t.Fatalf("vfs_ast_outline did not list saxpy: %+v", outline.Nodes)
	}

	symRead, isErr, raw := callToolJSON[vfsReadSymbolOutput](t, cs, "vfs_read", map[string]any{
		"path":   "kernel/saxpy.cu",
		"symbol": "saxpy",
		"part":   "body",
	})
	if isErr || !strings.Contains(symRead.Text, "v += 1.0f;") {
		t.Fatalf("vfs_read symbol body failed (isErr=%v): %s", isErr, raw)
	}

	editRes, isErr, raw := callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "kernel/saxpy.cu",
		"expected_rev": 0,
		"edits": []map[string]any{{
			"op":       "replace_symbol_body",
			"symbol":   "saxpy",
			"new_text": "{\n    int i = threadIdx.x;\n    if (i < 32) {\n        out[i] = fmaf(2.0f, x[i], y[i]);\n    }\n}",
		}},
	})
	if isErr || editRes.NewRev != 1 {
		t.Fatalf("vfs_edit fix failed (isErr=%v): %s", isErr, raw)
	}
	if !strings.Contains(editRes.Diff, "+        out[i] = fmaf(2.0f, x[i], y[i]);") {
		t.Errorf("unexpected edit diff:\n%s", editRes.Diff)
	}
	if len(editRes.SyntaxErrors) != 0 || len(editRes.GuardErrors) != 0 {
		t.Errorf("unexpected syntax/guard errors: syntax=%+v guard=%+v", editRes.SyntaxErrors, editRes.GuardErrors)
	}

	// Run check_correctness -> PASS, writes iter-002.txtar and latest.txtar.
	chk2, isErr, raw := callToolJSON[checkCorrectnessOutput](t, cs, "check_correctness", map[string]any{
		"label": "fixed-fmaf",
	})
	if isErr || !chk2.Verdict.Pass {
		t.Fatalf("expected fixed kernel to pass (isErr=%v): %s", isErr, raw)
	}
	if chk2.Iteration != 2 || chk2.Verdict.Stage != cudakorrect.StageHostEmu || chk2.Verdict.Outcome != hotswap.OutcomeOK {
		t.Fatalf("unexpected passing verdict: %+v", chk2)
	}
	if len(chk2.Verdict.Slices) != 1 || !chk2.Verdict.Slices[0].Passed || chk2.Verdict.Slices[0].ExactCount != 32 {
		t.Fatalf("unexpected passing slice: %+v", chk2.Verdict.Slices)
	}
	if chk2.Verdict.Counterexample != nil {
		t.Errorf("passing verdict unexpectedly has counterexample: %+v", chk2.Verdict.Counterexample)
	}

	// Parse iter-002.txtar and latest.txtar via txtar.Parse and verify every file & SHA-256.
	iter2Path := filepath.Join(outDir, "iter-002.txtar")
	latestPath := filepath.Join(outDir, "latest.txtar")
	iter2Bytes, err := os.ReadFile(iter2Path)
	if err != nil {
		t.Fatalf("read iter-002.txtar: %v", err)
	}
	latestBytes, err := os.ReadFile(latestPath)
	if err != nil {
		t.Fatalf("read latest.txtar: %v", err)
	}
	if !bytes.Equal(iter2Bytes, latestBytes) {
		t.Fatal("latest.txtar content differs from iter-002.txtar")
	}
	if sha256Hex(iter2Bytes) != chk2.TxtarSHA256 {
		t.Fatalf("iter-002.txtar sha256 = %s, tool returned %s", sha256Hex(iter2Bytes), chk2.TxtarSHA256)
	}

	parsed := txtar.Parse(iter2Bytes)
	byName := make(map[string][]byte, len(parsed.Files))
	for _, f := range parsed.Files {
		byName[f.Name] = f.Data
	}

	requiredFiles := []string{
		"host/launch.go",
		"kernel/includes/common.cuh",
		"kernel/saxpy.cu",
		"kernel/saxpy.baseline.cu",
		"kernel/saxpy.candidate.cu",
		"kernel/saxpy.diff",
		"diagnostics/lsp_diagnostics.json",
		"diagnostics/static.json",
		"correctness/oracle_report.json",
		"correctness/iterations.jsonl",
		"manifest.json",
	}
	for _, req := range requiredFiles {
		if _, ok := byName[req]; !ok {
			t.Errorf("iter-002.txtar missing required file %q", req)
		}
	}

	// Verify manifest.json digests match every non-manifest file in iter-002.txtar.
	var manifest txtar.Manifest
	if err := json.Unmarshal(byName["manifest.json"], &manifest); err != nil {
		t.Fatalf("unmarshal manifest.json: %v", err)
	}
	if manifest.Schema != txtar.ManifestSchema {
		t.Errorf("manifest schema = %q, want %q", manifest.Schema, txtar.ManifestSchema)
	}
	if len(manifest.Files) != len(parsed.Files)-1 {
		t.Fatalf("manifest has %d entries, archive has %d non-manifest files", len(manifest.Files), len(parsed.Files)-1)
	}
	for _, mf := range manifest.Files {
		data, ok := byName[mf.Path]
		if !ok {
			t.Errorf("manifest references missing file %q", mf.Path)
			continue
		}
		if len(data) != mf.Bytes {
			t.Errorf("file %q bytes = %d, manifest says %d", mf.Path, len(data), mf.Bytes)
		}
		if got := sha256Hex(data); got != mf.SHA256 {
			t.Errorf("file %q sha256 = %s, manifest says %s", mf.Path, got, mf.SHA256)
		}
	}

	// Verify oracle_report.json, lsp_diagnostics.json, diff, and iterations.jsonl contents.
	var oracleReport cudakorrect.Verdict
	if err := json.Unmarshal(byName["correctness/oracle_report.json"], &oracleReport); err != nil {
		t.Fatalf("unmarshal oracle_report.json: %v", err)
	}
	if !oracleReport.Pass || oracleReport.Outcome != hotswap.OutcomeOK {
		t.Errorf("unexpected oracle_report.json: %+v", oracleReport)
	}

	var lspDiags lspDiagnosticsOutput
	if err := json.Unmarshal(byName["diagnostics/lsp_diagnostics.json"], &lspDiags); err != nil {
		t.Fatalf("unmarshal lsp_diagnostics.json: %v", err)
	}
	if _, ok := lspDiags.DiagnosticsByPath["host/launch.go"]; !ok {
		t.Errorf("lsp_diagnostics.json missing host/launch.go entry: %+v", lspDiags.DiagnosticsByPath)
	}
	if _, ok := lspDiags.DiagnosticsByPath["kernel/saxpy.cu"]; !ok {
		t.Errorf("lsp_diagnostics.json missing kernel/saxpy.cu entry: %+v", lspDiags.DiagnosticsByPath)
	}

	lines := strings.Split(strings.TrimSpace(string(byName["correctness/iterations.jsonl"])), "\n")
	if len(lines) != 2 {
		t.Fatalf("iterations.jsonl has %d lines, want 2:\n%s", len(lines), byName["correctness/iterations.jsonl"])
	}
	var rec1, rec2 cudakorrect.IterationRecord
	if err := json.Unmarshal([]byte(lines[0]), &rec1); err != nil {
		t.Fatalf("unmarshal iteration 1: %v", err)
	}
	if err := json.Unmarshal([]byte(lines[1]), &rec2); err != nil {
		t.Fatalf("unmarshal iteration 2: %v", err)
	}
	if rec1.Iteration != 1 || rec1.Pass || rec1.Outcome != hotswap.OutcomeWrongAnswer {
		t.Errorf("unexpected iteration 1 record: %+v", rec1)
	}
	if rec2.Iteration != 2 || !rec2.Pass || rec2.Outcome != hotswap.OutcomeOK {
		t.Errorf("unexpected iteration 2 record: %+v", rec2)
	}

	diffText := string(byName["kernel/saxpy.diff"])
	if !strings.Contains(diffText, "-        if (i == 11) v += 1.0f;") ||
		!strings.Contains(diffText, "+        out[i] = fmaf(2.0f, x[i], y[i]);") {
		t.Errorf("unexpected kernel/saxpy.diff:\n%s", diffText)
	}

	diags, isErr, raw := callToolJSON[lspDiagnosticsOutput](t, cs, "lsp_diagnostics", nil)
	if isErr || diags.Rev != h.vfs.Rev() {
		t.Fatalf("diagnostics revision must match VFS revision: %s", raw)
	}
	_, isErr, raw = callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "kernel/includes/common.cuh",
		"expected_rev": diags.Rev,
		"edits": []map[string]any{{
			"op": "replace_text", "expected_old": "SAXPY_N 32", "new_text": "SAXPY_N 64",
		}},
	})
	if isErr {
		t.Fatalf("replace_text: %s", raw)
	}
	out, isErr, raw := callToolJSON[exportTxtarOutput](t, cs, "export_txtar", map[string]any{})
	if isErr {
		t.Fatalf("export_txtar: %s", raw)
	}
	data, err := os.ReadFile(out.Path)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range txtar.Parse(data).Files {
		if f.Name == "kernel/workspace.diff" && strings.Contains(string(f.Data), "+#define SAXPY_N 64") {
			return
		}
	}
	t.Fatal("export is missing the edited header diff")
}
