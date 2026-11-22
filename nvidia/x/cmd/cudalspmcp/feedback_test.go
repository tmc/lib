package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/txtar"
)

func TestFeedbackDirPermissions(t *testing.T) {
	base := t.TempDir()

	// World/group-readable directory must be refused.
	publicDir := filepath.Join(base, "public-feedback")
	if err := os.Mkdir(publicDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(publicDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := newHarness(harnessConfig{FeedbackDir: publicDir}); err == nil {
		t.Fatal("expected newHarness to reject 0755 feedback directory")
	}

	// Group-only readable directory must also be refused.
	groupDir := filepath.Join(base, "group-feedback")
	if err := os.Mkdir(groupDir, 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(groupDir, 0o750); err != nil {
		t.Fatal(err)
	}
	if _, err := newHarness(harnessConfig{FeedbackDir: groupDir}); err == nil {
		t.Fatal("expected newHarness to reject 0750 feedback directory")
	}

	// Non-existent directory should be created with 0700.
	privateDir := filepath.Join(base, "private-feedback")
	h, err := newHarness(harnessConfig{FeedbackDir: privateDir})
	if err != nil {
		t.Fatalf("newHarness(privateDir): %v", err)
	}
	info, err := os.Stat(privateDir)
	if err != nil {
		t.Fatalf("stat privateDir: %v", err)
	}
	if got := info.Mode().Perm(); got != 0o700 {
		t.Fatalf("privateDir perm = %04o, want 0700", got)
	}

	// Verify send_feedback is registered when FeedbackDir is set.
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	listed, err := cs.ListTools(ctx, nil)
	if err != nil {
		t.Fatalf("ListTools: %v", err)
	}
	var names []string
	for _, tool := range listed.Tools {
		names = append(names, tool.Name)
	}
	if !slices.Contains(names, "send_feedback") {
		t.Fatalf("send_feedback not registered; tools = %v", names)
	}
	if initRes := cs.InitializeResult(); initRes == nil || !strings.Contains(initRes.Instructions, "send_feedback") {
		t.Fatalf("server instructions missing send_feedback guidance: %+v", initRes)
	}
}

func TestSendFeedbackValidation(t *testing.T) {
	fbDir := filepath.Join(t.TempDir(), "feedback")
	h, err := newHarness(harnessConfig{FeedbackDir: fbDir})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	cases := []struct {
		name    string
		args    map[string]any
		wantErr string
	}{
		{
			name: "empty summary",
			args: map[string]any{
				"category": "bug",
				"summary":  "   ",
			},
			wantErr: "summary is required",
		},
		{
			name: "oversized summary",
			args: map[string]any{
				"category": "bug",
				"summary":  strings.Repeat("a", maxFeedbackSummaryBytes+1),
			},
			wantErr: "summary exceeds",
		},
		{
			name: "invalid category",
			args: map[string]any{
				"category": "unknown_cat",
				"summary":  "valid summary",
			},
			wantErr: "invalid category",
		},
		{
			name: "invalid severity",
			args: map[string]any{
				"category": "ergonomics",
				"severity": "critical",
				"summary":  "valid summary",
			},
			wantErr: "invalid severity",
		},
		{
			name: "oversized suggestion",
			args: map[string]any{
				"category":   "missing_feature",
				"summary":    "need feature",
				"suggestion": strings.Repeat("x", maxFeedbackSuggestionBytes+1),
			},
			wantErr: "suggestion exceeds",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, isErr, raw := callToolJSON[map[string]any](t, cs, "send_feedback", tc.args)
			if !isErr || !strings.Contains(raw, tc.wantErr) {
				t.Fatalf("send_feedback(%s) isErr=%v raw=%s, want error containing %q", tc.name, isErr, raw, tc.wantErr)
			}
		})
	}

	// Ensure no feedback files were created by rejected calls.
	entries, err := os.ReadDir(fbDir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	if len(entries) != 0 {
		t.Fatalf("expected 0 files after rejected calls, got %d", len(entries))
	}
}

func TestSendFeedbackRecordsAndExportsTxtar(t *testing.T) {
	dir := t.TempDir()
	fbDir := filepath.Join(dir, "feedback")
	outDir := filepath.Join(dir, "out")
	seedPath := filepath.Join(dir, "seed.txtar")

	const cuSrc = `__global__ void vec_add(const float* a, float* b) {
    int i = threadIdx.x;
    b[i] += a[i];
}
`
	seedArc := &txtar.Archive{
		Files: []txtar.File{{Name: "kernel/vec_add.cu", Data: []byte(cuSrc)}},
	}
	if err := os.WriteFile(seedPath, txtar.Format(seedArc), 0o644); err != nil {
		t.Fatal(err)
	}

	step := 0
	h, err := newHarness(harnessConfig{
		SeedPath:      seedPath,
		WritablePaths: []string{"kernel/vec_add.cu"},
		OutDir:        outDir,
		FeedbackDir:   fbDir,
		Now: func() time.Time {
			step++
			return time.Date(2026, 11, 22, 1, 0, step, 0, time.UTC)
		},
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// 1. Send first feedback with default severity.
	out1, isErr, raw := callToolJSON[sendFeedbackOutput](t, cs, "send_feedback", map[string]any{
		"category":         "error_message",
		"tool_name":        "vfs_edit",
		"experiment_label": "iter-001",
		"receipt_id":       "iter-001.txtar",
		"summary":          "CAS error should include current file SHA-256",
		"suggestion":       "Add current_sha256 field to revision mismatch error detail.",
	})
	if isErr {
		t.Fatalf("send_feedback #1 failed: %s", raw)
	}
	if out1.ID == "" || out1.Count != 1 || out1.Path != filepath.Join(fbDir, out1.ID+".json") {
		t.Fatalf("unexpected send_feedback #1 output: %+v", out1)
	}

	// Verify per-record JSON file and 0600 permissions.
	recInfo, err := os.Stat(out1.Path)
	if err != nil {
		t.Fatalf("stat record file: %v", err)
	}
	if got := recInfo.Mode().Perm(); got != 0o600 {
		t.Errorf("record file perm = %04o, want 0600", got)
	}
	recBytes, err := os.ReadFile(out1.Path)
	if err != nil {
		t.Fatalf("read record file: %v", err)
	}
	var rec1 feedbackRecord
	if err := json.Unmarshal(recBytes, &rec1); err != nil {
		t.Fatalf("unmarshal record file: %v", err)
	}
	if rec1.ID != out1.ID || rec1.Category != "error_message" || rec1.Severity != "medium" ||
		rec1.ToolName != "vfs_edit" || rec1.ExperimentLabel != "iter-001" || rec1.ReceiptID != "iter-001.txtar" {
		t.Fatalf("unexpected record #1: %+v", rec1)
	}

	// 2. Send second feedback with explicit severity.
	out2, isErr, raw := callToolJSON[sendFeedbackOutput](t, cs, "send_feedback", map[string]any{
		"category": "performance",
		"severity": "high",
		"summary":  "vfs_ast_outline could cache unchanged ASTs",
	})
	if isErr || out2.Count != 2 || out2.ID == out1.ID {
		t.Fatalf("send_feedback #2 failed (isErr=%v): %+v raw=%s", isErr, out2, raw)
	}

	// Verify feedback.jsonl has 0600 permissions and 2 valid JSON lines.
	jsonlPath := filepath.Join(fbDir, "feedback.jsonl")
	jsonlInfo, err := os.Stat(jsonlPath)
	if err != nil {
		t.Fatalf("stat feedback.jsonl: %v", err)
	}
	if got := jsonlInfo.Mode().Perm(); got != 0o600 {
		t.Errorf("feedback.jsonl perm = %04o, want 0600", got)
	}
	jsonlBytes, err := os.ReadFile(jsonlPath)
	if err != nil {
		t.Fatalf("read feedback.jsonl: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(jsonlBytes)), "\n")
	if len(lines) != 2 {
		t.Fatalf("feedback.jsonl has %d lines, want 2:\n%s", len(lines), jsonlBytes)
	}
	var line2 feedbackRecord
	if err := json.Unmarshal([]byte(lines[1]), &line2); err != nil {
		t.Fatalf("unmarshal line 2: %v", err)
	}
	if line2.ID != out2.ID || line2.Severity != "high" || line2.Category != "performance" {
		t.Fatalf("unexpected line 2 record: %+v", line2)
	}

	// Verify feedback/agent_feedback.jsonl is derived (not editable by agents).
	_, isErr, raw = callToolJSON[map[string]any](t, cs, "vfs_edit", map[string]any{
		"path":         feedbackDerivedVFSPath,
		"expected_rev": 0,
		"edits": []map[string]any{{
			"op":           "replace_lines",
			"start_line":   1,
			"end_line":     1,
			"expected_old": lines[0],
			"new_text":     "{}",
		}},
	})
	if !isErr {
		t.Fatalf("expected vfs_edit on derived feedback file to fail: %s", raw)
	}

	// 3. Export txtar and verify feedback/agent_feedback.jsonl appears in both export and latest.txtar with matching manifest.json SHA-256.
	exp, isErr, raw := callToolJSON[exportTxtarOutput](t, cs, "export_txtar", map[string]any{
		"filename": "with-feedback.txtar",
	})
	if isErr || exp.Path == "" || exp.LatestPath == "" {
		t.Fatalf("export_txtar failed (isErr=%v): %s", isErr, raw)
	}

	for _, arcPath := range []string{exp.Path, exp.LatestPath} {
		arcBytes, err := os.ReadFile(arcPath)
		if err != nil {
			t.Fatalf("read %s: %v", arcPath, err)
		}
		parsed := txtar.Parse(arcBytes)
		byName := make(map[string][]byte, len(parsed.Files))
		for _, f := range parsed.Files {
			byName[f.Name] = f.Data
		}
		gotFB, ok := byName[feedbackDerivedVFSPath]
		if !ok {
			t.Fatalf("%s missing %s", arcPath, feedbackDerivedVFSPath)
		}
		if !bytes.Equal(gotFB, jsonlBytes) {
			t.Errorf("%s: %s content differs from disk feedback.jsonl", arcPath, feedbackDerivedVFSPath)
		}

		var manifest txtar.Manifest
		if err := json.Unmarshal(byName["manifest.json"], &manifest); err != nil {
			t.Fatalf("%s: unmarshal manifest.json: %v", arcPath, err)
		}
		wantSHA := sha256Hex(gotFB)
		var foundInManifest bool
		for _, mf := range manifest.Files {
			if mf.Path == feedbackDerivedVFSPath {
				foundInManifest = true
				if mf.SHA256 != wantSHA {
					t.Errorf("%s: manifest sha256 for %s = %s, want %s", arcPath, feedbackDerivedVFSPath, mf.SHA256, wantSHA)
				}
				if mf.Bytes != len(gotFB) {
					t.Errorf("%s: manifest bytes for %s = %d, want %d", arcPath, feedbackDerivedVFSPath, mf.Bytes, len(gotFB))
				}
			}
		}
		if !foundInManifest {
			t.Errorf("%s: manifest.json missing %s entry", arcPath, feedbackDerivedVFSPath)
		}
	}
}
