package main

import (
	"bytes"
	"encoding/json"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/txtar"
)

func TestSessionNotebookLifecycleAndExport(t *testing.T) {
	dir := t.TempDir()
	seedPath := filepath.Join(dir, "seed.txtar")
	outDir := filepath.Join(dir, "out")
	fbDir := filepath.Join(dir, "feedback")

	seed := `-- kernel/saxpy.cu --
__global__ void saxpy(const float* x, float* y, int n) {
    int i = threadIdx.x;
    if (i < n) {
        y[i] = x[i] + 1.0f;
    }
}
`
	if err := os.WriteFile(seedPath, []byte(seed), 0o600); err != nil {
		t.Fatal(err)
	}

	now := time.Date(2026, 11, 24, 9, 0, 0, 0, time.UTC)
	h, err := newHarness(harnessConfig{
		SeedPath:      seedPath,
		WritablePaths: []string{"kernel/saxpy.cu"},
		OutDir:        outDir,
		FeedbackDir:   fbDir,
		Now: func() time.Time {
			cur := now
			now = now.Add(time.Second)
			return cur
		},
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// 1. session_start
	started, isErr, raw := callToolJSON[sessionStartOutput](t, cs, "session_start", map[string]any{
		"goal": "optimize saxpy kernel",
		"tier": "kernel",
	})
	if isErr {
		t.Fatalf("session_start failed: %s", raw)
	}
	if started.SessionID == "" || started.GenerationID == "" {
		t.Fatalf("session_start missing IDs: %+v", started)
	}

	// 2. hypothesis_add
	hyp, isErr, raw := callToolJSON[hypothesisAddOutput](t, cs, "hypothesis_add", map[string]any{
		"claim":      "unrolling by 2 reduces loop overhead",
		"prediction": "fewer branch instructions and same output",
		"falsifier":  "correctness check fails or instruction count increases",
	})
	if isErr {
		t.Fatalf("hypothesis_add failed: %s", raw)
	}
	if hyp.ID != "H1" || hyp.Status != "open" {
		t.Fatalf("hypothesis_add = %+v, want ID=H1 status=open", hyp)
	}

	// 3. hypothesis_update (append-only: two updates must preserve full history)
	upd1, isErr, raw := callToolJSON[hypothesisUpdateOutput](t, cs, "hypothesis_update", map[string]any{
		"id":       "H1",
		"status":   "open",
		"evidence": "baseline checked",
		"note":     "preparing edit",
	})
	if isErr || upd1.UpdateCount != 2 {
		t.Fatalf("hypothesis_update 1 = %+v (err=%v): %s", upd1, isErr, raw)
	}

	// 4. attempt_begin
	attBegin, isErr, raw := callToolJSON[attemptBeginOutput](t, cs, "attempt_begin", map[string]any{
		"hypothesis_id": "H1",
		"intent":        "scale x[i] by 2.0f in saxpy",
	})
	if isErr || attBegin.AttemptID != "A001" || attBegin.Index != 1 {
		t.Fatalf("attempt_begin = %+v (err=%v): %s", attBegin, isErr, raw)
	}

	// 5. vfs_edit (auto-attaches to open attempt)
	_, isErr, raw = callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "kernel/saxpy.cu",
		"expected_rev": 0,
		"edits": []map[string]any{{
			"op":           "replace_lines",
			"start_line":   4,
			"end_line":     4,
			"expected_old": "        y[i] = x[i] + 1.0f;",
			"new_text":     "        y[i] = x[i] * 2.0f;",
		}},
	})
	if isErr {
		t.Fatalf("vfs_edit failed: %s", raw)
	}

	// 6. check_correctness (auto-attaches to open attempt)
	chk, isErr, raw := callToolJSON[checkCorrectnessOutput](t, cs, "check_correctness", map[string]any{
		"label": "attempt-1",
	})
	if isErr || !chk.OverallPass {
		t.Fatalf("check_correctness = %+v (err=%v): %s", chk, isErr, raw)
	}

	// 7. send_feedback (local-only, auto-attaches to active session feedback.jsonl)
	fbOut, isErr, raw := callToolJSON[sendFeedbackOutput](t, cs, "send_feedback", map[string]any{
		"category":   "ergonomics",
		"severity":   "low",
		"tool_name":  "vfs_edit",
		"receipt_id": chk.TxtarSHA256,
		"summary":    "edit workflow worked cleanly",
	})
	if isErr || fbOut.Count != 1 {
		t.Fatalf("send_feedback = %+v (err=%v): %s", fbOut, isErr, raw)
	}

	// 8. attempt_end with content-addressed profile refs
	sha := strings.Repeat("a", 64)
	profRef := "profiles/" + sha[:2] + "/" + sha + ".pb.gz"
	capRef := "captures/" + sha[:16] + "/"
	attEnd, isErr, raw := callToolJSON[attemptEndOutput](t, cs, "attempt_end", map[string]any{
		"status":          "passed",
		"notes":           "static check passed",
		"profile_summary": "no stalls observed",
		"profiles":        []string{profRef, capRef},
	})
	if isErr || attEnd.EditCount != 1 || attEnd.CheckCount != 1 {
		t.Fatalf("attempt_end = %+v (err=%v): %s", attEnd, isErr, raw)
	}

	// Attempting to end again must fail (immutable once ended).
	_, isErr, _ = callToolJSON[map[string]any](t, cs, "attempt_end", map[string]any{
		"status": "completed",
	})
	if !isErr {
		t.Fatal("expected second attempt_end to fail because ended attempt is immutable")
	}

	// 9. Second hypothesis_update -> supported
	upd2, isErr, raw := callToolJSON[hypothesisUpdateOutput](t, cs, "hypothesis_update", map[string]any{
		"id":       "H1",
		"status":   "supported",
		"evidence": "A001 passed static check",
		"note":     "verified",
	})
	if isErr || upd2.UpdateCount != 3 || len(upd2.History) != 3 {
		t.Fatalf("hypothesis_update 2 = %+v (err=%v): %s", upd2, isErr, raw)
	}

	// 10. session_conclude
	conc, isErr, raw := callToolJSON[sessionConcludeOutput](t, cs, "session_conclude", map[string]any{
		"summary": "H1 supported by A001",
	})
	if isErr || conc.Status != "concluded" {
		t.Fatalf("session_conclude = %+v (err=%v): %s", conc, isErr, raw)
	}

	// 11. session_list & session_read (observe tier)
	listed, isErr, raw := callToolJSON[sessionListOutput](t, cs, "session_list", map[string]any{})
	if isErr || len(listed.Sessions) != 1 || listed.Sessions[0].AttemptsCount != 1 || listed.Sessions[0].HypothesesCount != 1 {
		t.Fatalf("session_list = %+v (err=%v): %s", listed, isErr, raw)
	}
	readOut, isErr, raw := callToolJSON[sessionReadOutput](t, cs, "session_read", map[string]any{
		"session_id": started.SessionID,
		"section":    "all",
	})
	if isErr || readOut.FeedbackCount != 1 || !strings.Contains(readOut.FeedbackJSONL, "edit workflow worked cleanly") {
		t.Fatalf("session_read = %+v (err=%v): %s", readOut, isErr, raw)
	}

	// 12. session_export_txtar
	exp, isErr, raw := callToolJSON[sessionExportTxtarOutput](t, cs, "session_export_txtar", map[string]any{})
	if isErr {
		t.Fatalf("session_export_txtar failed: %s", raw)
	}
	if exp.Path == "" || exp.SHA256 == "" || exp.ReceiptID == "" || exp.GenerationID == "" {
		t.Fatalf("session_export_txtar missing metadata: %+v", exp)
	}
	arc := txtar.Parse([]byte(exp.Txtar))
	names := make([]string, 0, len(arc.Files))
	fileMap := make(map[string]string, len(arc.Files))
	for _, f := range arc.Files {
		names = append(names, f.Name)
		fileMap[f.Name] = string(f.Data)
	}
	wantFiles := []string{
		"session.json",
		"hypotheses.md",
		"attempts/001/intent.md",
		"attempts/001/patch.diff",
		"attempts/001/result.json",
		"attempts/001/profile-summary.txt",
		"attempts/001/profiles.json",
		"attempts/001/log.txt",
		"feedback.jsonl",
		"conclusion.md",
	}
	for _, wf := range wantFiles {
		if !slices.Contains(names, wf) {
			t.Errorf("exported session txtar missing %q; got %v", wf, names)
		}
	}
	if !strings.Contains(fileMap["attempts/001/patch.diff"], "-        y[i] = x[i] + 1.0f;") ||
		!strings.Contains(fileMap["attempts/001/patch.diff"], "+        y[i] = x[i] * 2.0f;") {
		t.Errorf("unexpected patch.diff:\n%s", fileMap["attempts/001/patch.diff"])
	}
	if !strings.Contains(fileMap["attempts/001/profiles.json"], profRef) ||
		!strings.Contains(fileMap["attempts/001/profiles.json"], capRef) {
		t.Errorf("profiles.json missing content-addressed refs:\n%s", fileMap["attempts/001/profiles.json"])
	}
	if !strings.Contains(fileMap["feedback.jsonl"], "edit workflow worked cleanly") {
		t.Errorf("feedback.jsonl missing auto-attached send_feedback record:\n%s", fileMap["feedback.jsonl"])
	}
	if !strings.Contains(fileMap["hypotheses.md"], "preparing edit") || !strings.Contains(fileMap["hypotheses.md"], "A001 passed static check") {
		t.Errorf("hypotheses.md missing append-only history:\n%s", fileMap["hypotheses.md"])
	}
}

func TestSessionValidationAndImmutability(t *testing.T) {
	h, err := newHarness(harnessConfig{})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	// Empty goal rejected.
	if _, isErr, _ := callToolJSON[map[string]any](t, cs, "session_start", map[string]any{"goal": "  "}); !isErr {
		t.Fatal("expected empty goal to fail")
	}
	// Start valid session.
	if _, isErr, raw := callToolJSON[sessionStartOutput](t, cs, "session_start", map[string]any{"goal": "test validation"}); isErr {
		t.Fatalf("session_start: %s", raw)
	}
	// Open explore attempt.
	if _, isErr, raw := callToolJSON[attemptBeginOutput](t, cs, "attempt_begin", map[string]any{
		"hypothesis_id": "explore",
		"intent":        "explore baseline",
	}); isErr {
		t.Fatalf("attempt_begin: %s", raw)
	}
	// Concluding while attempt is open must fail.
	if _, isErr, _ := callToolJSON[map[string]any](t, cs, "session_conclude", map[string]any{"summary": "done"}); !isErr {
		t.Fatal("expected session_conclude with open attempt to fail")
	}
	// Non-content-addressed profile ref must be rejected.
	if _, isErr, _ := callToolJSON[map[string]any](t, cs, "attempt_end", map[string]any{
		"status":   "completed",
		"profiles": []string{"/tmp/raw-profile.pb.gz"},
	}); !isErr {
		t.Fatal("expected non-content-addressed profile ref to fail")
	}
	// Close attempt cleanly.
	if _, isErr, raw := callToolJSON[attemptEndOutput](t, cs, "attempt_end", map[string]any{"status": "completed"}); isErr {
		t.Fatalf("attempt_end: %s", raw)
	}
}

func TestSessionReplayAndRegressionDetection(t *testing.T) {
	dir := t.TempDir()
	seedPath := filepath.Join(dir, "seed.txtar")
	outDir := filepath.Join(dir, "out")
	seed := `-- kernel/add.cu --
__global__ void add_one(const float* x, float* y, int n) {
    int i = threadIdx.x;
    if (i < n) {
        y[i] = x[i] + 1.0f;
    }
}
`
	if err := os.WriteFile(seedPath, []byte(seed), 0o600); err != nil {
		t.Fatal(err)
	}

	h, err := newHarness(harnessConfig{
		SeedPath:      seedPath,
		WritablePaths: []string{"kernel/add.cu"},
		OutDir:        outDir,
	})
	if err != nil {
		t.Fatalf("newHarness: %v", err)
	}
	cs, cleanup := connectInMemory(t, h)
	defer cleanup()

	if _, isErr, raw := callToolJSON[sessionStartOutput](t, cs, "session_start", map[string]any{"goal": "replay test"}); isErr {
		t.Fatalf("session_start: %s", raw)
	}
	if _, isErr, raw := callToolJSON[attemptBeginOutput](t, cs, "attempt_begin", map[string]any{
		"hypothesis_id": "explore",
		"intent":        "change constant to 2.0f",
	}); isErr {
		t.Fatalf("attempt_begin: %s", raw)
	}
	if _, isErr, raw := callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "kernel/add.cu",
		"expected_rev": 0,
		"edits": []map[string]any{{
			"op":           "replace_lines",
			"start_line":   4,
			"end_line":     4,
			"expected_old": "        y[i] = x[i] + 1.0f;",
			"new_text":     "        y[i] = x[i] + 2.0f;",
		}},
	}); isErr {
		t.Fatalf("vfs_edit: %s", raw)
	}
	if _, isErr, raw := callToolJSON[checkCorrectnessOutput](t, cs, "check_correctness", map[string]any{}); isErr {
		t.Fatalf("check_correctness: %s", raw)
	}
	if _, isErr, raw := callToolJSON[attemptEndOutput](t, cs, "attempt_end", map[string]any{"status": "passed"}); isErr {
		t.Fatalf("attempt_end: %s", raw)
	}
	exp, isErr, raw := callToolJSON[sessionExportTxtarOutput](t, cs, "session_export_txtar", map[string]any{})
	if isErr {
		t.Fatalf("session_export_txtar: %s", raw)
	}

	// Clean replay: zero regressions.
	var stdout, stderr bytes.Buffer
	if err := runSessionReplay([]string{exp.Path}, &stdout, &stderr); err != nil {
		t.Fatalf("runSessionReplay clean failed: %v\nstdout=%s\nstderr=%s", err, stdout.String(), stderr.String())
	}
	var rep replayReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("decode replayReport: %v\n%s", err, stdout.String())
	}
	if rep.TotalAttempts != 1 || rep.Replayed != 1 || rep.Passed != 1 || rep.Regressions != 0 {
		t.Fatalf("unexpected clean replayReport: %+v", rep)
	}

	// Tamper with patch.diff to introduce a syntax error while result.json still says overall_pass=true -> regression detected.
	arc := txtar.Parse([]byte(exp.Txtar))
	for i := range arc.Files {
		if arc.Files[i].Name == "attempts/001/patch.diff" {
			arc.Files[i].Data = []byte("--- a/kernel/add.cu\n+++ b/kernel/add.cu\n@@ -1,6 +1,6 @@\n __global__ void add_one(const float* x, float* y, int n) {\n     int i = threadIdx.x;\n     if (i < n) {\n-        y[i] = x[i] + 1.0f;\n+        y[i] = x[i] + 2.0f; {{{ \n     }\n }\n")
		}
	}
	brokenPath := filepath.Join(dir, "broken-session.txtar")
	if err := os.WriteFile(brokenPath, txtar.Format(arc), 0o600); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	err = runSessionReplay([]string{brokenPath}, &stdout, &stderr)
	if err == nil {
		t.Fatalf("expected runSessionReplay to report regression error; stdout=%s", stdout.String())
	}
	var brokenRep replayReport
	if uerr := json.Unmarshal(stdout.Bytes(), &brokenRep); uerr != nil {
		t.Fatalf("decode broken replayReport: %v", uerr)
	}
	if brokenRep.Regressions != 1 {
		t.Fatalf("brokenRep.Regressions = %d, want 1 (%+v)", brokenRep.Regressions, brokenRep)
	}
}

func TestNoNetHTTPImport(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") {
			continue
		}
		f, err := parser.ParseFile(fset, entry.Name(), nil, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("parse %s: %v", entry.Name(), err)
		}
		for _, imp := range f.Imports {
			if strings.Trim(imp.Path.Value, `"`) == "net/http" {
				t.Fatalf("%s imports net/http; cudalspmcp must remain 100%% local-only", entry.Name())
			}
		}
	}
}
