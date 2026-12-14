package timing

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// These phases execute only /bin/sh and printf. GPU marks the scheduling
// contract being tested; no test child imports or calls a GPU API.
func diagnosticPadding(n int) string {
	s := fmt.Sprintf("i=0; while [ $i -lt %d ]; do printf '%%01024d' 0; i=$((i+1)); done; ", n/1024)
	if n%1024 != 0 {
		s += fmt.Sprintf("printf '%%0%dd' 0; ", n%1024)
	}
	return s
}

// Each child has its own five-second cap. Let the campaign use the test
// deadline because scanning a full buffer under -race can take much longer
// than writing it. The next phase tests the loss latch, not scan speed.
func diagnosticRunner(t *testing.T) *Runner {
	budget := time.Hour
	if end, ok := t.Deadline(); ok {
		budget = time.Until(end)
	}
	return NewRunner(budget)
}

func diagnosticReceiptTruncated(t *testing.T, res CampaignResult) bool {
	t.Helper()
	data, err := json.Marshal(res)
	if err != nil {
		t.Fatal(err)
	}
	var receipt struct {
		OutputTruncated bool `json:"output_truncated"`
	}
	if err := json.Unmarshal(data, &receipt); err != nil {
		t.Fatal(err)
	}
	return receipt.OutputTruncated
}

func TestRunTruncatedDiagnosticsStopsGPU(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs /bin/sh")
	}
	const terminal = "CUDA error: an illegal memory access was encountered"
	tests := []struct {
		name     string
		script   string
		metadata bool
	}{
		{"late terminal diagnostic", diagnosticPadding(maxCapturedOutput) + "printf '\\n" + terminal + "\\n'", false},
		{"incomplete ignored metadata", "printf '%s' '{\"source_code\":\"" + terminal + "'; " + diagnosticPadding(maxCapturedOutput) + "printf '%s' '\",\"status\":\"PASS\"}'", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			log, marker := filepath.Join(dir, "full.log"), filepath.Join(dir, "later-gpu")
			r := diagnosticRunner(t)
			healthCalls := 0
			r.Health = func(context.Context) error { healthCalls++; return nil }
			got := r.Run(context.Background(), Phase{Name: "diagnostic", Argv: []string{"/bin/sh", "-c", tt.script}, Cap: 5 * time.Second, GPU: true, Log: log})
			next := r.Run(context.Background(), Phase{Name: "later-gpu", Argv: []string{"/bin/sh", "-c", `printf ran > "$1"`, "owned-cpu-test", marker}, Cap: 5 * time.Second, GPU: true})
			_, markerErr := os.Stat(marker)
			// Capture both outcomes before asserting, so the old source really
			// proves that the scheduled later CPU marker was allowed to run.
			t.Logf("first=%s exit=%d terminal_bytes=%d truncated=%v next=%s marker_exists=%v health_calls=%d", got.Status, got.ExitCode, len(got.TerminalError), diagnosticReceiptTruncated(t, got), next.Status, markerErr == nil, healthCalls)
			if got.Status != Hold || got.ExitCode != 0 || got.TimedOut || !strings.Contains(got.Reason, "diagnostic output truncated") {
				t.Errorf("first status=%s exit=%d timeout=%v reason_prefix=%q; want bounded-diagnostic HOLD", got.Status, got.ExitCode, got.TimedOut, got.Reason[:min(len(got.Reason), 80)])
			}
			if !diagnosticReceiptTruncated(t, got) || got.TerminalError != "" {
				t.Errorf("truncated=%v terminal_bytes=%d; incomplete output is unknown, not a terminal diagnosis", diagnosticReceiptTruncated(t, got), len(got.TerminalError))
			}
			if next.Status != NotRun || markerErr == nil || r.Lost() == "" || healthCalls != 1 {
				t.Errorf("next=%s marker_exists=%v lost_empty=%v health_calls=%d; want latched NOT_RUN despite healthy probe", next.Status, markerErr == nil, r.Lost() == "", healthCalls)
			}
			full, err := os.ReadFile(log)
			if err != nil || len(full) <= maxCapturedOutput || !strings.Contains(string(full), terminal) {
				t.Errorf("full log size=%d error=%v; complete raw log must be retained", len(full), err)
			}
			if tt.metadata && (!json.Valid(full) || DetectTerminalCUDAError(full) != "") {
				t.Error("complete full log must be valid, ignored source metadata")
			}
			cpu := r.Run(context.Background(), Phase{Name: "archive", Argv: []string{"/bin/sh", "-c", "exit 0"}, Cap: 5 * time.Second})
			if cpu.Status != Pass {
				t.Errorf("CPU archive after latch = %s", cpu.Status)
			}
		})
	}
}

func TestRunDiagnosticOutputBoundaries(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs /bin/sh")
	}
	const head = `{"source_code":"CUDA error: an illegal memory access was encountered`
	const tail = `","status":"PASS"}`
	exactMetadata := "printf '%s' '" + head + "'; " + diagnosticPadding(maxCapturedOutput-len(head)-len(tail)) + "printf '%s' '" + tail + "'"
	tests := []struct {
		name      string
		script    string
		gpu       bool
		status    Status
		exit      int
		truncated bool
		lost      bool
	}{
		{"below bound", diagnosticPadding(maxCapturedOutput - 1), true, Pass, 0, false, false},
		{"exact bound", diagnosticPadding(maxCapturedOutput), true, Pass, 0, false, false},
		{"exact ignored metadata", exactMetadata, true, Pass, 0, false, false},
		{"overflow ordinary GPU output", diagnosticPadding(maxCapturedOutput + 1), true, Hold, 0, true, true},
		{"overflow CPU output does not lose GPU", diagnosticPadding(maxCapturedOutput + 1), false, Hold, 0, true, false},
		{"numerical failure remains local", `printf '%s' '{"error":"maximum absolute error exceeded","status":"FAIL"}'; exit 1`, true, Hold, 1, false, false},
		{"complete ignored source and config", `printf '%s' '{"source_code":"CUDA error: an illegal memory access was encountered","config":{"expected_errors":["cudaErrorIllegalAddress"]},"status":"PASS"}'`, true, Pass, 0, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := diagnosticRunner(t)
			r.Health = func(context.Context) error { return nil }
			got := r.Run(context.Background(), Phase{Name: tt.name, Argv: []string{"/bin/sh", "-c", tt.script}, Cap: 5 * time.Second, GPU: tt.gpu})
			if got.Status != tt.status || got.ExitCode != tt.exit || got.TimedOut || diagnosticReceiptTruncated(t, got) != tt.truncated || got.TerminalError != "" {
				t.Fatalf("status=%s exit=%d timeout=%v truncated=%v terminal_bytes=%d; want %s/%d/%v", got.Status, got.ExitCode, got.TimedOut, diagnosticReceiptTruncated(t, got), len(got.TerminalError), tt.status, tt.exit, tt.truncated)
			}
			if (r.Lost() != "") != tt.lost {
				t.Errorf("lost=%q, want stopped=%v", r.Lost(), tt.lost)
			}
			next := r.Run(context.Background(), Phase{Name: "next", Argv: []string{"/bin/sh", "-c", "exit 0"}, Cap: 5 * time.Second, GPU: true})
			want := Pass
			if tt.lost {
				want = NotRun
			}
			if next.Status != want {
				t.Errorf("next GPU-marked CPU child = %s (%s), want %s", next.Status, next.Reason, want)
			}
		})
	}
}
