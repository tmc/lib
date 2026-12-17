package diagdemocmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func TestCMD_Usage(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run([]string{"--help"}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("expected no error for --help, got: %v", err)
	}
	if !strings.Contains(stdout.String(), "gpudiagdemo:") {
		t.Fatalf("expected usage message, got:\n%s", stdout.String())
	}
}

func TestCMD_NoArgs(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run([]string{}, &stdout, &stderr)
	if err == nil {
		t.Fatal("expected error with no arguments")
	}
}

// The demo compares its injected delay with the slowest baseline request.
// Use a virtual clock so a descheduled baseline cannot hide the delay.
func runDemo(t *testing.T, args ...string) string {
	t.Helper()
	var stdout, stderr bytes.Buffer
	synctest.Test(t, func(t *testing.T) {
		if err := cmdRun(t.Context(), args, &stdout, &stderr); err != nil {
			t.Fatalf("run: %v\nstderr: %s", err, stderr.String())
		}
	})
	return stdout.String()
}

func TestCMD_RunAndVerify(t *testing.T) {
	outDir := filepath.Join(t.TempDir(), "artifacts")
	outStr := runDemo(t,
		"-n", "6",
		"-c", "2",
		"-host-delay", "5ms",
		"-device-delay", "100us",
		"-out-dir", outDir,
	)
	if !strings.Contains(outStr, "=== Demonstration Summary ===") {
		t.Fatalf("expected summary header, got:\n%s", outStr)
	}
	if !strings.Contains(outStr, "Host Delay Diagnosis: host_submission_delay") {
		t.Fatalf("expected host_submission_delay in output, got:\n%s", outStr)
	}

	var stdout, stderr bytes.Buffer
	verifyArgs := []string{"verify", "-dir", outDir}
	if err := run(verifyArgs, &stdout, &stderr); err != nil {
		t.Fatalf("cmd verify failed: %v\nstderr: %s", err, stderr.String())
	}

	if !strings.Contains(stdout.String(), "verified successfully") {
		t.Fatalf("expected verification success, got: %s", stdout.String())
	}
}

func TestCMD_JSONOutput(t *testing.T) {
	out := runDemo(t,
		"-n", "4",
		"-c", "2",
		"-host-delay", "5ms",
		"-device-delay", "100us",
		"-json",
	)

	var res diag.DemonstrationResult
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatalf("failed to parse json output: %v\noutput: %s", err, out)
	}

	if res.HostDelayDiagnosis.Mechanism != "host_submission_delay" {
		t.Fatalf("expected mechanism host_submission_delay, got %q", res.HostDelayDiagnosis.Mechanism)
	}
	delay := res.HostDelayDiagnosis.TimeAccounting.PreEntryDuration
	if delay == nil {
		t.Fatal("missing pre-entry duration")
	}
	if *delay != 5*time.Millisecond {
		t.Fatalf("pre-entry duration = %v, want 5ms", *delay)
	}
}

func TestCMD_VerifyMissingDir(t *testing.T) {
	var stdout, stderr bytes.Buffer
	nonExistentDir := filepath.Join(os.TempDir(), "non-existent-dir-gpudiagdemo")
	err := run([]string{"verify", "-dir", nonExistentDir}, &stdout, &stderr)
	if err == nil {
		t.Fatal("expected error when verifying non-existent directory")
	}
}

func TestNativeInvalidBounds(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if err := run([]string{"run", "-native", "-elements", "0"}, &stdout, &stderr); err == nil {
		t.Fatal("native invalid bounds accepted")
	}
	if stdout.Len() != 0 {
		t.Fatal("invalid trial produced qualification receipt")
	}
}
