//go:build unix

package diag

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestQuarantineKillsGrandchild runs the child under a shell, so the
// process the parent starts is not the one that hangs. Killing only the
// direct child would leave it running.
func TestQuarantineKillsGrandchild(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	pidfile := filepath.Join(t.TempDir(), "pid")
	spec := quarantineFixture(t)
	spec.Deadline = 200 * time.Millisecond
	v, err := Quarantine(context.Background(), spec, QuarantineConfig{
		Command: []string{"/bin/sh", "-c", `"$0" & wait`, exe},
		Env:     []string{quarantineFakeEnv + "=grandchild-hang", "QUARANTINE_TEST_PIDFILE=" + pidfile},
		Dir:     t.TempDir(),
		Startup: 500 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	if v.Verdict != QuarantineDeadline || !v.Killed {
		t.Errorf("verdict = %q killed=%v, want deadline, killed", v.Verdict, v.Killed)
	}
	b, err := os.ReadFile(pidfile)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 1 {
		t.Fatalf("pid file holds %q", b)
	}
	deadline := time.Now().Add(5 * time.Second)
	for syscall.Kill(pid, 0) == nil {
		if time.Now().After(deadline) {
			syscall.Kill(pid, syscall.SIGKILL)
			t.Fatalf("grandchild %d survived the parent's kill", pid)
		}
		time.Sleep(50 * time.Millisecond)
	}
}
