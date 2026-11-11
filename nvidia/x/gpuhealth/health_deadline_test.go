//go:build unix

package gpuhealth

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// runSMI's CommandContext already honors an actually supplied deadline. Both
// controls use generated CPU shell scripts, never NVIDIA tools or device nodes.
func TestCPUExpiredContextNeverStartsSMICommand(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "fake-cpu-tool")
	marker := filepath.Join(dir, "marker")
	if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf cpu > '"+marker+"'\n"), 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	result := runSMI(ctx, script, time.Second)
	if result.ExitCode == 0 {
		t.Fatalf("expired result = %+v", result)
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("expired child marker: %v", err)
	}
}

func TestCPUParentDeadlineBoundsSMIWait(t *testing.T) {
	script := filepath.Join(t.TempDir(), "fake-cpu-tool")
	// exec replaces the shell: this deliberately does not test descendant pipes.
	if err := os.WriteFile(script, []byte("#!/bin/sh\nexec /bin/sleep 2\n"), 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	started := time.Now()
	result := runSMI(ctx, script, 3*time.Second)
	if result.ExitCode == 0 || ctx.Err() != context.DeadlineExceeded {
		t.Fatalf("parent deadline result = %+v; %v", result, ctx.Err())
	}
	if time.Since(started) > time.Second {
		t.Fatal("parent deadline was replaced by fresh timeout")
	}
}
