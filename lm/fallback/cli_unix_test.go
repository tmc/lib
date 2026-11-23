// SPDX-License-Identifier: Apache-2.0

//go:build unix

package fallback

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func waitForPIDFile(t *testing.T, path string, timeout time.Duration) int {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		data, err := os.ReadFile(path)
		if err == nil {
			s := strings.TrimSpace(string(data))
			if pid, err := strconv.Atoi(s); err == nil && pid > 0 {
				return pid
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for pid file %s", path)
	return 0
}

func assertProcessGone(t *testing.T, pid int, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		err := syscall.Kill(pid, 0)
		if errors.Is(err, syscall.ESRCH) {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("grandchild process %d is still alive after cancellation", pid)
}

func TestCLIBackendContextCancellationNoProcessLeak(t *testing.T) {
	t.Run("buffered cancel kills process group", func(t *testing.T) {
		dir := t.TempDir()
		pidFile := filepath.Join(dir, "grandchild.pid")
		script := filepath.Join(dir, "hang-buffered.sh")
		src := `#!/bin/sh
sleep 30 &
echo $! > "` + pidFile + `"
wait
`
		if err := os.WriteFile(script, []byte(src), 0o755); err != nil {
			t.Fatalf("write script: %v", err)
		}

		cli, err := NewCLIBackend(script, testEdgeModel, nil)
		if err != nil {
			t.Fatalf("NewCLIBackend: %v", err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		errCh := make(chan error, 1)
		go func() {
			_, _, _, err := cli.ServeChat(ctx, []byte(sampleChatReq("gpt-4o", false)), false)
			errCh <- err
		}()

		grandchildPID := waitForPIDFile(t, pidFile, 3*time.Second)
		start := time.Now()
		cancel()

		select {
		case err := <-errCh:
			if err == nil {
				t.Fatal("expected cancellation error, got nil")
			}
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("error = %v, want context.Canceled", err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("ServeChat did not return promptly after context cancel")
		}
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			t.Fatalf("cancellation took %s, want < 2s", elapsed)
		}
		assertProcessGone(t, grandchildPID, 2*time.Second)
	})

	t.Run("streaming close kills process group", func(t *testing.T) {
		dir := t.TempDir()
		pidFile := filepath.Join(dir, "grandchild-stream.pid")
		script := filepath.Join(dir, "hang-stream.sh")
		src := `#!/bin/sh
sleep 30 &
echo $! > "` + pidFile + `"
echo "first-chunk"
wait
`
		if err := os.WriteFile(script, []byte(src), 0o755); err != nil {
			t.Fatalf("write script: %v", err)
		}

		cli, err := NewCLIBackend(script, testEdgeModel, nil)
		if err != nil {
			t.Fatalf("NewCLIBackend: %v", err)
		}

		status, _, body, err := cli.ServeChat(context.Background(), []byte(sampleChatReq("gpt-4o", true)), true)
		if err != nil {
			t.Fatalf("ServeChat stream: %v", err)
		}
		if status != 200 {
			t.Fatalf("status = %d, want 200", status)
		}

		buf := make([]byte, 256)
		n, err := body.Read(buf)
		if err != nil && !errors.Is(err, io.EOF) {
			t.Fatalf("Read first SSE chunk: %v", err)
		}
		if !strings.Contains(string(buf[:n]), "first-chunk") {
			t.Fatalf("first chunk = %q, want first-chunk", string(buf[:n]))
		}

		grandchildPID := waitForPIDFile(t, pidFile, 3*time.Second)
		start := time.Now()
		if err := body.Close(); err != nil {
			t.Fatalf("body.Close: %v", err)
		}
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			t.Fatalf("body.Close took %s, want < 2s", elapsed)
		}
		assertProcessGone(t, grandchildPID, 2*time.Second)
	})
}
