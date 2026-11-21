//go:build unix

package servestrategy

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestServepairEvaluatorProcessGroupKill(t *testing.T) {
	base := Baseline()
	baseFlags, err := base.Flags()
	if err != nil {
		t.Fatalf("Baseline.Flags: %v", err)
	}
	td := t.TempDir()
	pidFile := filepath.Join(t.TempDir(), "child.pid")
	cfg := helperServepairConfig(t, td, "hang-with-child", "SERVESTRATEGY_HELPER_PIDFILE="+pidFile)
	ev, err := NewServepairEvaluator(cfg)
	if err != nil {
		t.Fatalf("NewServepairEvaluator: %v", err)
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	type res struct {
		got Evaluation
		err error
	}
	done := make(chan res, 1)
	go func() {
		got, err := ev(ctx, Choice{Strategy: base, Flags: baseFlags}, Trial{Trace: "search-digest", Seed: 9})
		done <- res{got: got, err: err}
	}()

	// Wait until the helper subprocess has started its grandchild and published its PID.
	var childPID int
	waitDeadline := time.Now().Add(10 * time.Second)
	for {
		if b, rerr := os.ReadFile(pidFile); rerr == nil {
			pid, perr := strconv.Atoi(strings.TrimSpace(string(b)))
			if perr == nil && pid > 0 {
				childPID = pid
				break
			}
		}
		select {
		case r := <-done:
			t.Fatalf("evaluator exited before child started: got=%+v err=%v", r.got, r.err)
		default:
		}
		if time.Now().After(waitDeadline) {
			cancel()
			t.Fatal("timed out waiting for helper subprocess to publish child PID")
		}
		time.Sleep(15 * time.Millisecond)
	}

	cancel()
	r := <-done
	assertNoTempLeaks(t, td)
	if !errors.Is(r.err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled (got=%+v)", r.err, r.got)
	}

	// Verify the grandchild sleep process was killed along with the process group.
	killDeadline := time.Now().Add(3 * time.Second)
	for {
		kerr := syscall.Kill(childPID, 0)
		if errors.Is(kerr, syscall.ESRCH) {
			break
		}
		if time.Now().After(killDeadline) {
			_ = syscall.Kill(childPID, syscall.SIGKILL)
			t.Fatalf("grandchild pid %d survived process-group kill (kill err=%v)", childPID, kerr)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
