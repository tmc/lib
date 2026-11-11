//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"context"
	"os"
	"os/exec"
	"syscall"
	"testing"
	"time"
)

func TestCaptureProcessGroupOption(t *testing.T) {
	for _, mode := range []string{"new", "inherited"} {
		opts, err := parseCaptureArgs([]string{"--no-inject", "--process-group=" + mode, "--", "target"})
		if err != nil || opts.ProcessGroup != mode {
			t.Fatalf("%s: %+v %v", mode, opts, err)
		}
		cmd := &exec.Cmd{Process: &os.Process{Pid: 42}, SysProcAttr: &syscall.SysProcAttr{Setpgid: mode == "new"}}
		want := 42
		if mode == "new" {
			want = -42
		}
		if got := captureSignalTarget(cmd); got != want {
			t.Fatalf("%s signal target %d want %d", mode, got, want)
		}
	}
	opts, err := parseCaptureArgs([]string{"--no-inject", "--", "target"})
	if err != nil || opts.ProcessGroup != "new" {
		t.Fatalf("default policy: %+v %v", opts, err)
	}
	for _, mode := range []string{"", "parent", "auto"} {
		if _, err := parseCaptureArgs([]string{"--process-group=" + mode, "--", "target"}); err == nil {
			t.Fatalf("accepted policy %q", mode)
		}
	}
}

func TestCaptureInheritedCancellation(t *testing.T) {
	for _, alreadyExited := range []bool{false, true} {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		signals := 0
		waits := 0
		cancelled, waitErr, err := waitCaptureProcess(ctx, time.Second, captureProcessOps{
			group: false, ready: func() (bool, error) { return alreadyExited || signals > 0, nil }, policy: func() error { return nil },
			signal: func(sig syscall.Signal) error {
				if sig != syscall.SIGTERM {
					t.Fatal("inherited target already exited before kill")
				}
				signals++
				return nil
			},
			reap: func() error { waits++; return nil },
		})
		wantSignals := 1
		if alreadyExited {
			wantSignals = 0
		}
		if !cancelled || waitErr != nil || err != nil || waits != 1 || signals != wantSignals {
			t.Fatalf("inherited cancel exited=%v: %v %v %v waits%d signals%d", alreadyExited, cancelled, waitErr, err, waits, signals)
		}
	}
}
