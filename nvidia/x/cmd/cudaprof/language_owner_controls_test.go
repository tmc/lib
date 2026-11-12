//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func TestLanguageOwnerOrdering(t *testing.T) {
	reaped := false
	var signals []syscall.Signal
	err := languageCleanup(captureProcessOps{group: true, ready: func() (bool, error) {
		if reaped {
			t.Fatal("observe after reap")
		}
		return true, nil
	}, policy: func() error { return nil }, signal: func(s syscall.Signal) error {
		if reaped {
			t.Fatal("signal after reap")
		}
		signals = append(signals, s)
		return nil
	}, reap: func() error {
		if reaped {
			t.Fatal("double reap")
		}
		reaped = true
		return nil
	}})
	if err != nil || !reaped || len(signals) != 2 || signals[0] != syscall.SIGTERM || signals[1] != syscall.SIGKILL {
		t.Fatalf("order: err%v reaped%t signals%v", err, reaped, signals)
	}
}
func TestLanguageOwnerPolicies(t *testing.T) {
	reaped, signalled := false, false
	err := languageCleanup(captureProcessOps{group: true, ready: func() (bool, error) { return true, nil }, policy: func() error { return errors.New("unsupported policy") }, signal: func(syscall.Signal) error { signalled = true; return nil }, reap: func() error { reaped = true; return nil }})
	if err == nil || reaped || signalled {
		t.Fatalf("policy refusal err=%v reap=%t signal=%t", err, reaped, signalled)
	}
}
func TestLanguageOwnerOutputBound(t *testing.T) {
	var b languageOutput
	b.Write([]byte(strings.Repeat("x", languageOutputLimit+5)))
	s, over := b.result()
	if len(s) != languageOutputLimit || !over {
		t.Fatalf("bound len=%d overflow=%t", len(s), over)
	}
}
func TestLanguageFixtureAdmission(t *testing.T) {
	b, err := os.ReadFile("testdata/script/language_stacks.txt")
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(string(b), "\n") {
		args := strings.Fields(strings.TrimPrefix(line, "! "))
		if len(args) > 0 && args[0] == "exec" && !languageAllowed(args[1:]) {
			t.Fatalf("fixture exec not admitted: %s", line)
		}
	}
	for _, bad := range [][]string{{"python3", "-c", "pass"}, {"cudaprof", "capture", "--no-inject", "--", "python3", "workload.py"}, {"sh", "-c", "true"}} {
		if languageAllowed(bad) {
			t.Fatalf("unsafe argv accepted: %q", bad)
		}
	}
	for _, bad := range []string{"os.fork(", "os.setsid(", "os.setpgid(", "subprocess.", "os.exec", "socket.", "ctypes."} {
		if strings.Contains(string(b), bad) {
			t.Fatalf("fixture added escaping/foreign operation: %s", bad)
		}
	}
	if strings.Count(string(b), "assert os.getpgrp()") != 3 {
		t.Fatal("fixture group assertions missing")
	}
}

// The helper only runs this test binary, never fixture CLI/Python/native code.
func TestLanguageOwnerHelper(t *testing.T) {
	mode := os.Getenv("LANGUAGE_OWNER_HELPER")
	if mode == "" {
		return
	}
	switch mode {
	case "success":
		fmt.Print("owned success")
		os.Exit(0)
	case "nonzero":
		os.Exit(7)
	case "deadline", "holder":
		if mode == "holder" {
			fmt.Print("owned pipe holder\n")
			// Tell the pipe helper the line is written.
			os.NewFile(3, "ready").Close()
		}
		for {
			time.Sleep(time.Second)
		}
	case "pipe":
		cmd := exec.Command(os.Args[0], "-test.run=^TestLanguageOwnerHelper$")
		cmd.Env = []string{"LANGUAGE_OWNER_HELPER=holder", "GORACE=atexit_sleep_ms=0"}
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
		ready, w, err := os.Pipe()
		if err != nil {
			os.Exit(8)
		}
		cmd.ExtraFiles = []*os.File{w}
		if err := cmd.Start(); err != nil {
			os.Exit(8)
		}
		w.Close()
		// Exit once the holder has written its line, however long its
		// start takes on a loaded host, leaving it holding the pipe.
		io.ReadAll(ready)
		os.Exit(0)
	}
	os.Exit(9)
}
func TestLanguageOwnerOwnedHelpers(t *testing.T) {
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" || runtime.GOARCH != "amd64" && runtime.GOARCH != "arm64" {
		t.Skip("unsupported ownership platform")
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"success", "nonzero", "deadline", "pipe"} {
		t.Run(mode, func(t *testing.T) {
			// Only the deadline mode needs a short deadline. The others
			// start up to three copies of this binary, which on a loaded
			// host can take longer than a second; their regressions show
			// as an error, not as time.
			ctx := testdeadline.Context(t)
			if mode == "deadline" {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, time.Second)
				defer cancel()
			}
			start := time.Now()
			out, _, err := languageRun(ctx, exe, []string{"-test.run=^TestLanguageOwnerHelper$"}, "", []string{"LANGUAGE_OWNER_HELPER=" + mode, "GORACE=atexit_sleep_ms=0"})
			if mode == "deadline" && time.Since(start) > 3*time.Second {
				t.Fatal("unbounded helper cleanup")
			}
			switch mode {
			case "success":
				if err != nil || !strings.Contains(out, "owned success") {
					t.Fatalf("success: %q %v", out, err)
				}
			case "nonzero":
				var e languageExitError
				if !errors.As(err, &e) || e.ExitCode() != 7 {
					t.Fatalf("exit: %v", err)
				}
			case "deadline":
				if !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("deadline: %v", err)
				}
			case "pipe":
				if err != nil || !strings.Contains(out, "owned pipe holder") {
					t.Fatalf("pipe closure: %q %v", out, testdeadline.Err(ctx, err))
				}
			}
		})
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, err = languageRun(ctx, exe, nil, "", nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
