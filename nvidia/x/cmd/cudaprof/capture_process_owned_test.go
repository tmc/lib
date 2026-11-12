//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// This helper only exercises OS process lifecycle. It imports no CUDA driver
// and never invokes capture, injection, profiling or a native agent.
func TestCaptureOwnedHelper(t *testing.T) {
	switch os.Getenv("CUDAPROF_OWNED_HELPER") {
	case "":
		return
	case "exit7":
		os.Exit(7)
	case "group":
		term := make(chan os.Signal, 1)
		signal.Notify(term, syscall.SIGTERM)
		child := exec.Command(os.Args[0], "-test.run=^TestCaptureOwnedHelper$")
		child.Env = []string{"CUDAPROF_OWNED_HELPER=ignore", "PATH=/usr/bin:/bin", "GORACE=atexit_sleep_ms=0"}
		child.Stdout, child.Stderr = os.Stdout, os.Stderr
		if err := child.Start(); err != nil {
			os.Exit(5)
		}
		fmt.Println("LEADER")
		<-term
		os.Exit(0)
	case "ignore":
		signal.Ignore(syscall.SIGTERM)
		fmt.Println("READY")
		for {
			time.Sleep(time.Hour)
		}
	case "stop":
		signal.Ignore(syscall.SIGTERM)
		fmt.Println("READY")
		_ = syscall.Kill(os.Getpid(), syscall.SIGSTOP)
		for {
			time.Sleep(time.Hour)
		}
	case "policy-ignore", "policy-nowait":
		if err := setCaptureTestPolicy(os.Getenv("CUDAPROF_OWNED_HELPER") == "policy-ignore"); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		if err := configureCaptureProcess(exec.Command("must-not-spawn"), "new"); err == nil {
			fmt.Fprintln(os.Stderr, "unsafe SIGCHLD policy accepted")
			os.Exit(3)
		}
		os.Exit(0)
	}
	os.Exit(4)
}

func TestCaptureOwnedProcess(t *testing.T) {
	for _, mode := range []string{"exit7", "ignore", "stop", "group", "policy-ignore", "policy-nowait"} {
		t.Run(mode, func(t *testing.T) {
			// Every wait below ends with the test deadline. How long a
			// fresh copy of the test binary takes to start, stop or
			// release a pipe depends on what else the host is running.
			bound := testdeadline.Context(t)
			deadline, _ := bound.Deadline()
			cmd := exec.Command(os.Args[0], "-test.run=^TestCaptureOwnedHelper$")
			cmd.Env = []string{"CUDAPROF_OWNED_HELPER=" + mode, "PATH=/usr/bin:/bin", "GORACE=atexit_sleep_ms=0"}
			if err := configureCaptureProcess(cmd, "new"); err != nil {
				t.Fatal(err)
			}
			r, w, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			defer w.Close()
			cmd.Stdout = w
			cmd.Stderr = w
			cmd.WaitDelay = 100 * time.Millisecond
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			_ = w.Close()
			reaped := false
			defer func() {
				if !reaped {
					if _, err := captureChildReady(cmd.Process.Pid); err != nil {
						t.Errorf("owned helper cleanup unavailable: %v", err)
						return
					}
					_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
					_ = cmd.Wait()
				}
			}()
			if mode == "ignore" || mode == "stop" || mode == "group" {
				_ = r.SetReadDeadline(deadline)
				reader := bufio.NewReader(r)
				lines := 1
				if mode == "group" {
					lines = 2
				}
				seen := map[string]bool{}
				for range lines {
					line, err := reader.ReadString('\n')
					if err != nil || (line != "READY\n" && line != "LEADER\n") {
						t.Fatalf("helper readiness %q %v", line, err)
					}
					seen[line] = true
				}
				if !seen["READY\n"] || (mode == "group" && !seen["LEADER\n"]) {
					t.Fatal("missing helper readiness")
				}
			}
			if mode == "stop" {
				// Wait for an observed owned-child stop (not just a sent signal).
				for {
					stopped, err := captureTestStopped(cmd.Process.Pid)
					if err != nil {
						t.Fatal(err)
					}
					if stopped {
						break
					}
					if bound.Err() != nil {
						t.Fatalf("owned child stop not observed: %v", context.Cause(bound))
					}
					time.Sleep(time.Millisecond)
				}
				// The leader has not been reaped. STOP/CONT must never count as exit.
				ready, err := captureChildReady(cmd.Process.Pid)
				if err != nil || ready {
					t.Fatalf("stopped became ready: %v %v", ready, err)
				}
				if err := syscall.Kill(cmd.Process.Pid, syscall.SIGCONT); err != nil {
					t.Fatal(err)
				}
			}
			ctx, cancel := context.WithCancel(bound)
			defer cancel()
			if mode == "ignore" || mode == "stop" || mode == "group" {
				cancel()
			}
			ops := captureCommandOps(cmd)
			if mode == "group" {
				// The leader exits on SIGTERM and the test requires its
				// own status, so the SIGKILL that ends its child waits
				// for the leader to be waitable. The grace alone does not
				// order them: on a loaded host the leader may not run
				// within it.
				kill := ops.signal
				ops.signal = func(sig syscall.Signal) error {
					for sig == syscall.SIGKILL && bound.Err() == nil {
						if ready, err := ops.ready(); err != nil || ready {
							break
						}
						time.Sleep(time.Millisecond)
					}
					return kill(sig)
				}
			}
			cancelled, waitErr, ownershipErr := waitCaptureProcess(ctx, 50*time.Millisecond, ops)
			reaped = cmd.ProcessState != nil
			if ownershipErr != nil {
				t.Fatal(ownershipErr)
			}
			if mode == "exit7" {
				var ee *exec.ExitError
				if cancelled || !errors.As(waitErr, &ee) || ee.ExitCode() != 7 {
					t.Fatalf("native exit %v %v", cancelled, waitErr)
				}
			} else if mode == "group" {
				if !cancelled || waitErr != nil || cmd.ProcessState.ExitCode() != 0 {
					t.Fatalf("cooperative leader lost native status: %v %v", cancelled, waitErr)
				}
				_ = r.SetReadDeadline(deadline)
				if _, err := io.ReadAll(r); err != nil {
					t.Fatalf("owned group retained a pipe writer after kill: %v", err)
				}
			} else if mode == "ignore" || mode == "stop" {
				if !cancelled || waitErr == nil {
					t.Fatalf("cancel %v %v", cancelled, waitErr)
				}
			} else if cancelled || waitErr != nil {
				t.Fatalf("policy helper %v %v", cancelled, waitErr)
			}
			if !reaped {
				t.Fatal("owned leader was not reaped")
			}
		})
	}
}

func TestCapturePrecancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	result, err := runCapture(ctx, captureOptions{NoInject: true, command: []string{"must-not-spawn"}})
	if !errors.Is(err, context.Canceled) || result.TargetPID != 0 || result.ScratchDir != "" {
		t.Fatalf("pre-cancel started capture: %+v %v", result, err)
	}
}
