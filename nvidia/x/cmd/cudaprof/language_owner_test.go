//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"reflect"
	"sync"
	"syscall"
	"testing"
	"time"

	"rsc.io/script"
)

const languageOutputLimit = 1 << 20

type languageOutput struct {
	mu       sync.Mutex
	b        []byte
	overflow bool
}

func (w *languageOutput) Write(b []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	n := len(b)
	left := languageOutputLimit - len(w.b)
	if len(b) > left {
		b = b[:left]
		w.overflow = true
	}
	w.b = append(w.b, b...)
	return n, nil
}
func (w *languageOutput) result() (string, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return string(w.b), w.overflow
}

// languageCleanup retains the live (or waitable) group leader until the
// final signal and sole reap, under exclusive reaping/quiescent SIGCHLD.
func languageCleanup(ops captureProcessOps) error {
	cleanup, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, ownerErr := waitCaptureProcess(cleanup, 100*time.Millisecond, ops)
	return ownerErr
}

type languageInvocation struct {
	Path      string
	Args, Env []string
	Dir       string
}
type languageStatus struct {
	State string
	Code  int
	Error string
}
type languageExitError int

func (e languageExitError) Error() string { return fmt.Sprintf("language command exit %d", int(e)) }
func (e languageExitError) ExitCode() int { return int(e) }

// TestLanguageSupervisor is a trusted live identity anchor, not a sandbox.
// FD3 is one bounded invocation; FD4 is ready+terminal status, never inherited
// by a worker. The supervisor consumes TERM and stays live after child exit.
func TestLanguageSupervisor(t *testing.T) {
	if os.Getenv("LANGUAGE_SUPERVISOR") != "1" {
		return
	}
	config, status := os.NewFile(3, "invocation"), os.NewFile(4, "status")
	syscall.CloseOnExec(3)
	syscall.CloseOnExec(4)
	data, err := io.ReadAll(io.LimitReader(config, 16385))
	config.Close()
	if err != nil || len(data) > 16384 {
		os.Exit(20)
	}
	var v languageInvocation
	if json.Unmarshal(data, &v) != nil {
		os.Exit(21)
	}
	term := make(chan os.Signal, 1)
	signal.Notify(term, syscall.SIGTERM)
	go func() {
		for range term {
		}
	}()
	enc := json.NewEncoder(status)
	if enc.Encode(languageStatus{State: "ready"}) != nil {
		os.Exit(22)
	}
	cmd := exec.Command(v.Path, v.Args...)
	cmd.Env = append(v.Env, fmt.Sprintf("CUDAPROF_TEST_PGID=%d", syscall.Getpgrp()))
	cmd.Dir = v.Dir
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	err = cmd.Run()
	result := languageStatus{State: "terminal"}
	if err != nil {
		var e *exec.ExitError
		if errors.As(err, &e) {
			result.Code = e.ExitCode()
		} else {
			result.Error = err.Error()
		}
	}
	if enc.Encode(result) != nil {
		os.Exit(23)
	}
	for {
		time.Sleep(time.Hour)
	}
}

func languageRun(ctx context.Context, path string, args []string, dir string, env []string) (string, string, error) {
	if err := ctx.Err(); err != nil {
		return "", "", err
	}
	data, err := json.Marshal(languageInvocation{path, args, env, dir})
	if err != nil {
		return "", "", err
	}
	if len(data) > 16384 {
		return "", "", errors.New("language invocation byte limit")
	}
	cr, err := os.CreateTemp("", "language-invocation-")
	if err != nil {
		return "", "", err
	}
	defer func() { cr.Close(); os.Remove(cr.Name()) }()
	if _, err := cr.Write(data); err != nil {
		return "", "", err
	}
	if _, err := cr.Seek(0, 0); err != nil {
		return "", "", err
	}
	sr, sw, err := os.Pipe()
	if err != nil {
		return "", "", err
	}
	defer sr.Close()
	defer sw.Close()
	exe, err := os.Executable()
	if err != nil {
		return "", "", err
	}
	cmd := exec.Command(exe, "-test.run=^TestLanguageSupervisor$")
	cmd.Env = []string{"LANGUAGE_SUPERVISOR=1", "GORACE=atexit_sleep_ms=0"}
	cmd.ExtraFiles = []*os.File{cr, sw}
	cmd.WaitDelay = time.Second
	var out, stderr languageOutput
	cmd.Stdout = &out
	cmd.Stderr = &stderr
	if err := configureCaptureProcess(cmd, "new"); err != nil {
		return "", "", err
	}
	if err := cmd.Start(); err != nil {
		return "", "", err
	}
	cr.Close()
	sw.Close()
	frames := make(chan languageStatus, 2)
	go func() {
		defer close(frames)
		d := json.NewDecoder(io.LimitReader(sr, 4097))
		for i := 0; i < 2; i++ {
			var v languageStatus
			if d.Decode(&v) != nil {
				return
			}
			frames <- v
		}
	}()
	var result languageStatus
	var runErr error
	for stage := 0; stage < 2; stage++ {
		select {
		case v, ok := <-frames:
			if !ok || stage == 0 && v.State != "ready" || stage == 1 && v.State != "terminal" {
				runErr = errors.New("invalid language supervisor status")
			} else {
				result = v
			}
		case <-ctx.Done():
			runErr = ctx.Err()
		}
		if runErr != nil {
			break
		}
	}
	ownerErr := languageCleanup(captureProcessOps{group: true, settle: captureSettle, ready: func() (bool, error) { return captureChildReady(cmd.Process.Pid) }, policy: captureReapingPolicy, signal: func(s syscall.Signal) error { return signalCaptureChild(cmd, s) }, reap: cmd.Wait})
	if ownerErr != nil {
		runErr = errors.Join(runErr, ownerErr)
	}
	if result.State != "terminal" && runErr == nil {
		runErr = errors.New("missing language terminal")
	}
	if result.Error != "" {
		runErr = errors.Join(runErr, errors.New(result.Error))
	}
	if result.Code != 0 {
		runErr = errors.Join(runErr, languageExitError(result.Code))
	}
	a, overA := out.result()
	b, overB := stderr.result()
	if overA || overB {
		runErr = errors.Join(runErr, errors.New("language command output limit"))
	}
	return a, b, runErr
}

// Exact argv admission prevents this fixture's exec command becoming a general
// subprocess runner. Changes to fixtures require updating and reviewing this list.
func languageAllowed(args []string) bool {
	for _, a := range [][]string{
		{"cudaprof", "capture", "--stacks", "--no-inject", "--process-group=inherited", "-o", "capture.pprof", "--", "python3", "workload.py"},
		{"cudaprof", "-extract", "extracted", "capture.pprof"},
		{"python3", "verify.py", "extracted"},
		{"cudaprof", "capture", "--no-inject", "--process-group=inherited", "-o", "disabled.pprof", "--", "python3", "disabled.py"},
		{"cudaprof", "trace", "query", "-list"},
		{"cudaprof", "capture", "--stacks=bad", "--no-inject", "--process-group=inherited", "--", "python3", "workload.py"},
	} {
		if reflect.DeepEqual(a, args) {
			return true
		}
	}
	return false
}
func languageExec(bin, python string) script.Cmd {
	return script.Command(script.CmdUsage{Summary: "run a contained offline fixture command", Args: "program [args...]", Async: true}, func(s *script.State, args ...string) (script.WaitFunc, error) {
		if !languageAllowed(args) {
			return nil, fmt.Errorf("unreviewed language fixture command: %q", args)
		}
		path := bin
		if args[0] == "python3" {
			path = python
		}
		if !filepath.IsAbs(path) {
			return nil, errors.New("language executable must be absolute")
		}
		return func(s *script.State) (string, string, error) {
			return languageRun(s.Context(), path, args[1:], s.Getwd(), s.Environ())
		}, nil
	})
}
