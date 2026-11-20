package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// A Server is one SGLang server process started by the adapter.
type Server struct {
	URL  string
	cmd  *exec.Cmd
	done chan struct{} // closed when the process has exited
	err  error         // the process's exit status, once done is closed
}

// reservedFlags are the SGLang flags the adapter sets itself.
var reservedFlags = []string{"--model-path", "--host", "--port"}

// launchArgs returns the arguments of python that start an SGLang server
// for model on 127.0.0.1:port, with flags passed through.
func launchArgs(model string, port int, flags []string) ([]string, error) {
	for _, a := range flags {
		for _, r := range reservedFlags {
			if a == r || strings.HasPrefix(a, r+"=") {
				return nil, fmt.Errorf("flag %s is set by the adapter", r)
			}
		}
	}
	args := []string{"-m", "sglang.launch_server", "--model-path", model, "--host", "127.0.0.1", "--port", strconv.Itoa(port)}
	return append(args, flags...), nil
}

// StartServer starts python with args in its own process group, with
// output to log, and returns once the process has started.
func StartServer(python string, args []string, port int, log *os.File) (*Server, error) {
	cmd := exec.Command(python, args...)
	cmd.Stdout, cmd.Stderr = log, log
	setGroup(cmd)
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start sglang: %w", err)
	}
	s := &Server{URL: "http://127.0.0.1:" + strconv.Itoa(port), cmd: cmd, done: make(chan struct{})}
	go func() {
		s.err = cmd.Wait()
		close(s.done)
	}()
	return s, nil
}

// WaitReady polls /health_generate, which SGLang answers 200 only once it
// can generate, until it succeeds, the process exits, or ctx is done.
func (s *Server) WaitReady(ctx context.Context, poll time.Duration) error {
	hc := &http.Client{Timeout: 10 * time.Second}
	t := time.NewTicker(poll)
	defer t.Stop()
	for {
		req, err := http.NewRequestWithContext(ctx, "GET", s.URL+"/health_generate", nil)
		if err != nil {
			return err
		}
		if resp, err := hc.Do(req); err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
		select {
		case <-s.done:
			return fmt.Errorf("wait for sglang: server exited: %v", s.err)
		case <-ctx.Done():
			return fmt.Errorf("wait for sglang: %w", ctx.Err())
		case <-t.C:
		}
	}
}

// Stop signals the server's process group to terminate, waits up to grace
// for the group to empty, then kills it. SGLang's scheduler and
// detokenizer are children that can outlive the launcher, so Stop waits
// for the whole group, not only the launcher. It returns an error if the
// group is still alive after the kill.
func (s *Server) Stop(grace time.Duration) error {
	signalGroup(s.cmd, false)
	if s.waitGroup(grace) {
		return nil
	}
	signalGroup(s.cmd, true)
	if s.waitGroup(grace) {
		return nil
	}
	return errors.New("stop sglang: process group still alive after kill")
}

// waitGroup reports whether the launcher has exited and its process group
// is empty within d.
func (s *Server) waitGroup(d time.Duration) bool {
	deadline := time.Now().Add(d)
	for {
		select {
		case <-s.done:
			if !groupAlive(s.cmd) {
				return true
			}
		default:
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(50 * time.Millisecond)
	}
}
