//go:build unix

package gpucampaign

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

// groupOwner is private to the Linux runner. observe must not reap; wait is
// the sole reaper. No other waiter or automatic/external child reaping is
// allowed. Tests supply fake operations; this is not a public process API.
type groupOwner struct {
	pid     int
	observe func() (bool, error)
	kill    func() error
	wait    func() error
	release func() error
}

func (p groupOwner) unknown(reason error) error {
	return fmt.Errorf("process group %d: %w", p.pid, errors.Join(errGroupUnconfirmed, reason))
}

// finish sends any group signal before the only wait. There is no asynchronous
// canceller left that can race with that wait, including when exit and context
// cancellation are both ready. Unknown cleanup is a receipt, never success.
func (p groupOwner) finish(ctx context.Context, grace time.Duration) (error, time.Time) {
	poll := time.NewTicker(time.Millisecond)
	defer poll.Stop()
	var cancelErr, signalErr, signalProof error
	var deadline time.Time
	var cleanup <-chan time.Time
	var timer *time.Timer
	defer func() {
		if timer != nil {
			timer.Stop()
		}
	}()
	contextDone := ctx.Done()
	checkCancellation := func() {
		if cancelErr != nil || ctx.Err() == nil {
			return
		}
		cancelErr = ctx.Err()
		contextDone = nil
		started := time.Now()
		if cancelErr == context.DeadlineExceeded {
			if due, ok := ctx.Deadline(); ok && due.Before(started) {
				started = due
			}
		}
		deadline = started.Add(grace)
		timer = time.NewTimer(time.Until(deadline))
		cleanup = timer.C
	}
	signaled := false
	for {
		checkCancellation()
		exited, err := p.observe()
		checkCancellation()
		if err != nil && !errors.Is(err, syscall.EINTR) {
			// Identity cannot be established. In particular ECHILD must not
			// trigger a numeric-PID signal or another wait on that identity.
			deadline = cleanupEnd(deadline, grace)
			return p.unknown(errors.Join(cancelErr, signalErr, signalProof, err, p.release())), deadline
		}
		if cancelErr != nil && err == nil && !signaled {
			// This is one cleanup attempt, permitted even when observation
			// returned late. The owned leader remains unreaped, so the group
			// number cannot be reused under the sole-waiter contract.
			signaled = true
			signalErr = p.kill()
			if signalErr == nil {
				signalProof = errGroupSignaled
			}
		}
		if err == nil && exited {
			// All group cancellation is now quiescent; only this call reaps.
			// Start normal-exit output grace before, not after, the reap.
			deadline = cleanupEnd(deadline, grace)
			waitErr := p.wait()
			if waitErr != nil {
				var exited *exec.ExitError
				if !errors.As(waitErr, &exited) {
					return p.unknown(errors.Join(cancelErr, signalErr, signalProof, waitErr, p.release())), cleanupEnd(deadline, grace)
				}
			}
			if signalErr != nil {
				return p.unknown(errors.Join(cancelErr, signalErr, signalProof, waitErr)), cleanupEnd(deadline, grace)
			}
			return errors.Join(cancelErr, signalProof, waitErr), cleanupEnd(deadline, grace)
		}
		if !deadline.IsZero() && !time.Now().Before(deadline) {
			go p.reapLater()
			return p.unknown(errors.Join(cancelErr, signalErr, signalProof, errors.New("leader did not exit within cleanup grace"))), deadline
		}
		select {
		case <-cleanup:
			// No more raw signals are permitted. Retain a sole non-signaling
			// reaper for a child that may finish later; no later GPU phase is
			// admitted while cleanup remains unknown.
			go p.reapLater()
			return p.unknown(errors.Join(cancelErr, signalErr, signalProof, errors.New("leader did not exit within cleanup grace"))), deadline
		case <-contextDone:
		case <-poll.C:
		}
	}
}

func cleanupEnd(deadline time.Time, grace time.Duration) time.Time {
	if deadline.IsZero() {
		return time.Now().Add(grace)
	}
	return deadline
}

// reapLater owns no signal authority. Failure releases only the Go process
// reference; it cannot turn a previously unknown group into an accepted one.
func (p groupOwner) reapLater() {
	for {
		exited, err := p.observe()
		if err != nil && !errors.Is(err, syscall.EINTR) {
			_ = p.release()
			return
		}
		if err == nil && exited {
			_ = p.wait()
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// drainGroupOutput shares the original cleanup deadline. A surviving pipe or
// blocked writer cannot turn incomplete custody into success. snapshot protects
// the runner's bounded prefix even if a failed writer returns later.
func drainGroupOutput(reader io.Closer, copied <-chan error, deadline time.Time) error {
	select {
	case err := <-copied:
		return err
	default:
	}
	remaining := time.Until(deadline)
	if remaining > 0 {
		timer := time.NewTimer(remaining)
		defer timer.Stop()
		select {
		case err := <-copied:
			return err
		case <-timer.C:
		}
	}
	closeErr := reader.Close()
	return errors.Join(exec.ErrWaitDelay, closeErr)
}

// Cmd.Environ is best-effort and discards these errors. Preserve Linux Start's
// rejection of NUL and implicit-PWD resolution failures before starting a child.
func commandEnvironment(cmd *exec.Cmd) ([]string, error) {
	env := cmd.Env
	if env == nil {
		env = os.Environ()
		if cmd.Dir != "" {
			if _, err := filepath.Abs(cmd.Dir); err != nil {
				return nil, err
			}
		}
	}
	for _, item := range env {
		if strings.IndexByte(item, 0) >= 0 {
			return nil, errors.New("exec: environment variable contains NUL")
		}
	}
	return cmd.Environ(), nil
}
