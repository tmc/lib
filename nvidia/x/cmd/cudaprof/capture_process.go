package main

import (
	"context"
	"fmt"
	"os/exec"
	"syscall"
	"time"
)

// The capture command exclusively owns this child wait. No external reaper may
// wait for it or change SIGCHLD disposition during the invocation. Observing a
// waitable child does not reap it: its PID remains reserved until all numeric
// signal decisions are disabled and the sole Cmd.Wait runs.
type captureProcessOps struct {
	group  bool // group ownership requires a final signal even after leader exit
	ready  func() (bool, error)
	policy func() error
	signal func(syscall.Signal) error
	reap   func() error
}

func waitCaptureProcess(ctx context.Context, grace time.Duration, ops captureProcessOps) (cancelled bool, waitErr, ownershipErr error) {
	tick := time.NewTicker(20 * time.Millisecond)
	defer tick.Stop()
	for {
		ready, err := ops.ready()
		if err != nil {
			return ctx.Err() != nil, nil, fmt.Errorf("observe capture child; closure unknown: %w", err)
		}
		if ctx.Err() != nil {
			if ready && !ops.group {
				return true, ops.reap(), nil
			}
			break
		}
		if ready {
			return false, ops.reap(), nil
		}
		select {
		case <-ctx.Done():
		case <-tick.C:
		}
	}
	// Cancellation remains cancellation even if the native target exits zero.
	// Keep its leader reserved through the final group signal: a cooperative
	// leader may exit while a same-group child still ignores TERM.
	send := func(sig syscall.Signal) error {
		if err := ops.policy(); err != nil {
			return fmt.Errorf("capture child ownership: %w", err)
		}
		if err := ops.signal(sig); err != nil && err != syscall.ESRCH {
			return fmt.Errorf("signal capture child: %w", err)
		}
		return nil
	}
	signalFailed := func(err error) (bool, error, error) {
		// A failed group signal is not proof of group closure. If the owned
		// leader remains waitable, retain its status without another signal.
		if ready, observeErr := ops.ready(); observeErr == nil && ready && ops.policy() == nil {
			return true, ops.reap(), fmt.Errorf("%w; group closure unknown", err)
		}
		return true, nil, err
	}
	if err := send(syscall.SIGTERM); err != nil {
		return signalFailed(err)
	}
	timer := time.NewTimer(grace)
	defer timer.Stop()
	for {
		select {
		case <-tick.C:
			ready, err := ops.ready()
			if err != nil {
				return true, nil, fmt.Errorf("observe cancelled capture child; closure unknown: %w", err)
			}
			if ready && !ops.group {
				return true, ops.reap(), nil
			}
		case <-timer.C:
			if err := send(syscall.SIGKILL); err != nil {
				return signalFailed(err)
			}
			// No further signal is possible after this point. The bounded readiness
			// check reports unknown closure rather than waiting forever for a target
			// stuck in an uninterruptible kernel operation.
			end := time.NewTimer(grace)
			defer end.Stop()
			for {
				ready, err := ops.ready()
				if err != nil {
					return true, nil, fmt.Errorf("observe killed capture child; closure unknown: %w", err)
				}
				if ready {
					return true, ops.reap(), nil
				}
				select {
				case <-tick.C:
				case <-end.C:
					return true, nil, fmt.Errorf("capture child did not become waitable after kill; closure unknown")
				}
			}
		}
	}
}

func waitCaptureCommand(ctx context.Context, cmd *exec.Cmd, grace time.Duration) (bool, error, error) {
	return waitCaptureProcess(ctx, grace, captureProcessOps{
		group:  captureOwnsGroup(cmd),
		ready:  func() (bool, error) { return captureChildReady(cmd.Process.Pid) },
		policy: captureReapingPolicy,
		signal: func(sig syscall.Signal) error { return signalCaptureChild(cmd, sig) },
		reap:   cmd.Wait,
	})
}
