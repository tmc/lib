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
	group  bool          // group ownership requires a final signal even after leader exit
	settle time.Duration // least wait for a child no signal can reach any more; zero means grace
	ready  func() (bool, error)
	policy func() error
	signal func(syscall.Signal) error
	reap   func() error
}

// captureSettle is the least time a capture waits for its child to become
// waitable once no further signal can be sent. The grace between SIGTERM and
// SIGKILL is how long a target gets to stop by itself and may be short. It
// says nothing of how long a killed process takes to finish exiting, which is
// processor time the host has to give it: on a loaded host that is longer
// than a short grace, and reporting unknown closure then leaves a child
// that is about to exit unreaped.
const captureSettle = 5 * time.Second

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
	// settled waits for the child to become waitable when no further signal
	// will be sent. The wait is bounded, so that a target stuck in an
	// uninterruptible kernel operation is reported as unknown closure rather
	// than waited for forever. The bound expiring is not itself the answer:
	// this goroutine may not have run for the whole of it, so one observation
	// always follows the expiry.
	settled := func() (bool, error) {
		end := time.NewTimer(max(grace, ops.settle))
		defer end.Stop()
		for expired := false; ; {
			ready, err := ops.ready()
			if err != nil || ready || expired {
				return ready, err
			}
			select {
			case <-tick.C:
			case <-end.C:
				expired = true
			}
		}
	}
	signalFailed := func(err error) (bool, error, error) {
		// A failed group signal is not proof of group closure. If the owned
		// leader becomes waitable, retain its status without another signal.
		// It may not be waitable yet: a group whose members are all exiting
		// refuses the signal before its leader can be waited for.
		if ready, observeErr := settled(); observeErr == nil && ready && ops.policy() == nil {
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
			ready, err := settled()
			if err != nil {
				return true, nil, fmt.Errorf("observe killed capture child; closure unknown: %w", err)
			}
			if !ready {
				return true, nil, fmt.Errorf("capture child did not become waitable after kill; closure unknown")
			}
			return true, ops.reap(), nil
		}
	}
}

func waitCaptureCommand(ctx context.Context, cmd *exec.Cmd, grace time.Duration) (bool, error, error) {
	return waitCaptureProcess(ctx, grace, captureCommandOps(cmd))
}

// captureCommandOps returns the operations on a started command that was
// configured by configureCaptureProcess.
func captureCommandOps(cmd *exec.Cmd) captureProcessOps {
	return captureProcessOps{
		group:  captureOwnsGroup(cmd),
		settle: captureSettle,
		ready:  func() (bool, error) { return captureChildReady(cmd.Process.Pid) },
		policy: captureReapingPolicy,
		signal: func(sig syscall.Signal) error { return signalCaptureChild(cmd, sig) },
		reap:   cmd.Wait,
	}
}
