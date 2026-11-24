package checkpoint

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// ErrProcessFailed reports that a CUDA process entered [StateFailed] and
// cannot be recovered automatically.
var ErrProcessFailed = errors.New("checkpoint: process is in unrecoverable failed state")

// DumpFunc captures the CPU process state (for example via CRIU) while the
// CUDA process is in [StateCheckpointed]. restoreTID is the CUDA driver
// restore thread ID returned by [Driver.RestoreThreadID].
type DumpFunc func(ctx context.Context, pid int, restoreTID int) error

// RestoreFunc recreates the CPU process (for example via CRIU) before CUDA
// GPU memory is restored.
type RestoreFunc func(ctx context.Context, pid int) error

// CheckpointOptions configures [Coordinator.Checkpoint].
type CheckpointOptions struct {
	LockTimeout    time.Duration // 0 means no driver lock timeout
	Quiescer       Quiescer      // optional pre-lock instrumentation quiescer
	QuiesceTimeout time.Duration // timeout for Quiesce/Resume; 0 uses DefaultQuiesceTimeout
}

// CheckpointResult reports the outcome of [Coordinator.Checkpoint].
type CheckpointResult struct {
	PID        int
	RestoreTID int
	FinalState State
}

// RestoreOptions configures [Coordinator.Restore].
type RestoreOptions struct {
	DeviceMaps    []DeviceMap   // optional GPU UUID remapping
	Quiescer      Quiescer      // optional post-unlock instrumentation resumer
	ResumeTimeout time.Duration // timeout for Resume; 0 uses DefaultQuiesceTimeout
}

// RestoreResult reports the outcome of [Coordinator.Restore].
type RestoreResult struct {
	PID        int
	FinalState State
}

// Coordinator drives the CUDA process checkpoint and restore state machine
// against an injected [Driver].
//
// The zero value of Coordinator is not usable; construct one with
// [NewCoordinator].
type Coordinator struct {
	drv Driver
}

// NewCoordinator returns a [Coordinator] using drv. It returns an error if drv is nil.
func NewCoordinator(drv Driver) (*Coordinator, error) {
	if drv == nil {
		return nil, errors.New("checkpoint: nil driver")
	}
	return &Coordinator{drv: drv}, nil
}

// Checkpoint optionally quiesces in-process instrumentation via opts.Quiescer,
// locks pid, checkpoints its GPU memory, queries its restore thread ID, and
// invokes dump. If Quiesce fails, Checkpoint fails closed without calling
// [Driver.Lock]. If Lock, Checkpoint, RestoreThreadID, or dump fails after
// quiescing, locking, or checkpointing, Checkpoint attempts deterministic
// rollback (Restore if checkpointed, Unlock if locked, and Resume if the
// process returns to [StateRunning]) using a detached context so a live
// process is not left stranded, and joins any rollback error into the returned
// error.
func (c *Coordinator) Checkpoint(ctx context.Context, pid int, dump DumpFunc, opts CheckpointOptions) (CheckpointResult, error) {
	if c == nil || c.drv == nil {
		return CheckpointResult{}, errors.New("checkpoint: uninitialized coordinator")
	}
	if err := validatePID(pid); err != nil {
		return CheckpointResult{}, fmt.Errorf("checkpoint: %w", err)
	}
	if dump == nil {
		return CheckpointResult{}, errors.New("checkpoint: nil dump hook")
	}
	if _, err := encodeLockTimeout(opts.LockTimeout); err != nil {
		return CheckpointResult{}, fmt.Errorf("checkpoint: %w", err)
	}
	if opts.QuiesceTimeout < 0 {
		return CheckpointResult{}, fmt.Errorf("checkpoint: negative quiesce timeout %s", opts.QuiesceTimeout)
	}
	if err := checkContext(ctx, "coordinator checkpoint"); err != nil {
		return CheckpointResult{}, err
	}

	state, err := c.drv.State(ctx, pid)
	if err != nil {
		return CheckpointResult{PID: pid}, fmt.Errorf("checkpoint pid %d: query state: %w", pid, err)
	}
	if state != StateRunning {
		return CheckpointResult{PID: pid, FinalState: state}, fmt.Errorf("checkpoint pid %d: state is %s, want running", pid, state)
	}

	if opts.Quiescer != nil {
		qCtx, cancel := withQuiesceTimeout(ctx, opts.QuiesceTimeout)
		err := opts.Quiescer.Quiesce(qCtx, pid)
		cancel()
		if err != nil {
			return CheckpointResult{PID: pid, FinalState: state}, fmt.Errorf("checkpoint pid %d: quiesce: %w", pid, err)
		}
	}

	if err := c.drv.Lock(ctx, pid, opts.LockTimeout); err != nil {
		resumeErr := resumeDetached(ctx, opts.Quiescer, pid, opts.QuiesceTimeout)
		return CheckpointResult{PID: pid, FinalState: state}, errors.Join(
			fmt.Errorf("checkpoint pid %d: lock: %w", pid, err),
			resumeErr,
		)
	}

	if err := c.drv.Checkpoint(ctx, pid); err != nil {
		finalState, rbErr := c.rollback(ctx, pid, false)
		var resumeErr error
		if finalState == StateRunning {
			resumeErr = resumeDetached(ctx, opts.Quiescer, pid, opts.QuiesceTimeout)
		}
		return CheckpointResult{PID: pid, FinalState: finalState}, errors.Join(
			fmt.Errorf("checkpoint pid %d: checkpoint: %w", pid, err),
			rbErr,
			resumeErr,
		)
	}

	restoreTID, err := c.drv.RestoreThreadID(ctx, pid)
	if err != nil {
		finalState, rbErr := c.rollback(ctx, pid, true)
		var resumeErr error
		if finalState == StateRunning {
			resumeErr = resumeDetached(ctx, opts.Quiescer, pid, opts.QuiesceTimeout)
		}
		return CheckpointResult{PID: pid, FinalState: finalState}, errors.Join(
			fmt.Errorf("checkpoint pid %d: restore thread id: %w", pid, err),
			rbErr,
			resumeErr,
		)
	}

	if err := dump(ctx, pid, restoreTID); err != nil {
		finalState, rbErr := c.rollback(ctx, pid, true)
		var resumeErr error
		if finalState == StateRunning {
			resumeErr = resumeDetached(ctx, opts.Quiescer, pid, opts.QuiesceTimeout)
		}
		return CheckpointResult{PID: pid, RestoreTID: restoreTID, FinalState: finalState}, errors.Join(
			fmt.Errorf("checkpoint pid %d: dump: %w", pid, err),
			rbErr,
			resumeErr,
		)
	}

	return CheckpointResult{
		PID:        pid,
		RestoreTID: restoreTID,
		FinalState: StateCheckpointed,
	}, nil
}

// Restore optionally invokes preRestore, verifies pid is in [StateCheckpointed],
// restores GPU memory (applying opts.DeviceMaps if non-empty), unlocks pid, and
// optionally resumes in-process instrumentation via opts.Quiescer after
// [Driver.Unlock] succeeds.
func (c *Coordinator) Restore(ctx context.Context, pid int, preRestore RestoreFunc, opts RestoreOptions) (RestoreResult, error) {
	if c == nil || c.drv == nil {
		return RestoreResult{}, errors.New("checkpoint: uninitialized coordinator")
	}
	if err := validatePID(pid); err != nil {
		return RestoreResult{}, fmt.Errorf("restore: %w", err)
	}
	if err := validateDeviceMaps(opts.DeviceMaps); err != nil {
		return RestoreResult{}, fmt.Errorf("restore: %w", err)
	}
	if opts.ResumeTimeout < 0 {
		return RestoreResult{}, fmt.Errorf("restore: negative resume timeout %s", opts.ResumeTimeout)
	}
	if err := checkContext(ctx, "coordinator restore"); err != nil {
		return RestoreResult{}, err
	}

	if preRestore != nil {
		if err := preRestore(ctx, pid); err != nil {
			return RestoreResult{PID: pid}, fmt.Errorf("restore pid %d: pre-restore: %w", pid, err)
		}
	}

	state, err := c.drv.State(ctx, pid)
	if err != nil {
		return RestoreResult{PID: pid}, fmt.Errorf("restore pid %d: query state: %w", pid, err)
	}
	if state != StateCheckpointed {
		return RestoreResult{PID: pid, FinalState: state}, fmt.Errorf("restore pid %d: state is %s, want checkpointed", pid, state)
	}

	if err := c.drv.Restore(ctx, pid, opts.DeviceMaps); err != nil {
		return RestoreResult{PID: pid, FinalState: state}, fmt.Errorf("restore pid %d: restore: %w", pid, err)
	}

	if err := c.drv.Unlock(ctx, pid); err != nil {
		return RestoreResult{PID: pid, FinalState: StateLocked}, fmt.Errorf("restore pid %d: unlock: %w", pid, err)
	}

	if opts.Quiescer != nil {
		rCtx, cancel := withQuiesceTimeout(ctx, opts.ResumeTimeout)
		err := opts.Quiescer.Resume(rCtx, pid)
		cancel()
		if err != nil {
			return RestoreResult{PID: pid, FinalState: StateRunning}, fmt.Errorf("restore pid %d: resume: %w", pid, err)
		}
	}

	return RestoreResult{
		PID:        pid,
		FinalState: StateRunning,
	}, nil
}

// Recover inspects pid's current [State] and returns it to [StateRunning] when
// possible (Unlock from StateLocked; Restore then Unlock from StateCheckpointed).
// If the process is in [StateFailed], Recover returns [ErrProcessFailed].
func (c *Coordinator) Recover(ctx context.Context, pid int) (State, error) {
	if c == nil || c.drv == nil {
		return 0, errors.New("checkpoint: uninitialized coordinator")
	}
	if err := validatePID(pid); err != nil {
		return 0, fmt.Errorf("recover: %w", err)
	}
	if err := checkContext(ctx, "coordinator recover"); err != nil {
		return 0, err
	}

	state, err := c.drv.State(ctx, pid)
	if err != nil {
		return 0, fmt.Errorf("recover pid %d: query state: %w", pid, err)
	}

	switch state {
	case StateRunning:
		return StateRunning, nil
	case StateLocked:
		if err := c.drv.Unlock(ctx, pid); err != nil {
			return StateLocked, fmt.Errorf("recover pid %d: unlock: %w", pid, err)
		}
		return StateRunning, nil
	case StateCheckpointed:
		if err := c.drv.Restore(ctx, pid, nil); err != nil {
			return StateCheckpointed, fmt.Errorf("recover pid %d: restore: %w", pid, err)
		}
		if err := c.drv.Unlock(ctx, pid); err != nil {
			return StateLocked, fmt.Errorf("recover pid %d: unlock: %w", pid, err)
		}
		return StateRunning, nil
	case StateFailed:
		return StateFailed, fmt.Errorf("recover pid %d: %w", pid, ErrProcessFailed)
	case StateCheckpointing, StateRestoring:
		return state, fmt.Errorf("recover pid %d: operation in progress (%s)", pid, state)
	default:
		return state, fmt.Errorf("recover pid %d: unknown state %s", pid, state)
	}
}

func (c *Coordinator) rollback(ctx context.Context, pid int, checkpointed bool) (State, error) {
	rbCtx := context.Background()
	if ctx != nil {
		rbCtx = context.WithoutCancel(ctx)
	}
	if checkpointed {
		if err := c.drv.Restore(rbCtx, pid, nil); err != nil {
			return StateCheckpointed, fmt.Errorf("rollback pid %d: restore: %w", pid, err)
		}
	}
	if err := c.drv.Unlock(rbCtx, pid); err != nil {
		return StateLocked, fmt.Errorf("rollback pid %d: unlock: %w", pid, err)
	}
	return StateRunning, nil
}
