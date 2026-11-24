package checkpoint

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// fakeDriver simulates the CUDA Driver Process Checkpoint state machine.
type fakeDriver struct {
	state      State
	restoreTID int
	calls      []string
	lastRemap  []DeviceMap

	stateErr      error
	lockErr       error
	checkpointErr error
	restoreErr    error
	unlockErr     error
	tidErr        error
}

func newFakeDriver(initial State) *fakeDriver {
	return &fakeDriver{
		state:      initial,
		restoreTID: 9001,
	}
}

func (f *fakeDriver) Lock(ctx context.Context, pid int, timeout time.Duration) error {
	f.calls = append(f.calls, "Lock")
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	if f.lockErr != nil {
		return f.lockErr
	}
	if f.state != StateRunning {
		return &driver.CallError{Func: "cuCheckpointProcessLock", Result: driver.ErrIllegalState}
	}
	f.state = StateLocked
	return nil
}

func (f *fakeDriver) Checkpoint(ctx context.Context, pid int) error {
	f.calls = append(f.calls, "Checkpoint")
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	if f.checkpointErr != nil {
		return f.checkpointErr
	}
	if f.state != StateLocked {
		return &driver.CallError{Func: "cuCheckpointProcessCheckpoint", Result: driver.ErrIllegalState}
	}
	f.state = StateCheckpointed
	return nil
}

func (f *fakeDriver) Restore(ctx context.Context, pid int, remap []DeviceMap) error {
	f.calls = append(f.calls, "Restore")
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	if f.restoreErr != nil {
		return f.restoreErr
	}
	if f.state != StateCheckpointed {
		return &driver.CallError{Func: "cuCheckpointProcessRestore", Result: driver.ErrIllegalState}
	}
	f.lastRemap = slices.Clone(remap)
	f.state = StateLocked
	return nil
}

func (f *fakeDriver) Unlock(ctx context.Context, pid int) error {
	f.calls = append(f.calls, "Unlock")
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	if f.unlockErr != nil {
		return f.unlockErr
	}
	if f.state != StateLocked {
		return &driver.CallError{Func: "cuCheckpointProcessUnlock", Result: driver.ErrIllegalState}
	}
	f.state = StateRunning
	return nil
}

func (f *fakeDriver) State(ctx context.Context, pid int) (State, error) {
	f.calls = append(f.calls, "State")
	if ctx != nil && ctx.Err() != nil {
		return 0, ctx.Err()
	}
	if f.stateErr != nil {
		return 0, f.stateErr
	}
	return f.state, nil
}

func (f *fakeDriver) RestoreThreadID(ctx context.Context, pid int) (int, error) {
	f.calls = append(f.calls, "RestoreThreadID")
	if ctx != nil && ctx.Err() != nil {
		return 0, ctx.Err()
	}
	if f.tidErr != nil {
		return 0, f.tidErr
	}
	return f.restoreTID, nil
}

func TestNewCoordinatorNilDriver(t *testing.T) {
	if _, err := NewCoordinator(nil); err == nil {
		t.Errorf("NewCoordinator(nil): expected error, got nil")
	}
	var zero Coordinator
	if _, err := zero.Checkpoint(context.Background(), 10, func(context.Context, int, int) error { return nil }, CheckpointOptions{}); err == nil {
		t.Errorf("zero Coordinator.Checkpoint: expected error")
	}
	if _, err := zero.Restore(context.Background(), 10, nil, RestoreOptions{}); err == nil {
		t.Errorf("zero Coordinator.Restore: expected error")
	}
	if _, err := zero.Recover(context.Background(), 10); err == nil {
		t.Errorf("zero Coordinator.Recover: expected error")
	}
}

func TestCoordinatorCheckpointSuccess(t *testing.T) {
	drv := newFakeDriver(StateRunning)
	coord, err := NewCoordinator(drv)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}

	var dumpedPID, dumpedTID int
	res, err := coord.Checkpoint(context.Background(), 1234, func(ctx context.Context, pid, tid int) error {
		dumpedPID = pid
		dumpedTID = tid
		return nil
	}, CheckpointOptions{LockTimeout: 2 * time.Second})
	if err != nil {
		t.Fatalf("Checkpoint: %v", err)
	}
	if res.PID != 1234 || res.RestoreTID != 9001 || res.FinalState != StateCheckpointed {
		t.Errorf("res = %+v, want PID=1234 RestoreTID=9001 FinalState=checkpointed", res)
	}
	if dumpedPID != 1234 || dumpedTID != 9001 {
		t.Errorf("dump called with (%d, %d), want (1234, 9001)", dumpedPID, dumpedTID)
	}
	wantCalls := []string{"State", "Lock", "Checkpoint", "RestoreThreadID"}
	if !slices.Equal(drv.calls, wantCalls) {
		t.Errorf("driver calls = %v, want %v", drv.calls, wantCalls)
	}
}

func TestCoordinatorRejectsInvalidStartState(t *testing.T) {
	for _, st := range []State{StateLocked, StateCheckpointed, StateFailed, StateCheckpointing, StateRestoring} {
		t.Run("checkpoint_from_"+st.String(), func(t *testing.T) {
			drv := newFakeDriver(st)
			coord, err := NewCoordinator(drv)
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			_, err = coord.Checkpoint(context.Background(), 1234, func(context.Context, int, int) error { return nil }, CheckpointOptions{})
			if err == nil {
				t.Errorf("Checkpoint from %s: expected error", st)
			}
			if len(drv.calls) != 1 || drv.calls[0] != "State" {
				t.Errorf("calls = %v, want [State]", drv.calls)
			}
		})
	}

	for _, st := range []State{StateRunning, StateLocked, StateFailed} {
		t.Run("restore_from_"+st.String(), func(t *testing.T) {
			drv := newFakeDriver(st)
			coord, err := NewCoordinator(drv)
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			_, err = coord.Restore(context.Background(), 1234, nil, RestoreOptions{})
			if err == nil {
				t.Errorf("Restore from %s: expected error", st)
			}
		})
	}
}

func TestCoordinatorCheckpointRollback(t *testing.T) {
	t.Run("checkpoint_fails_rolls_back_unlock", func(t *testing.T) {
		drv := newFakeDriver(StateRunning)
		drv.checkpointErr = errors.New("oom during checkpoint")
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		res, err := coord.Checkpoint(context.Background(), 1234, func(context.Context, int, int) error {
			t.Errorf("dump must not run when Checkpoint fails")
			return nil
		}, CheckpointOptions{})
		if err == nil {
			t.Fatalf("expected error")
		}
		if res.FinalState != StateRunning || drv.state != StateRunning {
			t.Errorf("final state = %s (drv=%s), want running", res.FinalState, drv.state)
		}
		wantCalls := []string{"State", "Lock", "Checkpoint", "Unlock"}
		if !slices.Equal(drv.calls, wantCalls) {
			t.Errorf("calls = %v, want %v", drv.calls, wantCalls)
		}
	})

	t.Run("dump_fails_with_canceled_ctx_rolls_back_restore_and_unlock", func(t *testing.T) {
		drv := newFakeDriver(StateRunning)
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		dumpErr := errors.New("criu dump failed")
		res, err := coord.Checkpoint(ctx, 1234, func(context.Context, int, int) error {
			cancel() // cancel caller ctx before returning; detached rollback must still run
			return dumpErr
		}, CheckpointOptions{})
		if !errors.Is(err, dumpErr) {
			t.Fatalf("err = %v, want wrapped %v", err, dumpErr)
		}
		if res.FinalState != StateRunning || drv.state != StateRunning {
			t.Errorf("final state = %s (drv=%s), want running", res.FinalState, drv.state)
		}
		wantCalls := []string{"State", "Lock", "Checkpoint", "RestoreThreadID", "Restore", "Unlock"}
		if !slices.Equal(drv.calls, wantCalls) {
			t.Errorf("calls = %v, want %v", drv.calls, wantCalls)
		}
	})

	t.Run("rollback_error_is_joined", func(t *testing.T) {
		drv := newFakeDriver(StateRunning)
		rbErr := errors.New("restore rollback failed")
		drv.restoreErr = rbErr
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		dumpErr := errors.New("criu dump failed")
		res, err := coord.Checkpoint(context.Background(), 1234, func(context.Context, int, int) error {
			return dumpErr
		}, CheckpointOptions{})
		if !errors.Is(err, dumpErr) || !errors.Is(err, rbErr) {
			t.Errorf("err = %v, want both dumpErr and rbErr joined", err)
		}
		if res.FinalState != StateCheckpointed {
			t.Errorf("FinalState = %s, want checkpointed", res.FinalState)
		}
	})
}

func TestCoordinatorRestoreSuccess(t *testing.T) {
	drv := newFakeDriver(StateCheckpointed)
	coord, err := NewCoordinator(drv)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}
	u1 := mustParseUUID(t, "GPU-11111111-1111-1111-1111-111111111111")
	u2 := mustParseUUID(t, "GPU-22222222-2222-2222-2222-222222222222")
	maps := []DeviceMap{{Old: u1, New: u2}}

	preCalled := false
	res, err := coord.Restore(context.Background(), 4321, func(ctx context.Context, pid int) error {
		preCalled = true
		if pid != 4321 {
			return fmt.Errorf("unexpected pid %d", pid)
		}
		return nil
	}, RestoreOptions{DeviceMaps: maps})
	if err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if !preCalled {
		t.Errorf("preRestore was not called")
	}
	if res.PID != 4321 || res.FinalState != StateRunning || drv.state != StateRunning {
		t.Errorf("res = %+v, drv.state = %s, want running", res, drv.state)
	}
	if !slices.Equal(drv.lastRemap, maps) {
		t.Errorf("lastRemap = %+v, want %+v", drv.lastRemap, maps)
	}
	wantCalls := []string{"State", "Restore", "Unlock"}
	if !slices.Equal(drv.calls, wantCalls) {
		t.Errorf("calls = %v, want %v", drv.calls, wantCalls)
	}
}

func TestCoordinatorRecover(t *testing.T) {
	cases := []struct {
		name      string
		initial   State
		wantFinal State
		wantCalls []string
		wantErrIs error
	}{
		{"running_noop", StateRunning, StateRunning, []string{"State"}, nil},
		{"locked_unlocks", StateLocked, StateRunning, []string{"State", "Unlock"}, nil},
		{"checkpointed_restores_and_unlocks", StateCheckpointed, StateRunning, []string{"State", "Restore", "Unlock"}, nil},
		{"failed_returns_sentinel_without_unlock", StateFailed, StateFailed, []string{"State"}, ErrProcessFailed},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			drv := newFakeDriver(tc.initial)
			coord, err := NewCoordinator(drv)
			if err != nil {
				t.Fatalf("NewCoordinator: %v", err)
			}
			got, err := coord.Recover(context.Background(), 777)
			if tc.wantErrIs != nil {
				if !errors.Is(err, tc.wantErrIs) {
					t.Errorf("Recover error = %v, want errors.Is(_, %v)", err, tc.wantErrIs)
				}
			} else if err != nil {
				t.Fatalf("Recover: unexpected error: %v", err)
			}
			if got != tc.wantFinal {
				t.Errorf("Recover final state = %s, want %s", got, tc.wantFinal)
			}
			if !slices.Equal(drv.calls, tc.wantCalls) {
				t.Errorf("calls = %v, want %v", drv.calls, tc.wantCalls)
			}
		})
	}
}

func TestCoordinatorLivenessControls(t *testing.T) {
	ctx := context.Background()

	// Planted: dump fails -> rollback must fire (Restore + Unlock) and return to StateRunning.
	plantedDrv := newFakeDriver(StateRunning)
	plantedCoord, err := NewCoordinator(plantedDrv)
	if err != nil {
		t.Fatalf("NewCoordinator(planted): %v", err)
	}
	plantedRes, plantedErr := plantedCoord.Checkpoint(ctx, 100, func(context.Context, int, int) error {
		return errors.New("planted dump failure")
	}, CheckpointOptions{})
	plantedReported := 0
	if plantedErr != nil && plantedRes.FinalState == StateRunning && slices.Contains(plantedDrv.calls, "Restore") && slices.Contains(plantedDrv.calls, "Unlock") {
		plantedReported = 1
	}

	// Adjacent: healthy dump -> rollback must NOT fire (0 Restore/Unlock calls).
	adjDrv := newFakeDriver(StateRunning)
	adjCoord, err := NewCoordinator(adjDrv)
	if err != nil {
		t.Fatalf("NewCoordinator(adjacent): %v", err)
	}
	adjRes, adjErr := adjCoord.Checkpoint(ctx, 101, func(context.Context, int, int) error {
		return nil
	}, CheckpointOptions{})
	adjReported := 0
	if adjErr != nil || adjRes.FinalState != StateCheckpointed || slices.Contains(adjDrv.calls, "Restore") || slices.Contains(adjDrv.calls, "Unlock") {
		adjReported = 1
	}

	// Refused: Recover on StateFailed must refuse with ErrProcessFailed without calling Unlock.
	refDrv := newFakeDriver(StateFailed)
	refCoord, err := NewCoordinator(refDrv)
	if err != nil {
		t.Fatalf("NewCoordinator(refused): %v", err)
	}
	_, refErr := refCoord.Recover(ctx, 102)
	refRejected := errors.Is(refErr, ErrProcessFailed) && !slices.Contains(refDrv.calls, "Unlock")

	if err := cudatest.Assert(
		cudatest.Planted{
			Site:     "Coordinator.Checkpoint dump failure triggers Restore+Unlock rollback",
			Reported: plantedReported,
			Ran:      true,
		},
		cudatest.Adjacent{
			Site:     "Coordinator.Checkpoint healthy dump must not trigger rollback",
			Reported: adjReported,
			Ran:      true,
		},
		cudatest.Counted{
			Site: "Coordinator.Checkpoint rollback driver call count",
			Want: 6,
			Got:  int64(len(plantedDrv.calls)),
			Why:  "State + Lock + Checkpoint + RestoreThreadID + Restore + Unlock = 6 calls",
			Ran:  true,
		},
		cudatest.Refused{
			Site:     "Coordinator.Recover on StateFailed must refuse with ErrProcessFailed",
			Rejected: refRejected,
			Ran:      true,
		},
	); err != nil {
		t.Fatalf("liveness controls failed: %v", err)
	}
}

type fakeQuiescer struct {
	events      *[]string
	quiesceErr  error
	resumeErr   error
	lastQCtx    context.Context
	lastRCtx    context.Context
	lastRCtxErr error
}

func (f *fakeQuiescer) Quiesce(ctx context.Context, pid int) error {
	f.lastQCtx = ctx
	if f.events != nil {
		*f.events = append(*f.events, "Quiesce")
	}
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	return f.quiesceErr
}

func (f *fakeQuiescer) Resume(ctx context.Context, pid int) error {
	f.lastRCtx = ctx
	if ctx != nil {
		f.lastRCtxErr = ctx.Err()
	}
	if f.events != nil {
		*f.events = append(*f.events, "Resume")
	}
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	return f.resumeErr
}

type tracingDriver struct {
	*fakeDriver
	events *[]string
}

func (d *tracingDriver) Lock(ctx context.Context, pid int, timeout time.Duration) error {
	*d.events = append(*d.events, "Lock")
	return d.fakeDriver.Lock(ctx, pid, timeout)
}

func (d *tracingDriver) Checkpoint(ctx context.Context, pid int) error {
	*d.events = append(*d.events, "Checkpoint")
	return d.fakeDriver.Checkpoint(ctx, pid)
}

func (d *tracingDriver) Restore(ctx context.Context, pid int, remap []DeviceMap) error {
	*d.events = append(*d.events, "Restore")
	return d.fakeDriver.Restore(ctx, pid, remap)
}

func (d *tracingDriver) Unlock(ctx context.Context, pid int) error {
	*d.events = append(*d.events, "Unlock")
	return d.fakeDriver.Unlock(ctx, pid)
}

func (d *tracingDriver) State(ctx context.Context, pid int) (State, error) {
	*d.events = append(*d.events, "State")
	return d.fakeDriver.State(ctx, pid)
}

func (d *tracingDriver) RestoreThreadID(ctx context.Context, pid int) (int, error) {
	*d.events = append(*d.events, "RestoreThreadID")
	return d.fakeDriver.RestoreThreadID(ctx, pid)
}

func TestCoordinatorCheckpointQuiesceFailClosed(t *testing.T) {
	var events []string
	drv := &tracingDriver{fakeDriver: newFakeDriver(StateRunning), events: &events}
	qErr := errors.New("cupti subscriber busy")
	q := &fakeQuiescer{events: &events, quiesceErr: qErr}

	coord, err := NewCoordinator(drv)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}
	res, err := coord.Checkpoint(context.Background(), 1234, func(context.Context, int, int) error {
		t.Errorf("dump must not run when Quiesce fails")
		return nil
	}, CheckpointOptions{Quiescer: q})
	if !errors.Is(err, qErr) {
		t.Fatalf("Checkpoint error = %v, want wrapped %v", err, qErr)
	}
	if res.FinalState != StateRunning || drv.state != StateRunning {
		t.Errorf("final state = %s (drv=%s), want running", res.FinalState, drv.state)
	}
	wantEvents := []string{"State", "Quiesce"}
	if !slices.Equal(events, wantEvents) {
		t.Errorf("events = %v, want %v (must fail closed before Lock)", events, wantEvents)
	}
}

func TestCoordinatorCheckpointQuiesceOrderAndRollback(t *testing.T) {
	t.Run("success_quiesces_before_lock_without_resume", func(t *testing.T) {
		var events []string
		drv := &tracingDriver{fakeDriver: newFakeDriver(StateRunning), events: &events}
		q := &fakeQuiescer{events: &events}
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		res, err := coord.Checkpoint(context.Background(), 1234, func(context.Context, int, int) error {
			events = append(events, "Dump")
			return nil
		}, CheckpointOptions{Quiescer: q})
		if err != nil {
			t.Fatalf("Checkpoint: %v", err)
		}
		if res.FinalState != StateCheckpointed {
			t.Errorf("FinalState = %s, want checkpointed", res.FinalState)
		}
		wantEvents := []string{"State", "Quiesce", "Lock", "Checkpoint", "RestoreThreadID", "Dump"}
		if !slices.Equal(events, wantEvents) {
			t.Errorf("events = %v, want %v", events, wantEvents)
		}
		if _, hasDeadline := q.lastQCtx.Deadline(); !hasDeadline {
			t.Errorf("Quiesce context missing default deadline")
		}
	})

	t.Run("lock_fails_resumes_with_detached_ctx", func(t *testing.T) {
		var events []string
		drv := &tracingDriver{fakeDriver: newFakeDriver(StateRunning), events: &events}
		lockErr := errors.New("lock timed out")
		drv.lockErr = lockErr
		q := &fakeQuiescer{events: &events}
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		res, err := coord.Checkpoint(context.Background(), 1234, func(context.Context, int, int) error { return nil }, CheckpointOptions{Quiescer: q})
		if !errors.Is(err, lockErr) {
			t.Fatalf("error = %v, want wrapped %v", err, lockErr)
		}
		if res.FinalState != StateRunning {
			t.Errorf("FinalState = %s, want running", res.FinalState)
		}
		wantEvents := []string{"State", "Quiesce", "Lock", "Resume"}
		if !slices.Equal(events, wantEvents) {
			t.Errorf("events = %v, want %v", events, wantEvents)
		}
	})

	t.Run("dump_fails_canceled_ctx_rolls_back_and_resumes_joining_errors", func(t *testing.T) {
		var events []string
		drv := &tracingDriver{fakeDriver: newFakeDriver(StateRunning), events: &events}
		resumeErr := errors.New("resume socket closed")
		q := &fakeQuiescer{events: &events, resumeErr: resumeErr}
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		dumpErr := errors.New("criu dump failed")
		res, err := coord.Checkpoint(ctx, 1234, func(context.Context, int, int) error {
			cancel()
			return dumpErr
		}, CheckpointOptions{Quiescer: q, QuiesceTimeout: 2 * time.Second})
		if !errors.Is(err, dumpErr) || !errors.Is(err, resumeErr) {
			t.Fatalf("error = %v, want both dumpErr and resumeErr joined", err)
		}
		if res.FinalState != StateRunning || drv.state != StateRunning {
			t.Errorf("final state = %s (drv=%s), want running", res.FinalState, drv.state)
		}
		wantEvents := []string{"State", "Quiesce", "Lock", "Checkpoint", "RestoreThreadID", "Restore", "Unlock", "Resume"}
		if !slices.Equal(events, wantEvents) {
			t.Errorf("events = %v, want %v", events, wantEvents)
		}
		if q.lastRCtxErr != nil {
			t.Errorf("rollback Resume received canceled ctx: %v", q.lastRCtxErr)
		}
	})

	t.Run("rollback_fails_does_not_resume", func(t *testing.T) {
		var events []string
		drv := &tracingDriver{fakeDriver: newFakeDriver(StateRunning), events: &events}
		drv.restoreErr = errors.New("restore rollback failed")
		q := &fakeQuiescer{events: &events}
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		res, err := coord.Checkpoint(context.Background(), 1234, func(context.Context, int, int) error {
			return errors.New("dump failed")
		}, CheckpointOptions{Quiescer: q})
		if err == nil {
			t.Fatalf("expected error")
		}
		if res.FinalState != StateCheckpointed {
			t.Errorf("FinalState = %s, want checkpointed", res.FinalState)
		}
		if slices.Contains(events, "Resume") {
			t.Errorf("Resume must not run when rollback left process in %s: events=%v", res.FinalState, events)
		}
	})
}

func TestCoordinatorRestoreQuiesceResume(t *testing.T) {
	t.Run("resume_runs_after_unlock", func(t *testing.T) {
		var events []string
		drv := &tracingDriver{fakeDriver: newFakeDriver(StateCheckpointed), events: &events}
		q := &fakeQuiescer{events: &events}
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		res, err := coord.Restore(context.Background(), 4321, nil, RestoreOptions{Quiescer: q})
		if err != nil {
			t.Fatalf("Restore: %v", err)
		}
		if res.FinalState != StateRunning {
			t.Errorf("FinalState = %s, want running", res.FinalState)
		}
		wantEvents := []string{"State", "Restore", "Unlock", "Resume"}
		if !slices.Equal(events, wantEvents) {
			t.Errorf("events = %v, want %v", events, wantEvents)
		}
		if _, hasDeadline := q.lastRCtx.Deadline(); !hasDeadline {
			t.Errorf("Resume context missing default deadline")
		}
	})

	t.Run("unlock_fails_skips_resume", func(t *testing.T) {
		var events []string
		drv := &tracingDriver{fakeDriver: newFakeDriver(StateCheckpointed), events: &events}
		drv.unlockErr = errors.New("unlock failed")
		q := &fakeQuiescer{events: &events}
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		_, err = coord.Restore(context.Background(), 4321, nil, RestoreOptions{Quiescer: q})
		if err == nil {
			t.Fatalf("expected error")
		}
		if slices.Contains(events, "Resume") {
			t.Errorf("Resume must not run when Unlock fails: events=%v", events)
		}
	})

	t.Run("resume_error_returned_with_running_state", func(t *testing.T) {
		var events []string
		drv := &tracingDriver{fakeDriver: newFakeDriver(StateCheckpointed), events: &events}
		resumeErr := errors.New("cupti restart failed")
		q := &fakeQuiescer{events: &events, resumeErr: resumeErr}
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		res, err := coord.Restore(context.Background(), 4321, nil, RestoreOptions{Quiescer: q, ResumeTimeout: time.Second})
		if !errors.Is(err, resumeErr) {
			t.Fatalf("Restore error = %v, want wrapped %v", err, resumeErr)
		}
		if res.FinalState != StateRunning {
			t.Errorf("FinalState = %s, want running", res.FinalState)
		}
	})

	t.Run("negative_timeouts_rejected", func(t *testing.T) {
		drv := newFakeDriver(StateRunning)
		coord, err := NewCoordinator(drv)
		if err != nil {
			t.Fatalf("NewCoordinator: %v", err)
		}
		if _, err := coord.Checkpoint(context.Background(), 123, func(context.Context, int, int) error { return nil }, CheckpointOptions{QuiesceTimeout: -time.Second}); err == nil {
			t.Errorf("negative QuiesceTimeout: expected error")
		}
		if _, err := coord.Restore(context.Background(), 123, nil, RestoreOptions{ResumeTimeout: -time.Second}); err == nil {
			t.Errorf("negative ResumeTimeout: expected error")
		}
	})
}

func TestCoordinatorQuiesceLivenessControls(t *testing.T) {
	ctx := context.Background()

	// Planted: Quiesce fails -> Lock must NOT be called.
	plantedDrv := newFakeDriver(StateRunning)
	plantedCoord, err := NewCoordinator(plantedDrv)
	if err != nil {
		t.Fatalf("NewCoordinator(planted): %v", err)
	}
	_, plantedErr := plantedCoord.Checkpoint(ctx, 200, func(context.Context, int, int) error { return nil }, CheckpointOptions{
		Quiescer: &fakeQuiescer{quiesceErr: errors.New("planted quiesce failure")},
	})
	plantedReported := 0
	if plantedErr != nil && !slices.Contains(plantedDrv.calls, "Lock") {
		plantedReported = 1
	}

	// Adjacent: Quiesce succeeds -> Lock MUST be called and Checkpoint completes.
	adjDrv := newFakeDriver(StateRunning)
	adjCoord, err := NewCoordinator(adjDrv)
	if err != nil {
		t.Fatalf("NewCoordinator(adjacent): %v", err)
	}
	adjRes, adjErr := adjCoord.Checkpoint(ctx, 201, func(context.Context, int, int) error { return nil }, CheckpointOptions{
		Quiescer: &fakeQuiescer{},
	})
	adjReported := 0
	if adjErr != nil || adjRes.FinalState != StateCheckpointed || !slices.Contains(adjDrv.calls, "Lock") {
		adjReported = 1
	}

	if err := cudatest.Assert(
		cudatest.Planted{
			Site:     "Coordinator.Checkpoint fails closed before Lock when Quiesce fails",
			Reported: plantedReported,
			Ran:      true,
		},
		cudatest.Adjacent{
			Site:     "Coordinator.Checkpoint proceeds to Lock when Quiesce succeeds",
			Reported: adjReported,
			Ran:      true,
		},
	); err != nil {
		t.Fatalf("quiesce liveness controls failed: %v", err)
	}
}
