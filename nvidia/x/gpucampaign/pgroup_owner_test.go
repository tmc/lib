//go:build unix

package gpucampaign

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

func TestGroupOwnerOrdering(t *testing.T) {
	tests := []struct {
		name        string
		cancel      bool
		exited      bool
		interrupt   bool
		observeErr  error
		signalErr   error
		waitErr     error
		releaseErr  error
		wantKills   int
		wantWaits   int
		wantRelease int
		unknown     bool
	}{
		{name: "normal exit", exited: true, wantWaits: 1},
		{name: "EINTR then normal exit", exited: true, interrupt: true, wantWaits: 1},
		{name: "cancellation", cancel: true, wantKills: 1, wantWaits: 1},
		{name: "exit and cancellation both ready", cancel: true, exited: true, wantKills: 1, wantWaits: 1},
		{name: "EINTR and cancellation", cancel: true, interrupt: true, wantKills: 1, wantWaits: 1},
		{name: "ECHILD", cancel: true, observeErr: syscall.ECHILD, wantRelease: 1, unknown: true},
		{name: "observer unsupported", cancel: true, observeErr: syscall.ENOSYS, wantRelease: 1, unknown: true},
		{name: "observer permission", observeErr: syscall.EPERM, wantRelease: 1, unknown: true},
		{name: "release failure", observeErr: syscall.ECHILD, releaseErr: io.ErrClosedPipe, wantRelease: 1, unknown: true},
		{name: "failed group signal", cancel: true, signalErr: syscall.EPERM, wantKills: 1, wantWaits: 1, unknown: true},
		{name: "missing group signal", cancel: true, signalErr: syscall.ESRCH, wantKills: 1, wantWaits: 1, unknown: true},
		{name: "wait lost ownership", exited: true, waitErr: syscall.ECHILD, wantWaits: 1, wantRelease: 1, unknown: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if tt.cancel {
				cancel()
			}
			exited, reaped, signaling := tt.exited, false, false
			observes, kills, waits, released := 0, 0, 0, 0
			owner := groupOwner{pid: 731}
			owner.observe = func() (bool, error) {
				observes++
				if tt.interrupt && observes == 1 {
					return false, syscall.EINTR
				}
				return exited, tt.observeErr
			}
			owner.kill = func() error {
				if reaped {
					t.Fatal("group signal after reap")
				}
				signaling = true
				kills++
				exited = true // Even a failed signal may race a natural exit.
				signaling = false
				return tt.signalErr
			}
			owner.wait = func() error {
				if signaling || reaped || !exited {
					t.Fatal("wait before cancellation quiescence, twice, or before exit")
				}
				reaped = true
				waits++
				cancel() // Must not wake another raw-group canceller.
				return tt.waitErr
			}
			owner.release = func() error { released++; return tt.releaseErr }
			err, _ := owner.finish(ctx, 50*time.Millisecond)
			if errors.Is(err, errGroupUnconfirmed) != tt.unknown {
				t.Fatalf("finish error = %v, want unknown=%v", err, tt.unknown)
			}
			if kills != tt.wantKills || waits != tt.wantWaits || released != tt.wantRelease {
				t.Fatalf("kills/waits/releases = %d/%d/%d, want %d/%d/%d", kills, waits, released, tt.wantKills, tt.wantWaits, tt.wantRelease)
			}
			for _, want := range []error{tt.observeErr, tt.signalErr, tt.waitErr, tt.releaseErr} {
				if want != nil && !errors.Is(err, want) {
					t.Errorf("finish error %v lost primary %v", err, want)
				}
			}
		})
	}
}

func TestGroupOwnerUnknownThenSoleLateReap(t *testing.T) {
	for _, signalErr := range []error{nil, syscall.EPERM} {
		t.Run(fmt.Sprint(signalErr), func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			var exited atomic.Bool
			var kills, waits atomic.Int32
			reaped := make(chan struct{})
			owner := groupOwner{pid: 731,
				observe: func() (bool, error) { return exited.Load(), nil },
				kill:    func() error { kills.Add(1); return signalErr },
				wait:    func() error { waits.Add(1); close(reaped); return nil },
				release: func() error { t.Error("unexpected release"); return nil },
			}
			started := time.Now()
			err, deadline := owner.finish(ctx, 10*time.Millisecond)
			if !errors.Is(err, errGroupUnconfirmed) || time.Since(started) > time.Second || time.Now().Before(deadline) {
				t.Fatalf("finish = %v, deadline %v, elapsed %v", err, deadline, time.Since(started))
			}
			exited.Store(true)
			select {
			case <-reaped:
			case <-time.After(time.Second):
				t.Fatal("late child was not reaped")
			}
			if kills.Load() != 1 || waits.Load() != 1 {
				t.Fatalf("kills/waits = %d/%d", kills.Load(), waits.Load())
			}
		})
	}
}

func TestGroupOwnerInterruptedUntilBound(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	var failed atomic.Bool
	released := make(chan struct{})
	owner := groupOwner{pid: 731,
		observe: func() (bool, error) {
			if failed.Load() {
				return false, syscall.ECHILD
			}
			return false, syscall.EINTR
		},
		kill:    func() error { t.Error("signal without a valid observation"); return nil },
		wait:    func() error { t.Error("wait without exit observation"); return nil },
		release: func() error { close(released); return nil },
	}
	err, _ := owner.finish(ctx, 10*time.Millisecond)
	if !errors.Is(err, errGroupUnconfirmed) {
		t.Fatal(err)
	}
	failed.Store(true)
	select {
	case <-released:
	case <-time.After(time.Second):
		t.Fatal("late failed observer did not release")
	}
}

func TestGroupOwnerUnknownStopsGPUDespiteHealthyProbe(t *testing.T) {
	r := NewRunner(time.Minute)
	r.Health = func(context.Context) error { return nil }
	if !r.latchProcessError(errors.Join(context.Canceled, errGroupUnconfirmed)) {
		t.Fatal("unknown cleanup not latched")
	}
	got := r.Run(context.Background(), Phase{Name: "next GPU", Argv: []string{"must-not-start"}, Cap: time.Second, GPU: true})
	if got.Status != NotRun || r.Lost() == "" {
		t.Fatalf("next GPU = %+v, lost %q", got, r.Lost())
	}
	if NewRunner(time.Minute).latchProcessError(errors.New("ordinary phase failure")) {
		t.Fatal("ordinary phase error marked as unknown cleanup")
	}
}

type testCloser struct{ closed bool }

func (c *testCloser) Close() error { c.closed = true; return nil }

func TestGroupOutputDrainBound(t *testing.T) {
	tests := []struct {
		name  string
		ready bool
		err   error
	}{
		{"complete", true, nil},
		{"writer error", true, io.ErrShortWrite},
		{"residual inherited pipe", false, exec.ErrWaitDelay},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			done := make(chan error, 1)
			if tt.ready {
				done <- tt.err
			}
			reader := new(testCloser)
			err := drainGroupOutput(reader, done, time.Now().Add(5*time.Millisecond))
			if !errors.Is(err, tt.err) || reader.closed == tt.ready {
				t.Fatalf("drain error = %v, closed %v", err, reader.closed)
			}
		})
	}
}

func TestGroupBoundedOutputSnapshot(t *testing.T) {
	buf := &boundedBuffer{max: 1024}
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 1024; i++ {
			_, _ = buf.Write([]byte("raw output\n"))
		}
	}()
	for i := 0; i < 1024; i++ {
		snapshot, _ := buf.snapshot()
		if len(snapshot) > 1024 {
			t.Fatal("unbounded snapshot")
		}
	}
	wg.Wait()
	first, truncated := buf.snapshot()
	if !truncated {
		t.Fatal("overflowing output not marked truncated")
	}
	first[0] = '!'
	second, _ := buf.snapshot()
	if second[0] == '!' {
		t.Fatal("snapshot aliases a buffer that may still be written")
	}
}

func TestGroupOwnerCancellationDuringReapNeverSignalsLater(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	kills, waits := 0, 0
	owner := groupOwner{pid: 731,
		observe: func() (bool, error) { return true, nil },
		kill:    func() error { kills++; return nil },
		wait:    func() error { waits++; cancel(); return nil },
		release: func() error { t.Error("unexpected release"); return nil },
	}
	if err, _ := owner.finish(ctx, time.Millisecond); err != nil {
		t.Fatal(err)
	}
	if kills != 0 || waits != 1 {
		t.Fatalf("kills/waits = %d/%d", kills, waits)
	}
}

func TestGroupOwnerLateObservationAllowsOnlyOwnedCleanup(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	var exited atomic.Bool
	var kills atomic.Int32
	done := make(chan struct{})
	owner := groupOwner{pid: 731,
		observe: func() (bool, error) {
			if !exited.Load() {
				time.Sleep(15 * time.Millisecond)
			}
			return exited.Load(), nil
		},
		kill:    func() error { kills.Add(1); return nil },
		wait:    func() error { close(done); return nil },
		release: func() error { t.Error("unexpected release"); return nil },
	}
	err, _ := owner.finish(ctx, time.Millisecond)
	if !errors.Is(err, errGroupUnconfirmed) || !errors.Is(err, context.Canceled) || kills.Load() != 1 {
		t.Fatalf("error %v, kills %d", err, kills.Load())
	}
	exited.Store(true)
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("late reaper did not finish")
	}
}

func TestGroupOwnerKeepsExitError(t *testing.T) {
	original := &exec.ExitError{}
	owner := groupOwner{pid: 731,
		observe: func() (bool, error) { return true, nil },
		kill:    func() error { t.Error("unexpected signal"); return nil },
		wait:    func() error { return original },
		release: func() error { t.Error("unexpected release"); return nil },
	}
	err, _ := owner.finish(context.Background(), time.Millisecond)
	var actual *exec.ExitError
	if !errors.As(err, &actual) || actual != original || errors.Is(err, errGroupUnconfirmed) {
		t.Fatal("exit error was replaced or misclassified")
	}
}

func TestGroupOutputUsesExistingDeadline(t *testing.T) {
	reader := new(testCloser)
	started := time.Now()
	err := drainGroupOutput(reader, make(chan error), started.Add(-time.Second))
	if !errors.Is(err, exec.ErrWaitDelay) || !reader.closed || time.Since(started) > 100*time.Millisecond {
		t.Fatalf("drain = %v, closed %v, elapsed %v", err, reader.closed, time.Since(started))
	}
}

func TestGroupOwnerRejectsOldCallbackSchedule(t *testing.T) {
	late := errors.New("fake group signal after reap")
	for _, old := range []bool{true, false} {
		t.Run(fmt.Sprint("old=", old), func(t *testing.T) {
			reaped := false
			kills := 0
			kill := func() error {
				kills++
				if reaped {
					return late
				}
				return nil
			}
			wait := func() error { reaped = true; return nil }
			if old {
				// Source-bound old callback's fake signal operation after the
				// permitted Wait-before-watcher interleaving. No OS calls.
				_ = wait()
				if !errors.Is(kill(), late) {
					t.Fatal("old schedule did not discriminate")
				}
			} else {
				ctx, cancel := context.WithCancel(context.Background())
				cancel()
				owner := groupOwner{pid: 731, observe: func() (bool, error) { return true, nil }, kill: kill,
					wait: wait, release: func() error { t.Fatal("unexpected release"); return nil }}
				err, _ := owner.finish(ctx, time.Second)
				if errors.Is(err, late) || errors.Is(err, errGroupUnconfirmed) || kills != 1 || !reaped {
					t.Fatalf("new ordering error %v, kills %d, reaped %v", err, kills, reaped)
				}
			}
		})
	}
}

func TestGroupOwnerCancellationDuringObserverError(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	owner := groupOwner{pid: 731,
		observe: func() (bool, error) { cancel(); return false, syscall.ECHILD },
		kill:    func() error { t.Error("unproved group signal"); return nil },
		wait:    func() error { t.Error("wait after ECHILD"); return nil },
		release: func() error { return nil },
	}
	err, _ := owner.finish(ctx, time.Second)
	if !errors.Is(err, context.Canceled) || !errors.Is(err, syscall.ECHILD) || !errors.Is(err, errGroupUnconfirmed) {
		t.Fatal(err)
	}
}

func TestGroupCommandEnvironment(t *testing.T) {
	dir := t.TempDir()
	cmd := exec.Command("not-executed")
	cmd.Dir = dir
	cmd.Env = []string{"A=one", "A=two", "ODD", "PWD=explicit"}
	got, err := commandEnvironment(cmd)
	if err != nil || !reflect.DeepEqual(got, cmd.Environ()) {
		t.Fatalf("environment %q: %v", got, err)
	}
	cmd.Env = []string{"OK=one", "BAD=has\x00nul"}
	if _, err := commandEnvironment(cmd); err == nil || !strings.Contains(err.Error(), "NUL") {
		t.Fatal("invalid original environment admitted")
	}
	cmd.Env = nil
	got, err = commandEnvironment(cmd)
	if err != nil {
		t.Fatal(err)
	}
	pwd, _ := filepath.Abs(dir)
	found := false
	for _, v := range got {
		found = found || v == "PWD="+pwd
	}
	if !found {
		t.Fatal("implicit PWD changed")
	}
}

func TestGroupOwnerObserverFailsAfterSignal(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	observes, kills, waits, releases := 0, 0, 0, 0
	owner := groupOwner{pid: 731,
		observe: func() (bool, error) {
			observes++
			if observes == 1 {
				return false, nil
			}
			return false, syscall.ECHILD
		},
		kill:    func() error { kills++; return nil },
		wait:    func() error { waits++; return nil },
		release: func() error { releases++; return nil },
	}
	err, _ := owner.finish(ctx, time.Second)
	if !errors.Is(err, errGroupUnconfirmed) || !errors.Is(err, syscall.ECHILD) || !errors.Is(err, context.Canceled) || kills != 1 || waits != 0 || releases != 1 {
		t.Fatalf("error %v, kills/waits/releases %d/%d/%d", err, kills, waits, releases)
	}
}
