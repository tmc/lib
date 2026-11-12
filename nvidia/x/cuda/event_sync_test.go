package cuda

import (
	"context"
	"errors"
	"testing"
)

func TestEventSynchronizeIdleSkipsWait(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e := &Event{}
	query := func() (bool, error) { return true, nil }
	// The waiter goroutine runs only wait, so no call means no goroutine.
	wait := func() error {
		t.Error("wait called for a completed event")
		return nil
	}
	if err := e.synchronizeWith(ctx, query, wait); err != nil {
		t.Fatalf("synchronizeWith = %v", err)
	}
	if !e.mu.TryLock() {
		t.Fatal("synchronizeWith retained the event lock")
	}
	e.mu.Unlock()
}

func TestEventSynchronizeWaitResult(t *testing.T) {
	waitErr := errors.New("sticky")
	for _, tt := range []struct {
		name string
		err  error
	}{
		{"complete", nil},
		{"error", waitErr},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			e := &Event{}
			query := func() (bool, error) { return false, nil }
			err := e.synchronizeWith(ctx, query, func() error { return tt.err })
			if !errors.Is(err, tt.err) || (tt.err == nil) != (err == nil) {
				t.Fatalf("synchronizeWith = %v, want %v", err, tt.err)
			}
			if !e.mu.TryLock() {
				t.Fatal("synchronizeWith retained the event lock")
			}
			e.mu.Unlock()
		})
	}
}

func TestEventSynchronizeCancelWhileWaiting(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e := &Event{}
	query := func() (bool, error) { return false, nil }
	started := make(chan struct{})
	release := make(chan struct{})
	returned := make(chan struct{})
	wait := func() error {
		close(started)
		<-release
		close(returned)
		return nil
	}
	go func() {
		<-started
		cancel()
	}()
	if err := e.synchronizeWith(ctx, query, wait); !errors.Is(err, context.Canceled) {
		t.Fatalf("synchronizeWith = %v, want %v", err, context.Canceled)
	}
	// The driver wait has not returned, so Close must still be excluded.
	if e.mu.TryLock() {
		e.mu.Unlock()
		t.Fatal("event lock released before the driver wait returned")
	}
	close(release)
	e.mu.Lock()
	select {
	case <-returned:
	default:
		t.Fatal("event lock acquired before the driver wait returned")
	}
	e.mu.Unlock()
}
