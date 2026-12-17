package cuda

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
)

func TestStreamCleanupDirect(t *testing.T) {
	s := &Stream{}
	called1 := false
	called2 := false

	s.AddCleanup(func() {
		called1 = true
	})
	s.AddCleanup(func() {
		called2 = true
	})

	if called1 || called2 {
		t.Fatal("cleanups ran before drain")
	}

	s.drainCleanups()

	if !called1 || !called2 {
		t.Fatal("drainCleanups failed to execute all registered callbacks")
	}

	// Verify that subsequent drain is a no-op
	called1 = false
	s.drainCleanups()
	if called1 {
		t.Fatal("cleanups should be cleared after first drain")
	}
}

func TestStreamSynchronizeCanceledRetainsCleanups(t *testing.T) {
	for _, tt := range []struct {
		name     string
		deadline bool
		want     error
	}{
		{"canceled", false, context.Canceled},
		{"deadline", true, context.DeadlineExceeded},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			if tt.deadline {
				cancel()
				ctx, cancel = context.WithDeadline(context.Background(), time.Unix(0, 0))
			} else {
				cancel()
			}
			defer cancel()
			s := &Stream{}
			calls := 0
			s.AddCleanup(func() { calls++ })
			if err := s.Synchronize(ctx); !errors.Is(err, tt.want) {
				t.Fatalf("Synchronize = %v, want %v", err, tt.want)
			}
			if calls != 0 || len(s.cleanups) != 1 {
				t.Fatalf("cleanup calls = %d, retained = %d", calls, len(s.cleanups))
			}
			if !s.lifeMu.TryLock() {
				t.Fatal("Synchronize retained lifecycle lock")
			}
			s.lifeMu.Unlock()
			s.drainCleanups()
			s.drainCleanups()
			if calls != 1 {
				t.Fatalf("cleanup calls after drain = %d, want 1", calls)
			}
		})
	}
}

func TestDefaultStream(t *testing.T) {
	d := &Device{}
	s := d.DefaultStream()
	if s == nil {
		t.Fatal("DefaultStream returned nil")
	}
	if got := s.Raw(); got != 0 {
		t.Errorf("default stream handle = %v, want 0 (legacy null stream)", got)
	}
	if s.Device() != d {
		t.Error("default stream is not bound to its device")
	}
	if again := d.DefaultStream(); again != s {
		t.Error("DefaultStream returned a different stream on the second call")
	}

	// The zero Device used by this unit test has no CUDA context, so exercise
	// the cleanup state directly rather than pretending a physical stream
	// synchronization succeeded.
	drained := false
	s.AddCleanup(func() { drained = true })
	s.drainCleanups()
	if !drained {
		t.Error("Close did not drain registered cleanups")
	}
	if d.DefaultStream() != s {
		t.Error("default stream was discarded by Close")
	}
}

func TestStreamSynchronizeIdleSkipsWait(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := &Stream{}
	calls := 0
	s.AddCleanup(func() { calls++ })
	query := func() (bool, error) { return true, nil }
	// The waiter goroutine runs only wait, so no call means no goroutine.
	wait := func(*Stream) error {
		t.Error("wait called for an idle stream")
		return nil
	}
	if err := s.synchronizeWith(ctx, query, wait); err != nil {
		t.Fatalf("synchronizeWith = %v", err)
	}
	if calls != 1 {
		t.Fatalf("cleanup calls = %d, want 1", calls)
	}
	if !s.lifeMu.TryLock() {
		t.Fatal("synchronizeWith retained lifecycle lock")
	}
	s.lifeMu.Unlock()
}

func TestStreamSynchronizeWaitResult(t *testing.T) {
	waitErr := errors.New("sticky")
	for _, tt := range []struct {
		name      string
		err       error
		wantCalls int
	}{
		{"complete", nil, 1},
		{"error", waitErr, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			s := &Stream{}
			calls := 0
			s.AddCleanup(func() { calls++ })
			query := func() (bool, error) { return false, nil }
			wait := func(*Stream) error {
				time.Sleep(time.Millisecond)
				return tt.err
			}
			err := s.synchronizeWith(ctx, query, wait)
			if !errors.Is(err, tt.err) || (tt.err == nil) != (err == nil) {
				t.Fatalf("synchronizeWith = %v, want %v", err, tt.err)
			}
			if calls != tt.wantCalls || len(s.cleanups) != 1-tt.wantCalls {
				t.Fatalf("cleanup calls = %d, retained = %d", calls, len(s.cleanups))
			}
			if !s.lifeMu.TryLock() {
				t.Fatal("synchronizeWith retained lifecycle lock")
			}
			s.lifeMu.Unlock()
		})
	}
}

func TestStreamSynchronizeCancelWhileWaiting(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := &Stream{}
	calls := 0
	s.AddCleanup(func() { calls++ })
	query := func() (bool, error) { return false, nil }
	started := make(chan struct{})
	release := make(chan struct{})
	returned := make(chan struct{})
	wait := func(*Stream) error {
		close(started)
		<-release
		close(returned)
		return nil
	}
	go func() {
		<-started
		cancel()
	}()
	if err := s.synchronizeWith(ctx, query, wait); !errors.Is(err, context.Canceled) {
		t.Fatalf("synchronizeWith = %v, want %v", err, context.Canceled)
	}
	if calls != 0 {
		t.Fatalf("cleanup ran on cancellation: calls = %d", calls)
	}
	// The driver wait has not returned, so the lock must still be held.
	if s.lifeMu.TryLock() {
		s.lifeMu.Unlock()
		t.Fatal("lifecycle lock released before the driver wait returned")
	}
	close(release)
	s.lifeMu.Lock()
	select {
	case <-returned:
	default:
		t.Fatal("lifecycle lock acquired before the driver wait returned")
	}
	if calls != 0 || len(s.cleanups) != 1 {
		t.Fatalf("after wait: cleanup calls = %d, retained = %d", calls, len(s.cleanups))
	}
	s.lifeMu.Unlock()
	if err := s.synchronizeWith(nil, query, func(*Stream) error { return nil }); err != nil {
		t.Fatalf("synchronizeWith after cancel = %v", err)
	}
	if err := s.synchronizeWith(nil, query, func(*Stream) error { return nil }); err != nil {
		t.Fatalf("second synchronizeWith after cancel = %v", err)
	}
	if calls != 1 {
		t.Fatalf("cleanup calls = %d, want 1", calls)
	}
}

func TestStreamSynchronizeDoesNotBlockReaders(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := &Stream{isDefault: true}
	var beforeCleaned bool
	s.AddCleanup(func() { beforeCleaned = true })
	started := make(chan struct{})
	release := make(chan struct{})
	syncDone := make(chan error, 1)
	go func() {
		syncDone <- s.synchronizeWith(ctx, func() (bool, error) { return false, nil }, func(*Stream) error {
			close(started)
			<-release
			return nil
		})
	}()
	<-started

	// WithHandle and AddCleanup must not block while Synchronize waits.
	handleDone := make(chan error, 1)
	go func() {
		handleDone <- s.WithHandle(func(_ driver.Stream) error { return nil })
	}()
	select {
	case err := <-handleDone:
		if err != nil {
			t.Fatalf("WithHandle during Synchronize: %v", err)
		}
	case <-time.After(time.Second):
		close(release)
		t.Fatal("WithHandle blocked while Synchronize was waiting")
	}

	cleanupDone := make(chan struct{})
	var duringCleaned bool
	go func() {
		s.AddCleanup(func() { duringCleaned = true })
		close(cleanupDone)
	}()
	select {
	case <-cleanupDone:
	case <-time.After(time.Second):
		close(release)
		t.Fatal("AddCleanup blocked while Synchronize was waiting")
	}

	// Close (write lock) must still be excluded while Synchronize waits.
	if s.lifeMu.TryLock() {
		s.lifeMu.Unlock()
		close(release)
		t.Fatal("lifeMu.TryLock succeeded while Synchronize was waiting")
	}

	close(release)
	if err := <-syncDone; err != nil {
		t.Fatalf("synchronizeWith: %v", err)
	}
	if !beforeCleaned {
		t.Fatal("cleanup registered before Synchronize did not run")
	}
	if duringCleaned {
		t.Fatal("cleanup registered during Synchronize ran prematurely")
	}
	// A subsequent Synchronize must drain the cleanup registered during the first wait.
	if err := s.synchronizeWith(ctx, func() (bool, error) { return true, nil }, func(*Stream) error { return nil }); err != nil {
		t.Fatalf("second synchronizeWith: %v", err)
	}
	if !duringCleaned {
		t.Fatal("cleanup registered during first Synchronize did not run on subsequent Synchronize")
	}
}

// A canceled context exercises the public entry point without calling the driver.
func TestStreamSynchronizeCanceledAllocs(t *testing.T) {
	s := new(Stream)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	n := testing.AllocsPerRun(1000, func() {
		if err := s.Synchronize(ctx); err != context.Canceled {
			t.Fatalf("Synchronize = %v, want context.Canceled", err)
		}
	})
	if n != 0 {
		t.Errorf("Synchronize allocated %g times, want 0", n)
	}
}

func BenchmarkStreamSynchronizeHost(b *testing.B) {
	s := new(Stream)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	canceled, stop := context.WithCancel(ctx)
	stop()
	b.Run("canceled", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if err := s.Synchronize(canceled); err != context.Canceled {
				b.Fatal(err)
			}
		}
	})
	for _, tt := range []struct {
		name string
		ctx  context.Context
	}{
		{"blocking", context.Background()},
		{"idle", ctx},
	} {
		b.Run(tt.name, func(b *testing.B) {
			query := func() (bool, error) { return true, nil }
			b.ReportAllocs()
			for b.Loop() {
				if err := s.synchronizeWith(tt.ctx, query, stubStreamWait); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func stubStreamWait(*Stream) error { return nil }
