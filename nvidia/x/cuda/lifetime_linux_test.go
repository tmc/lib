//go:build linux

package cuda_test

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

func TestConcurrentWithContextAndClose(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for range 100 {
				if err := dev.WithContext(func() error { return nil }); err != nil {
					return
				}
			}
		}()
	}
	close(start)
	if err := dev.Close(); err != nil {
		t.Fatal(err)
	}
	wg.Wait()
	if err := dev.WithContext(func() error { return nil }); err == nil {
		t.Fatal("WithContext succeeded after Close")
	}
	if err := dev.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

// TestNestedWithContextDuringClose nests a WithContext inside another while
// a Close is waiting. A reader-writer lock deadlocks here: the nested read
// queues behind the waiting Close, which waits for the outer read.
func TestNestedWithContextDuringClose(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	entered := make(chan struct{})
	resume := make(chan struct{})
	outer := make(chan error, 1)
	go func() {
		outer <- dev.WithContext(func() error {
			close(entered)
			<-resume
			return dev.WithContext(func() error { return nil })
		})
	}()
	<-entered
	closed := make(chan error, 1)
	go func() { closed <- dev.Close() }()
	// Give Close time to start waiting for the outer use.
	time.Sleep(100 * time.Millisecond)
	select {
	case err := <-closed:
		t.Fatalf("Close returned during a use of the context: %v", err)
	default:
	}
	close(resume)
	select {
	case err := <-outer:
		if err != nil {
			t.Fatalf("nested WithContext: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("nested WithContext blocked behind a pending Close")
	}
	select {
	case err := <-closed:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not return after the use ended")
	}
	if err := dev.WithContext(func() error { return nil }); err == nil {
		t.Fatal("WithContext succeeded after Close")
	}
}

// TestNestedContextRunDuringRelease is TestNestedWithContextDuringClose for
// a Context a caller holds from PrimaryContext: Run nests inside Run while
// Release waits.
func TestNestedContextRunDuringRelease(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	ctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	resume := make(chan struct{})
	outer := make(chan error, 1)
	go func() {
		outer <- ctx.Run(func() error {
			close(entered)
			<-resume
			return ctx.Run(func() error { return nil })
		})
	}()
	<-entered
	released := make(chan error, 1)
	go func() { released <- ctx.Release() }()
	// Give Release time to start waiting for the outer Run.
	time.Sleep(100 * time.Millisecond)
	select {
	case err := <-released:
		t.Fatalf("Release returned during a Run: %v", err)
	default:
	}
	close(resume)
	select {
	case err := <-outer:
		if err != nil {
			t.Fatalf("nested Run: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("nested Run blocked behind a pending Release")
	}
	select {
	case err := <-released:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Release did not return after the Run ended")
	}
	if err := ctx.Run(func() error { return nil }); err == nil {
		t.Fatal("Run succeeded after Release")
	}
}

func TestStreamOperationSerializedWithClose(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	var streamOwner *cuda.TestOwner
	stream, err := dev.NewStream()
	if stream != nil {
		streamOwner = owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	release := make(chan struct{})
	releaseOnce := sync.OnceFunc(func() { close(release) })
	stream.AddCleanup(func() {
		close(entered)
		<-release
	})
	destroyDone := make(chan error, 1)
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		destroyDone <- streamOwner.Close()
	}()
	// On every path, unblock the callback and let Close finish before
	// cleanup sweeps the owners.
	defer func() {
		releaseOnce()
		<-closed
	}()
	<-entered
	queryDone := make(chan error, 1)
	go func() {
		_, err := stream.Query()
		queryDone <- err
	}()
	ctx := testdeadline.Context(t)
	select {
	case err := <-queryDone:
		if err == nil {
			t.Fatal("Query crossed concurrent Close")
		}
	case <-ctx.Done():
		t.Fatalf("Query remained blocked during cleanup callback: %v", context.Cause(ctx))
	}
	releaseOnce()
	if err := <-destroyDone; err != nil {
		t.Fatal(err)
	}
}

func TestWithHandleExcludesClose(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	var streamOwner *cuda.TestOwner
	stream, err := dev.NewStream()
	if stream != nil {
		streamOwner = owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	release := make(chan struct{})
	submitDone := make(chan error, 1)
	go func() {
		submitDone <- stream.WithHandle(func(driver.Stream) error {
			close(entered)
			<-release
			return nil
		})
	}()
	<-entered
	destroyDone := make(chan error, 1)
	go func() { destroyDone <- streamOwner.Close() }()
	select {
	case err := <-destroyDone:
		t.Fatalf("Close crossed live-handle submission: %v", err)
	default:
	}
	close(release)
	if err := <-submitDone; err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	select {
	case err := <-destroyDone:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatalf("Close remained blocked after submission returned: %v", context.Cause(ctx))
	}
	if err := stream.WithHandle(func(driver.Stream) error { return nil }); err == nil {
		t.Fatal("WithHandle succeeded after Close")
	}
}

func TestEventOperationsAfterCloseFail(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	var eventOwner *cuda.TestOwner
	event, err := dev.NewEvent()
	if event != nil {
		eventOwner = owners.Add("event", event.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := eventOwner.Close(); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		do   func() error
	}{
		{"record", func() error { return event.Record(stream) }},
		{"query", func() error { _, err := event.Query(); return err }},
		{"synchronize", func() error { return event.Synchronize(context.Background()) }},
		{"elapsed", func() error { _, err := event.ElapsedSince(event); return err }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.do(); err == nil {
				t.Fatal("operation after Close succeeded")
			}
		})
	}
}

func TestEventQuerySerializedWithClose(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	var eventOwner *cuda.TestOwner
	event, err := dev.NewEvent()
	if event != nil {
		eventOwner = owners.Add("event", event.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := event.Record(stream); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		t.Fatal(err)
	}
	start := make(chan struct{})
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		<-start
		for {
			select {
			case <-stop:
				return
			default:
			}
			if _, err := event.Query(); err != nil {
				return
			}
		}
	}()
	// A failed Close leaves the event live; stop the loop rather than
	// let it query until the process exits.
	defer func() {
		close(stop)
		<-done
	}()
	close(start)
	if err := eventOwner.Close(); err != nil {
		t.Fatal(err)
	}
	<-done
}

func TestContextRunRestoresCurrent(t *testing.T) {
	// The current context is per thread, so the checks below read the one
	// Run restored only while this goroutine stays on the same thread.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev := cudatest.RequireDevice(t)
	defer dev.Close()
	ctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Release()

	defer driver.Context(0).SetCurrent()
	if err := driver.Context(0).SetCurrent(); err != nil {
		t.Fatal(err)
	}
	if err := ctx.Run(func() error {
		current, err := driver.CtxGetCurrent()
		if err != nil {
			return err
		}
		if current != ctx.Raw() {
			t.Errorf("current context = %v, want %v", current, ctx.Raw())
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	current, err := driver.CtxGetCurrent()
	if err != nil {
		t.Fatal(err)
	}
	if current != 0 {
		t.Fatalf("current context after Run = %v, want none", current)
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("Run callback did not panic")
			}
		}()
		_ = ctx.Run(func() error { panic("sentinel") })
	}()
	current, err = driver.CtxGetCurrent()
	if err != nil {
		t.Fatal(err)
	}
	if current != 0 {
		t.Fatalf("current context after panic = %v, want none", current)
	}
}

func TestContextRunRestoresChangedCurrent(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev := cudatest.RequireDevice(t)
	defer dev.Close()
	ctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Release()
	previous, err := driver.CtxGetCurrent()
	if err != nil {
		t.Fatal(err)
	}
	defer previous.SetCurrent()
	sentinel := errors.New("callback error")
	for _, panicCallback := range []bool{false, true} {
		if err := ctx.Raw().SetCurrent(); err != nil {
			t.Fatal(err)
		}
		func() {
			if panicCallback {
				defer func() {
					if got := recover(); got != sentinel {
						t.Errorf("panic = %v, want %v", got, sentinel)
					}
				}()
			}
			err := ctx.Run(func() error {
				if err := driver.Context(0).SetCurrent(); err != nil {
					return err
				}
				if panicCallback {
					panic(sentinel)
				}
				return sentinel
			})
			if !errors.Is(err, sentinel) {
				t.Errorf("Run error = %v, want %v", err, sentinel)
			}
		}()
		current, err := driver.CtxGetCurrent()
		if err != nil {
			t.Fatal(err)
		}
		if current != ctx.Raw() {
			t.Fatalf("current context = %v, want restored %v", current, ctx.Raw())
		}
	}
}

func TestRepeatedRelease(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	devOwner := owners.Add("device", dev.Close)
	ctx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	ctxOwner := owners.Add("context", ctx.Release)
	var streamOwner, eventOwner *cuda.TestOwner
	stream, err := dev.NewStream()
	if stream != nil {
		streamOwner = owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	event, err := dev.NewEvent()
	if event != nil {
		eventOwner = owners.Add("event", event.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := event.Record(stream); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		t.Fatal(err)
	}

	// The first release goes through the owner so cleanup does not repeat
	// it. A failed release stops the sequence: later entries depend on it.
	tests := []struct {
		name    string
		owner   *cuda.TestOwner
		release func() error
	}{
		{"event", eventOwner, event.Close},
		{"stream", streamOwner, stream.Close},
		{"context", ctxOwner, ctx.Release},
		{"device", devOwner, dev.Close},
	}
	for _, tt := range tests {
		ok := t.Run(tt.name, func(t *testing.T) {
			if err := tt.owner.Close(); err != nil {
				t.Fatalf("first release: %v", err)
			}
			if err := tt.release(); err != nil {
				t.Fatalf("second release: %v", err)
			}
		})
		if !ok {
			break
		}
	}
}
