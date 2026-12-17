package cuda

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
)

type streamCleanup struct {
	seq uint64
	fn  func()
}

// Stream represents an asynchronous sequence of GPU commands.
type Stream struct {
	raw        driver.Stream
	device     *Device
	isDefault  bool
	mu         sync.Mutex
	cleanupSeq uint64
	cleanups   []streamCleanup
	lifeMu     sync.RWMutex
	destroyed  bool
}

// Raw returns the underlying driver.Stream handle. The handle is invalid after
// Close. Callers using it directly must serialize that use with Close;
// wrapper methods do this automatically.
func (s *Stream) Raw() driver.Stream {
	return s.raw
}

// WithHandle calls fn with the live driver handle while excluding Close.
// It protects only the host-side call: resources referenced by asynchronous
// work must remain live until the stream completes. The callback must not call
// methods on s. A nil or zero-value Stream is invalid; the default stream
// returned by [Device.DefaultStream] may have handle zero.
func (s *Stream) WithHandle(fn func(driver.Stream) error) error {
	if s == nil {
		return errors.New("cuda: nil stream")
	}
	if fn == nil {
		return errors.New("cuda: nil stream handle function")
	}
	s.lifeMu.RLock()
	defer s.lifeMu.RUnlock()
	if s.destroyed {
		return errors.New("cuda: stream is destroyed")
	}
	if s.raw == 0 && !s.isDefault {
		return errors.New("cuda: invalid stream handle")
	}
	return fn(s.raw)
}

// Device returns the device on which this stream was created.
func (s *Stream) Device() *Device {
	return s.device
}

// AddCleanup registers a host callback to be invoked once the stream is synchronized or destroyed.
// This is used to tie resource lifetimes (such as host memory pins) to stream completion.
//
// Callers must enqueue the GPU work that uses the resource before calling
// AddCleanup. A concurrent Synchronize may otherwise run the cleanup before
// the work is enqueued, releasing the resource while the work still needs it.
func (s *Stream) AddCleanup(fn func()) {
	if fn == nil {
		return
	}
	s.lifeMu.RLock()
	if s.destroyed {
		s.lifeMu.RUnlock()
		fn()
		return
	}
	s.mu.Lock()
	s.cleanupSeq++
	s.cleanups = append(s.cleanups, streamCleanup{seq: s.cleanupSeq, fn: fn})
	s.mu.Unlock()
	s.lifeMu.RUnlock()
}

func (s *Stream) cleanupSnapshot() uint64 {
	s.mu.Lock()
	seq := s.cleanupSeq
	s.mu.Unlock()
	return seq
}

func (s *Stream) drainCleanups() {
	for _, fn := range s.takeCleanups() {
		fn()
	}
}

func (s *Stream) takeCleanups() []func() {
	s.mu.Lock()
	entries := s.cleanups
	s.cleanups = nil
	s.mu.Unlock()
	if len(entries) == 0 {
		return nil
	}
	cleanups := make([]func(), len(entries))
	for i, e := range entries {
		cleanups[i] = e.fn
	}
	return cleanups
}

func (s *Stream) takeCleanupsThrough(maxSeq uint64) []func() {
	s.mu.Lock()
	var due []func()
	var keep []streamCleanup
	for _, e := range s.cleanups {
		if e.seq <= maxSeq {
			due = append(due, e.fn)
		} else {
			keep = append(keep, e)
		}
	}
	s.cleanups = keep
	s.mu.Unlock()
	return due
}

// Query reports whether all previously enqueued operations on the stream have completed.
// It returns true if the stream is idle, or false if work is still pending.
func (s *Stream) Query() (bool, error) {
	s.lifeMu.RLock()
	defer s.lifeMu.RUnlock()
	if s.destroyed {
		return false, errors.New("cuda: stream is destroyed")
	}
	return s.query()
}

func (s *Stream) query() (bool, error) {
	var queryErr error
	err := s.device.WithContext(func() error {
		queryErr = s.raw.Query()
		return nil
	})
	if err != nil {
		return false, err
	}
	err = queryErr
	if err == nil {
		return true, nil
	}
	if errors.Is(err, driver.ErrNotReady) {
		return false, nil
	}
	return false, fmt.Errorf("cuda: query stream: %w", err)
}

// Synchronize waits for operations enqueued on the stream to finish, then runs
// registered cleanup callbacks. A nil context, or one that can never be
// cancelled, waits in the driver without cancellation.
//
// With a cancellable context, Synchronize queries the stream once and, if work
// is pending, waits in the driver on another goroutine, so completion is seen
// as soon as the driver reports it. Cancellation returns the context error
// without waiting for the driver; it does not cancel GPU work or run cleanup
// callbacks. Retained resources must remain live until a later successful
// Synchronize or Close. After a cancelled Synchronize, Close waits until the
// abandoned driver wait returns, that is, until the device work enqueued before
// the cancelled call has finished. Cleanups registered concurrently while
// Synchronize is waiting are retained for a subsequent Synchronize or Close.
// Cancellation cannot interrupt waiting for another stream operation's
// lifecycle lock or cleanup callbacks. If completion is observed before
// cancellation, Synchronize succeeds.
func (s *Stream) Synchronize(ctx context.Context) error {
	return s.synchronizeWith(ctx, s.query, func(s *Stream) error {
		return s.device.WithContext(s.raw.Synchronize)
	})
}

// synchronizeWith implements Synchronize with the driver query and blocking
// wait passed in, so the lock handoff can be tested without a device.
// Bind s to wait only when starting a goroutine so the other paths do
// not allocate a closure.
func (s *Stream) synchronizeWith(ctx context.Context, query func() (bool, error), wait func(*Stream) error) error {
	s.lifeMu.RLock()
	if s.destroyed {
		s.lifeMu.RUnlock()
		return errors.New("cuda: stream is destroyed")
	}
	if ctx == nil || ctx.Done() == nil {
		snap := s.cleanupSnapshot()
		return s.finishSynchronize(wait(s), snap)
	}
	if err := ctx.Err(); err != nil {
		s.lifeMu.RUnlock()
		return err
	}
	snap := s.cleanupSnapshot()
	idle, err := query()
	if err != nil {
		s.lifeMu.RUnlock()
		return err
	}
	if idle {
		return s.finishSynchronize(nil, snap)
	}

	// The waiter owns the lifeMu read lock until the driver returns. On
	// cancellation it releases the lock itself, leaving the cleanups for a
	// later call.
	done, err := waitInDriver(ctx, func() error { return wait(s) }, s.lifeMu.RUnlock)
	if !done {
		return err
	}
	return s.finishSynchronize(err, snap)
}

// finishSynchronize completes a Synchronize holding s.lifeMu.RLock: on success
// it takes cleanups registered at or before snap before releasing the lock and
// runs them after.
func (s *Stream) finishSynchronize(err error, snap uint64) error {
	if err != nil {
		s.lifeMu.RUnlock()
		return fmt.Errorf("cuda: stream synchronize: %w", err)
	}
	cleanups := s.takeCleanupsThrough(snap)
	s.lifeMu.RUnlock()
	for _, fn := range cleanups {
		fn()
	}
	return nil
}

// waitInDriver runs wait on a new goroutine and waits for it or for ctx.
// The caller holds a lock that must stay held until wait returns. If wait
// returns first, or has returned by the time ctx is done, waitInDriver
// reports done with wait's error, and the caller still holds the lock.
// Otherwise it reports ctx.Err() and leaves the lock to the goroutine,
// which calls unlock when wait returns.
func waitInDriver(ctx context.Context, wait func() error, unlock func()) (done bool, err error) {
	result := make(chan error)
	abandoned := make(chan struct{})
	go func() {
		err := wait()
		select {
		case result <- err:
		case <-abandoned:
			unlock()
		}
	}()
	select {
	case err := <-result:
		return true, err
	case <-ctx.Done():
	}
	select {
	case err := <-result:
		return true, err
	default:
		close(abandoned)
		return false, ctx.Err()
	}
}

// WaitEvent makes all future work submitted to the stream wait until the specified event has been recorded.
func (s *Stream) WaitEvent(e *Event) error {
	if e == nil {
		return errors.New("cuda: nil event passed to WaitEvent")
	}
	s.lifeMu.RLock()
	defer s.lifeMu.RUnlock()
	e.mu.RLock()
	defer e.mu.RUnlock()
	if s.destroyed {
		return errors.New("cuda: stream is destroyed")
	}
	if e.destroyed {
		return errors.New("cuda: event is destroyed")
	}
	if err := s.device.WithContext(func() error { return s.raw.WaitEvent(e.raw, 0) }); err != nil {
		return fmt.Errorf("cuda: stream wait event: %w", err)
	}
	return nil
}

// Close waits for all in-flight work on the stream to complete before draining
// registered cleanups and destroying the stream handle. Closing the stream
// returned by [Device.DefaultStream] drains its cleanups but keeps the handle,
// which belongs to the driver rather than to the caller. Repeated calls are safe.
// If destruction succeeds but context restoration fails, Close returns the
// error after marking the stream destroyed and draining its cleanups.
func (s *Stream) Close() error {
	if s == nil {
		return nil
	}
	return s.closeWith(s.device.WithContext,
		func() error { return s.raw.Synchronize() },
		func() error { return s.raw.Close() })
}

// closeWith keeps operation results separate from context restoration errors.
// Callbacks are per-call so lifecycle tests need no driver or global hooks.
func (s *Stream) closeWith(run func(func() error) error, synchronize, destroy func() error) error {
	s.lifeMu.Lock()
	if s.destroyed {
		s.lifeMu.Unlock()
		return nil
	}
	if !s.isDefault && s.raw == 0 && s.device == nil {
		s.destroyed = true
		s.lifeMu.Unlock()
		return nil
	}
	// Do not release host pinners unless completion was established.
	if err := run(synchronize); err != nil {
		s.lifeMu.Unlock()
		return fmt.Errorf("cuda: stream synchronize before destroy: %w", err)
	}
	if s.isDefault {
		cleanups := s.takeCleanups()
		s.lifeMu.Unlock()
		for _, fn := range cleanups {
			fn()
		}
		return nil
	}
	err := run(func() error {
		if err := destroy(); err != nil {
			return err
		}
		s.destroyed = true
		return nil
	})
	if err != nil && !s.destroyed {
		s.lifeMu.Unlock()
		return fmt.Errorf("cuda: stream destroy: %w", err)
	}
	cleanups := s.takeCleanups()
	s.lifeMu.Unlock()
	for _, fn := range cleanups {
		fn()
	}
	if err != nil {
		return fmt.Errorf("cuda: stream destroy: %w", err)
	}
	return nil
}
