package cuda

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/driver"
)

// StreamCompletion tracks asynchronous execution on a [Stream] and owns
// borrowed resource release callbacks until a stream drain succeeds.
//
// The zero value represents a completed operation.
type StreamCompletion struct {
	state *streamCompletionState
}

type streamCompletionState struct {
	mu       sync.Mutex
	done     atomic.Bool
	wait     func(context.Context) error
	releases []func()
	once     sync.Once
}

func (s *streamCompletionState) complete() {
	s.once.Do(func() {
		for _, rel := range s.releases {
			if rel != nil {
				rel()
			}
		}
		s.releases = nil
		s.done.Store(true)
	})
}

// NewStreamCompletion adopts releases for work already queued on stream.
// Wait synchronizes the whole stream; it does not record an event or submit
// work. Cancellation or a drain error retains every release for a later Wait.
// After a successful drain, releases run exactly once.
//
// The caller must keep the device, stream, and queued resources live until Wait
// succeeds, and exclude concurrent Close or further use of borrowed resources.
// A release must not call methods on this completion. The callback list is
// copied; the callbacks themselves remain the caller's responsibility.
// On error no callback is adopted or called, so the caller still owns the
// resources and their drain responsibility.
func NewStreamCompletion(stream *Stream, releases ...func()) (*StreamCompletion, error) {
	if stream == nil || stream.Device() == nil {
		return nil, fmt.Errorf("cuda: stream has no device")
	}
	if err := stream.WithHandle(func(driver.Stream) error { return nil }); err != nil {
		return nil, fmt.Errorf("cuda: adopt stream: %w", err)
	}
	owned := append([]func(){}, releases...)
	return &StreamCompletion{
		state: &streamCompletionState{
			wait:     stream.Synchronize,
			releases: owned,
		},
	}, nil
}

// Done reports whether a successful native drain has been observed. It does
// not poll the device; work may have finished before Wait observes it.
func (c *StreamCompletion) Done() bool {
	if c == nil || c.state == nil {
		return true
	}
	return c.state.done.Load()
}

// Wait waits for queued GPU work to complete and releases borrowed leases.
// Cancellation or a native wait error stops only the host wait and retains
// every release callback for a subsequent Wait or Close.
func (c *StreamCompletion) Wait(ctx context.Context) error {
	if c == nil || c.state == nil {
		return nil
	}
	s := c.state
	s.mu.Lock()
	defer s.mu.Unlock()

	if !s.done.Load() {
		if s.wait != nil {
			if err := s.wait(ctx); err != nil {
				return fmt.Errorf("cuda: wait stream completion: %w", err)
			}
		}
		s.complete()
	}
	return nil
}

// Close waits without cancellation and releases borrowed leases.
// It is safe to call repeatedly or concurrently with Wait.
func (c *StreamCompletion) Close() error {
	return c.Wait(nil)
}
