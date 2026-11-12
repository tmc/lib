package cuda

import (
	"context"
	"errors"
	"time"
)

// SynchronizeBackoff is the cancellable Stream.Synchronize wait that polled
// with a 50us doubling backoff capped at 5ms, kept as the positive control
// for the wait latency comparison in stream_wait_linux_test.go.
var SynchronizeBackoff = (*Stream).synchronizeBackoff

func (s *Stream) synchronizeBackoff(ctx context.Context) error {
	s.lifeMu.Lock()
	if s.destroyed {
		s.lifeMu.Unlock()
		return errors.New("cuda: stream is destroyed")
	}
	if err := ctx.Err(); err != nil {
		s.lifeMu.Unlock()
		return err
	}
	backoff := 50 * time.Microsecond
	maxBackoff := 5 * time.Millisecond
	for {
		idle, err := s.query()
		if err != nil {
			s.lifeMu.Unlock()
			return err
		}
		if idle {
			cleanups := s.takeCleanups()
			s.lifeMu.Unlock()
			for _, fn := range cleanups {
				fn()
			}
			return nil
		}
		select {
		case <-ctx.Done():
			s.lifeMu.Unlock()
			return ctx.Err()
		case <-time.After(backoff):
			backoff *= 2
			if backoff > maxBackoff {
				backoff = maxBackoff
			}
		}
	}
}
