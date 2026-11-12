package cudamega

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// ErrTileRunning reports a wait for the background tile that ended, by
// its context, while the tile's launch was still running on the device.
// The error also matches the context's error. The launch is left
// running: its memory must not be freed until a later wait succeeds.
var ErrTileRunning = errors.New("cudamega: background tile still running")

// pollDone calls done until it reports true or fails, sleeping between
// calls with a backoff from 50 µs to 5 ms. When ctx ends first, it
// returns an error matching both [ErrTileRunning] and ctx.Err(). done
// must not block: it is a query, such as cuEventQuery, not a
// synchronize.
func pollDone(ctx context.Context, done func() (bool, error)) error {
	const maxBackoff = 5 * time.Millisecond
	backoff := 50 * time.Microsecond
	timer := time.NewTimer(0)
	defer timer.Stop()
	<-timer.C
	for {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("%w: %w", ErrTileRunning, err)
		}
		ok, err := done()
		if err != nil {
			return err
		}
		if ok {
			return nil
		}
		timer.Reset(backoff)
		select {
		case <-ctx.Done():
			return fmt.Errorf("%w: %w", ErrTileRunning, ctx.Err())
		case <-timer.C:
		}
		backoff = min(2*backoff, maxBackoff)
	}
}
