package testdeadline

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// MaxMargin is the most time [Context] leaves between its deadline and the
// test binary's, for the test to stop its subprocess and report.
const MaxMargin = 10 * time.Second

// A T is the part of *testing.T that Context uses.
type T interface {
	Helper()
	Context() context.Context
	Deadline() (time.Time, bool)
	Cleanup(func())
}

// Context returns a context derived from t.Context that is canceled when
// the test ends and that times out before t's deadline: a tenth of the time
// remaining before it, but no more than [MaxMargin]. If the test binary has
// no deadline (go test -timeout 0), the context does not time out.
func Context(t T) context.Context {
	t.Helper()
	dl, ok := t.Deadline()
	if !ok {
		return t.Context()
	}
	margin := min(time.Until(dl)/10, MaxMargin)
	ctx, cancel := context.WithDeadlineCause(t.Context(), dl.Add(-margin), &timeoutError{margin})
	t.Cleanup(cancel)
	return ctx
}

// Err returns err unchanged unless ctx has timed out, in which case it
// returns an error that says so and wraps both [context.DeadlineExceeded]
// and err. A subprocess killed by its context fails with only the signal
// that killed it; Err is how its test says it timed out.
func Err(ctx context.Context, err error) error {
	if err == nil || !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return err
	}
	return fmt.Errorf("%w: %w", context.Cause(ctx), err)
}

type timeoutError struct {
	margin time.Duration
}

func (e *timeoutError) Error() string {
	return fmt.Sprintf("timed out %v before the go test deadline", e.margin.Round(time.Millisecond))
}

func (e *timeoutError) Unwrap() error { return context.DeadlineExceeded }
