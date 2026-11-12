package testdeadline

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"time"
)

// MaxMargin is the most time [Context] leaves between its deadline and the
// test binary's, for the test to stop its subprocess and report.
const MaxMargin = 10 * time.Second

// MinMargin is the least time [Context] leaves between its deadline and the
// test binary's: a [Command]'s [WaitDelay] and a second to report. With less
// than MinMargin left, the context returned is already done, so a test's
// later subprocesses fail at once instead of outliving the binary.
const MinMargin = WaitDelay + time.Second

// A T is the part of *testing.T that Context uses.
type T interface {
	Helper()
	Context() context.Context
	Deadline() (time.Time, bool)
	Cleanup(func())
}

// Context returns a context derived from t.Context that is canceled when
// the test ends and that times out before t's deadline: a tenth of the time
// remaining before it, but no more than [MaxMargin] and no less than
// [MinMargin]. If the test binary has
// no deadline (go test -timeout 0), the context does not time out.
func Context(t T) context.Context {
	t.Helper()
	dl, ok := t.Deadline()
	if !ok {
		return t.Context()
	}
	margin := max(min(time.Until(dl)/10, MaxMargin), MinMargin)
	ctx, cancel := context.WithDeadlineCause(t.Context(), dl.Add(-margin), &timeoutError{margin})
	t.Cleanup(cancel)
	return ctx
}

// WaitDelay is the WaitDelay of a command made by [Command]: how long its
// Wait waits, once ctx is done and the process killed, for the process's
// children to close its output.
const WaitDelay = time.Second

// Command is like [exec.CommandContext] but sets the command's WaitDelay to
// [WaitDelay]. Killing a process does not kill its children, and a child
// that inherited the process's output keeps the command's Wait from
// returning: nvcc's cicc and ptxas do this, as do a compiler driver's
// linker and a shell's commands. Without WaitDelay, a compile killed at
// the deadline of ctx is still waited for until its children finish.
func Command(ctx context.Context, name string, arg ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, name, arg...)
	cmd.WaitDelay = WaitDelay
	return cmd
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
