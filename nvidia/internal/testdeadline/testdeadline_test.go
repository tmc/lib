package testdeadline

import (
	"context"
	"errors"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// fakeT is a T with a chosen deadline.
type fakeT struct {
	*testing.T
	dl time.Time
	ok bool
}

func (f fakeT) Deadline() (time.Time, bool) { return f.dl, f.ok }

func TestContext(t *testing.T) {
	now := time.Now()
	tests := []struct {
		name   string
		dl     time.Time
		ok     bool
		want   time.Duration // ctx deadline before dl
		noTime bool          // ctx has no deadline
	}{
		{name: "far deadline leaves MaxMargin", dl: now.Add(time.Hour), ok: true, want: MaxMargin},
		{name: "near deadline leaves a tenth", dl: now.Add(40 * time.Second), ok: true, want: 4 * time.Second},
		{name: "nearer deadline leaves MinMargin", dl: now.Add(5 * time.Second), ok: true, want: MinMargin},
		{name: "no deadline", noTime: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := Context(fakeT{t, tt.dl, tt.ok})
			got, ok := ctx.Deadline()
			if tt.noTime {
				if ok {
					t.Fatalf("deadline %v, want none", got)
				}
				return
			}
			if !ok {
				t.Fatal("no deadline")
			}
			if margin := tt.dl.Sub(got); margin > tt.want || margin < tt.want-time.Second {
				t.Fatalf("deadline %v before the test's, want %v", margin, tt.want)
			}
		})
	}
}

// TestContextPastMinMargin checks that a test with less than MinMargin
// left, such as a subtest after one that used up the time, gets a context
// that is already done rather than one a Command would outlive.
func TestContextPastMinMargin(t *testing.T) {
	ctx := Context(fakeT{t, time.Now().Add(MinMargin / 2), true})
	if !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		t.Fatalf("ctx.Err() = %v, want a deadline exceeded", ctx.Err())
	}
	if err := Err(ctx, errors.New("not started")); !strings.Contains(err.Error(), "timed out") {
		t.Fatalf("Err = %v, want a timeout", err)
	}
}

func TestContextCanceledAtCleanup(t *testing.T) {
	var ctx context.Context
	t.Run("sub", func(t *testing.T) {
		ctx = Context(fakeT{t, time.Now().Add(time.Hour), true})
	})
	if ctx.Err() == nil {
		t.Fatal("context outlived its test")
	}
}

func TestErr(t *testing.T) {
	other := errors.New("exit status 1")
	if err := Err(context.Background(), nil); err != nil {
		t.Errorf("Err(nil) = %v", err)
	}
	if err := Err(context.Background(), other); err != other {
		t.Errorf("Err without timeout = %v, want %v", err, other)
	}
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if err := Err(canceled, other); err != other {
		t.Errorf("Err after cancel = %v, want %v", err, other)
	}
}

// TestErrKilledExec checks the case the package exists for: a subprocess
// killed at the deadline reports a timeout, not only the signal.
func TestErrKilledExec(t *testing.T) {
	sleep, err := exec.LookPath("sleep")
	if err != nil {
		t.Skip("no sleep command")
	}
	ctx := Context(fakeT{t, time.Now().Add(MinMargin + time.Second), true})
	runErr := exec.CommandContext(ctx, sleep, "30").Run()
	if runErr == nil {
		t.Fatal("sleep 30 finished before a 1s deadline")
	}
	if strings.Contains(runErr.Error(), "timed out") {
		t.Fatalf("exec error already says timed out: %v", runErr)
	}
	err = Err(ctx, runErr)
	if !strings.Contains(err.Error(), "timed out") || !errors.Is(err, context.DeadlineExceeded) || !errors.Is(err, runErr) {
		t.Fatalf("Err = %v, want a timeout wrapping %v", err, runErr)
	}
}

// TestCommandChildHoldsOutput checks that a command killed at its deadline
// returns while a child it started still holds its output open, as cicc does
// for a killed nvcc.
func TestCommandChildHoldsOutput(t *testing.T) {
	sh, err := exec.LookPath("sh")
	if err != nil {
		t.Skip("no sh command")
	}
	ctx := Context(fakeT{t, time.Now().Add(MinMargin + time.Second), true})
	// The shell runs sleep as a child, not with exec, because a command
	// follows it.
	cmd := Command(ctx, sh, "-c", "sleep 60; echo done")
	start := time.Now()
	out, err := cmd.CombinedOutput()
	if elapsed := time.Since(start); elapsed > 10*time.Second {
		t.Fatalf("CombinedOutput returned after %v, want about %v after the deadline", elapsed.Round(time.Second), WaitDelay)
	}
	if err == nil {
		t.Fatalf("sh finished before its deadline: %s", out)
	}
	if err := Err(ctx, err); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Err = %v, want a timeout", err)
	}
}
