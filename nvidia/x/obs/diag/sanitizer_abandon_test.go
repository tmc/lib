package diag

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

// TestAwaitExitBounded checks that the wait after SIGKILL gives up on a
// process that never exits, such as one blocked in a driver call, rather
// than blocking its caller forever.
func TestAwaitExitBounded(t *testing.T) {
	never := make(chan error)
	result := make(chan bool, 1)
	go func() { result <- awaitExit(never, 50*time.Millisecond) }()
	select {
	case ok := <-result:
		if ok {
			t.Fatal("awaitExit reported an exit that never happened")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("awaitExit did not return for a process that never exits")
	}

	exited := make(chan error, 1)
	exited <- nil
	if !awaitExit(exited, time.Minute) {
		t.Fatal("awaitExit missed an exit")
	}
}

// stuckWriter blocks every Write until release is closed, holding the
// copying goroutine of exec.Cmd.Wait inside it.
type stuckWriter struct {
	once    sync.Once
	entered chan struct{}
	release chan struct{}
}

func (w *stuckWriter) Write(p []byte) (int, error) {
	w.once.Do(func() { close(w.entered) })
	<-w.release
	return len(p), nil
}

// TestRunSanitizerAbandoned drives runs to abandonment: Wait cannot return
// while the output copy is stuck in the caller's writer. The exit status
// must be reported unknown, not read from the ProcessState that the still
// running Wait sets; -race reports that read as well.
func TestRunSanitizerAbandoned(t *testing.T) {
	for _, tt := range []struct {
		name string
		env  string
	}{
		// The tool is killed on cancellation and Wait reaps it.
		{"killed", fakeSleep + "=5m"},
		// The tool exits with a status of its own before cancellation, so
		// an unsynchronized read would find 7 rather than -1.
		{"exited", fakeExit + "=7"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			w := &stuckWriter{entered: make(chan struct{}), release: make(chan struct{})}
			t.Cleanup(func() { close(w.release) })
			cfg := baseConfig(t)
			cfg.Stdout = w
			cfg.KillDelay = 100 * time.Millisecond
			cfg.Timeout = time.Minute
			cfg.Env = fixtureEnv(fakeReport+"="+cleanReport, fakeStdout+"=output", tt.env)

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			go func() {
				select {
				case <-w.entered:
					cancel()
				case <-ctx.Done():
				}
			}()
			res, err := RunSanitizer(ctx, cfg, "/nonexistent/app-under-test")
			if err != nil {
				t.Fatalf("RunSanitizer: %v", err)
			}
			if !errors.Is(res.Err, errAbandoned) || !errors.Is(res.Err, context.Canceled) {
				t.Fatalf("Err = %v, want cancellation and abandonment", res.Err)
			}
			if res.Outcome != OutcomeToolFailure {
				t.Errorf("Outcome = %v, want %v", res.Outcome, OutcomeToolFailure)
			}
			if res.ExitCode != -1 {
				t.Errorf("ExitCode = %d, want -1 (unknown)", res.ExitCode)
			}
		})
	}
}
