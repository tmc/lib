//go:build darwin || linux

package lock

import (
	"errors"
	"os"
	"runtime"
	"testing"
	"time"
)

// TestReleaseWaitsAtPollInterval checks that Release retries a busy namespace
// guard at the shorter of the handle's poll interval and DefaultPollInterval.
// Contenders polling the guard every millisecond otherwise starve a release
// for whole multiples of DefaultPollInterval, and a handle with a long poll
// must not release more slowly than the default.
func TestReleaseWaitsAtPollInterval(t *testing.T) {
	const hold = 50 * time.Millisecond
	tests := []struct {
		name  string
		poll  time.Duration
		limit time.Duration
	}{
		{"short", time.Millisecond, DefaultPollInterval * 4 / 5},
		{"long", 2 * time.Second, time.Second},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := privateGuardDir(t)
			h, err := Acquire(t.Context(), WithDir(dir), WithPollInterval(tt.poll))
			if err != nil {
				t.Fatal(err)
			}
			g, err := openNamespace(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer g.file.Close()
			if err := guardLock(g.file); err != nil {
				t.Fatal(err)
			}

			start := time.Now()
			done := make(chan error, 1)
			go func() { done <- h.Release() }()
			// Release takes h.mu before it tries the guard; wait until it has.
			for h.mu.TryLock() {
				h.mu.Unlock()
				select {
				case err := <-done:
					t.Fatalf("Release returned while the guard was held: %v", err)
				default:
				}
				runtime.Gosched()
			}
			time.Sleep(hold)
			select {
			case err := <-done:
				t.Fatalf("Release returned while the guard was held: %v", err)
			default:
			}
			if err := guardUnlock(g.file); err != nil {
				t.Fatal(err)
			}
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			if elapsed := time.Since(start); elapsed >= tt.limit {
				t.Fatalf("Release took %v after a %v guard hold with a %v poll; want under %v", elapsed, hold, tt.poll, tt.limit)
			}
			if _, err := os.Stat(dir); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("release left lock: %v", err)
			}
		})
	}
}
