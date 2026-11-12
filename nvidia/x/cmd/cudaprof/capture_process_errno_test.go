//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"os"
	"sync"
	"syscall"
	"testing"
	"time"
)

// TestCaptureChildReadyErrno asks about a process that is not a child while
// other goroutines keep the scheduler parking and waking threads. The answer
// is ECHILD every time: the error number must be the one the wait call set,
// not one a later call on the same thread left behind.
func TestCaptureChildReadyErrno(t *testing.T) {
	stop := make(chan struct{})
	var churn sync.WaitGroup
	for range 16 {
		churn.Add(1)
		go func() {
			defer churn.Done()
			for {
				select {
				case <-stop:
					return
				case <-time.After(50 * time.Microsecond):
				}
			}
		}()
	}
	defer churn.Wait()
	defer close(stop)

	n := 20000
	if testing.Short() {
		n = 2000
	}
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for range cap(errs) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range n {
				if _, err := captureChildReady(os.Getpid()); err != syscall.ECHILD {
					errs <- err
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("captureChildReady(self) = %v, want %v", err, syscall.ECHILD)
	}
}
