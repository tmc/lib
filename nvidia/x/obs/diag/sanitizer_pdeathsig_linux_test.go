package diag

import (
	"context"
	"os/exec"
	"runtime"
	"sync"
	"testing"
)

// TestRunContextOutlivesThreads ends threads as fast as the runtime makes
// them while runContext waits for children. The kernel kills a child with
// a parent-death signal when the thread that started it exits, so a child
// started on a thread the runtime may reuse and end does not survive this.
func TestRunContextOutlivesThreads(t *testing.T) {
	stop := make(chan struct{})
	var wg sync.WaitGroup
	for range 4 * runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
				}
				// A goroutine that exits while locked to its
				// thread takes the thread with it.
				locked := make(chan struct{})
				go func() {
					runtime.LockOSThread()
					close(locked)
				}()
				<-locked
			}
		})
	}
	defer wg.Wait()
	defer close(stop)

	for i := range 20 {
		if err := runContext(context.Background(), exec.Command("sleep", "0.2")); err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
	}
}
