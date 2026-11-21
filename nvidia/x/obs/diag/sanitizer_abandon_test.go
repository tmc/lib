package diag

import (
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
