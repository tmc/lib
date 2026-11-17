package sys_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

// This example bounds a wait for a flag that is never set. With a 1µs step
// and a 1ms budget the wait gives up after the same number of polls on any
// host.
func Example_virtualclock() {
	c := sys.NewVirtualClock(time.Microsecond)
	ready := func() bool { return false }
	budget := uint64(time.Millisecond)
	polls := 0
	for start := c.Now(); !ready(); polls++ {
		if c.Now()-start > budget {
			break
		}
	}
	fmt.Println("gave up after", polls, "polls at", c.Elapsed())
	// Output:
	// gave up after 1000 polls at 1.002ms
}
