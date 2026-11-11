package stepwait_test

import (
	"fmt"
	"strings"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/stepdesc"
	"github.com/tmc/lib/nvidia/x/stepwait"
)

func ExampleWaitGE() {
	var ready atomic.Uint64
	var abort uint32
	go ready.Store(3)
	c := stepwait.WaitGE(ready.Load, 3, time.Now().Add(time.Second), &abort, 0)
	fmt.Println(stepdesc.AbortName(c))

	// Nothing publishes 4, so the deadline ends the wait and raises a cause.
	c = stepwait.WaitGE(ready.Load, 4, time.Now().Add(time.Millisecond), &abort, 0)
	fmt.Println(stepdesc.AbortName(c), stepdesc.AbortName(abort))
	// Output:
	// none
	// deadline deadline
}

func ExampleHeader() {
	src := stepwait.Header() + `
extern "C" __global__ void step(unsigned long long* ready, unsigned* abort, unsigned long long budget_ns) {
    if (eg_grid_barrier(ready, 1u, eg_now_ns() + budget_ns, abort, 0ull) != 0u) {
        return;
    }
}
`
	fmt.Println(strings.Contains(src, "#define STEPDESC_ABORT_DEADLINE 7u"))
	// Output: true
}

func ExampleCheckWaits() {
	src := `extern "C" __global__ void consume(const unsigned* ready) {
    while (*(const volatile unsigned*)ready == 0u) {}
}`
	fmt.Println(stepwait.CheckWaits(src))
	fmt.Println(stepwait.CheckWaits(stepwait.Header()))
	// Output:
	// stepwait: unbounded wait: consume at line 2 polls with no clock, deadline or poll count
	// <nil>
}
