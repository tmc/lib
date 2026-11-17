package mega_test

import (
	"fmt"
	"strings"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExampleWaitGE() {
	var ready atomic.Uint64
	var abort uint32
	go ready.Store(3)
	c := mega.WaitGE(ready.Load, 3, time.Now().Add(time.Second), &abort, 0)
	fmt.Println(mega.AbortName(c))

	// Nothing publishes 4, so the deadline ends the wait and raises a cause.
	c = mega.WaitGE(ready.Load, 4, time.Now().Add(time.Millisecond), &abort, 0)
	fmt.Println(mega.AbortName(c), mega.AbortName(abort))
	// Output:
	// none
	// deadline deadline
}

func ExampleStepWaitHeader() {
	src := mega.StepWaitHeader() + `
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
	fmt.Println(mega.CheckWaits(src))
	fmt.Println(mega.CheckWaits(mega.StepWaitHeader()))
	// Output:
	// stepwait: unbounded wait: consume at line 2 polls with no clock, deadline or poll count
	// <nil>
}
