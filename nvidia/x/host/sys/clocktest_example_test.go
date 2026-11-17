package sys_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

func Example_clocktest() {
	// NTP slews CLOCK_MONOTONIC by -90 ppm; the device clock ticks in 32 ns.
	c := sys.TestClock{SlewPPM: -90, TickNs: 32}
	const t = 500_000_000 // 0.5 s
	fmt.Println(c.Raw(t), c.Mono(t), c.Device(t+31))
	// Output:
	// 500000000 499955000 500000000
}

func ExampleTestClock_WithStep() {
	// An NTP frequency update at 1 s moves the slew from -90 to -20 ppm.
	c := sys.TestClock{SlewPPM: -90}.WithStep(1_000_000_000, 70)
	fmt.Println(c.SlewAt(0), c.SlewAt(2_000_000_000), c.Mono(2_000_000_000))
	// Output:
	// -90 -20 1999890000
}
