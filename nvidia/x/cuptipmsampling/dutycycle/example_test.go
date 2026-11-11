package dutycycle_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuptipmsampling/dutycycle"
)

func ExampleCheck() {
	// A tensor-pipe counter that follows the kernel, then one that reports
	// how long the sampling range was open.
	pipe := []dutycycle.Point{{Set: 1, Measured: 61.8}, {Set: 0.5, Measured: 31.2}, {Set: 0, Measured: 0.3}}
	open := []dutycycle.Point{{Set: 1, Measured: 99.9}, {Set: 0.5, Measured: 99.8}, {Set: 0, Measured: 99.9}}
	fmt.Println(dutycycle.Check(pipe, 0.1, dutycycle.DefaultTolerance))
	fmt.Println(dutycycle.Check(open, 0, dutycycle.DefaultTolerance))
	// Output:
	// <nil>
	// dutycycle: counter does not track the duty cycle: fraction 0.50 reads 0.999 of full
}
