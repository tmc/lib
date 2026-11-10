package hoststate_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/hoststate"
)

func ExampleState_Busy() {
	s := hoststate.State{GOOS: "linux", GOARCH: "arm64", CPUs: 16, GOMAXPROCS: 16, Load1: 240, Load5: 200, Load15: 150, Runnable: 37}
	fmt.Println(s.Busy(0.5))
	// Output:
	// host busy: load 240.00 on 16 CPUs is 15.00 per CPU, above 0.50 (linux/arm64 16 CPUs "" GOMAXPROCS=16 load 240.00 200.00 150.00 runnable 37)
}
