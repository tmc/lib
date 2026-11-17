package telemetry_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func ExampleLookup() {
	e, ok := telemetry.Lookup(13, telemetry.H100)
	fmt.Println(ok, e.Description, e.ImmediateAction)
	_, ok = telemetry.Lookup(999, telemetry.H100)
	fmt.Println(ok)
	// Output:
	// true Graphics Engine Exception RESTART_APP
	// false
}
