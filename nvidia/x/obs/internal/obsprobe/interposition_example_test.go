package obsprobe_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/internal/obsprobe"
	"time"
)

func ExampleInterposition() {
	declaration := obsprobe.Interposition{Status: "declared_active", Evidence: "operator run manifest"}
	event := obsprobe.Event{Identity: obsprobe.ProbeIdentity{Interposition: declaration}}
	record, err := event.Record(time.Unix(100, 0))
	fmt.Println(err, record.Labels["probe.interposition"], record.Labels["probe.interposition_source"])
	// Output: <nil> declared_active caller_reported
}

func ExampleInterposition_Validate() {
	fmt.Println((obsprobe.Interposition{}).Validate())
	// Output: <nil>
}
