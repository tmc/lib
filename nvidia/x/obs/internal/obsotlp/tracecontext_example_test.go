package obsotlp_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
)

func ExampleParseTraceparent() {
	trace, parent, sampled, err := obsotlp.ParseTraceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
	if err != nil {
		panic(err)
	}
	fmt.Println(obsotlp.FormatTraceparent(trace, parent, sampled))
	// Output: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
}
func ExampleTraceStateValue() {
	value, err := obsotlp.TraceStateValue("vendor=opaque,iket=exemplar;layers:0-3", "iket")
	if err != nil {
		panic(err)
	}
	fmt.Println(value)
	// Output: exemplar;layers:0-3
}
