package cudaotlp_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

func ExampleParseTraceparent() {
	trace, parent, sampled, err := cudaotlp.ParseTraceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
	if err != nil {
		panic(err)
	}
	fmt.Println(cudaotlp.FormatTraceparent(trace, parent, sampled))
	// Output: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
}
func ExampleTraceStateValue() {
	value, err := cudaotlp.TraceStateValue("vendor=opaque,iket=exemplar;layers:0-3", "iket")
	if err != nil {
		panic(err)
	}
	fmt.Println(value)
	// Output: exemplar;layers:0-3
}
