package graph_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func ExampleCaptureWithMode() {
	// On a CUDA device, pass an independent nonblocking stream in place of
	// nil. The callback enqueues operations on that stream only.
	_, err := graph.CaptureWithMode(nil, driver.StreamCaptureModeThreadLocal, func() {})
	fmt.Println(err)
	// Output: cudagraph: nil stream passed to Capture
}
