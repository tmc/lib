package cudagraph_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudagraph"
)

func ExampleCaptureWithMode() {
	// On a CUDA device, pass an independent nonblocking stream in place of
	// nil. The callback enqueues operations on that stream only.
	_, err := cudagraph.CaptureWithMode(nil, driver.StreamCaptureModeThreadLocal, func() {})
	fmt.Println(err)
	// Output: cudagraph: nil stream passed to Capture
}
