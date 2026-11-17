package perfetto_test

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/perfetto"
)

// Example writes a one-slice trace to a buffer. The bytes are a .pftrace file,
// openable at https://ui.perfetto.dev.
func Example() {
	var buf bytes.Buffer
	w := perfetto.NewWriter(&buf)
	const track = 1
	if err := w.WriteTrackDescriptor(track, "gpu", 0); err != nil {
		fmt.Println(err)
		return
	}
	if err := w.WriteSliceBegin(track, 1_000_000, "matmul", "kernel"); err != nil {
		fmt.Println(err)
		return
	}
	if err := w.WriteSliceEnd(track, 3_500_000); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(buf.Len() > 0)
	// Output: true
}

// A counter track carries a scalar sampled over time, such as bytes resident on
// the device.
func ExampleWriter_WriteCounterValue() {
	var buf bytes.Buffer
	w := perfetto.NewWriter(&buf)
	const counter = 2
	if err := w.WriteCounterDescriptor(counter, "device bytes", "bytes", 0); err != nil {
		fmt.Println(err)
		return
	}
	for i, v := range []int64{0, 4096, 8192} {
		if err := w.WriteCounterValue(counter, uint64(i)*1_000_000, v); err != nil {
			fmt.Println(err)
			return
		}
	}
	fmt.Println(buf.Len() > 0)
	// Output: true
}
