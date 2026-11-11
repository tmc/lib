package cudatrace_test

import (
	"bytes"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudatrace"
	"github.com/tmc/lib/nvidia/x/perfetto"
)

// Example records one device interval on a named timeline. The timestamps are
// host-domain nanoseconds; see Calibrate for converting CUDA event times.
func Example() {
	var buf bytes.Buffer
	tr := cudatrace.New(&buf)
	track, err := tr.RegisterTimeline("decode", 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	err = tr.RecordSpan(track, 1_000_000, 2_500_000, "attention", "kernel",
		perfetto.NewIntAnnotation("seq_len", 1024))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(buf.Len() > 0)
	// Output: true
}
