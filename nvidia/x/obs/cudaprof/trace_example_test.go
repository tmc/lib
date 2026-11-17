package cudaprof_test

import (
	"bytes"
	"fmt"

	host_perfetto "github.com/tmc/lib/nvidia/x/host/perfetto"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func Example_trace() {
	var buf bytes.Buffer
	tr := cudaprof.NewTraceCollector(&buf)
	track, err := tr.RegisterTimeline("decode", 0)
	if err != nil {
		fmt.Println(err)
		return
	}
	err = tr.RecordSpan(track, 1_000_000, 2_500_000, "attention", "kernel",
		host_perfetto.NewIntAnnotation("seq_len", 1024))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(buf.Len() > 0)
	// Output: true
}
