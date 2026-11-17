package diag_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func ExampleSubmissionTiming() {
	// Constructed replay intervals, not physical observations.
	timing := diag.SubmissionTiming{PreEntry: tracecontract.Interval{Start: 10, End: 400, Clock: "replay"}}
	fmt.Println(timing.PreEntry.Duration())
	// Output: 390
}

func ExampleTimingSource() {
	source := diag.TimingSource{Version: 1, SourceClass: "synthetic", ClockEpoch: "replay-one"}
	fmt.Println(source.Version, source.SourceClass, source.ClockEpoch)
	// Output: 1 synthetic replay-one
}
