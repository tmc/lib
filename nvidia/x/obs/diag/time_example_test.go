package diag_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func ExampleSumDuration() {
	d, err := diag.SumDuration([]tracecontract.Interval{{Start: 0, End: 10}, {Start: 5, End: 15}})
	fmt.Println(d, err)
	// Output: 20ns <nil>
}

func ExampleUnionDuration() {
	d, err := diag.UnionDuration([]tracecontract.Interval{{Start: 0, End: 10}, {Start: 5, End: 15}})
	fmt.Println(d, err)
	// Output: 15ns <nil>
}

func ExampleComputeTimeAccounting() {
	ta, err := diag.ComputeTimeAccounting(tracecontract.Interval{End: 20}, nil, []diag.KernelEvent{{Span: tracecontract.Interval{End: 10}}}, diag.SchedEvidence{})
	fmt.Println(ta.SummedKernelDuration, ta.BusyDuration, err)
	// Output: 10ns 10ns <nil>
}

func ExampleSchedEvidence_Durations() {
	s := diag.SchedEvidence{Intervals: []diag.SchedInterval{{State: diag.SchedRunning, Span: tracecontract.Interval{End: 10}}}}
	runnable, scheduled, wait, err := s.Durations()
	fmt.Println(runnable, scheduled, wait, err)
	// Output: 0s 10ns 0s <nil>
}
