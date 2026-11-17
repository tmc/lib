package cudaprof_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func Example_overview() {
	r := cudaprof.AnalyzeOverview(timeline.Records{}, "driver", nil)
	fmt.Println(r.Version, len(r.Tokens), len(r.Unmatched))
	// Output: 1 0 0
}
func ExampleAnalyzeOverview() {
	records := timeline.Records{Activities: []timeline.Activity{{Journal: "j", Subtype: "kernel", Name: "raw_kernel", Start: 10, End: 20}}}
	r := cudaprof.AnalyzeOverview(records, "driver", nil)
	fmt.Println(r.Hierarchy.Metrics.KernelCount, len(r.Unmatched))
	// Output: 1 1
}

func ExampleReference() {
	r := cudaprof.Reference{Journal: "capture.journal", Kind: "activity", Index: 0}
	fmt.Println(r.Kind, r.Index)
	// Output: activity 0
}
func ExampleInterval() {
	i := cudaprof.Interval{Journal: "j", Start: 10, End: 20}
	fmt.Println(i.End - i.Start)
	// Output: 10
}
func ExampleMetrics() {
	m := cudaprof.Metrics{KernelCount: 2, KernelSumNanos: 30}
	fmt.Println(m.KernelCount, m.KernelSumNanos)
	// Output: 2 30
}
func ExampleOverviewNode() {
	n := cudaprof.OverviewNode{Kind: "operation", Label: "gemv", Provenance: "observed"}
	fmt.Println(n.Kind, n.Provenance)
	// Output: operation observed
}
func ExampleToken() {
	t := cudaprof.Token{Index: 0, Provenance: "observed"}
	fmt.Println(t.Index, t.Delivery == nil)
	// Output: 0 true
}
func ExampleOverviewReport() {
	r := cudaprof.AnalyzeOverview(timeline.Records{}, "driver", nil)
	fmt.Println(r.Version, len(r.Inferred))
	// Output: 1 0
}

func ExampleToken_inferredBoundary() {
	t := cudaprof.Token{Provenance: "inferred kernel-marker interval", InferredBoundary: &cudaprof.Interval{Journal: "j", Start: 10, End: 20}}
	fmt.Println(t.InferredBoundary.End-t.InferredBoundary.Start, t.Delivery == nil)
	// Output: 10 true
}
