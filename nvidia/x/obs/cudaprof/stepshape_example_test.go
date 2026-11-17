package cudaprof_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func Example_shape() {
	report := cudaprof.CompareShapes(timeline.Records{}, timeline.Records{}, "driver")
	fmt.Println(report.Version, report.Pass, len(report.Groups))
	// Output: 1 false 0
}

func ExampleCompareShapes() {
	records := timeline.Records{Activities: []timeline.Activity{{Name: "gemv<float>", Start: 10, End: 20}}}
	report := cudaprof.CompareShapes(records, records, "driver")
	fmt.Println(report.Pass, report.BaseUnmatched[0].RawSymbol)
	// Output: false gemv<float>
}

func ExampleShapeIdentity() {
	id := cudaprof.ShapeIdentity{Phase: "decode", Token: 0, Operation: "gemv", DType: "float32", CacheLength: 32}
	fmt.Println(id.Phase, id.Token, id.Layer == nil)
	// Output: decode 0 true
}

func ExampleShapeLaunch() {
	launch := cudaprof.ShapeLaunch{RawSymbol: "gemv<float>", Reason: "required evidence unavailable"}
	fmt.Println(launch.RawSymbol, launch.Reason)
	// Output: gemv<float> required evidence unavailable
}

func ExampleShapeDistribution() {
	d := cudaprof.ShapeDistribution{Count: 1, Min: 10, Median: 10, Max: 10, Sum: 10}
	fmt.Println(d.Count, d.Median)
	// Output: 1 10
}

func ExampleGroup() {
	group := cudaprof.Group{Identity: cudaprof.ShapeIdentity{Operation: "gemv"}}
	fmt.Println(group.Identity.Operation)
	// Output: gemv
}

func ExampleShapeReport() {
	report := cudaprof.CompareShapes(timeline.Records{}, timeline.Records{}, "driver")
	fmt.Println(report.Sources["grid"])
	// Output: observed CUPTI activity
}

func ExampleAnnotated() {
	// A kernel with no NVTX application range around its launch.
	r := timeline.Records{
		Activities: []timeline.Activity{{Journal: "j", Name: "k", Start: 10, End: 20, Correlation: 1, Grid: [3]int{1, 1, 1}, Block: [3]int{32, 1, 1}}},
		Calls:      []timeline.Call{{Journal: "j", Process: 1, Thread: 2, Domain: "driver", Correlation: 1, Start: 2, End: 3}},
	}
	fmt.Println(cudaprof.Annotated(r, "driver"))
	// Output: 0
}

func ExampleRequestPair() {
	pair := cudaprof.RequestPair{BaseJournal: "go", BaseProcess: 1, BaseID: "request-1", TargetJournal: "python", TargetProcess: 2, TargetID: "run-a", Role: "measured"}
	fmt.Println(pair.BaseID, pair.TargetID, pair.Role)
	// Output: request-1 run-a measured
}

func ExampleCompareScoped() {
	report := cudaprof.CompareScoped(timeline.Records{}, timeline.Records{}, "driver", nil)
	fmt.Println(report.Pass)
	fmt.Println(report.WorkScope)
	// Output:
	// false
	// unavailable: legacy metadata or successful execution counters missing
}
