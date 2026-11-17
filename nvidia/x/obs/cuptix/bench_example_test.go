package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func Example_bench() {
	result := cuptix.BenchResult{Operations: 4, Ranges: []cuptix.Range{{ID: "operation#1", Name: "operation", Kind: "operation", Metrics: []cuptix.BenchMetric{{Name: "smsp__inst_executed.sum", Unit: "inst", Value: 120, Additive: true}}}}}
	fmt.Println(result.Ranges[0].Metrics[0].Value/float64(result.Operations), "inst/op")
	// Output: 30 inst/op
}
func ExampleNew() {
	_, err := cuptix.New(nil, cuptix.BenchConfig{})
	fmt.Println(err != nil)
	// Output: true
}
func ExampleBenchPlan_Collect() {
	var plan *cuptix.BenchPlan
	_, err := plan.Collect(cuptix.Workload{})
	fmt.Println(err)
	// Output: cuptibench: nil plan
}
func ExampleBenchPlan_Close() {
	var plan *cuptix.BenchPlan
	fmt.Println(plan.Close())
	// Output: <nil>
}
func ExampleBenchScope_Region() {
	workload := cuptix.Workload{Run: func(scope *cuptix.BenchScope) error {
		return scope.Region("attention", func() error { return nil })
	}}
	fmt.Println(workload.Run != nil)
	// Output: true
}
func ExampleResolve() {
	// A selector is a curated set name or a native metric name, so a caller
	// can mix the two and name metrics no set covers.
	names, err := cuptix.Resolve("launches", "l1tex__t_sectors.sum")
	fmt.Println(names, err)
	_, err = cuptix.Resolve("unknown")
	fmt.Println(err)
	// Output:
	// [sm__ctas_launched.sum sm__warps_launched.sum l1tex__t_sectors.sum] <nil>
	// cuptibench: unknown metric set "unknown", have default, instructions, l2, l2-read, launches, time
}
