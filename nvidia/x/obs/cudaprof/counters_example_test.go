package cudaprof_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func ExampleSelect() {
	_, err := cudaprof.Select(cudaprof.ShapeReport{Version: 1}, cudaprof.ShapeIdentity{Operation: "gemv"})
	fmt.Println(err)
	// Output: counters: shape qualification failed
}

func ExampleCompareCounters() {
	report := cudaprof.CompareCounters(cudaprof.CountersReceipt{}, cudaprof.CountersReceipt{})
	fmt.Println(report.Compatible, report.Reason)
	// Output: false shape identity unavailable
}

func ExampleCollect() {
	report, err := cudaprof.Collect(nil, cudaprof.CollectOptions{}, cudaprof.CountersReplay{})
	fmt.Println(report.LockDeclared, err)
	// Output: false counters: an existing GPU lock declaration is required
}
