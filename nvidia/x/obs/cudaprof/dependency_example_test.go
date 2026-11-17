package cudaprof_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func Example_dependency() {
	report, err := cudaprof.AnalyzeDependency(cudaprof.DependencyGraph{})
	fmt.Println(report.State, err)
	// Output: partial <nil>
}
func ExampleAnalyzeDependency() {
	report, err := cudaprof.AnalyzeDependency(cudaprof.DependencyGraph{})
	fmt.Println(len(report.CriticalPath), err)
	// Output: 0 <nil>
}
func ExampleDependencyGraph() {
	g := cudaprof.DependencyGraph{Complete: false}
	fmt.Println(g.Complete)
	// Output: false
}
func ExampleDependencyNode() {
	n := cudaprof.DependencyNode{ID: "kernel", Record: "journal:activity:0"}
	fmt.Println(n.Record)
	// Output: journal:activity:0
}
func ExampleDependencyEdge() {
	e := cudaprof.DependencyEdge{Kind: "event_wait", Record: "journal:event:4"}
	fmt.Println(e.Kind)
	// Output: event_wait
}
func ExampleDependencyReport() {
	r := cudaprof.DependencyReport{State: "partial"}
	fmt.Println(r.State)
	// Output: partial
}
