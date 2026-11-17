package graph_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func ExampleInstantiateOptions() {
	options := graph.InstantiateOptions{UseNodePriority: true}
	fmt.Println(options.DeviceLaunch, options.UseNodePriority)
	// Output: false true
}

func ExampleGraph_InstantiateWithOptions() {
	var g graph.Graph
	_, err := g.InstantiateWithOptions(graph.InstantiateOptions{})
	fmt.Println(err)
	// Output: cudagraph: graph is closed
}

func ExampleGraph_Eligibility() {
	var g graph.Graph
	el, err := g.Eligibility()
	fmt.Println(err)
	fmt.Println(el.Captured)
	// Output:
	// cudagraph: graph is closed
	// false
}

func ExampleGraph_ProgrammaticEdges() {
	var g graph.Graph
	n, err := g.ProgrammaticEdges()
	fmt.Println(n, err)
	// Output: 0 cudagraph: graph is closed
}
