package graph_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func ExampleTensor_MatMul() {
	g := graph.NewGraph()
	x := graph.NewInput(g, "X", []int{2, 3}, graph.Float32)
	w := graph.NewInput(g, "W", []int{3, 4}, graph.Float32)

	y := x.MatMul(w).Relu()
	if err := y.Err(); err != nil {
		panic(err)
	}

	fmt.Printf("shape: %v, op: %s\n", y.Shape(), y.Node().Op)
	// Output:
	// shape: [2 4], op: relu
}

func ExampleCanonicalizeRanks() {
	eg := &graph.EinsumGraph{Nodes: []graph.EinsumNode{
		{ID: "input", OutputRank: 1},
		{ID: "relu", Equation: "x->x", Inputs: []string{"input"}},
	}}
	canonical, err := graph.CanonicalizeRanks(eg)
	if err != nil {
		panic(err)
	}
	fmt.Println(canonical.Nodes[1].Equation)
	fmt.Println(graph.CanonicalKey(eg) != "")
	// Output:
	// A->A
	// true
}

func ExampleComputeSOLBounds() {
	eg := &graph.EinsumGraph{Nodes: []graph.EinsumNode{
		{ID: "input", OutputRank: 1, OutputTensors: []graph.TensorInfo{{Name: "x", Elements: 4}}},
		{ID: "copy", Equation: "i->i", Inputs: []string{"input"}, MACs: 4,
			InputTensors:  []graph.TensorInfo{{Name: "x", Elements: 4}},
			OutputTensors: []graph.TensorInfo{{Name: "y", Elements: 4}}},
	}}
	canonical, err := graph.CanonicalizeRanks(eg)
	if err != nil {
		panic(err)
	}
	report, err := graph.ComputeSOLBounds(canonical, graph.Ceiling{
		MACsPerCycle: 1, BytesPerCycle: 4, FrequencyGHz: 1, BytesPerElement: 2,
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("fused bound: %.0f ns\n", report.Fused*1e9)
	// Output:
	// fused bound: 4 ns
}
