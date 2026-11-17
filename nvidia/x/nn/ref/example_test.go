package ref_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func ExampleEvaluate() {
	g := graph.NewGraph()
	x := g.AddInput("X", []int{2, 2}, graph.Float32)
	w := g.AddInput("W", []int{2, 2}, graph.Float32)
	y := g.AddMatMul(x, w)
	out := g.AddUnary("relu", y)
	_ = g.SetOutputs(out)

	inputs := map[string][]float32{
		"X": {1, -2, 3, 4},
		"W": {1, 0, 0, 1},
	}

	res, err := ref.Evaluate(g, inputs)
	if err != nil {
		panic(err)
	}

	fmt.Println(res[out.Name])
	// Output:
	// [1 0 3 4]
}

func ExampleAttention() {
	a := ref.Attention{HeadDim: 1, Scale: 1, Mask: ref.CausalMask(0)}
	out, err := a.Forward([]float64{0, 0}, []float64{0, 0}, []float64{2, 4})
	if err != nil {
		panic(err)
	}
	fmt.Println(out)
	// Output:
	// [2 3]
}
