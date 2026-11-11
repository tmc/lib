package cudamega_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudataskgraph"
)

func ExampleBody() {
	// Source and Evaluate belong to the same trusted, immutable body.
	b := pairBody{}
	source, _ := b.Source([]string{"left", "right"}, "out")
	fmt.Println(source)
	fmt.Println(b.Evaluate([]uint32{3, 2}))
	// Output:
	// out = left*7u + right;
	// 23
}

func ExampleProgram_Storage() {
	g, _ := cudataskgraph.New([]cudataskgraph.Task{
		{ID: "a", Extent: 5, Scope: cudataskgraph.ScopeDevice},
		{ID: "b", Extent: 2, Scope: cudataskgraph.ScopeDevice},
	})
	p, _ := cudamega.NewProgram(g, map[string]cudamega.Operation{
		"a": {Kind: cudamega.Add, Scalar: 1},
		"b": {Kind: cudamega.Multiply, Scalar: 2},
	}, cudamega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 5}, cudamega.SM80)
	layout, _ := p.Storage(5)
	fmt.Println(layout)
	// Output: [{0 5} {5 2}]
}

func ExampleTensorBody() {
	// sum reads all four input words into each of its two output words;
	// NewProgram takes the task's extent from the body.
	g, _ := cudataskgraph.New([]cudataskgraph.Task{
		{ID: "sum", Scope: cudataskgraph.ScopeDevice},
	})
	p, err := cudamega.NewProgram(g, map[string]cudamega.Operation{
		"sum": {TensorBody: weightedSum{in: []uint64{4}, out: 2}},
	}, cudamega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 4}, cudamega.SM80)
	if err != nil {
		fmt.Println(err)
		return
	}
	layout, _ := p.Storage(4)
	fmt.Println(layout)
	_, err = p.Storage(3)
	fmt.Println(err)
	// Output:
	// [{0 2}]
	// task "sum" tensor input 0 requires 4 elements, source has 3: unsupported task inputs
}
