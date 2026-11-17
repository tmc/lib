package mega_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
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
	g, _ := taskgraph.New([]taskgraph.Task{
		{ID: "a", Extent: 5, Scope: taskgraph.ScopeDevice},
		{ID: "b", Extent: 2, Scope: taskgraph.ScopeDevice},
	})
	p, _ := mega.NewProgram(g, map[string]mega.Operation{
		"a": {Kind: mega.Add, Scalar: 1},
		"b": {Kind: mega.Multiply, Scalar: 2},
	}, mega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 5}, mega.SM80)
	layout, _ := p.Storage(5)
	fmt.Println(layout)
	// Output: [{0 5} {5 2}]
}

func ExampleTensorBody() {
	// sum reads all four input words into each of its two output words;
	// NewProgram takes the task's extent from the body.
	g, _ := taskgraph.New([]taskgraph.Task{
		{ID: "sum", Scope: taskgraph.ScopeDevice},
	})
	p, err := mega.NewProgram(g, map[string]mega.Operation{
		"sum": {TensorBody: weightedSum{in: []uint64{4}, out: 2}},
	}, mega.Grid{CTAs: 1, ThreadsPerCTA: 32, MaxElements: 4}, mega.SM80)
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
