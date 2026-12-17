package tileir_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func ExampleLowerOptions_lineInfo() {
	g := graph.NewGraph()
	x := g.AddInput("x", []int{5}, graph.Float32)
	y := g.AddInput("y", []int{5}, graph.Float32)
	x.SourceLoc = graph.SourceLocation{File: "model.go", Line: 10}
	sum := g.AddBinary("add", x, y)
	sum.SourceLoc = graph.SourceLocation{File: "model.go", Line: 12, Function: "build"}
	snap, err := g.Snapshot()
	if err != nil {
		fmt.Println(err)
		return
	}
	r, err := tileir.LowerSemanticRegion(snap, tileir.LowerOptions{LineInfo: true})
	if err != nil {
		fmt.Println(err)
		return
	}
	fn := r.Module.Functions[0]
	fmt.Println(fn.Loc.Scope, fn.Loc)
	for _, op := range fn.Operations {
		if op.OpCode == "cuda_tile.addf" {
			fmt.Println(op.OpCode, op.Loc)
		}
	}
	// Output:
	// build model.go:12:1
	// cuda_tile.addf model.go:12:1
}

func ExampleAttentionOptions_lineInfo() {
	g := graph.NewGraph()
	s := g.AddInput("scores", []int{2}, graph.Float32)
	v := g.AddInput("values", []int{2, 1}, graph.Float32)
	e := g.AddUnary("exp", g.AddBinary("sub", s, g.AddReduce("max", s, 0)))
	e.SourceLoc = graph.SourceLocation{File: "softmax.go", Line: 8}
	p := g.AddBinary("div", e, g.AddReduce("sum", e, 0))
	g.AddMatMul(g.AddReshape(p, []int{1, 2}), v)
	snap, err := g.Snapshot()
	if err != nil {
		fmt.Println(err)
		return
	}
	c, err := egraph.NewCheckedOnlineAttentionCandidate(snap,
		map[string][]float32{"scores": {0, 0}, "values": {3, -1}}, 2, egraph.AttentionCandidatePolicy{})
	if err != nil {
		fmt.Println(err)
		return
	}
	a, err := tileir.LowerOnlineAttention(c, tileir.AttentionOptions{TileSize: 2, LineInfo: true})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, op := range a.Result().Module.Functions[0].Operations {
		if op.OpCode == "cuda_tile.exp" {
			fmt.Println(op.OpCode, op.Loc)
		}
	}
	// Output:
	// cuda_tile.exp softmax.go:8:1
	// cuda_tile.exp softmax.go:8:1
}
