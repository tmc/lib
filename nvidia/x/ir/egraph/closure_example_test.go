package egraph_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// ExampleCheckClosed checks a graph before and after the rebuild that a
// union requires: f(a) and f(b) become congruent when a and b merge.
func ExampleCheckClosed() {
	g := egraph.New()
	a, b := g.Add(egraph.NewLeaf("a")), g.Add(egraph.NewLeaf("b"))
	g.Add(egraph.NewNode("f", a))
	g.Add(egraph.NewNode("f", b))
	g.Union(a, b)
	fmt.Println(egraph.CheckClosed(g))
	g.Rebuild()
	fmt.Println(egraph.CheckClosed(g))
	// Output:
	// egraph: rebuild pending: 1 worklist entries
	// <nil>
}
