package egraph_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// TestRebuildPropagatesEveryPendingUnion checks that a congruence merge
// found while processing one pending union does not discard the others.
func TestRebuildPropagatesEveryPendingUnion(t *testing.T) {
	eg := egraph.New()
	a := eg.Add(egraph.NewLeaf("a"))
	b := eg.Add(egraph.NewLeaf("b"))
	c := eg.Add(egraph.NewLeaf("c"))
	d := eg.Add(egraph.NewLeaf("d"))
	fa := eg.Add(egraph.NewNode("f", a))
	fb := eg.Add(egraph.NewNode("f", b))
	gc := eg.Add(egraph.NewNode("g", c))
	gd := eg.Add(egraph.NewNode("g", d))

	eg.Union(a, b)
	eg.Union(c, d)
	eg.Rebuild()

	if eg.Find(fa) != eg.Find(fb) {
		t.Errorf("f(a) and f(b) not merged after a = b")
	}
	if eg.Find(gc) != eg.Find(gd) {
		t.Errorf("g(c) and g(d) not merged after c = d")
	}
}
