package egraph

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/egraphcore"
)

type boundedCostFunc func(ENode, []float64) float64

func (f boundedCostFunc) NodeCost(n ENode, c []float64) float64 { return f(n, c) }

func TestBoundedExtractionDAGExpansion(t *testing.T) {
	g := New()
	root := g.Add(ENode{Op: "leaf"})
	for i := 0; i < 20; i++ {
		root = g.Add(ENode{Op: "pair", Children: []Id{root, root}})
	}
	limits := DefaultExtractionLimits()
	limits.MaxNodes = 100
	if expr, _, err := ExtractBounded(context.Background(), g, root, nil, limits); expr != nil || !errors.Is(err, ErrExtractionLimit) {
		t.Fatalf("unbounded tree: %v %v", expr, err)
	}
}

func TestBoundedExtractionLimitsAndCancellation(t *testing.T) {
	for _, kind := range []string{"work", "nodes", "depth", "canceled", "callback"} {
		t.Run(kind, func(t *testing.T) {
			g := New()
			leaf := g.Add(ENode{Op: "leaf"})
			root := g.Add(ENode{Op: "wrap", Children: []Id{leaf}})
			limits := DefaultExtractionLimits()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			calls := 0
			model := boundedCostFunc(func(n ENode, c []float64) float64 {
				calls++
				if kind == "callback" {
					cancel()
				}
				return (AstSizeCost{}).NodeCost(n, c)
			})
			want := ErrExtractionLimit
			switch kind {
			case "work":
				limits.MaxWork = 1
			case "nodes":
				limits.MaxNodes = 1
			case "depth":
				limits.MaxDepth = 1
			case "canceled":
				cancel()
				want = context.Canceled
			case "callback":
				want = context.Canceled
			}
			expr, _, err := ExtractBounded(ctx, g, root, model, limits)
			if expr != nil || !errors.Is(err, want) {
				t.Fatalf("expr=%v err=%v want=%v", expr, err, want)
			}
			if kind == "canceled" && calls != 0 {
				t.Fatal("called model after cancellation")
			}
			if kind == "callback" && calls != 1 {
				t.Fatal("continued after callback canceled")
			}
		})
	}
}

func ExampleExtractBounded() {
	g := New()
	root := g.Add(ENode{Op: "leaf"})
	expr, cost, err := ExtractBounded(context.Background(), g, root, AstSizeCost{}, DefaultExtractionLimits())
	fmt.Println(expr, cost, err)
	// Output: leaf 1 <nil>
}

func TestExtractionStatsIncludeFailedWork(t *testing.T) {
	g := New()
	root := g.Add(ENode{Op: "leaf"})
	limits := DefaultExtractionLimits()
	_, _, stats, err := ExtractBoundedWithStats(context.Background(), g, root, nil, limits)
	if err != nil || stats.Work != 3 || stats.Nodes != 1 || stats.WorkExhausted {
		t.Fatalf("stats=%+v err=%v", stats, err)
	}
	limits.MaxWork = 1
	_, _, stats, err = ExtractBoundedWithStats(context.Background(), g, root, nil, limits)
	if !errors.Is(err, ErrExtractionLimit) || stats.Work != 1 || !stats.WorkExhausted {
		t.Fatalf("failed stats=%+v err=%v", stats, err)
	}
}

func ExampleExtractBoundedWithStats() {
	g := New()
	root := g.Add(ENode{Op: "leaf"})
	expr, _, usage, err := ExtractBoundedWithStats(context.Background(), g, root, nil, DefaultExtractionLimits())
	fmt.Println(expr, usage.Work, usage.Nodes, err)
	// Output: leaf 3 1 <nil>
}

func TestExtractDAGSharesClasses(t *testing.T) {
	tests := []struct {
		name      string
		levels    int
		wantNodes int
	}{
		{"leaf", 0, 1},
		{"one pair", 1, 2},
		{"twenty pairs", 20, 21},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := New()
			root := g.Add(ENode{Op: "leaf"})
			for range tt.levels {
				root = g.Add(ENode{Op: "pair", Children: []Id{root, root}})
			}
			limits := DefaultExtractionLimits()
			limits.MaxNodes = tt.wantNodes
			expr, cost, stats, err := ExtractDAG(context.Background(), g, root, nil, limits)
			if err != nil {
				t.Fatal(err)
			}
			if stats.Nodes != tt.wantNodes {
				t.Errorf("materialized %d nodes, want %d", stats.Nodes, tt.wantNodes)
			}
			// AstSizeCost prices the tree: 2^(levels+1) - 1 nodes.
			if want := float64(int(1)<<(tt.levels+1) - 1); cost != want {
				t.Errorf("cost %g, want %g", cost, want)
			}
			for e := expr; len(e.Children) == 2; e = e.Children[0] {
				if e.Children[0] != e.Children[1] {
					t.Fatalf("children of %s are distinct expressions, want one shared", e.Op)
				}
			}
			if tt.wantNodes > 1 {
				limits.MaxNodes--
				if got, _, _, err := ExtractDAG(t.Context(), g, root, nil, limits); got != nil || !errors.Is(err, ErrExtractionLimit) {
					t.Fatalf("DAG with limit %d: got %v, %v, want no result and ErrExtractionLimit", limits.MaxNodes, got, err)
				}
			}
			if tt.levels > 6 {
				return
			}
			limits.MaxNodes = int(cost)
			tree, treeCost, err := ExtractBounded(context.Background(), g, root, nil, limits)
			if err != nil {
				t.Fatal(err)
			}
			if treeCost != cost || !tree.Equal(expr) {
				t.Errorf("tree extraction %s (cost %g), DAG %s (cost %g)", tree, treeCost, expr, cost)
			}
		})
	}
}

func TestTopKCostBudget(t *testing.T) {
	g := New()
	root := g.Add(NewLeaf("x"))
	for i := range 64 {
		g.Add(NewLeaf(i))
	}
	g.Rebuild()
	calls := 0
	model := boundedCostFunc(func(n ENode, c []float64) float64 {
		calls++
		return 1
	})
	got, err := ExtractTopKWithBudget(g, root, 1, model, egraphcore.NewWorkBudget(1))
	if got != nil || !errors.Is(err, egraphcore.ErrTopKWorkBudget) || calls != 0 {
		t.Fatalf("one work unit: got %v, %v, %d calls, want no result, ErrTopKWorkBudget and no calls", got, err, calls)
	}
	got, err = ExtractTopKWithBudget(g, root, 1, model, egraphcore.NewWorkBudget(100))
	if err != nil || len(got) != 1 || calls != 1 {
		t.Fatalf("one leaf: got %v, %v, %d calls, want one result and one call", got, err, calls)
	}
}

func TestTopKSetup(t *testing.T) {
	for _, g := range []*EGraph{nil, {}} {
		if _, err := ExtractTopKWithBudget(g, 0, 1, nil, egraphcore.NewWorkBudget(1)); err == nil {
			t.Error("accepted invalid graph")
		}
	}
	g := New()
	root := g.Add(NewLeaf("x"))
	g.Union(root, g.Add(NewLeaf("y")))
	got, err := ExtractTopKWithBudget(g, root, 2, nil, egraphcore.NewWorkBudget(100))
	if err != nil || len(got) != 2 {
		t.Fatalf("tied leaves: got %v, %v", got, err)
	}
	ext := NewExtractor(g, nil)
	want, err := ext.ExtractTopK(root, 2)
	if err != nil || len(want) != 2 {
		t.Fatalf("unbounded: got %v, %v", want, err)
	}
	for i := range want {
		if got[i].Cost != want[i].Cost || !got[i].Expr.Equal(want[i].Expr) {
			t.Errorf("candidate %d: got %v, want %v", i, got[i], want[i])
		}
	}
	g.Add(NewLeaf("z"))
	if _, err := ext.ExtractTopK(root, 1); !errors.Is(err, ErrStaleExtractor) {
		t.Errorf("stale extractor: %v", err)
	}
	additive, err := NewAdditiveExtractorChecked(g, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := additive.ExtractTopK(root, 1); !errors.Is(err, ErrTopKAdditiveExtractor) {
		t.Errorf("additive extractor: %v", err)
	}
}
