package train_test

import (
	"errors"
	"testing"

	irgraph "github.com/tmc/lib/nvidia/x/ir/graph"
	nntrain "github.com/tmc/lib/nvidia/x/nn/train"
)

// TestDifferentiateDataTypePolicy checks that only float32 graphs are
// differentiated. Integer and reduced-precision losses, paths, and targets
// have no defined gradient or accumulation type and must be refused.
func TestDifferentiateDataTypePolicy(t *testing.T) {
	tests := []struct {
		name                 string
		build                func(g *irgraph.Graph) (loss *irgraph.Node, targets []*irgraph.Node)
		ok                   bool
		snapshotTypeMismatch bool
	}{
		{"float32", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.Float32)
			return g.AddReduce("sum", g.AddBinary("mul", x, x), 0), []*irgraph.Node{x}
		}, true, false},
		{"int32 loss", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.Int32)
			return g.AddReduce("sum", x, 0), []*irgraph.Node{x}
		}, false, false},
		{"int8 loss", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.Int8)
			return g.AddReduce("sum", x, 0), []*irgraph.Node{x}
		}, false, false},
		{"int8 matmul loss", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			a := g.AddInput("a", []int{2, 2}, irgraph.Int8)
			b := g.AddInput("b", []int{2, 2}, irgraph.Int8)
			r := g.AddReduce("sum", g.AddMatMul(a, b), 1)
			return g.AddReduce("sum", r, 0), []*irgraph.Node{b}
		}, false, false},
		// Node.Type is an exported field. These two manually retyped outputs
		// are malformed IR and must be rejected by Snapshot before autodiff.
		{"int8 matmul path", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			a := g.AddInput("a", []int{2, 2}, irgraph.Float32)
			b := g.AddInput("b", []int{2, 2}, irgraph.Float32)
			m := g.AddMatMul(a, b)
			m.Type = irgraph.Int8
			r := g.AddReduce("sum", m, 1)
			loss := g.AddReduce("sum", r, 0)
			r.Type, loss.Type = irgraph.Float32, irgraph.Float32
			return loss, []*irgraph.Node{b}
		}, false, true},
		{"int32 relu path", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.Float32)
			u := g.AddUnary("relu", x)
			u.Type = irgraph.Int32
			loss := g.AddReduce("sum", u, 0)
			loss.Type = irgraph.Float32
			return loss, []*irgraph.Node{x}
		}, false, true},
		{"float16 loss", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.Float16)
			return g.AddReduce("sum", g.AddUnary("exp", x), 0), []*irgraph.Node{x}
		}, false, false},
		{"bfloat16 loss", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.BFloat16)
			return g.AddReduce("sum", x, 0), []*irgraph.Node{x}
		}, false, false},
		{"int32 loss float32 target", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			w := g.AddInput("w", []int{4}, irgraph.Float32)
			x := g.AddInput("x", []int{4}, irgraph.Int32)
			return g.AddReduce("sum", g.AddUnary("neg", x), 0), []*irgraph.Node{w}
		}, false, false},
		{"int32 target off path", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.Float32)
			idx := g.AddInput("idx", []int{4}, irgraph.Int32)
			return g.AddReduce("sum", x, 0), []*irgraph.Node{x, idx}
		}, false, false},
		{"float16 target off path", func(g *irgraph.Graph) (*irgraph.Node, []*irgraph.Node) {
			x := g.AddInput("x", []int{4}, irgraph.Float32)
			h := g.AddInput("h", []int{4}, irgraph.Float16)
			return g.AddReduce("sum", x, 0), []*irgraph.Node{h}
		}, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := irgraph.NewGraph()
			loss, targets := tt.build(g)
			if err := g.SetOutputs(loss); err != nil {
				t.Fatal(err)
			}
			s, err := g.Snapshot()
			if tt.snapshotTypeMismatch {
				if !errors.Is(err, irgraph.ErrTypeMismatch) {
					t.Fatalf("Snapshot() = %v, want ErrTypeMismatch", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			res, err := nntrain.Differentiate(s, loss, targets)
			if tt.ok {
				if err != nil {
					t.Fatalf("Differentiate: %v", err)
				}
				for _, target := range targets {
					grad, ok := res.TargetGradientNode(target)
					if !ok || grad.Type != irgraph.Float32 {
						t.Fatalf("gradient for %s: node=%v ok=%v", target.Name, grad, ok)
					}
				}
				return
			}
			if !errors.Is(err, nntrain.ErrUnsupportedDerivative) {
				t.Fatalf("Differentiate = %v, want ErrUnsupportedDerivative", err)
			}
			if res != nil {
				t.Fatalf("refused graph returned a backward result")
			}
		})
	}
}
