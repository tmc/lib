package graph_test

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestSnapshotRejectsInvalidDataType(t *testing.T) {
	g := graph.NewGraph()
	g.AddInput("x", []int{1}, graph.DataType(99))
	if _, err := g.Snapshot(); !errors.Is(err, graph.ErrTypeMismatch) {
		t.Fatalf("Snapshot() error = %v, want ErrTypeMismatch", err)
	}
}

func TestSnapshotChecksOutputTypeByKind(t *testing.T) {
	tests := []struct {
		name  string
		build func(*graph.Graph) *graph.Node
	}{
		{"unary", func(g *graph.Graph) *graph.Node {
			return g.AddUnary("neg", g.AddInput("x", []int{2}, graph.Float32))
		}},
		{"binary", func(g *graph.Graph) *graph.Node {
			return g.AddBinary("add", g.AddInput("x", []int{2}, graph.Float32), g.AddInput("y", []int{2}, graph.Float32))
		}},
		{"matmul", func(g *graph.Graph) *graph.Node {
			return g.AddMatMul(g.AddInput("x", []int{2, 3}, graph.Float32), g.AddInput("y", []int{3, 4}, graph.Float32))
		}},
		{"reduce", func(g *graph.Graph) *graph.Node {
			return g.AddReduce("sum", g.AddInput("x", []int{2, 3}, graph.Float32), 1)
		}},
		{"reshape", func(g *graph.Graph) *graph.Node {
			return g.AddReshape(g.AddInput("x", []int{2, 3}, graph.Float32), []int{3, 2})
		}},
		{"transpose", func(g *graph.Graph) *graph.Node {
			return g.AddTranspose(g.AddInput("x", []int{2, 3}, graph.Float32), []int{1, 0})
		}},
		{"slice", func(g *graph.Graph) *graph.Node {
			return g.AddSlice(g.AddInput("x", []int{3}, graph.Float32), []int{0}, []int{2}, []int{1})
		}},
		{"concat", func(g *graph.Graph) *graph.Node {
			x := g.AddInput("x", []int{1, 2}, graph.Float32)
			y := g.AddInput("y", []int{1, 3}, graph.Float32)
			return g.AddConcat([]*graph.Node{x, y}, 1)
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := graph.NewGraph()
			out := tt.build(g)
			if out == nil {
				t.Fatal("builder returned nil")
			}
			out.Type = graph.Int8
			if _, err := g.Snapshot(); !errors.Is(err, graph.ErrTypeMismatch) {
				t.Fatalf("Snapshot() error = %v, want ErrTypeMismatch", err)
			}
		})
	}
}

func TestSnapshotRejectsMismatchedMatMulInputTypes(t *testing.T) {
	g := graph.NewGraph()
	a := g.AddInput("a", []int{2, 3}, graph.Float32)
	b := g.AddInput("b", []int{3, 2}, graph.Float32)
	out := g.AddMatMul(a, b)
	b.Type = graph.Float16
	if _, err := g.Snapshot(); !errors.Is(err, graph.ErrTypeMismatch) {
		t.Fatalf("Snapshot() error = %v, want ErrTypeMismatch", err)
	}
	_ = out
}
