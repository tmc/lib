package graph_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestFluentTensorMath(t *testing.T) {
	g := graph.NewGraph()

	a := graph.NewInput(g, "a", []int{1024}, graph.Float32)
	b := graph.NewInput(g, "b", []int{1024}, graph.Float32)
	c := graph.NewInput(g, "c", []int{1024}, graph.Float32)

	// (a + b) * c -> relu -> exp
	out := a.Add(b).Mul(c).Relu().Exp()

	if out.Err() != nil {
		t.Fatalf("unexpected error: %v", out.Err())
	}
	if out.Graph() != g {
		t.Error("expected matching graph reference")
	}
	if out.Node() == nil || out.Node().Op != "exp" {
		t.Fatalf("unexpected terminal node: %+v", out.Node())
	}
}

func TestTensorFrontendErrorPropagation(t *testing.T) {
	g := graph.NewGraph()
	a := graph.NewInput(g, "a", []int{2, 3}, graph.Float32)
	b := graph.NewInput(g, "b", []int{4, 5}, graph.Float32) // Incompatible for matmul (3 != 4)

	// Matmul should not panic, but return a Tensor carrying an error
	badMatMul := a.MatMul(b)
	if badMatMul.Err() == nil {
		t.Fatal("expected error on mismatched matmul dimensions")
	}

	// Subsequent chained operations should preserve the error without panicking
	chained := badMatMul.Relu().Exp().Add(a)
	if chained.Err() == nil {
		t.Fatal("expected error to propagate through chained operations")
	}

	// Mixed graph detection
	g2 := graph.NewGraph()
	foreign := graph.NewInput(g2, "foreign", []int{2, 3}, graph.Float32)
	mixed := a.Add(foreign)
	if mixed.Err() == nil {
		t.Fatal("expected error when combining tensors from different graphs")
	}
}

func TestTensorAuthoritativeOperations(t *testing.T) {
	g := graph.NewGraph()
	x := graph.NewInput(g, "X", []int{4, 8}, graph.Float32)
	w := graph.NewInput(g, "W", []int{8, 16}, graph.Float32)

	y := x.MatMul(w).Gelu().Log()
	if y.Err() != nil {
		t.Fatalf("unexpected error: %v", y.Err())
	}

	// Reduce
	r := y.ReduceSum(1) // [4]
	if r.Err() != nil {
		t.Fatalf("ReduceSum failed: %v", r.Err())
	}
	if len(r.Shape()) != 1 || r.Shape()[0] != 4 {
		t.Errorf("expected shape [4], got %v", r.Shape())
	}

	// Reshape
	reshaped := y.Reshape([]int{2, 32})
	if reshaped.Err() != nil {
		t.Fatalf("Reshape failed: %v", reshaped.Err())
	}

	// Transpose
	transposed := reshaped.Transpose([]int{1, 0}) // [32, 2]
	if transposed.Err() != nil {
		t.Fatalf("Transpose failed: %v", transposed.Err())
	}
	if transposed.Shape()[0] != 32 || transposed.Shape()[1] != 2 {
		t.Errorf("expected [32, 2], got %v", transposed.Shape())
	}

	// Output marking
	marked := transposed.MarkOutput()
	if marked.Err() != nil {
		t.Fatalf("MarkOutput failed: %v", marked.Err())
	}
	snap, err := g.Snapshot()
	if err != nil {
		t.Fatalf("Snapshot failed: %v", err)
	}
	if len(snap.Outputs()) != 1 || snap.Outputs()[0].ID != marked.Node().ID {
		t.Errorf("expected marked output in snapshot")
	}
}
