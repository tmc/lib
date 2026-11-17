package graph_test

import (
	"errors"
	"math"
	"reflect"
	"testing"

	hostshape "github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func snapshotSemanticGraph(kind graph.NodeKind) (*graph.Graph, *graph.Node) {
	g := graph.NewGraph()
	x := g.AddInput("x", []int{2, 2}, graph.Float32)
	var n *graph.Node
	switch kind {
	case graph.KindInput:
		n = x
	case graph.KindConstant:
		n = g.AddConstant("c", []int{4}, graph.Float32, []float32{7, 8, 9, 10})
	case graph.KindUnary:
		n = g.AddUnary("neg", x)
	case graph.KindBinary:
		n = g.AddBinary("add", x, g.AddConstant("c", nil, graph.Float32, []float32{2}))
	case graph.KindMatMul:
		n = g.AddMatMul(x, g.AddInput("y", []int{2, 2}, graph.Float32))
	case graph.KindReduce:
		n = g.AddReduce("sum", x, 1)
	case graph.KindReshape:
		n = g.AddReshape(x, []int{4})
	case graph.KindTranspose:
		n = g.AddTranspose(x, []int{1, 0})
	case graph.KindSlice:
		n = g.AddSlice(x, []int{0, 0}, []int{2, 2}, []int{1, 1})
	case graph.KindConcat:
		n = g.AddConcat([]*graph.Node{x, g.AddInput("y", []int{2, 2}, graph.Float32)}, 0)
	}
	_ = g.SetOutputs(n)
	return g, n
}

func snapshotSetShape(n *graph.Node, shape ...int) {
	n.Shape = shape
	n.Strides, _ = hostshape.RowMajorStrides(shape)
}

func TestSnapshotSemanticMutations(t *testing.T) {
	tests := []struct {
		name   string
		kind   graph.NodeKind
		mutate func(*graph.Node)
		want   error
	}{
		{"constant scalar substitute", graph.KindConstant, func(n *graph.Node) { n.ConstValues = []float32{7} }, graph.ErrShapeMismatch},
		{"constant surplus", graph.KindConstant, func(n *graph.Node) { n.ConstValues = append(n.ConstValues, 11) }, graph.ErrShapeMismatch},
		{"input dependency", graph.KindInput, func(n *graph.Node) { n.Inputs = []*graph.Node{n} }, nil},
		{"constant dependency", graph.KindConstant, func(n *graph.Node) { n.Inputs = []*graph.Node{n} }, nil},
		{"unary shape", graph.KindUnary, func(n *graph.Node) { snapshotSetShape(n, 4) }, graph.ErrShapeMismatch},
		{"binary shape", graph.KindBinary, func(n *graph.Node) { snapshotSetShape(n, 1) }, graph.ErrShapeMismatch},
		{"matmul shape", graph.KindMatMul, func(n *graph.Node) { snapshotSetShape(n, 1) }, graph.ErrShapeMismatch},
		{"reduction shape", graph.KindReduce, func(n *graph.Node) { snapshotSetShape(n, 1) }, graph.ErrShapeMismatch},
		{"reduction missing axis", graph.KindReduce, func(n *graph.Node) { n.Axes = nil }, graph.ErrInvalidAxis},
		{"reduction multiple axes", graph.KindReduce, func(n *graph.Node) { n.Axes = []int{0, 1} }, graph.ErrInvalidAxis},
		{"reduction duplicate axes", graph.KindReduce, func(n *graph.Node) { n.Axes = []int{1, 1} }, graph.ErrInvalidAxis},
		{"reduction negative axis", graph.KindReduce, func(n *graph.Node) { n.Axes = []int{-1} }, graph.ErrInvalidAxis},
		{"reduction high axis", graph.KindReduce, func(n *graph.Node) { n.Axes = []int{2} }, graph.ErrInvalidAxis},
		{"reshape shape", graph.KindReshape, func(n *graph.Node) { snapshotSetShape(n, 3) }, graph.ErrShapeMismatch},
		{"transpose high axis", graph.KindTranspose, func(n *graph.Node) { n.Perm = []int{2, 0} }, graph.ErrInvalidAxis},
		{"transpose negative axis", graph.KindTranspose, func(n *graph.Node) { n.Perm = []int{-1, 0} }, graph.ErrInvalidAxis},
		{"transpose duplicate axis", graph.KindTranspose, func(n *graph.Node) { n.Perm = []int{0, 0} }, graph.ErrInvalidAxis},
		{"transpose short permutation", graph.KindTranspose, func(n *graph.Node) { n.Perm = []int{0} }, graph.ErrInvalidAxis},
		{"transpose shape", graph.KindTranspose, func(n *graph.Node) { snapshotSetShape(n, 4) }, graph.ErrShapeMismatch},
		{"slice short starts", graph.KindSlice, func(n *graph.Node) { n.SliceStarts = []int{0} }, graph.ErrInvalidAxis},
		{"slice short ends", graph.KindSlice, func(n *graph.Node) { n.SliceEnds = []int{2} }, graph.ErrInvalidAxis},
		{"slice short steps", graph.KindSlice, func(n *graph.Node) { n.SliceSteps = []int{1} }, graph.ErrInvalidAxis},
		{"slice zero step", graph.KindSlice, func(n *graph.Node) { n.SliceSteps[0] = 0 }, graph.ErrInvalidAxis},
		{"slice negative step", graph.KindSlice, func(n *graph.Node) { n.SliceSteps[0] = -1 }, graph.ErrInvalidAxis},
		{"slice negative start", graph.KindSlice, func(n *graph.Node) { n.SliceStarts[0] = -1 }, graph.ErrInvalidAxis},
		{"slice reversed range", graph.KindSlice, func(n *graph.Node) { n.SliceStarts[0], n.SliceEnds[0] = 2, 1 }, graph.ErrInvalidAxis},
		{"slice high end", graph.KindSlice, func(n *graph.Node) { n.SliceEnds[0] = 3 }, graph.ErrInvalidAxis},
		{"slice shape", graph.KindSlice, func(n *graph.Node) { snapshotSetShape(n, 1, 2) }, graph.ErrShapeMismatch},
		{"slice arithmetic overflow", graph.KindSlice, func(n *graph.Node) { n.SliceSteps[0] = int(^uint(0) >> 1) }, hostshape.ErrShapeOverflow},
		{"concat negative axis", graph.KindConcat, func(n *graph.Node) { n.Axis = -1 }, graph.ErrInvalidAxis},
		{"concat high axis", graph.KindConcat, func(n *graph.Node) { n.Axis = 2 }, graph.ErrInvalidAxis},
		{"concat rank", graph.KindConcat, func(n *graph.Node) { snapshotSetShape(n.Inputs[1], 4) }, graph.ErrShapeMismatch},
		{"concat nonaxis extent", graph.KindConcat, func(n *graph.Node) { snapshotSetShape(n.Inputs[1], 2, 3) }, graph.ErrShapeMismatch},
		{"concat output shape", graph.KindConcat, func(n *graph.Node) { snapshotSetShape(n, 2, 4) }, graph.ErrShapeMismatch},
		{"unknown layout", graph.KindInput, func(n *graph.Node) { n.Layout = hostshape.Layout(99) }, nil},
		{"column layout", graph.KindInput, func(n *graph.Node) { n.Layout = hostshape.LayoutColumnMajor; n.Strides = []int{1, 2} }, nil},
		{"strided layout", graph.KindInput, func(n *graph.Node) { n.Layout = hostshape.LayoutStrided }, nil},
		{"missing strides", graph.KindInput, func(n *graph.Node) { n.Strides = nil }, hostshape.ErrRankMismatch},
		{"stride rank", graph.KindInput, func(n *graph.Node) { n.Strides = []int{1} }, hostshape.ErrRankMismatch},
		{"negative stride", graph.KindInput, func(n *graph.Node) { n.Strides = []int{-1, 1} }, hostshape.ErrInvalidStride},
		{"broadcast stride", graph.KindInput, func(n *graph.Node) { n.Strides = []int{0, 1} }, hostshape.ErrInvalidStride},
		{"noncontiguous stride", graph.KindInput, func(n *graph.Node) { n.Strides = []int{3, 1} }, hostshape.ErrInvalidStride},
		{"byte stride overflow", graph.KindInput, func(n *graph.Node) { n.Strides = []int{int(hostshape.MaxByteLimit), 1} }, hostshape.ErrShapeOverflow},
		{"dtype byte overflow", graph.KindInput, func(n *graph.Node) {
			snapshotSetShape(n, int(hostshape.MaxByteLimit/8))
			n.Type = graph.Int64
			n.Shape[0]++
		}, hostshape.ErrShapeOverflow},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g, n := snapshotSemanticGraph(tt.kind)
			if g.Err() != nil {
				t.Fatal(g.Err())
			}
			if _, err := g.Snapshot(); err != nil {
				t.Fatalf("valid control: %v", err)
			}
			tt.mutate(n)
			if snapshot, err := g.Snapshot(); err == nil || snapshot != nil || tt.want != nil && !errors.Is(err, tt.want) {
				t.Fatalf("Snapshot() = %v, %v; want refusal with %v", snapshot, err, tt.want)
			}
		})
	}
	for _, kind := range []graph.NodeKind{graph.KindReshape, graph.KindTranspose, graph.KindSlice, graph.KindConcat} {
		g, n := snapshotSemanticGraph(kind)
		n.Op = "unknown"
		if _, err := g.Snapshot(); !errors.Is(err, graph.ErrUnknownOperator) {
			t.Fatalf("%s operator mutation: %v", kind, err)
		}
	}
}

func TestSnapshotSemanticEvaluation(t *testing.T) {
	g := graph.NewGraph()
	x := g.AddInput("x", []int{4}, graph.Float32)
	c := g.AddConstant("c", []int{4}, graph.Float32, []float32{7, 8, 9, 10})
	y := g.AddBinary("add", x, c)
	s, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	got, err := ref.EvaluateSnapshot(s, map[string][]float32{"x": {1, 2, 3, 4}})
	if err != nil || !reflect.DeepEqual(got[y.Name], []float32{8, 10, 12, 14}) {
		t.Fatalf("vector constant control: %v, %v", got, err)
	}
	c.ConstValues = []float32{7}
	if _, err := g.Snapshot(); !errors.Is(err, graph.ErrShapeMismatch) {
		t.Fatalf("vector constant scalar substitute admitted: %v", err)
	}
	for _, kind := range []graph.NodeKind{graph.KindUnary, graph.KindBinary, graph.KindMatMul, graph.KindReduce, graph.KindReshape, graph.KindTranspose, graph.KindSlice, graph.KindConcat} {
		t.Run(kind.String(), func(t *testing.T) {
			g, n := snapshotSemanticGraph(kind)
			s, err := g.Snapshot()
			if err != nil {
				t.Fatal(err)
			}
			want := map[graph.NodeKind][]float32{
				graph.KindUnary: {-1, -2, -3, -4}, graph.KindBinary: {3, 4, 5, 6},
				graph.KindMatMul: {19, 22, 43, 50}, graph.KindReduce: {3, 7},
				graph.KindReshape: {1, 2, 3, 4}, graph.KindTranspose: {1, 3, 2, 4},
				graph.KindSlice: {1, 2, 3, 4}, graph.KindConcat: {1, 2, 3, 4, 5, 6, 7, 8},
			}[kind]
			// Both source and accessor mutations must leave the admitted snapshot intact.
			n.Shape, n.Strides = []int{99}, []int{99}
			s.NodeByID(n.ID).Op = "unknown"
			got, err := ref.EvaluateSnapshot(s, map[string][]float32{"x": {1, 2, 3, 4}, "y": {5, 6, 7, 8}})
			if err != nil || !reflect.DeepEqual(got[n.Name], want) {
				t.Fatalf("EvaluateSnapshot() = %v, %v; want %v", got, err, want)
			}
		})
	}
	for _, values := range [][]float32{nil, {2}} {
		for _, shape := range [][]int{nil, {1}, {1, 1, 1}} {
			g := graph.NewGraph()
			x := g.AddInput("x", []int{4}, graph.Float32)
			c := g.AddConstant("c", shape, graph.Float32, values)
			y := g.AddBinary("add", x, c)
			s, err := g.Snapshot()
			if err != nil {
				t.Fatal(err)
			}
			got, err := ref.EvaluateSnapshot(s, map[string][]float32{"x": {1, 2, 3, 4}})
			want := []float32{1, 2, 3, 4}
			if len(values) != 0 {
				want = []float32{3, 4, 5, 6}
			}
			if err != nil || !reflect.DeepEqual(got[y.Name], want) {
				t.Fatalf("scalar shape %v values %v: %v, %v", shape, values, got, err)
			}
		}
	}
	for _, op := range []string{"sum", "max"} {
		g := graph.NewGraph()
		x := g.AddInput("empty", []int{2, 0}, graph.Float32)
		y := g.AddReduce(op, x, 1)
		s, err := g.Snapshot()
		if err != nil {
			t.Fatal(err)
		}
		got, err := ref.EvaluateSnapshot(s, map[string][]float32{"empty": {}})
		want := float32(0)
		if op == "max" {
			want = float32(math.Inf(-1))
		}
		if err != nil || !reflect.DeepEqual(got[y.Name], []float32{want, want}) {
			t.Fatalf("empty %s: %v, %v", op, got, err)
		}
	}
}

func TestSnapshotSemanticParameters(t *testing.T) {
	for _, tc := range []struct {
		name        string
		ends, steps []int
		want        []float32
	}{
		{"stepped slice", []int{2, 2}, []int{1, 2}, []float32{1, 3}},
		{"empty slice", []int{0, 2}, []int{1, 1}, []float32{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := graph.NewGraph()
			x := g.AddInput("x", []int{2, 2}, graph.Float32)
			y := g.AddSlice(x, []int{0, 0}, tc.ends, tc.steps)
			s, err := g.Snapshot()
			if err != nil {
				t.Fatal(err)
			}
			got, err := ref.EvaluateSnapshot(s, map[string][]float32{"x": {1, 2, 3, 4}})
			if err != nil || !reflect.DeepEqual(got[y.Name], tc.want) {
				t.Fatalf("slice: %v, %v; want %v", got, err, tc.want)
			}
		})
	}
	// These registered semantics remain available to their execution consumers.
	for _, op := range []string{"mean", "rmsnorm_eps=1e-05", "rope_theta=10000"} {
		g := graph.NewGraph()
		x := g.AddInput("x", []int{2, 2}, graph.Float32)
		switch op {
		case "mean":
			g.AddReduce(op, x, 1)
		case "rmsnorm_eps=1e-05":
			g.AddUnary(op, x)
		default:
			g.AddBinary(op, x, g.AddConstant("position", nil, graph.Float32, []float32{1}))
		}
		if _, err := g.Snapshot(); err != nil {
			t.Fatalf("registered %s: %v", op, err)
		}
	}
}

func TestSnapshotSemanticDataTypes(t *testing.T) {
	for _, dt := range []graph.DataType{graph.Float32, graph.Float16, graph.BFloat16, graph.Int32, graph.Int64, graph.Uint8, graph.Int8} {
		g := graph.NewGraph()
		x := g.AddInput("x", []int{2, 3}, dt)
		_ = g.SetOutputs(x)
		s, err := g.Snapshot()
		if err != nil || s.NodeByID(x.ID).SizeBytes() != 6*dt.SizeBytes() {
			t.Fatalf("dtype %s: snapshot=%v, err=%v", dt, s, err)
		}
	}
}
