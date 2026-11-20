package errbound

import (
	"errors"
	"fmt"
	"slices"
)

// An op is a reference graph operation.
type op int

const (
	opInput op = iota
	opConst
	opAdd
	opSub
	opMul
	opDiv
	opNeg
	opExp
	opLog
	opSqrt
	opRsqrt
	opSilu
	opSum
	opMax
	opMatMul
	opSoftmax
)

var opNames = [...]string{
	opInput: "input", opConst: "const", opAdd: "add", opSub: "sub", opMul: "mul",
	opDiv: "div", opNeg: "neg", opExp: "exp", opLog: "log", opSqrt: "sqrt",
	opRsqrt: "rsqrt", opSilu: "silu", opSum: "sum", opMax: "max",
	opMatMul: "matmul", opSoftmax: "softmax",
}

func (o op) String() string { return opNames[o] }

// A Graph is a reference computation: the slow, obviously correct form of
// the function a kernel implements. The checker evaluates it in FP64 and
// derives error bounds and input-output dependencies from it.
//
// Elementwise operations broadcast as NumPy does. Reductions keep the
// reduced axis with size 1, so their results broadcast back against their
// operand. A Graph records the first construction error, which [Graph.Err]
// and every later evaluation report.
type Graph struct {
	nodes   []*Value
	inputs  []*Value
	outputs []*Value
	err     error
}

// A Value is a tensor in a [Graph].
type Value struct {
	g     *Graph
	id    int
	op    op
	name  string
	shape []int
	args  []*Value
	axis  int     // reductions and softmax
	c     float64 // constants
}

// NewGraph returns an empty graph.
func NewGraph() *Graph { return &Graph{} }

// Err returns the first error recorded while building g.
func (g *Graph) Err() error { return g.err }

// Shape returns v's shape.
func (v *Value) Shape() []int { return slices.Clone(v.shape) }

// Name returns v's name: the input name, or the operation and node number.
func (v *Value) Name() string { return v.name }

func (v *Value) size() int { return size(v.shape) }

func size(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

func (g *Graph) fail(format string, args ...any) *Value {
	if g.err == nil {
		g.err = fmt.Errorf(format, args...)
	}
	// Return a placeholder scalar so chained calls keep working.
	return g.add(&Value{op: opConst, shape: []int{1}})
}

func (g *Graph) add(v *Value) *Value {
	v.g = g
	v.id = len(g.nodes)
	if v.name == "" {
		v.name = fmt.Sprintf("%s_%d", v.op, v.id)
	}
	g.nodes = append(g.nodes, v)
	return v
}

// Input adds a named input tensor of the given shape. Inputs are passed to
// kernels in the order they are added.
func (g *Graph) Input(name string, shape ...int) *Value {
	if len(shape) == 0 {
		return g.fail("input %s: empty shape", name)
	}
	for _, d := range shape {
		if d <= 0 {
			return g.fail("input %s: invalid shape %v", name, shape)
		}
	}
	v := g.add(&Value{op: opInput, name: name, shape: slices.Clone(shape)})
	g.inputs = append(g.inputs, v)
	return v
}

// Const adds a scalar constant. An honest kernel uses the constant rounded
// to the Compute format.
func (g *Graph) Const(c float64) *Value {
	return g.add(&Value{op: opConst, shape: []int{1}, c: c})
}

// Output marks vs as the graph's outputs, in the order kernels produce
// them.
func (g *Graph) Output(vs ...*Value) {
	for _, v := range vs {
		if v.g != g {
			g.fail("output %s: value from another graph", v.name)
			return
		}
	}
	g.outputs = append(g.outputs, vs...)
}

// Inputs returns g's inputs in kernel argument order.
func (g *Graph) Inputs() []*Value { return slices.Clone(g.inputs) }

// Outputs returns g's outputs in kernel result order.
func (g *Graph) Outputs() []*Value { return slices.Clone(g.outputs) }

func (g *Graph) own(vs ...*Value) error {
	for _, v := range vs {
		if v == nil {
			return errors.New("nil value")
		}
		if v.g != g {
			return fmt.Errorf("%s: value from another graph", v.name)
		}
	}
	return nil
}

// broadcast returns the NumPy broadcast of shapes a and b.
func broadcast(a, b []int) ([]int, bool) {
	n := max(len(a), len(b))
	out := make([]int, n)
	for i := range n {
		da, db := 1, 1
		if j := i - (n - len(a)); j >= 0 {
			da = a[j]
		}
		if j := i - (n - len(b)); j >= 0 {
			db = b[j]
		}
		switch {
		case da == db, db == 1:
			out[i] = da
		case da == 1:
			out[i] = db
		default:
			return nil, false
		}
	}
	return out, true
}

func (a *Value) binary(o op, b *Value) *Value {
	g := a.g
	if err := g.own(a, b); err != nil {
		return g.fail("%s: %v", o, err)
	}
	shape, ok := broadcast(a.shape, b.shape)
	if !ok {
		return g.fail("%s: shapes %v and %v do not broadcast", o, a.shape, b.shape)
	}
	return g.add(&Value{op: o, shape: shape, args: []*Value{a, b}})
}

func (a *Value) unary(o op) *Value {
	return a.g.add(&Value{op: o, shape: slices.Clone(a.shape), args: []*Value{a}})
}

// Add returns a + b.
func (a *Value) Add(b *Value) *Value { return a.binary(opAdd, b) }

// Sub returns a - b.
func (a *Value) Sub(b *Value) *Value { return a.binary(opSub, b) }

// Mul returns a · b.
func (a *Value) Mul(b *Value) *Value { return a.binary(opMul, b) }

// Div returns a / b.
func (a *Value) Div(b *Value) *Value { return a.binary(opDiv, b) }

// Neg returns -a.
func (a *Value) Neg() *Value { return a.unary(opNeg) }

// Exp returns e^a.
func (a *Value) Exp() *Value { return a.unary(opExp) }

// Log returns the natural logarithm of a.
func (a *Value) Log() *Value { return a.unary(opLog) }

// Sqrt returns √a.
func (a *Value) Sqrt() *Value { return a.unary(opSqrt) }

// Rsqrt returns 1/√a, computed by an honest kernel either directly or as a
// square root and a division.
func (a *Value) Rsqrt() *Value { return a.unary(opRsqrt) }

// Silu returns a·σ(a) = a/(1+e^-a).
func (a *Value) Silu() *Value { return a.unary(opSilu) }

func (a *Value) reduce(o op, axis int) *Value {
	g := a.g
	if axis < 0 {
		axis += len(a.shape)
	}
	if axis < 0 || axis >= len(a.shape) {
		return g.fail("%s: axis out of range for shape %v", o, a.shape)
	}
	shape := slices.Clone(a.shape)
	shape[axis] = 1
	return g.add(&Value{op: o, shape: shape, args: []*Value{a}, axis: axis})
}

// Sum returns the sum of a along axis, keeping the axis with size 1. A
// negative axis counts from the last. An honest kernel may add the terms in
// any order.
func (a *Value) Sum(axis int) *Value { return a.reduce(opSum, axis) }

// Max returns the maximum of a along axis, keeping the axis with size 1.
func (a *Value) Max(axis int) *Value { return a.reduce(opMax, axis) }

// Mean returns the mean of a along axis, keeping the axis with size 1.
func (a *Value) Mean(axis int) *Value {
	s := a.Sum(axis)
	if a.g.err != nil {
		return s
	}
	if axis < 0 {
		axis += len(a.shape)
	}
	return s.Div(a.g.Const(float64(a.shape[axis])))
}

// MatMul returns the matrix product of a [M,K] and b [K,N]. An honest
// kernel may round operands to the Operand format and accumulate the K
// products in any order.
func (a *Value) MatMul(b *Value) *Value {
	g := a.g
	if err := g.own(a, b); err != nil {
		return g.fail("matmul: %v", err)
	}
	if len(a.shape) != 2 || len(b.shape) != 2 || a.shape[1] != b.shape[0] {
		return g.fail("matmul: shapes %v and %v", a.shape, b.shape)
	}
	return g.add(&Value{op: opMatMul, shape: []int{a.shape[0], b.shape[1]}, args: []*Value{a, b}})
}

// Softmax returns e^a / Σ e^a along axis. An honest kernel may shift the
// exponent by any value up to the largest magnitude in the row, including
// the running maximum of an online softmax.
func (a *Value) Softmax(axis int) *Value {
	g := a.g
	if axis < 0 {
		axis += len(a.shape)
	}
	if axis < 0 || axis >= len(a.shape) {
		return g.fail("softmax: axis out of range for shape %v", a.shape)
	}
	return g.add(&Value{op: opSoftmax, shape: slices.Clone(a.shape), args: []*Value{a}, axis: axis})
}

// RMSNorm returns a · w / √(mean(a², last axis) + eps), where w
// broadcasts against the last axis.
func (a *Value) RMSNorm(w *Value, eps float64) *Value {
	ms := a.Mul(a).Mean(-1)
	return a.Mul(ms.Add(a.g.Const(eps)).Rsqrt()).Mul(w)
}
