package egraph

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// epilogueFP8Definitions are the rewrites EpilogueFP8Rules returns.
var epilogueFP8Definitions = [...]struct{ name, lhs, rhs string }{
	{"fuse_add_rmsnorm_fp8", "(quant_fp8 (rmsnorm (add ?h ?r) ?w ?eps))", "(fused_add_rmsnorm_fp8 ?h ?r ?w ?eps)"},
	{"fuse_swiglu_fp8", "(quant_fp8 (swiglu ?gu))", "(fused_swiglu_fp8 ?gu)"},
	{"fuse_attention_combine_fp8", "(quant_fp8 (attention_combine ?p ?lse))", "(fused_attention_combine_fp8 ?p ?lse)"},
}

// EpilogueFP8Rules returns rewrites that fold a per-row FP8 quantization into
// the kernel computing its operand, for the three non-GEMM sub-graphs between
// the projections of a Llama layer:
//
//	(quant_fp8 (rmsnorm (add h r) w eps))  = (fused_add_rmsnorm_fp8 h r w eps)
//	(quant_fp8 (swiglu gu))                = (fused_swiglu_fp8 gu)
//	(quant_fp8 (attention_combine p lse))  = (fused_attention_combine_fp8 p lse)
//
// quant_fp8 rounds each row to float8_e4m3fn and produces one scale per row;
// swiglu takes rows holding the gate then the up projection; and
// attention_combine merges split-KV partial outputs p [..., splits, width]
// by their log-sum-exps. fused_add_rmsnorm_fp8 also stores h + r, which
// later layers read as the residual stream.
//
// The fused operators are lowered by package cudalower, not by
// [GenerateCUDA]; extract with [EpilogueCost], which prices them by the
// bytes they move. [FusedMegakernelCost] treats them as unlowerable.
func EpilogueFP8Rules() []*Rewrite {
	rules := make([]*Rewrite, len(epilogueFP8Definitions))
	for i, d := range epilogueFP8Definitions {
		rules[i] = MustRewrite(d.name, d.lhs, d.rhs)
	}
	return rules
}

// An EpilogueTensor is the shape and element size of a tensor leaf priced by
// [EpilogueCost].
type EpilogueTensor struct {
	Shape     []int
	ElemBytes int
}

func (t EpilogueTensor) bytes() uint64 {
	n := uint64(t.ElemBytes)
	for _, d := range t.Shape {
		n *= uint64(d)
	}
	return n
}

// rows is the number of rows of the last axis.
func (t EpilogueTensor) rows() uint64 {
	n := uint64(1)
	for _, d := range t.Shape[:len(t.Shape)-1] {
		n *= uint64(d)
	}
	return n
}

// EpilogueCost prices the terms of [EpilogueFP8Rules] as kernel launches. Each
// operator node is one kernel; its cost in nanoseconds is the roofline floor
// of the DRAM bytes it moves plus a fixed launch overhead. A kernel reads each
// operand once and writes its result: a materialized intermediate (rmsnorm,
// swiglu, attention_combine) at the intermediate element size, a residual
// add at its first operand's, and an FP8 result at one byte per element
// plus a four-byte scale per row. Leaves cost nothing.
//
// Build it after saturating the e-graph, since it records the shape of every
// e-class. Mutating the graph afterwards makes it stale.
type EpilogueCost struct {
	g        *EGraph
	model    *cudaroofline.Model
	launchNs float64
	interm   int
	leaves   map[string]EpilogueTensor
	value    map[Id]EpilogueTensor // the tensor each class computes; ElemBytes 0 for a scalar
}

// NewEpilogueCost returns the cost of g's terms under model. launchNs is the
// cost of one launch, a caller assertion: nothing here measures it.
// intermediateBytes is the element size of materialized intermediates (4 for
// F32, 2 for BF16). leaves gives the tensor each leaf names; other leaves
// are scalars such as eps. It fails if g holds an operator it cannot price or
// operands whose shapes disagree.
func NewEpilogueCost(g *EGraph, model *cudaroofline.Model, launchNs float64, intermediateBytes int, leaves map[string]EpilogueTensor) (*EpilogueCost, error) {
	if model == nil {
		return nil, fmt.Errorf("egraph: epilogue cost: nil roofline model")
	}
	if !(launchNs >= 0) {
		return nil, fmt.Errorf("egraph: epilogue cost: launch overhead %g ns", launchNs)
	}
	if intermediateBytes <= 0 {
		return nil, fmt.Errorf("egraph: epilogue cost: intermediate element size %d", intermediateBytes)
	}
	for name, t := range leaves {
		if len(t.Shape) == 0 || t.ElemBytes <= 0 || slices.ContainsFunc(t.Shape, func(d int) bool { return d <= 0 }) {
			return nil, fmt.Errorf("egraph: epilogue cost: leaf %s has shape %v of %d-byte elements", name, t.Shape, t.ElemBytes)
		}
	}
	c := &EpilogueCost{g: g, model: model, launchNs: launchNs, interm: intermediateBytes, leaves: leaves, value: make(map[Id]EpilogueTensor)}
	// Shapes flow from leaves to roots; iterate to a fixed point, then
	// require every class to have one.
	for changed := true; changed; {
		changed = false
		for _, class := range g.classes() {
			id := g.Find(class.ID)
			for _, n := range class.Nodes {
				if n.Subsumed {
					continue
				}
				v, ok, err := c.result(n)
				if err != nil {
					return nil, err
				}
				if !ok {
					continue
				}
				old, seen := c.value[id]
				if !seen {
					c.value[id] = v
					changed = true
					continue
				}
				if !slices.Equal(old.Shape, v.Shape) || old.ElemBytes != v.ElemBytes {
					return nil, fmt.Errorf("egraph: epilogue cost: %s computes %v of %d-byte elements, its class %v of %d", n, v.Shape, v.ElemBytes, old.Shape, old.ElemBytes)
				}
			}
		}
	}
	for _, class := range g.classes() {
		if _, ok := c.value[g.Find(class.ID)]; !ok {
			return nil, fmt.Errorf("egraph: epilogue cost: no shape for e-class %d (%s)", class.ID, class.Nodes[0])
		}
	}
	return c, nil
}

// result returns the tensor n computes, or ok false while an operand's is
// still unknown.
func (c *EpilogueCost) result(n ENode) (EpilogueTensor, bool, error) {
	interm := c.interm
	if len(n.Children) == 0 {
		if t, ok := c.leaves[n.Op]; ok {
			return t, true, nil
		}
		return EpilogueTensor{}, true, nil
	}
	arity := map[string]int{
		"add": 2, "rmsnorm": 3, "quant_fp8": 1, "swiglu": 1, "attention_combine": 2,
		"fused_add_rmsnorm_fp8": 4, "fused_swiglu_fp8": 1, "fused_attention_combine_fp8": 2,
	}
	want, known := arity[n.Op]
	if !known {
		return EpilogueTensor{}, false, fmt.Errorf("egraph: epilogue cost: cannot price %s", n)
	}
	if len(n.Children) != want {
		return EpilogueTensor{}, false, fmt.Errorf("egraph: epilogue cost: %s has %d operands, want %d", n, len(n.Children), want)
	}
	args := make([]EpilogueTensor, len(n.Children))
	for i, ch := range n.Children {
		v, ok := c.value[c.g.Find(ch)]
		if !ok {
			return EpilogueTensor{}, false, nil
		}
		args[i] = v
	}
	tensor := func(i int) error {
		if args[i].ElemBytes == 0 {
			return fmt.Errorf("egraph: epilogue cost: operand %d of %s is a scalar", i, n)
		}
		return nil
	}
	for i := range args {
		// eps is the only scalar operand.
		if (n.Op == "rmsnorm" && i == 2) || (n.Op == "fused_add_rmsnorm_fp8" && i == 3) {
			continue
		}
		if err := tensor(i); err != nil {
			return EpilogueTensor{}, false, err
		}
	}
	x := args[0]
	switch n.Op {
	case "add":
		if !slices.Equal(x.Shape, args[1].Shape) {
			return EpilogueTensor{}, false, fmt.Errorf("egraph: epilogue cost: %s adds %v and %v", n, x.Shape, args[1].Shape)
		}
		return x, true, nil
	case "fused_add_rmsnorm_fp8":
		if !slices.Equal(x.Shape, args[1].Shape) {
			return EpilogueTensor{}, false, fmt.Errorf("egraph: epilogue cost: %s adds %v and %v", n, x.Shape, args[1].Shape)
		}
		return EpilogueTensor{Shape: x.Shape, ElemBytes: 1}, true, nil
	case "rmsnorm":
		return EpilogueTensor{Shape: x.Shape, ElemBytes: interm}, true, nil
	case "quant_fp8":
		return EpilogueTensor{Shape: x.Shape, ElemBytes: 1}, true, nil
	case "swiglu", "fused_swiglu_fp8":
		last := x.Shape[len(x.Shape)-1]
		if last%2 != 0 {
			return EpilogueTensor{}, false, fmt.Errorf("egraph: epilogue cost: %s splits odd width %d", n, last)
		}
		shape := slices.Clone(x.Shape)
		shape[len(shape)-1] = last / 2
		e := interm
		if n.Op == "fused_swiglu_fp8" {
			e = 1
		}
		return EpilogueTensor{Shape: shape, ElemBytes: e}, true, nil
	default: // attention_combine, fused_attention_combine_fp8
		if len(x.Shape) < 2 {
			return EpilogueTensor{}, false, fmt.Errorf("egraph: epilogue cost: %s combines partials of shape %v", n, x.Shape)
		}
		shape := slices.Delete(slices.Clone(x.Shape), len(x.Shape)-2, len(x.Shape)-1)
		e := interm
		if n.Op == "fused_attention_combine_fp8" {
			e = 1
		}
		return EpilogueTensor{Shape: shape, ElemBytes: e}, true, nil
	}
}

// Kernel returns the DRAM traffic of the launch computing n, whose operands
// are e-classes of the graph.
func (c *EpilogueCost) Kernel(n ENode) (cudaroofline.Operation, error) {
	if len(n.Children) == 0 {
		return cudaroofline.Operation{}, fmt.Errorf("egraph: epilogue cost: leaf %s is not a kernel", n)
	}
	out, ok, err := c.result(n)
	if err != nil {
		return cudaroofline.Operation{}, err
	}
	if !ok {
		return cudaroofline.Operation{}, fmt.Errorf("egraph: epilogue cost: %s has an operand outside the priced graph", n)
	}
	var bytes uint64
	for _, ch := range n.Children {
		bytes += c.value[c.g.Find(ch)].bytes()
	}
	bytes += out.bytes()
	if out.ElemBytes == 1 {
		bytes += 4 * out.rows()
	}
	if n.Op == "fused_add_rmsnorm_fp8" {
		bytes += c.value[c.g.Find(n.Children[0])].bytes()
	}
	return cudaroofline.Operation{Name: n.Op, Bytes: bytes, Precision: cudaroofline.FP32}, nil
}

// NodeCost implements [CostModel]: the floor of n's kernel plus one launch,
// plus its operands' costs. A node it cannot price, which the graph can hold
// only if it changed after NewEpilogueCost, costs +Inf, so extraction
// treats it as unavailable.
func (c *EpilogueCost) NodeCost(n ENode, children []float64) float64 {
	total := 0.0
	for _, ch := range children {
		total += ch
	}
	if len(n.Children) == 0 {
		return total
	}
	op, err := c.Kernel(n)
	if err != nil {
		return math.Inf(1)
	}
	return total + c.model.Floor(op).FloorNs + c.launchNs
}

// Plan returns the kernels of e, operands before their users, each shared
// e-class once.
func (c *EpilogueCost) Plan(e *Expr) ([]cudaroofline.Operation, error) {
	var ops []cudaroofline.Operation
	seen := make(map[Id]bool)
	var walk func(*Expr) error
	walk = func(e *Expr) error {
		if len(e.Children) == 0 {
			return nil
		}
		id := c.g.Find(e.Class)
		if seen[id] {
			return nil
		}
		seen[id] = true
		n := ENode{Op: e.Op, Data: e.Data}
		for _, ch := range e.Children {
			if err := walk(ch); err != nil {
				return err
			}
			n.Children = append(n.Children, c.g.Find(ch.Class))
		}
		op, err := c.Kernel(n)
		if err != nil {
			return err
		}
		ops = append(ops, op)
		return nil
	}
	if err := walk(e); err != nil {
		return nil, err
	}
	return ops, nil
}
