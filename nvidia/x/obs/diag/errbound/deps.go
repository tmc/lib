package errbound

import (
	"fmt"
	"math/rand/v2"
	"strings"
)

// A probeGroup is a set of elements of one input, the unit a probe shifts.
type probeGroup struct {
	Input int    // input number
	Name  string // such as "x[:, 512:1024]"
	Elems []int  // row-major element indices
}

// groups returns the probe groups for g's inputs: each half of every axis
// longer than one, the last index of every axis (a ragged tail), and one
// random element.
func groups(g *Graph, r *rand.Rand) []probeGroup {
	var gs []probeGroup
	for k, in := range g.inputs {
		shape := in.shape
		for d, n := range shape {
			if n < 2 {
				continue
			}
			h := n / 2
			gs = append(gs,
				slab(k, in.name, shape, d, 0, h),
				slab(k, in.name, shape, d, h, n))
			if n > 2 {
				gs = append(gs, slab(k, in.name, shape, d, n-1, n))
			}
		}
		i := r.IntN(in.size())
		gs = append(gs, probeGroup{Input: k, Name: fmt.Sprintf("%s%v", in.name, unravel(shape, i)), Elems: []int{i}})
	}
	return gs
}

// slab returns the elements of an input with index lo <= i < hi along
// axis d.
func slab(k int, name string, shape []int, d, lo, hi int) probeGroup {
	st := strides(shape)
	var elems []int
	for i := range size(shape) {
		if j := i / st[d] % shape[d]; lo <= j && j < hi {
			elems = append(elems, i)
		}
	}
	idx := make([]string, len(shape))
	for a := range idx {
		idx[a] = ":"
	}
	if hi-lo == 1 {
		idx[d] = fmt.Sprint(lo)
	} else {
		idx[d] = fmt.Sprintf("%d:%d", lo, hi)
	}
	return probeGroup{Input: k, Name: name + "[" + strings.Join(idx, ", ") + "]", Elems: elems}
}

func unravel(shape []int, i int) []int {
	st := strides(shape)
	idx := make([]int, len(shape))
	for d := range shape {
		idx[d] = i / st[d] % shape[d]
	}
	return idx
}

// depends returns, for each output element, a mask of the groups (at most
// 64) whose elements it structurally depends on.
func (g *Graph) depends(gs []probeGroup) [][]uint64 {
	if len(gs) > 64 {
		panic("errbound: more than 64 groups")
	}
	masks := make([][]uint64, len(g.nodes))
	for _, in := range g.inputs {
		masks[in.id] = make([]uint64, in.size())
	}
	for b, gr := range gs {
		m := masks[g.inputs[gr.Input].id]
		for _, i := range gr.Elems {
			m[i] |= 1 << b
		}
	}
	for _, n := range g.nodes {
		if n.op == opInput {
			continue
		}
		out := make([]uint64, n.size())
		switch n.op {
		case opConst:
		case opSum, opMax:
			a := masks[n.args[0].id]
			outer, m, inner := axisSplit(n.args[0].shape, n.axis)
			for o := range outer {
				for in := range inner {
					for k := range m {
						out[o*inner+in] |= a[(o*m+k)*inner+in]
					}
				}
			}
		case opMatMul:
			a, b := masks[n.args[0].id], masks[n.args[1].id]
			M, K, N := n.args[0].shape[0], n.args[0].shape[1], n.args[1].shape[1]
			for i := range M {
				for j := range N {
					for k := range K {
						out[i*N+j] |= a[i*K+k] | b[k*N+j]
					}
				}
			}
		case opSoftmax:
			a := masks[n.args[0].id]
			outer, m, inner := axisSplit(n.shape, n.axis)
			for o := range outer {
				for in := range inner {
					var row uint64
					for k := range m {
						row |= a[(o*m+k)*inner+in]
					}
					for k := range m {
						out[(o*m+k)*inner+in] = row
					}
				}
			}
		default: // elementwise
			for _, arg := range n.args {
				a := masks[arg.id]
				for i, j := range bindex(n.shape, arg.shape) {
					out[i] |= a[j]
				}
			}
		}
		masks[n.id] = out
	}
	var outs [][]uint64
	for _, o := range g.outputs {
		outs = append(outs, masks[o.id])
	}
	return outs
}
