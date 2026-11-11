package lower

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// reduceRegions returns the reductions.
func reduceRegions() []regionOp {
	return []regionOp{
		{name: "cuda_tile.reduce", run: (*interp).reduce},
	}
}

// reduce folds body over dimension dim of each operand, in index order,
// starting from each operand's identity. The block takes
// [acc_0, x_0, acc_1, x_1, ...] and yields the new accumulators
// (Ops.td:4308-4352). Each result drops dim from the operand shape.
func (in *interp) reduce(op *tileir.Operation, args []*tileValue, types []tileir.Type, body *tileir.RegionBlock, env map[string]*tileValue, block [3]int) ([]*tileValue, error) {
	if len(args) == 0 || len(types) != len(args) {
		return nil, errors.New("reduce needs one result per operand")
	}
	dim, err := strconv.Atoi(tileAttr(op, "dim"))
	shape := args[0].typ.Shape
	if err != nil || dim < 0 || dim >= len(shape) {
		return nil, fmt.Errorf("reduce dim %q out of range", tileAttr(op, "dim"))
	}
	ids, err := identities(tileAttr(op, "identities"), args)
	if err != nil {
		return nil, err
	}
	var results []*tileValue
	for _, t := range types {
		rt, err := tileOf(t)
		if err != nil {
			return nil, err
		}
		results = append(results, newValue(rt))
	}
	// Split the operand shape around dim: outer x extent x inner.
	outer, extent, inner := 1, int(shape[dim]), 1
	for d, n := range shape {
		switch {
		case d < dim:
			outer *= int(n)
		case d > dim:
			inner *= int(n)
		}
	}
	for o := range outer {
		for p := range inner {
			acc := slices.Clone(ids)
			for k := range extent {
				src := (o*extent+k)*inner + p
				var blockArgs []*tileValue
				for i, a := range args {
					blockArgs = append(blockArgs, acc[i], scalarAt(a, src))
				}
				if acc, err = in.runBlock(body, env, blockArgs, block); err != nil {
					return nil, err
				}
				if len(acc) != len(args) {
					return nil, fmt.Errorf("yield carries %d values, want %d", len(acc), len(args))
				}
			}
			for i, r := range results {
				switch {
				case r.f != nil:
					r.f[o*inner+p] = acc[i].f[0]
				default:
					r.i[o*inner+p] = acc[i].i[0]
				}
			}
		}
	}
	return results, nil
}

// scalarAt returns element e of v as a rank-0 tile.
func scalarAt(v *tileValue, e int) *tileValue {
	s := &tileValue{typ: tileir.NewTile(nil, v.typ.ElementType)}
	if v.f != nil {
		s.f = []float64{v.f[e]}
	} else {
		s.i = []int64{v.i[e]}
	}
	return s
}

// identities parses the identities attribute printed by the decoder,
// "[v : type, ...]", into one rank-0 tile per operand.
func identities(text string, args []*tileValue) ([]*tileValue, error) {
	if !strings.HasPrefix(text, "[") || !strings.HasSuffix(text, "]") {
		return nil, fmt.Errorf("reduce identities %q", text)
	}
	parts := tileir.SplitOperands(text[1 : len(text)-1])
	if len(parts) != len(args) {
		return nil, fmt.Errorf("reduce has %d identities, want %d", len(parts), len(args))
	}
	var ids []*tileValue
	for i, part := range parts {
		lit, _, _ := strings.Cut(part, ":")
		lit = strings.TrimSpace(lit)
		k := args[i].kind()
		s := &tileValue{typ: tileir.NewTile(nil, args[i].typ.ElementType)}
		switch {
		case isFloat(k):
			var f float64
			if strings.HasPrefix(lit, "0x") {
				bits, err := strconv.ParseUint(lit[2:], 16, 64)
				if err != nil {
					return nil, fmt.Errorf("reduce identity %q: %v", lit, err)
				}
				f = math.Float64frombits(bits)
				if k == tileir.KindFloat32 {
					f = float64(math.Float32frombits(uint32(bits)))
				}
			} else {
				var err error
				if f, err = strconv.ParseFloat(lit, 64); err != nil {
					return nil, fmt.Errorf("reduce identity %q: %v", lit, err)
				}
			}
			s.f = []float64{round(k, f)}
		default:
			v, err := strconv.ParseInt(lit, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("reduce identity %q: %v", lit, err)
			}
			s.i = []int64{v}
		}
		ids = append(ids, s)
	}
	return ids, nil
}
