package ptxhazard

import (
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// resolveRegs resolves PTX identifiers declared in .reg space.
// ptxast represents identifiers without a '%' as symbols until their
// declarations are known. Keep register families compressed: looking
// up r23 in r<100> needs no table of 100 names.
func (c *ptxCheck) resolveRegs() {
	type family struct {
		typ   string
		count int
	}
	families := map[string]family{}
	declare := func(v *ptxast.Var) {
		if v.Space != "reg" {
			return
		}
		for _, d := range v.Declared {
			if d.Count == 0 {
				c.regType[d.Name] = v.Type
			} else {
				families[d.Name] = family{v.Type, d.Count}
			}
		}
	}
	for _, v := range c.fn.Params {
		declare(v)
	}
	for _, v := range c.fn.Returns {
		declare(v)
	}
	ptxast.Inspect(c.fn.Body, func(s ptxast.Stmt) bool {
		if v, ok := s.(*ptxast.Var); ok {
			declare(v)
		}
		return true
	})
	lookup := func(name string) bool {
		base, _, _ := strings.Cut(name, ".")
		if _, ok := c.regType[base]; ok {
			return true
		}
		for i := len(base) - 1; i >= 0 && base[i] >= '0' && base[i] <= '9'; i-- {
			if f, ok := families[base[:i]]; ok {
				n, err := strconv.Atoi(base[i:])
				if err == nil && n < f.count {
					c.regType[base] = f.typ
					return true
				}
			}
		}
		return false
	}
	ptxast.Inspect(c.fn.Body, func(s ptxast.Stmt) bool {
		if in, ok := s.(*ptxast.Instr); ok {
			for i, arg := range in.Args {
				in.Args[i] = resolveOperand(arg, lookup)
			}
		}
		return true
	})
}

func resolveOperand(arg ptxast.Operand, isReg func(string) bool) ptxast.Operand {
	switch a := arg.(type) {
	case *ptxast.Reg:
		isReg(a.Name)
	case *ptxast.Sym:
		if a.Offset == 0 && isReg(a.Name) {
			return &ptxast.Reg{Name: a.Name}
		}
	case *ptxast.Addr:
		a.Base = resolveOperand(a.Base, isReg)
	case *ptxast.CoordAddr:
		a.Ref = resolveOperand(a.Ref, isReg)
		for i, e := range a.Coords {
			a.Coords[i] = resolveOperand(e, isReg)
		}
	case *ptxast.Vec:
		for i, e := range a.Elems {
			a.Elems[i] = resolveOperand(e, isReg)
		}
	case *ptxast.List:
		for i, e := range a.Elems {
			a.Elems[i] = resolveOperand(e, isReg)
		}
	case *ptxast.Pair:
		a.A = resolveOperand(a.A, isReg)
		a.B = resolveOperand(a.B, isReg)
	case *ptxast.Not:
		a.X = resolveOperand(a.X, isReg)
	}
	return arg
}
