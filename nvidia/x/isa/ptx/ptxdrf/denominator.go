package ptxdrf

import (
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// Reasons an access instruction is in no checked pair.
const (
	excludeNotShared = "not shared memory"
	excludeUnreached = "shared, not reached on a completed path"
	excludeUnpaired  = "shared, in no conflicting pair"
)

// memSpace classifies in as a memory access: ok reports whether it is
// one, and space is "shared", "other" (global, local or const) or
// "generic". Parameter accesses, and bulk-group and cp.async bookkeeping,
// are not accesses.
func memSpace(in *ptxast.Instr) (space string, ok bool) {
	switch in.Mnemonic {
	case "ld", "ldu", "st", "atom", "red", "ldmatrix", "stmatrix", "multimem":
	case "cp":
		if in.HasMod("commit_group") || in.HasMod("wait_group") || in.HasMod("wait_all") || in.HasMod("prefetch") {
			return "", false
		}
	default:
		return "", false
	}
	if in.HasMod("param") {
		return "", false
	}
	for _, m := range in.Mods {
		if strings.HasPrefix(m, "shared") {
			return "shared", true
		}
	}
	if in.HasMod("global") || in.HasMod("const") || in.HasMod("local") {
		return "other", true
	}
	return "generic", true
}

// touchesShared reports whether in may touch shared memory, or calls a
// function that might.
func touchesShared(in *ptxast.Instr, shared map[string]bool) bool {
	switch in.Mnemonic {
	case "call", "mbarrier", "wgmma", "tcgen05":
		return true
	}
	for _, m := range in.Mods {
		if strings.HasPrefix(m, "shared") {
			return true
		}
	}
	for _, a := range in.Args {
		if x, ok := a.(*ptxast.Addr); ok {
			a = x.Base
		}
		if x, ok := a.(*ptxast.Sym); ok && shared[x.Name] {
			return true
		}
	}
	return false
}

// denominator accounts for an entry's memory-access instructions.
type denominator struct {
	space    map[*ptxast.Instr]string
	order    []*ptxast.Instr
	executed map[*ptxast.Instr]bool // made an event on a completed path
	paired   map[*ptxast.Instr]bool // in a checked pair
	global   map[*ptxast.Instr]bool // a generic access resolved to global memory
}

func newDenominator(f *ptxast.Func) *denominator {
	d := &denominator{
		space:    map[*ptxast.Instr]string{},
		executed: map[*ptxast.Instr]bool{},
		paired:   map[*ptxast.Instr]bool{},
		global:   map[*ptxast.Instr]bool{},
	}
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		if in, ok := s.(*ptxast.Instr); ok {
			if sp, ok := memSpace(in); ok {
				d.space[in] = sp
				d.order = append(d.order, in)
			}
		}
		return true
	})
	return d
}

// fill sets r.Accesses and r.Excluded.
func (d *denominator) fill(r *Report) {
	r.Accesses = len(d.order)
	var notShared, unreached, unpaired int
	for _, in := range d.order {
		switch {
		case d.space[in] == "other" || d.global[in] && !d.executed[in]:
			notShared++
		case !d.executed[in]:
			unreached++
		case !d.paired[in]:
			unpaired++
		}
	}
	r.Excluded = nil
	for _, x := range []Exclusion{{excludeNotShared, notShared}, {excludeUnreached, unreached}, {excludeUnpaired, unpaired}} {
		if x.Count > 0 {
			r.Excluded = append(r.Excluded, x)
		}
	}
}

// sharedFree reports whether nothing in f can touch shared memory, so
// that no CTA shape is needed to know that no pair can be checked. A
// generic address can point into shared memory only through a shared
// variable or cvta from the shared window, so with neither every generic
// access is to another space.
func sharedFree(m *ptxast.Module, f *ptxast.Func, d *denominator) bool {
	shared := map[string]bool{}
	for _, decl := range m.Decls {
		if v, ok := decl.(*ptxast.Var); ok && v.Space == "shared" {
			for _, dd := range v.Declared {
				shared[dd.Name] = true
			}
		}
	}
	free := true
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		switch s := s.(type) {
		case *ptxast.Var:
			if s.Space == "shared" {
				free = false
			}
		case *ptxast.Instr:
			if touchesShared(s, shared) {
				free = false
			}
		}
		return free
	})
	return free
}
