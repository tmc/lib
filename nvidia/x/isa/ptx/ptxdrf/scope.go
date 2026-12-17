package ptxdrf

import (
	"fmt"
	"maps"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// scopeRegs renames, in place, each register declared in a nested block
// whose name is declared more than once in f, so that a register name
// names one register. A nested declaration shadows an outer one and is
// not visible outside its block (PTX 5.2); the checker keys registers by
// name. Renamed registers have names no PTX source can spell, so a
// second call changes nothing.
func scopeRegs(f *ptxast.Func) {
	if f.Body == nil {
		return
	}
	count := map[string]int{}
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		if v, ok := s.(*ptxast.Var); ok && v.Space == "reg" {
			for _, d := range v.Declared {
				for _, n := range declNames(d) {
					count[n]++
				}
			}
		}
		return true
	})
	next := 0
	var walk func(b *ptxast.Block, env map[string]string, nested bool)
	walk = func(b *ptxast.Block, env map[string]string, nested bool) {
		env = maps.Clone(env)
		for _, s := range b.Stmts {
			v, ok := s.(*ptxast.Var)
			if !ok || v.Space != "reg" {
				continue
			}
			for i, d := range v.Declared {
				old := declNames(d)
				clash := false
				for _, n := range old {
					clash = clash || count[n] > 1
				}
				if nested && clash {
					next++
					d.Name = fmt.Sprintf("%s@%d", d.Name, next)
					if d.Count > 0 {
						d.Name += "_"
					}
					v.Declared[i] = d
				}
				for j, n := range declNames(d) {
					env[old[j]] = n
				}
			}
		}
		rename := func(r *ptxast.Reg) {
			base, rest := r.Name, ""
			if i := strings.IndexByte(base, '.'); i >= 0 {
				base, rest = base[:i], base[i:]
			}
			if n, ok := env[base]; ok {
				r.Name = n + rest
			}
		}
		for _, s := range b.Stmts {
			switch s := s.(type) {
			case *ptxast.Instr:
				if s.Guard != nil {
					r := &ptxast.Reg{Name: s.Guard.Pred}
					rename(r)
					s.Guard.Pred = r.Name
				}
				for _, a := range s.Args {
					ptxast.Regs(a, rename)
				}
			case *ptxast.Block:
				walk(s, env, true)
			}
		}
	}
	walk(f.Body, map[string]string{}, false)
}

// declNames returns the registers d declares.
func declNames(d ptxast.Declarator) []string {
	if d.Count == 0 {
		return []string{d.Name}
	}
	out := make([]string, d.Count)
	for i := range out {
		out[i] = fmt.Sprint(d.Name, i)
	}
	return out
}
