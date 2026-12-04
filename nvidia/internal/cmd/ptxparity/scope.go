package main

import (
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// scope returns the names of entry and every function it calls, directly
// or indirectly. It returns nil if the module has no function named entry.
func scope(m *ptxast.Module, entry string) map[string]bool {
	if f := m.Func(entry); f == nil || f.Body == nil {
		return nil
	}
	seen := map[string]bool{entry: true}
	work := []string{entry}
	for len(work) > 0 {
		f := m.Func(work[len(work)-1])
		work = work[:len(work)-1]
		if f == nil {
			continue
		}
		for _, in := range ptxast.Instrs(f.Body) {
			if in.Mnemonic != "call" {
				continue
			}
			for _, a := range in.Args {
				s, ok := a.(*ptxast.Sym)
				if !ok || seen[s.Name] {
					continue
				}
				if g := m.Func(s.Name); g != nil && g.Body != nil {
					seen[s.Name] = true
					work = append(work, s.Name)
				}
			}
		}
	}
	return seen
}

// propagates reports whether an instruction with this mnemonic carries an
// integer value from its sources to its destination.
var propagates = map[string]bool{
	"mov": true, "add": true, "sub": true, "mul": true, "mad": true,
	"shl": true, "shr": true, "cvt": true, "cvta": true, "and": true,
	"or": true, "xor": true, "selp": true, "neg": true, "abs": true,
	"min": true, "max": true, "div": true, "rem": true,
}

// region returns the source lines of the instructions in the functions of
// sc whose line text matches re, together with the lines on the forward
// data flow from each match that is an integer operation. The flow passes
// through integer operations and stops at, but includes, the first
// instruction of any other kind that reads a value from it. It returns the
// lines of the matched sites separately from the region.
func region(m *ptxast.Module, text []string, sc map[string]bool, re *regexp.Regexp) (sites, lines map[int]bool) {
	sites = make(map[int]bool)
	lines = make(map[int]bool)
	for _, f := range m.Funcs() {
		if !sc[f.Name] || f.Body == nil {
			continue
		}
		ins := ptxast.Instrs(f.Body)
		tainted := make(map[string]bool)
		for _, in := range ins {
			if in.Line < 1 || in.Line > len(text) || !re.MatchString(strings.TrimSpace(text[in.Line-1])) {
				continue
			}
			sites[in.Line] = true
			lines[in.Line] = true
			if propagates[in.Mnemonic] {
				if d := dest(in); d != "" {
					tainted[d] = true
				}
			}
		}
		if len(tainted) == 0 {
			continue
		}
		// Iterate to a fixed point: PTX loops let a use precede its
		// definition in source order.
		for changed := true; changed; {
			changed = false
			for _, in := range ins {
				if !reads(in, tainted) {
					continue
				}
				if !lines[in.Line] {
					lines[in.Line] = true
					changed = true
				}
				if propagates[in.Mnemonic] {
					if d := dest(in); d != "" && !tainted[d] {
						tainted[d] = true
						changed = true
					}
				}
			}
		}
	}
	return sites, lines
}

// dest returns the destination register of a register-writing
// instruction, or "".
func dest(in *ptxast.Instr) string {
	if len(in.Args) == 0 {
		return ""
	}
	if r, ok := in.Args[0].(*ptxast.Reg); ok {
		return r.Name
	}
	return ""
}

// reads reports whether in reads any register in set. For an instruction
// with a register destination, the first operand is not a read.
func reads(in *ptxast.Instr, set map[string]bool) bool {
	args := in.Args
	if dest(in) != "" {
		args = args[1:]
	}
	found := false
	for _, a := range args {
		ptxast.Regs(a, func(r *ptxast.Reg) {
			if set[r.Name] {
				found = true
			}
		})
	}
	return found
}
