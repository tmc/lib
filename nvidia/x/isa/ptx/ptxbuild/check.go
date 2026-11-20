package ptxbuild

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// uniform lists instructions whose operands all have the instruction's
// type, by operand count including the destination. shift marks those
// whose last operand is a .u32 shift amount instead.
var uniform = map[string]struct {
	n     int
	shift bool
}{
	"add": {n: 3}, "sub": {n: 3}, "mul": {n: 3}, "div": {n: 3}, "rem": {n: 3},
	"min": {n: 3}, "max": {n: 3}, "and": {n: 3}, "or": {n: 3}, "xor": {n: 3},
	"mad": {n: 4}, "fma": {n: 4},
	"not": {n: 2}, "neg": {n: 2}, "abs": {n: 2}, "mov": {n: 2},
	"rcp": {n: 2}, "sqrt": {n: 2}, "rsqrt": {n: 2}, "ex2": {n: 2}, "lg2": {n: 2},
	"sin": {n: 2}, "cos": {n: 2},
	"shl": {n: 3, shift: true}, "shr": {n: 3, shift: true},
}

// check validates the function's instructions against the ISA tables
// and its own declarations.
func (f *Func) check() []error {
	var errs []error
	syms := make(map[string]bool)
	for _, v := range append(append([]*ptxast.Var{}, f.params...), f.returns...) {
		syms[v.Declared[0].Name] = true
	}
	for _, g := range f.m.globals {
		syms[g.Declared[0].Name] = true
	}
	funcs := make(map[string]bool)
	for _, g := range f.m.funcs {
		funcs[g.name] = true
	}
	n := 0
	var walk func(stmts []ptxast.Stmt, local map[string]bool)
	walk = func(stmts []ptxast.Stmt, local map[string]bool) {
		for _, s := range stmts {
			switch s := s.(type) {
			case *ptxast.Block:
				inner := make(map[string]bool)
				for k := range local {
					inner[k] = true
				}
				walk(s.Stmts, inner)
			case *ptxast.Var:
				for _, d := range s.Declared {
					local[d.Name] = true
				}
			case *ptxast.Instr:
				n++
				for _, err := range f.checkInstr(s, func(name string) bool { return syms[name] || local[name] }, funcs) {
					errs = append(errs, fmt.Errorf("%s: instruction %d (%s): %w", f.name, n, s, err))
				}
			}
		}
	}
	walk(f.body, make(map[string]bool))
	for name, l := range f.labels {
		if !l.placed {
			errs = append(errs, fmt.Errorf("%s: label %s never placed with Mark", f.name, name))
		}
	}
	return errs
}

func (f *Func) checkInstr(in *ptxast.Instr, isSym func(string) bool, funcs map[string]bool) []error {
	var errs []error
	add := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }
	if !ptx.IsInstructionKeyword(in.Mnemonic) {
		add("unknown instruction %s", in.Mnemonic)
		return errs
	}
	for _, m := range in.Mods {
		if !ptx.IsInstructionQualifier(in.Mnemonic, m) {
			add("%s has no qualifier .%s", in.Mnemonic, m)
		}
	}
	if g := in.Guard; g != nil {
		if t, ok := f.regs[g.Pred]; !ok {
			add("guard %s is not a declared register", g.Pred)
		} else if t != Pred {
			add("guard %s is .%s, not .pred", g.Pred, t)
		}
	}
	for i, x := range in.Args {
		ptxast.Regs(x, func(r *ptxast.Reg) {
			if _, ok := f.regs[r.Name]; !ok && !ptx.IsSpecialRegister(r.Base()) {
				add("operand %d: register %s is not declared", i+1, r.Name)
			}
		})
		switch x := x.(type) {
		case *ptxast.Addr:
			if s, ok := x.Base.(*ptxast.Sym); ok && !isSym(s.Name) {
				add("operand %d: [%s] names no parameter or variable", i+1, s.Name)
			}
		case *ptxast.Sym:
			switch {
			case in.Mnemonic == "bra" || in.Mnemonic == "brx":
				if _, ok := f.labels[x.Name]; !ok {
					add("operand %d: branch target %s is not a label", i+1, x.Name)
				}
			case in.Mnemonic == "call":
				if !funcs[x.Name] {
					add("operand %d: %s is not a function", i+1, x.Name)
				}
			case !isSym(x.Name) && !funcs[x.Name]:
				add("operand %d: %s names no variable", i+1, x.Name)
			}
		}
	}
	if len(errs) > 0 {
		return errs
	}
	return append(errs, f.checkTypes(in)...)
}

// checkTypes checks operand count and register widths for the
// instructions in uniform, and register widths for setp, selp and cvt.
func (f *Func) checkTypes(in *ptxast.Instr) []error {
	var errs []error
	t := instrType(in)
	if t == "" {
		return nil
	}
	want := func(i int, t string) {
		if i >= len(in.Args) {
			return
		}
		r, ok := in.Args[i].(*ptxast.Reg)
		if !ok || ptx.IsSpecialRegister(r.Base()) {
			return
		}
		got := f.regs[r.Name]
		gb, wb := ptx.TypeBitSize(string(got)), ptx.TypeBitSize(t)
		switch {
		case t == "pred" || got == Pred:
			if t != string(got) {
				errs = append(errs, fmt.Errorf("operand %d: %s is .%s, want .%s", i+1, r.Name, got, t))
			}
		case gb != wb:
			errs = append(errs, fmt.Errorf("operand %d: %s is a %d-bit register, %s wants %d bits", i+1, r.Name, gb, in.Opcode(), wb))
		case (got == F32 || got == F64) && !strings.HasPrefix(t, "f") && !strings.HasPrefix(t, "b"):
			errs = append(errs, fmt.Errorf("operand %d: %s is .%s, %s wants .%s", i+1, r.Name, got, in.Opcode(), t))
		}
	}
	switch in.Mnemonic {
	case "setp":
		if len(in.Args) < 3 {
			return []error{fmt.Errorf("%s wants at least 3 operands, has %d", in.Opcode(), len(in.Args))}
		}
		want(0, "pred")
		want(1, t)
		want(2, t)
		return errs
	case "selp":
		if len(in.Args) != 4 {
			return []error{fmt.Errorf("%s wants 4 operands, has %d", in.Opcode(), len(in.Args))}
		}
		want(0, t)
		want(1, t)
		want(2, t)
		want(3, "pred")
		return errs
	case "cvt":
		types := dataTypes(in)
		if len(types) == 2 && len(in.Args) == 2 {
			want(0, types[0])
			want(1, types[1])
		}
		return errs
	}
	u, ok := uniform[in.Mnemonic]
	if !ok || in.HasMod("wide") || in.HasMod("cc") {
		return nil
	}
	if len(in.Args) != u.n {
		return []error{fmt.Errorf("%s wants %d operands, has %d", in.Opcode(), u.n, len(in.Args))}
	}
	for i := range in.Args {
		if u.shift && i == len(in.Args)-1 {
			want(i, "u32")
			continue
		}
		want(i, t)
	}
	return errs
}

// instrType returns the instruction's operand type: its last modifier
// that is a data type, or "".
func instrType(in *ptxast.Instr) string {
	ts := dataTypes(in)
	if len(ts) == 0 {
		return ""
	}
	return ts[len(ts)-1]
}

func dataTypes(in *ptxast.Instr) []string {
	var ts []string
	for _, m := range in.Mods {
		if ptx.IsDataType(m) {
			ts = append(ts, m)
		}
	}
	return ts
}

// audit checks the printed module with package ptx's architecture and
// version audits: each instruction's minimum target and PTX version.
func audit(mod *ptxast.Module) []error {
	m, err := ptx.ParseString(mod.String())
	if err != nil {
		return []error{fmt.Errorf("printed module does not parse: %w", err)}
	}
	var errs []error
	if err := m.AuditArchitecture(""); err != nil {
		errs = append(errs, err)
	}
	if err := m.AuditVersion(""); err != nil {
		errs = append(errs, err)
	}
	return errs
}
