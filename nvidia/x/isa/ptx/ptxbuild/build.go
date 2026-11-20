package ptxbuild

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A Type is a PTX fundamental type, without the dot.
type Type string

const (
	Pred Type = "pred"
	B16  Type = "b16"
	B32  Type = "b32"
	B64  Type = "b64"
	U16  Type = "u16"
	U32  Type = "u32"
	U64  Type = "u64"
	S16  Type = "s16"
	S32  Type = "s32"
	S64  Type = "s64"
	F16  Type = "f16"
	F32  Type = "f32"
	F64  Type = "f64"
)

// A Module builds a PTX module. Its zero value is not usable; call
// NewModule.
type Module struct {
	version string
	target  string
	globals []*ptxast.Var
	funcs   []*Func
	err     []error
}

// NewModule returns a module for PTX ISA version (such as "9.0") and
// target (such as "sm_121a"), with 64-bit addresses.
func NewModule(version, target string) *Module {
	return &Module{version: version, target: target}
}

// Global declares a module-scope variable in space ("global", "shared",
// "const") of n elements of type t, aligned to align bytes if align is
// not zero, and returns its symbol.
func (m *Module) Global(space string, t Type, name string, n, align int) *ptxast.Sym {
	d := ptxast.Declarator{Name: name}
	if n > 1 {
		d.Dims = []int{n}
	}
	m.globals = append(m.globals, &ptxast.Var{
		Linkage: []string{"visible"}, Space: space, Align: align, Type: string(t),
		Declared: []ptxast.Declarator{d},
	})
	return &ptxast.Sym{Name: name}
}

// Entry starts a kernel named name.
func (m *Module) Entry(name string) *Func {
	f := &Func{m: m, name: name, entry: true, labels: make(map[string]*label), regs: make(map[string]Type)}
	m.funcs = append(m.funcs, f)
	return f
}

// Func starts a device function named name.
func (m *Module) Func(name string) *Func {
	f := m.Entry(name)
	f.entry = false
	return f
}

// A Func builds the body of a kernel or device function. Instructions
// are appended in order; Module validates them.
type Func struct {
	m       *Module
	name    string
	entry   bool
	params  []*ptxast.Var
	returns []*ptxast.Var
	ptypes  map[string]Type
	attrs   []*ptxast.Directive
	regs    map[string]Type // declared registers by name
	counts  map[string]int  // registers allocated per prefix
	body    []ptxast.Stmt
	labels  map[string]*label
	ncalls  int
}

type label struct {
	sym    *ptxast.Sym
	placed bool
}

// Param declares a parameter of type t and returns its symbol, for use in
// an address: f.Inst("ld.param.u64", r, ptxbuild.Addr(p, 0)).
func (f *Func) Param(t Type, name string) *ptxast.Sym {
	f.params = append(f.params, &ptxast.Var{Space: "param", Type: string(t), Declared: []ptxast.Declarator{{Name: name}}})
	f.paramType(name, t)
	return &ptxast.Sym{Name: name}
}

// Return declares a return parameter of a device function.
func (f *Func) Return(t Type, name string) *ptxast.Sym {
	f.returns = append(f.returns, &ptxast.Var{Space: "param", Type: string(t), Declared: []ptxast.Declarator{{Name: name}}})
	f.paramType(name, t)
	return &ptxast.Sym{Name: name}
}

func (f *Func) paramType(name string, t Type) {
	if f.ptypes == nil {
		f.ptypes = make(map[string]Type)
	}
	f.ptypes[name] = t
}

// MaxNTID sets the .maxntid launch bound.
func (f *Func) MaxNTID(x, y, z int) {
	f.attrs = append(f.attrs, &ptxast.Directive{Name: ".maxntid", Args: fmt.Sprintf("%d, %d, %d", x, y, z)})
}

// regPrefix is the register name prefix nvcc uses for each type class.
func regPrefix(t Type) string {
	switch {
	case t == Pred:
		return "%p"
	case t == F32:
		return "%f"
	case t == F64:
		return "%fd"
	case t == F16:
		return "%h"
	}
	switch ptx.TypeBitSize(string(t)) {
	case 16:
		return "%rs"
	case 64:
		return "%rd"
	case 128:
		return "%rq"
	}
	return "%r"
}

// Reg allocates a register of type t.
func (f *Func) Reg(t Type) *ptxast.Reg {
	if f.counts == nil {
		f.counts = make(map[string]int)
	}
	p := regPrefix(t)
	f.counts[p]++
	name := p + strconv.Itoa(f.counts[p])
	f.regs[name] = declType(t)
	return &ptxast.Reg{Name: name}
}

// declType is the type a register of type t is declared with: the bit
// type of its width, except for predicates and floats.
func declType(t Type) Type {
	switch t {
	case Pred, F32, F64:
		return t
	}
	return Type("b" + strconv.Itoa(ptx.TypeBitSize(string(t))))
}

// Label returns a new label named name. Place it with Mark.
func (f *Func) Label(name string) *ptxast.Sym {
	if l, ok := f.labels[name]; ok {
		f.errorf("label %s declared twice", name)
		return l.sym
	}
	s := &ptxast.Sym{Name: name}
	f.labels[name] = &label{sym: s}
	return s
}

// Mark places label l before the next instruction.
func (f *Func) Mark(l *ptxast.Sym) {
	lb, ok := f.labels[l.Name]
	switch {
	case !ok:
		f.errorf("label %s not declared with Label", l.Name)
		return
	case lb.placed:
		f.errorf("label %s placed twice", l.Name)
		return
	}
	lb.placed = true
	f.body = append(f.body, &ptxast.Label{Name: l.Name})
}

// Inst appends an instruction. The opcode is the mnemonic with its
// modifiers, "add.s32".
func (f *Func) Inst(opcode string, args ...ptxast.Operand) *ptxast.Instr {
	parts := strings.Split(opcode, ".")
	in := &ptxast.Instr{Mnemonic: parts[0], Args: args}
	if len(parts) > 1 {
		in.Mods = parts[1:]
	}
	f.body = append(f.body, in)
	return in
}

// If returns a builder whose instructions are guarded by predicate p:
// f.If(p).Inst("bra", done).
func (f *Func) If(p *ptxast.Reg) Guarded {
	return Guarded{f, &ptxast.Guard{Pred: p.Name}}
}

// IfNot is like If but guards by the negation of p.
func (f *Func) IfNot(p *ptxast.Reg) Guarded {
	return Guarded{f, &ptxast.Guard{Neg: true, Pred: p.Name}}
}

// Guarded appends guarded instructions.
type Guarded struct {
	f *Func
	g *ptxast.Guard
}

// Inst appends a guarded instruction.
func (g Guarded) Inst(opcode string, args ...ptxast.Operand) *ptxast.Instr {
	in := g.f.Inst(opcode, args...)
	in.Guard = &ptxast.Guard{Neg: g.g.Neg, Pred: g.g.Pred}
	return in
}

// Call appends a call of device function callee with arguments args,
// storing its results in rets. Each argument and result is passed
// through a .param of its register's or the callee's declared type.
func (f *Func) Call(callee *Func, rets []*ptxast.Reg, args ...ptxast.Operand) {
	f.ncalls++
	b := new(ptxast.Block)
	if len(args) != len(callee.params) {
		f.errorf("call %s: %d arguments, %s has %d parameters", callee.name, len(args), callee.name, len(callee.params))
		return
	}
	if len(rets) != len(callee.returns) {
		f.errorf("call %s: %d results, %s returns %d", callee.name, len(rets), callee.name, len(callee.returns))
		return
	}
	var in, out []ptxast.Operand
	for i, a := range args {
		t := callee.params[i].Type
		name := fmt.Sprintf("param%d_%d", f.ncalls, i)
		b.Stmts = append(b.Stmts,
			&ptxast.Var{Space: "param", Type: t, Declared: []ptxast.Declarator{{Name: name}}},
			&ptxast.Instr{Mnemonic: "st", Mods: []string{"param", t}, Args: []ptxast.Operand{Addr(&ptxast.Sym{Name: name}, 0), a}})
		in = append(in, &ptxast.Sym{Name: name})
	}
	var loads []ptxast.Stmt
	for i, r := range rets {
		t := callee.returns[i].Type
		name := fmt.Sprintf("retval%d_%d", f.ncalls, i)
		b.Stmts = append(b.Stmts, &ptxast.Var{Space: "param", Type: t, Declared: []ptxast.Declarator{{Name: name}}})
		loads = append(loads, &ptxast.Instr{Mnemonic: "ld", Mods: []string{"param", t}, Args: []ptxast.Operand{r, Addr(&ptxast.Sym{Name: name}, 0)}})
		out = append(out, &ptxast.Sym{Name: name})
	}
	call := &ptxast.Instr{Mnemonic: "call", Mods: []string{"uni"}}
	if len(out) > 0 {
		call.Args = append(call.Args, &ptxast.List{Elems: out})
	}
	call.Args = append(call.Args, &ptxast.Sym{Name: callee.name})
	if len(in) > 0 {
		call.Args = append(call.Args, &ptxast.List{Elems: in})
	}
	b.Stmts = append(b.Stmts, call)
	b.Stmts = append(b.Stmts, loads...)
	f.body = append(f.body, b)
}

func (f *Func) errorf(format string, args ...any) {
	f.m.err = append(f.m.err, fmt.Errorf("%s: %s", f.name, fmt.Sprintf(format, args...)))
}

// Operand constructors.

// Imm returns an integer immediate.
func Imm(n int64) *ptxast.Imm { return &ptxast.Imm{Text: strconv.FormatInt(n, 10)} }

// Float32 returns a .f32 immediate in PTX's exact hexadecimal form,
// 0f3F800000 for 1.
func Float32(v float32) *ptxast.Imm {
	return &ptxast.Imm{Text: fmt.Sprintf("0f%08X", math.Float32bits(v))}
}

// Float64 returns a .f64 immediate, 0d3FF0000000000000 for 1.
func Float64(v float64) *ptxast.Imm {
	return &ptxast.Imm{Text: fmt.Sprintf("0d%016X", math.Float64bits(v))}
}

// Addr returns the memory operand [base+offset]; base is a register or a
// symbol.
func Addr(base ptxast.Operand, offset int64) *ptxast.Addr {
	return &ptxast.Addr{Base: base, Offset: offset}
}

// Special returns a special register, such as %tid.x.
func Special(name string) *ptxast.Reg { return &ptxast.Reg{Name: name} }

// Vec returns a vector operand {a, b, ...}.
func Vec(elems ...ptxast.Operand) *ptxast.Vec { return &ptxast.Vec{Elems: elems} }

// Module validates the module and returns its syntax tree. The error,
// if any, names each offending instruction and operand.
func (m *Module) Module() (*ptxast.Module, error) {
	errs := append([]error(nil), m.err...)
	maj, min, ok := strings.Cut(m.version, ".")
	vmaj, err1 := strconv.Atoi(maj)
	vmin, err2 := strconv.Atoi(min)
	if !ok || err1 != nil || err2 != nil {
		errs = append(errs, fmt.Errorf("version %q: want major.minor", m.version))
	}
	mod := &ptxast.Module{Decls: []ptxast.Decl{
		&ptxast.Version{Major: vmaj, Minor: vmin},
		&ptxast.Target{Names: []string{m.target}},
		&ptxast.AddressSize{Bits: 64},
	}}
	for _, g := range m.globals {
		mod.Decls = append(mod.Decls, g)
	}
	for _, f := range m.funcs {
		errs = append(errs, f.check()...)
		mod.Decls = append(mod.Decls, f.syntax())
	}
	if len(errs) == 0 {
		errs = append(errs, audit(mod)...)
	}
	if len(errs) > 0 {
		return nil, fmt.Errorf("ptxbuild: %w", errors.Join(errs...))
	}
	return mod, nil
}

// syntax returns the function's syntax tree, with its register
// declarations first.
func (f *Func) syntax() *ptxast.Func {
	fn := &ptxast.Func{Linkage: []string{"visible"}, Entry: f.entry, Name: f.name, Attrs: f.attrs}
	fn.Params = append([]*ptxast.Var{}, f.params...)
	if !f.entry {
		fn.Returns = append([]*ptxast.Var{}, f.returns...)
	}
	body := &ptxast.Block{}
	byDecl := make(map[string]Type)
	for name, t := range f.regs {
		byDecl[prefixOf(name)] = t
	}
	var prefixes []string
	for p := range f.counts {
		prefixes = append(prefixes, p)
	}
	sort.Strings(prefixes)
	for _, p := range prefixes {
		body.Stmts = append(body.Stmts, &ptxast.Var{
			Space: "reg", Type: string(byDecl[p]),
			Declared: []ptxast.Declarator{{Name: p, Count: f.counts[p] + 1}},
		})
	}
	body.Stmts = append(body.Stmts, f.body...)
	fn.Body = body
	return fn
}

func prefixOf(reg string) string {
	return strings.TrimRight(reg, "0123456789")
}
