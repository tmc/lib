package ptxast

import (
	"strconv"
	"strings"
)

// A Module is a parsed PTX module: its module-scope declarations in
// source order.
type Module struct {
	Decls []Decl
}

// A Decl is a module-scope declaration: *Version, *Target, *AddressSize,
// *File, *Var, *Func, *Directive or *Raw.
type Decl interface{ decl() }

// A Stmt is a statement in a function body: *Instr, *Label, *Var,
// *Block, *Directive or *Raw.
type Stmt interface{ stmt() }

// Version is the .version directive.
type Version struct {
	Line         int
	Major, Minor int
}

// Target is the .target directive. Names holds the target and its
// options, such as "sm_121a" or "texmode_independent".
type Target struct {
	Line  int
	Names []string
}

// AddressSize is the .address_size directive.
type AddressSize struct {
	Line int
	Bits int
}

// File is the .file directive. Rest holds the optional timestamp and
// size text that follows the name, or "".
type File struct {
	Line  int
	Index int
	Name  string // unquoted
	Rest  string
}

// A Var declares variables or registers in a state space, at module
// scope, in a function body, or as a function parameter:
//
//	.reg .b32 %r<5>;
//	.extern .shared .align 16 .b8 smem[];
//	.param .u64 .ptr .global .align 16 out
type Var struct {
	Line     int
	Linkage  []string // "visible", "extern", "weak", "common", without dots
	Space    string   // "reg", "param", "global", "shared", "const", "local", ...
	Align    int      // .align, or 0
	Vector   int      // 2, 4 or 8 for .v2/.v4/.v8, or 0
	Type     string   // "u32", "pred", "b8", ... without the dot
	Ptr      *Ptr     // .ptr attribute of a kernel parameter, or nil
	Declared []Declarator
}

// Ptr is the .ptr attribute of a kernel parameter.
type Ptr struct {
	Space string // "global", "shared", ... or ""
	Align int    // or 0
}

// A Declarator names one variable of a declaration.
type Declarator struct {
	Name  string
	Count int    // N of a parameterized name %r<N>, or 0
	Dims  []int  // array dimensions; -1 for an unsized []
	Init  string // initializer text after "=", or ""
}

// A Func is a kernel (.entry) or a device function (.func).
type Func struct {
	Line    int
	Linkage []string // "visible", "extern", "weak", without dots
	Entry   bool
	Returns []*Var // return parameters of a .func
	Name    string
	Params  []*Var
	Attrs   []*Directive // .maxntid, .noreturn, ... between ")" and the body
	Body    *Block       // nil for a declaration without a body
}

// A Block is a brace-delimited statement list.
type Block struct {
	Line  int
	Stmts []Stmt
}

// A Label marks the statement that follows it.
type Label struct {
	Line int
	Name string
}

// An Instr is an instruction statement.
//
//	@!%p1 ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1+16];
type Instr struct {
	Line     int
	Guard    *Guard
	Mnemonic string   // "ld"
	Mods     []string // "global", "v4", "f32", without dots
	Args     []Operand
}

// Opcode returns the mnemonic and its modifiers, as in "ld.global.f32".
func (in *Instr) Opcode() string {
	if len(in.Mods) == 0 {
		return in.Mnemonic
	}
	return in.Mnemonic + "." + strings.Join(in.Mods, ".")
}

// HasMod reports whether the instruction carries modifier m (without a
// dot).
func (in *Instr) HasMod(m string) bool {
	for _, x := range in.Mods {
		if x == m {
			return true
		}
	}
	return false
}

// Guard is an instruction's guard predicate, @%p or @!%p.
type Guard struct {
	Neg  bool
	Pred string
}

// A Directive is a statement or function attribute this package keeps as
// text: .loc, .pragma, .maxntid and the like. Args is the text after the
// name. Semi reports whether a ";" terminated it.
type Directive struct {
	Line int
	Name string // with the dot, ".loc"
	Args string
	Semi bool
}

// Raw is source text this package does not model, kept verbatim so that
// printing reproduces it: a .section block, for example.
type Raw struct {
	Line int
	Text string
}

func (*Version) decl()     {}
func (*Target) decl()      {}
func (*AddressSize) decl() {}
func (*File) decl()        {}
func (*Var) decl()         {}
func (*Func) decl()        {}
func (*Directive) decl()   {}
func (*Raw) decl()         {}

func (*Instr) stmt()     {}
func (*Label) stmt()     {}
func (*Var) stmt()       {}
func (*Block) stmt()     {}
func (*Directive) stmt() {}
func (*Raw) stmt()       {}

// An Operand is an instruction operand: *Reg, *Imm, *Sym, *Addr, *Vec,
// *CoordAddr, *Pair, *Not, *List or *RawOperand.
type Operand interface{ operand() }

// Reg is a register, %r1, or a special register with its component,
// %tid.x.
type Reg struct {
	Name string
}

// Base returns the register without a vector component: %tid for %tid.x.
func (r *Reg) Base() string {
	if i := strings.IndexByte(r.Name, '.'); i >= 0 {
		return r.Name[:i]
	}
	return r.Name
}

// Imm is an integer or floating-point literal, kept as written: -1,
// 0x3210, 0f3F800000.
type Imm struct {
	Text string
}

// Int returns the value of an integer literal as a signed integer. A
// literal above the int64 range, such as 0xffffffffffffffff, wraps; use
// Uint for those.
func (x *Imm) Int() (int64, bool) {
	neg := strings.HasPrefix(x.Text, "-")
	u, ok := parseUint(strings.TrimPrefix(x.Text, "-"))
	if !ok {
		return 0, false
	}
	if neg {
		return -int64(u), true
	}
	return int64(u), true
}

// Uint returns the value of a non-negative integer literal.
func (x *Imm) Uint() (uint64, bool) {
	if strings.HasPrefix(x.Text, "-") {
		return 0, false
	}
	return parseUint(x.Text)
}

// parseUint parses a PTX integer literal without its sign: decimal, 0x
// hexadecimal, 0b binary or 0 octal, with an optional U suffix.
func parseUint(t string) (uint64, bool) {
	t = strings.TrimSuffix(strings.TrimSuffix(t, "U"), "u")
	var u uint64
	var err error
	switch {
	case len(t) > 2 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X'):
		u, err = strconv.ParseUint(t[2:], 16, 64)
	case len(t) > 2 && t[0] == '0' && (t[1] == 'b' || t[1] == 'B'):
		u, err = strconv.ParseUint(t[2:], 2, 64)
	case len(t) > 1 && t[0] == '0':
		u, err = strconv.ParseUint(t[1:], 8, 64)
	default:
		u, err = strconv.ParseUint(t, 10, 64)
	}
	return u, err == nil
}

// Sym is a symbol: a label, variable, parameter or function name, with
// an optional byte offset (sym+8). The sink "_" is a Sym.
type Sym struct {
	Name   string
	Offset int64
}

// Addr is a memory operand, [base+offset]. Base is a *Reg, *Sym or
// *Imm.
type Addr struct {
	Base   Operand
	Offset int64
}

// CoordAddr is a texture, surface or tensor-map operand with
// coordinates, [tmap, {%r1, %r2}].
type CoordAddr struct {
	Ref    Operand
	Coords []Operand
}

// Vec is a brace-delimited vector operand, {%f1, %f2}.
type Vec struct {
	Elems []Operand
}

// Pair is the two-destination form p|q of setp and similar instructions.
type Pair struct {
	A, B Operand
}

// Not is a negated predicate operand, !%p.
type Not struct {
	X Operand
}

// List is a parenthesized operand list, as in the return and argument
// lists of call.
type List struct {
	Elems []Operand
}

// RawOperand is operand text this package does not model, kept
// verbatim.
type RawOperand struct {
	Text string
}

func (*Reg) operand()        {}
func (*Imm) operand()        {}
func (*Sym) operand()        {}
func (*Addr) operand()       {}
func (*CoordAddr) operand()  {}
func (*Vec) operand()        {}
func (*Pair) operand()       {}
func (*Not) operand()        {}
func (*List) operand()       {}
func (*RawOperand) operand() {}

// Version returns the module's .version as written, "9.5", or "".
func (m *Module) Version() string {
	for _, d := range m.Decls {
		if v, ok := d.(*Version); ok {
			return strconv.Itoa(v.Major) + "." + strconv.Itoa(v.Minor)
		}
	}
	return ""
}

// Target returns the first name of the module's .target, or "".
func (m *Module) Target() string {
	for _, d := range m.Decls {
		if t, ok := d.(*Target); ok && len(t.Names) > 0 {
			return t.Names[0]
		}
	}
	return ""
}

// Funcs returns the module's functions, declarations included, in source
// order.
func (m *Module) Funcs() []*Func {
	var fs []*Func
	for _, d := range m.Decls {
		if f, ok := d.(*Func); ok {
			fs = append(fs, f)
		}
	}
	return fs
}

// Func returns the function named name with a body, or nil.
func (m *Module) Func(name string) *Func {
	for _, f := range m.Funcs() {
		if f.Name == name && f.Body != nil {
			return f
		}
	}
	return nil
}
