package racedet

//go:generate sh -c "cd testdata && nvcc -ptx -arch=sm_121a -lineinfo -o litmus.sm_121a.ptx litmus.cu && sed -i.orig 's|/.*/\\(litmus\\.cu\\)|\\1|' litmus.sm_121a.ptx && rm litmus.sm_121a.ptx.orig"
//go:generate sh -c "cd testdata/corpus && for f in positive doublebuf reduce warpww; do nvcc -ptx -arch=sm_121a -lineinfo -o ${DOLLAR}f.sm_121a.ptx ${DOLLAR}f.cu && sed -i.orig \"s|/.*/\\(${DOLLAR}f\\.cu\\)|\\1|\" ${DOLLAR}f.sm_121a.ptx && rm ${DOLLAR}f.sm_121a.ptx.orig || exit 1; done"

import (
	_ "embed"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A Runtime selects the device code Instrument's hooks call.
type Runtime int

const (
	// RuntimeOff makes every hook return at once: the module computes
	// what the original does.
	RuntimeOff Runtime = iota
	// RuntimeTrace makes the hooks append Events to a device buffer;
	// see [Run].
	RuntimeTrace
)

//go:embed runtime_off.ptx
var runtimeOffSrc string

//go:embed runtime_trace.ptx
var runtimeTraceSrc string

// Names the trace runtime defines.
const (
	hookAccess  = "__racedet_access"
	hookBar     = "__racedet_bar"
	hookBulk    = "__racedet_bulk"
	symBuf      = "__racedet_buf"
	symCap      = "__racedet_cap"
	symCursor   = "__racedet_cursor"
	symDropped  = "__racedet_dropped"
	racedetName = "__racedet_"
	addrReg     = "%racedet_addr"
	sizeReg     = "%racedet_size"
)

// Instrument is a [ptxpass.Pass] that inserts a call to the runtime's
// __racedet_access before every shared memory load and store, and a call
// to __racedet_bar after every bar.sync 0 (or barrier.sync 0) over the
// whole CTA, and appends the runtime's functions to the module. A hook
// runs under its instruction's guard. Its arguments are the access's
// shared address, size and kind, or the barrier's id, and the
// instruction's line in the original PTX.
//
// The accesses it hooks are ld.shared and st.shared, with .shared::cta,
// .volatile and .v2/.v4, and st.bulk.shared::cta, whose hook
// (__racedet_bulk) takes the address and size and logs the store as
// 16- or 8-byte Stores. A hook records no memory order, so a .volatile
// access is traced as a plain one. Constructs whose effect on shared memory or on
// ordering it does not model make Run return an error, unless Partial is
// set, in which case Run counts them in Uncovered and leaves them
// unhooked: atom and red on shared memory, cp.async and the bulk copies,
// mbarrier, named barriers and barriers with a thread count, bar.arrive,
// bar.red, bar.warp.sync, barrier.cluster, .shared::cluster accesses,
// ld and st with .relaxed, .acquire or .release, ldmatrix, stmatrix,
// wgmma, tcgen05, st.async and red.async, any other instruction with a
// .shared state space (such as wmma.load.shared, tensormap.replace and
// clusterlaunchcontrol.try_cancel), and ld, st, wmma.load, wmma.store
// and tensormap.replace with no state space, which may address shared
// memory. Address arithmetic (cvta, mapa, isspacep, getctarank) is not
// an access.
//
// Synchronization through global memory is not modeled either: a
// handoff through a flag in global memory orders nothing in the trace,
// so its accesses are reported as races.
type Instrument struct {
	Runtime Runtime
	Partial bool // instrument what is in scope and count the rest in Uncovered

	// Set by Run.
	Accesses  int            // hooks inserted before loads and stores
	Barriers  int            // hooks inserted after barriers
	Uncovered map[string]int // unhooked constructs by opcode, under Partial
}

func (*Instrument) Name() string { return "racedet" }

// Run instruments m in place.
func (p *Instrument) Run(m *ptxast.Module) (bool, error) {
	p.Accesses, p.Barriers, p.Uncovered = 0, 0, make(map[string]int)
	for _, d := range m.Decls {
		var names []string
		switch d := d.(type) {
		case *ptxast.Func:
			names = []string{d.Name}
		case *ptxast.Var:
			for _, x := range d.Declared {
				names = append(names, x.Name)
			}
		}
		for _, n := range names {
			if strings.HasPrefix(n, racedetName) {
				return false, fmt.Errorf("module already defines %s", n)
			}
		}
	}
	for _, d := range m.Decls {
		if a, ok := d.(*ptxast.AddressSize); ok && a.Bits != 64 {
			return false, fmt.Errorf(".address_size %d: want 64", a.Bits)
		}
	}
	for _, f := range m.Funcs() {
		if f.Body == nil {
			continue
		}
		regs := regTypes(f)
		if err := p.block(f, f.Body, regs); err != nil {
			return false, fmt.Errorf("%s: %w", f.Name, err)
		}
	}
	if !p.Partial && len(p.Uncovered) > 0 {
		return false, fmt.Errorf("constructs racedet does not model: %s", formatCounts(p.Uncovered))
	}
	if err := p.addRuntime(m); err != nil {
		return false, err
	}
	return true, nil
}

func formatCounts(c map[string]int) string {
	var parts []string
	for _, k := range slices.Sorted(maps.Keys(c)) {
		parts = append(parts, fmt.Sprintf("%s ×%d", k, c[k]))
	}
	return strings.Join(parts, ", ")
}

// block instruments the statements of b and of the blocks nested in it.
func (p *Instrument) block(f *ptxast.Func, b *ptxast.Block, regs map[string]string) error {
	var out []ptxast.Stmt
	for _, s := range b.Stmts {
		switch s := s.(type) {
		case *ptxast.Block:
			if err := p.block(f, s, regs); err != nil {
				return err
			}
		case *ptxast.Instr:
			c, err := classify(s)
			if err != nil {
				return fmt.Errorf("line %d: %s: %w", s.Line, s.Opcode(), err)
			}
			switch c.kind {
			case opAccess:
				hook, err := accessHook(s, c, regs)
				if err != nil {
					return fmt.Errorf("line %d: %s: %w", s.Line, s.Opcode(), err)
				}
				out = append(out, hook)
				p.Accesses++
			case opBar:
				p.Barriers++
				out = append(out, s, barHook(s))
				continue
			case opUncovered:
				p.Uncovered[s.Opcode()]++
			}
		}
		out = append(out, s)
	}
	b.Stmts = out
	return nil
}

type opKind int

const (
	opOther opKind = iota
	opAccess
	opBar
	opUncovered
)

type op struct {
	kind  opKind
	store bool
	size  int
	addr  *ptxast.Addr
	bulk  ptxast.Operand // st.bulk's size operand, or nil
}

// classify says what Instrument does with in.
func classify(in *ptxast.Instr) (op, error) {
	mn := in.Mnemonic
	has := func(ms ...string) bool {
		for _, m := range ms {
			if in.HasMod(m) {
				return true
			}
		}
		return false
	}
	shared := has("shared", "shared::cta")
	switch mn {
	case "ld", "st":
		if has("shared::cluster") {
			return op{kind: opUncovered}, nil
		}
		if !shared {
			if has("global", "local", "param", "const", "tex") {
				return op{}, nil
			}
			return op{kind: opUncovered}, nil // generic: may be shared memory
		}
		if has("relaxed", "acquire", "release", "mmio", "bulk") {
			return op{kind: opUncovered}, nil
		}
		if mn == "st" && has("bulk") {
			return bulkStore(in)
		}
		if len(in.Args) != 2 {
			return op{}, fmt.Errorf("%d operands", len(in.Args))
		}
		store := mn == "st"
		a := in.Args[1]
		if store {
			a = in.Args[0]
		}
		addr, ok := a.(*ptxast.Addr)
		if !ok {
			return op{}, fmt.Errorf("address operand %T", a)
		}
		size, err := accessSize(in)
		if err != nil {
			return op{}, err
		}
		return op{kind: opAccess, store: store, size: size, addr: addr}, nil
	case "bar", "barrier":
		if has("warp") {
			return op{kind: opUncovered}, nil
		}
		if !has("sync") || has("arrive", "red", "cluster") {
			return op{kind: opUncovered}, nil
		}
		if len(in.Args) != 1 {
			return op{kind: opUncovered}, nil // a thread count
		}
		id, ok := in.Args[0].(*ptxast.Imm)
		if !ok {
			return op{kind: opUncovered}, nil
		}
		if v, ok := id.Uint(); !ok || v != 0 {
			return op{kind: opUncovered}, nil
		}
		return op{kind: opBar}, nil
	case "atom", "red":
		if shared || has("shared::cluster") || !has("global") {
			return op{kind: opUncovered}, nil
		}
	case "cp", "mbarrier", "ldmatrix", "stmatrix", "wgmma", "tcgen05":
		return op{kind: opUncovered}, nil
	case "cvta", "mapa", "isspacep", "getctarank":
		return op{}, nil // address arithmetic: no access
	}
	if (mn == "st" || mn == "red") && has("async") {
		return op{kind: opUncovered}, nil
	}
	// Anything else that names the shared state space reads, writes or
	// orders shared memory in a way not modeled here.
	for _, m := range in.Mods {
		if m == "shared" || strings.HasPrefix(m, "shared::") {
			return op{kind: opUncovered}, nil
		}
	}
	// Generic addresses may point into shared memory.
	switch mn {
	case "wmma":
		if has("load", "store") && !has("global") {
			return op{kind: opUncovered}, nil
		}
	case "tensormap":
		if !has("global") {
			return op{kind: opUncovered}, nil
		}
	}
	return op{}, nil
}

// bulkStore classifies st.bulk.shared::cta [a], size, initval, which
// writes size bytes from a.
func bulkStore(in *ptxast.Instr) (op, error) {
	if len(in.Args) != 3 {
		return op{}, fmt.Errorf("%d operands", len(in.Args))
	}
	addr, ok := in.Args[0].(*ptxast.Addr)
	if !ok {
		return op{}, fmt.Errorf("address operand %T", in.Args[0])
	}
	switch size := in.Args[1].(type) {
	case *ptxast.Reg:
	case *ptxast.Imm:
		if v, ok := size.Int(); !ok || v <= 0 || v > math.MaxUint32 {
			return op{}, fmt.Errorf("size %s", size.Text)
		}
	default:
		return op{}, fmt.Errorf("size operand %T", size)
	}
	return op{kind: opAccess, store: true, addr: addr, bulk: in.Args[1]}, nil
}

// accessSize returns the bytes an ld or st moves.
func accessSize(in *ptxast.Instr) (int, error) {
	n := 1
	elem := 0
	for _, m := range in.Mods {
		switch m {
		case "v2":
			n = 2
		case "v4":
			n = 4
		case "v8":
			n = 8
		}
		if len(m) >= 2 && strings.ContainsRune("busf", rune(m[0])) {
			if bits, err := strconv.Atoi(m[1:]); err == nil {
				elem = bits / 8
			}
		}
	}
	if elem == 0 {
		return 0, fmt.Errorf("no element type")
	}
	return n * elem, nil
}

// regTypes maps each register f declares to its type.
func regTypes(f *ptxast.Func) map[string]string {
	regs := make(map[string]string)
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		v, ok := s.(*ptxast.Var)
		if !ok || v.Space != "reg" {
			return true
		}
		for _, d := range v.Declared {
			if d.Count == 0 {
				regs[d.Name] = v.Type
				continue
			}
			for i := range d.Count {
				regs[d.Name+strconv.Itoa(i)] = v.Type
			}
		}
		return true
	})
	return regs
}

func reg(name string) *ptxast.Reg { return &ptxast.Reg{Name: name} }
func imm(v int64) *ptxast.Imm     { return &ptxast.Imm{Text: strconv.FormatInt(v, 10)} }

// accessHook returns the block that computes in's 32-bit shared address
// and calls __racedet_access under in's guard.
func accessHook(in *ptxast.Instr, c op, regs map[string]string) (*ptxast.Block, error) {
	var ins []*ptxast.Instr
	a := reg(addrReg)
	switch base := c.addr.Base.(type) {
	case *ptxast.Reg:
		switch t := regs[base.Name]; t {
		case "b32", "u32", "s32":
			ins = append(ins, &ptxast.Instr{Mnemonic: "add", Mods: []string{"u32"}, Args: []ptxast.Operand{a, base, imm(c.addr.Offset)}})
		case "b64", "u64", "s64":
			ins = append(ins,
				&ptxast.Instr{Mnemonic: "cvt", Mods: []string{"u32", "u64"}, Args: []ptxast.Operand{a, base}},
				&ptxast.Instr{Mnemonic: "add", Mods: []string{"u32"}, Args: []ptxast.Operand{a, a, imm(c.addr.Offset)}})
		default:
			return nil, fmt.Errorf("address register %s of type %q", base.Name, t)
		}
	case *ptxast.Sym:
		ins = append(ins,
			&ptxast.Instr{Mnemonic: "mov", Mods: []string{"u32"}, Args: []ptxast.Operand{a, &ptxast.Sym{Name: base.Name}}},
			&ptxast.Instr{Mnemonic: "add", Mods: []string{"u32"}, Args: []ptxast.Operand{a, a, imm(base.Offset + c.addr.Offset)}})
	case *ptxast.Imm:
		v, ok := base.Int()
		if !ok {
			return nil, fmt.Errorf("address %s", base.Text)
		}
		ins = append(ins, &ptxast.Instr{Mnemonic: "mov", Mods: []string{"u32"}, Args: []ptxast.Operand{a, imm(v + c.addr.Offset)}})
	default:
		return nil, fmt.Errorf("address base %T", base)
	}
	stmts := []ptxast.Stmt{&ptxast.Var{Space: "reg", Type: "b32", Declared: []ptxast.Declarator{{Name: addrReg}}}}
	var decls, call []ptxast.Stmt
	if c.bulk != nil {
		size := c.bulk
		if r, ok := size.(*ptxast.Reg); ok {
			switch t := regs[r.Name]; t {
			case "b32", "u32", "s32":
			case "b64", "u64", "s64":
				size = reg(sizeReg)
				stmts = append(stmts, &ptxast.Var{Space: "reg", Type: "b32", Declared: []ptxast.Declarator{{Name: sizeReg}}})
				ins = append(ins, &ptxast.Instr{Mnemonic: "cvt", Mods: []string{"u32", "u64"}, Args: []ptxast.Operand{size, r}})
			default:
				return nil, fmt.Errorf("size register %s of type %q", r.Name, t)
			}
		}
		decls, call = callHook(hookBulk, in.Guard, a, size, imm(int64(in.Line)))
	} else {
		kind := int64(Load)
		if c.store {
			kind = int64(Store)
		}
		decls, call = callHook(hookAccess, in.Guard, a, imm(int64(c.size)), imm(kind), imm(int64(in.Line)))
	}
	stmts = append(stmts, decls...)
	for _, x := range ins {
		stmts = append(stmts, x)
	}
	stmts = append(stmts, call...)
	return &ptxast.Block{Stmts: stmts}, nil
}

// barHook returns the block that calls __racedet_bar for in.
func barHook(in *ptxast.Instr) *ptxast.Block {
	decls, call := callHook(hookBar, in.Guard, in.Args[0], imm(int64(in.Line)))
	return &ptxast.Block{Stmts: append(decls, call...)}
}

// callHook returns the .param declarations and the statements that pass
// args to fn through them and call it under guard g.
func callHook(fn string, g *ptxast.Guard, args ...ptxast.Operand) (decls, call []ptxast.Stmt) {
	var params []ptxast.Operand
	for i, x := range args {
		name := "racedet_p" + strconv.Itoa(i)
		decls = append(decls, &ptxast.Var{Space: "param", Type: "b32", Declared: []ptxast.Declarator{{Name: name}}})
		call = append(call, &ptxast.Instr{Mnemonic: "st", Mods: []string{"param", "b32"},
			Args: []ptxast.Operand{&ptxast.Addr{Base: &ptxast.Sym{Name: name}}, x}})
		params = append(params, &ptxast.Sym{Name: name})
	}
	in := &ptxast.Instr{Mnemonic: "call", Args: []ptxast.Operand{&ptxast.Sym{Name: fn}, &ptxast.List{Elems: params}}}
	if g != nil {
		in.Guard = &ptxast.Guard{Neg: g.Neg, Pred: g.Pred}
	}
	return decls, append(call, in)
}

// addRuntime inserts the runtime's declarations before m's first
// function.
func (p *Instrument) addRuntime(m *ptxast.Module) error {
	src := runtimeOffSrc
	if p.Runtime == RuntimeTrace {
		src = runtimeTraceSrc
	}
	rt, err := ptxast.ParseString(src)
	if err != nil {
		return fmt.Errorf("parse runtime: %w", err)
	}
	at := len(m.Decls)
	for i, d := range m.Decls {
		if _, ok := d.(*ptxast.Func); ok {
			at = i
			break
		}
	}
	m.Decls = slices.Insert(m.Decls, at, rt.Decls...)
	return nil
}
