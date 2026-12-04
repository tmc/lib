package racedet

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// This file holds the global memory engine: an instrumentation pass that
// logs every global load and store and every operation that can order
// memory between CTAs, and a checker that finds accesses of distinct
// CTAs to the same bytes that no such ordering separates.

//go:embed runtime_global.ptx
var runtimeGlobalSrc string

//go:embed runtime_global_off.ptx
var runtimeGlobalOffSrc string

// Names the global runtime defines.
const (
	hookGlobal  = "__racedet_gevent"
	symGBuf     = "__racedet_gbuf"
	symGCap     = "__racedet_gcap"
	symGCursor  = "__racedet_gcursor"
	symGDropped = "__racedet_gdropped"
	gaddrReg    = "%racedet_gaddr"
	GEventSize  = 24 // bytes of one encoded GEvent
)

// A GKind is the kind of a global memory event.
type GKind uint8

const (
	GLoad    GKind = iota + 1 // a plain global load
	GStore                    // a plain global store
	GPublish                  // before an atomic, strong or volatile write
	GObserve                  // after an atomic, strong or volatile read
	GFence                    // after a gpu- or system-scope fence
)

func (k GKind) String() string {
	switch k {
	case GLoad:
		return "load"
	case GStore:
		return "store"
	case GPublish:
		return "publish"
	case GObserve:
		return "observe"
	case GFence:
		return "fence"
	}
	return fmt.Sprintf("GKind(%d)", uint8(k))
}

// GStrong marks a GPublish with release semantics or a GObserve with
// acquire semantics. Without it, a publish or observe orders only through
// a fence on its side, as in __threadfence(); atomicAdd(...).
const GStrong = 1

// A GEvent is one global memory event of one thread.
type GEvent struct {
	Kind    GKind
	Size    int    // bytes accessed (GLoad, GStore)
	Flags   int    // GStrong
	CTA     int    // linear CTA index in the grid
	Thread  int    // linear thread index in the CTA
	PTXLine int    // line of the instruction in the PTX module
	Addr    uint64 // address accessed, or 0 for a fence
}

// A GTrace is a launch's global memory events in the order the device
// logged them. A thread's events are in its program order, and a CTA
// barrier orders the events of the threads it joins.
type GTrace struct {
	Grid    Dim3
	Block   Dim3
	Events  []GEvent
	Dropped uint64
}

// The device writes each event as 24 little-endian bytes:
//
//	word:u32 (kind | size<<8 | flags<<16) cta:u32 thread:u32 ptxline:u32 addr:u64

// decodeGEvents parses n events from b.
func decodeGEvents(b []byte) ([]GEvent, error) {
	if len(b)%GEventSize != 0 {
		return nil, fmt.Errorf("decode global trace: %d bytes is not a multiple of %d", len(b), GEventSize)
	}
	le := binary.LittleEndian
	ev := make([]GEvent, len(b)/GEventSize)
	for i := range ev {
		r := b[i*GEventSize:]
		w := le.Uint32(r)
		k := GKind(w & 0xff)
		if k < GLoad || k > GFence {
			return nil, fmt.Errorf("decode global trace: event %d: unknown kind %d", i, k)
		}
		ev[i] = GEvent{
			Kind:    k,
			Size:    int(w >> 8 & 0xff),
			Flags:   int(w >> 16 & 0xff),
			CTA:     int(le.Uint32(r[4:])),
			Thread:  int(le.Uint32(r[8:])),
			PTXLine: int(le.Uint32(r[12:])),
			Addr:    le.Uint64(r[16:]),
		}
	}
	return ev, nil
}

// A GlobalRace is a pair of accesses by two CTAs to the same global
// memory bytes, at least one a plain store, that no grid-scope
// synchronization orders.
type GlobalRace struct {
	Conflict   Conflict
	Addr       uint64 // first byte both touch
	CTA        int    // CTA of the later access in the trace
	Thread     int
	PTXLine    int
	PeerCTA    int // CTA of the earlier access
	PeerThread int
	PeerLine   int
}

func (r GlobalRace) String() string {
	return fmt.Sprintf("%s at %#x: CTA %d thread %d (PTX line %d) and CTA %d thread %d (PTX line %d)",
		r.Conflict, r.Addr, r.CTA, r.Thread, r.PTXLine, r.PeerCTA, r.PeerThread, r.PeerLine)
}

// A vclock is a vector clock over the CTAs of a grid.
type vclock []uint32

func (v vclock) join(w vclock) {
	for i, x := range w {
		v[i] = max(v[i], x)
	}
}

type gaccess struct {
	cta, thread, line int
	clock             uint32
}

type gshadow struct {
	write gaccess // cta -1: none
	reads map[int]gaccess
}

// CheckGlobal returns the races in tr, at most one per pair of PTX lines
// and conflict kind, in the order it finds them.
//
// The checker keeps one vector clock per CTA, as if each CTA were one
// thread: the device logs the events of a CTA in an order its barriers
// respect, and races between threads of one CTA are not its concern. A
// strong publish (a release) sends the CTA's clock to the address it
// writes and starts a new epoch; a strong observe (an acquire) joins the
// address's clock into the CTA's. A plain atomic, relaxed or volatile
// publish sends the clock as of the CTA's last fence, and a plain observe
// takes effect at the CTA's next fence. Two accesses of different CTAs to
// one byte, at least one a store, race when the later one's clock does
// not cover the earlier one's epoch.
//
// The happens-before edges come from the trace, so a CTA whose acquire
// read a value published before the trace's order shows it is treated
// as having seen every publish logged before its observe. Spinning
// acquires make that exact in practice: the observe that leaves the loop
// follows every publish it waited for.
func CheckGlobal(tr *GTrace) []GlobalRace {
	n := tr.Grid.Size()
	vc := make([]vclock, n)
	fenced := make([]vclock, n)
	pending := make([]vclock, n)
	for i := range vc {
		vc[i] = make(vclock, n)
		vc[i][i] = 1
	}
	sync := map[uint64]vclock{}
	shadow := map[uint64]*gshadow{}
	seen := map[[3]int]bool{}
	var races []GlobalRace
	report := func(c Conflict, addr uint64, later, earlier gaccess) {
		k := [3]int{int(c), later.line, earlier.line}
		if seen[k] {
			return
		}
		seen[k] = true
		races = append(races, GlobalRace{c, addr, later.cta, later.thread, later.line, earlier.cta, earlier.thread, earlier.line})
	}
	for _, e := range tr.Events {
		c := e.CTA
		if c < 0 || c >= n {
			continue
		}
		switch e.Kind {
		case GFence:
			if pending[c] != nil {
				vc[c].join(pending[c])
				pending[c] = nil
			}
			fenced[c] = slices.Clone(vc[c])
			vc[c][c]++
		case GPublish:
			l := sync[e.Addr]
			if l == nil {
				l = make(vclock, n)
				sync[e.Addr] = l
			}
			if e.Flags&GStrong != 0 {
				l.join(vc[c])
				vc[c][c]++
			} else if fenced[c] != nil {
				l.join(fenced[c])
			}
		case GObserve:
			l := sync[e.Addr]
			switch {
			case l == nil:
			case e.Flags&GStrong != 0:
				vc[c].join(l)
			default:
				if pending[c] == nil {
					pending[c] = make(vclock, n)
				}
				pending[c].join(l)
			}
		case GLoad, GStore:
			a := gaccess{c, e.Thread, e.PTXLine, vc[c][c]}
			for i := range uint64(max(e.Size, 1)) {
				addr := e.Addr + i
				s := shadow[addr]
				if s == nil {
					s = &gshadow{write: gaccess{cta: -1}}
					shadow[addr] = s
				}
				w := s.write
				if w.cta >= 0 && w.cta != c && w.clock > vc[c][w.cta] {
					if e.Kind == GStore {
						report(WAW, addr, a, w)
					} else {
						report(RAW, addr, a, w)
					}
				}
				if e.Kind == GLoad {
					if s.reads == nil {
						s.reads = map[int]gaccess{}
					}
					s.reads[c] = a
					continue
				}
				for rc, r := range s.reads {
					if rc != c && r.clock > vc[c][rc] {
						report(WAR, addr, a, r)
					}
				}
				s.write = a
				s.reads = nil
			}
		}
	}
	return races
}

// A GlobalInstrument is a [ptxpass.Pass] that logs global memory events
// through the runtime's __racedet_gevent: before every ld.global and
// st.global with no memory order; before an atomic, strong or volatile
// write and after an atomic, strong or volatile read (atom, red, and ld
// or st with .relaxed, .acquire, .release or .volatile, in the global or
// generic state space); and after every gpu- or system-scope fence and
// membar. An atom both publishes and observes.
//
// Constructs whose effect on global memory it does not model make Run
// return an error, unless Partial is set, in which case Run counts them
// in Uncovered: ld and st with no state space and no memory order, which
// may address global memory, bulk and tensor copies to or from global
// memory, multimem, st.async and red.async.
type GlobalInstrument struct {
	Runtime Runtime
	Partial bool

	// Set by Run.
	Accesses  int // plain loads and stores hooked
	Syncs     int // ordering operations hooked
	Uncovered map[string]int
}

func (*GlobalInstrument) Name() string { return "racedet-global" }

// Run instruments m in place.
func (p *GlobalInstrument) Run(m *ptxast.Module) (bool, error) {
	p.Accesses, p.Syncs, p.Uncovered = 0, 0, make(map[string]int)
	for _, d := range m.Decls {
		if f, ok := d.(*ptxast.Func); ok && strings.HasPrefix(f.Name, racedetName) {
			return false, fmt.Errorf("module already defines %s", f.Name)
		}
		if v, ok := d.(*ptxast.Var); ok {
			for _, x := range v.Declared {
				if strings.HasPrefix(x.Name, racedetName) {
					return false, fmt.Errorf("module already defines %s", x.Name)
				}
			}
		}
		if a, ok := d.(*ptxast.AddressSize); ok && a.Bits != 64 {
			return false, fmt.Errorf(".address_size %d: want 64", a.Bits)
		}
	}
	for _, f := range m.Funcs() {
		if f.Body == nil {
			continue
		}
		if err := p.block(f.Body, regTypes(f)); err != nil {
			return false, fmt.Errorf("%s: %w", f.Name, err)
		}
	}
	if !p.Partial && len(p.Uncovered) > 0 {
		return false, fmt.Errorf("constructs racedet-global does not model: %s", formatCounts(p.Uncovered))
	}
	src := runtimeGlobalOffSrc
	if p.Runtime == RuntimeTrace {
		src = runtimeGlobalSrc
	}
	rt, err := ptxast.ParseString(src)
	if err != nil {
		return false, fmt.Errorf("parse global runtime: %w", err)
	}
	at := len(m.Decls)
	for i, d := range m.Decls {
		if _, ok := d.(*ptxast.Func); ok {
			at = i
			break
		}
	}
	m.Decls = slices.Insert(m.Decls, at, rt.Decls...)
	return true, nil
}

// A gop says how GlobalInstrument hooks an instruction.
type gop struct {
	before, after GKind // 0: no hook
	beforeFlags   int
	afterFlags    int
	size          int
	addr          *ptxast.Addr
	uncovered     bool
}

func classifyGlobal(in *ptxast.Instr) (gop, error) {
	has := func(ms ...string) bool {
		return slices.ContainsFunc(ms, in.HasMod)
	}
	space := ""
	for _, m := range in.Mods {
		switch {
		case m == "global", m == "local", m == "param", m == "const", m == "tex":
			space = m
		case m == "shared" || strings.HasPrefix(m, "shared::"):
			space = "shared"
		}
	}
	ordered := has("relaxed", "acquire", "release", "acq_rel", "volatile", "mmio")
	scoped := !has("cta", "cluster") // .gpu, .sys or the default scope
	addrOf := func(i int) (*ptxast.Addr, error) {
		if i >= len(in.Args) {
			return nil, fmt.Errorf("%d operands", len(in.Args))
		}
		a, ok := in.Args[i].(*ptxast.Addr)
		if !ok {
			return nil, fmt.Errorf("address operand %T", in.Args[i])
		}
		return a, nil
	}
	switch in.Mnemonic {
	case "ld", "st":
		if has("async") {
			return gop{uncovered: space != "shared"}, nil
		}
		if space != "" && space != "global" {
			return gop{}, nil
		}
		i := 1
		if in.Mnemonic == "st" {
			i = 0
		}
		a, err := addrOf(i)
		if err != nil {
			return gop{}, err
		}
		if ordered {
			if !scoped {
				return gop{}, nil
			}
			if in.Mnemonic == "st" {
				return gop{before: GPublish, beforeFlags: boolFlag(has("release")), addr: a}, nil
			}
			return gop{after: GObserve, afterFlags: boolFlag(has("acquire")), addr: a}, nil
		}
		if space == "" {
			return gop{uncovered: true}, nil
		}
		size, err := accessSize(in)
		if err != nil {
			return gop{}, err
		}
		kind := GLoad
		if in.Mnemonic == "st" {
			kind = GStore
		}
		return gop{before: kind, size: size, addr: a}, nil
	case "atom", "red":
		if has("async") {
			return gop{uncovered: true}, nil
		}
		if (space != "" && space != "global") || !scoped {
			return gop{}, nil
		}
		i := 1
		if in.Mnemonic == "red" {
			i = 0
		}
		a, err := addrOf(i)
		if err != nil {
			return gop{}, err
		}
		g := gop{before: GPublish, addr: a}
		if has("release", "acq_rel") {
			g.beforeFlags = GStrong
		}
		if in.Mnemonic == "atom" {
			g.after = GObserve
			if has("acquire", "acq_rel") {
				g.afterFlags = GStrong
			}
		}
		return g, nil
	case "fence":
		if slices.ContainsFunc(in.Mods, func(m string) bool { return strings.HasPrefix(m, "proxy") }) {
			return gop{}, nil
		}
		if has("gpu", "sys") {
			return gop{after: GFence}, nil
		}
	case "membar":
		if has("gl", "sys") {
			return gop{after: GFence}, nil
		}
	case "cp", "multimem":
		if space == "global" || has("global") || in.Mnemonic == "multimem" {
			return gop{uncovered: true}, nil
		}
		for _, m := range in.Mods {
			if m == "global" || strings.HasPrefix(m, "global") {
				return gop{uncovered: true}, nil
			}
		}
	}
	return gop{}, nil
}

func boolFlag(b bool) int {
	if b {
		return GStrong
	}
	return 0
}

func (p *GlobalInstrument) block(b *ptxast.Block, regs map[string]string) error {
	var out []ptxast.Stmt
	for _, s := range b.Stmts {
		switch s := s.(type) {
		case *ptxast.Block:
			if err := p.block(s, regs); err != nil {
				return err
			}
		case *ptxast.Instr:
			g, err := classifyGlobal(s)
			if err != nil {
				return fmt.Errorf("line %d: %s: %w", s.Line, s.Opcode(), err)
			}
			if g.uncovered {
				p.Uncovered[s.Opcode()]++
				break
			}
			if g.before == 0 && g.after == 0 {
				break
			}
			hooked, err := globalHook(s, g, regs)
			if err != nil {
				return fmt.Errorf("line %d: %s: %w", s.Line, s.Opcode(), err)
			}
			switch g.before {
			case GLoad, GStore:
				p.Accesses++
			case 0:
			default:
				p.Syncs++
			}
			if g.after != 0 && g.before == 0 {
				p.Syncs++
			}
			out = append(out, hooked)
			continue
		}
		out = append(out, s)
	}
	b.Stmts = out
	return nil
}

// globalHook returns a block holding in and its hooks. The address is
// computed before in runs, since in may overwrite its base register.
func globalHook(in *ptxast.Instr, g gop, regs map[string]string) (*ptxast.Block, error) {
	a := reg(gaddrReg)
	stmts := []ptxast.Stmt{&ptxast.Var{Space: "reg", Type: "b64", Declared: []ptxast.Declarator{{Name: gaddrReg}}}}
	add := func(x *ptxast.Instr) { stmts = append(stmts, x) }
	if g.addr == nil {
		add(&ptxast.Instr{Mnemonic: "mov", Mods: []string{"u64"}, Args: []ptxast.Operand{a, imm(0)}})
	} else {
		switch base := g.addr.Base.(type) {
		case *ptxast.Reg:
			switch t := regs[base.Name]; t {
			case "b64", "u64", "s64":
				add(&ptxast.Instr{Mnemonic: "add", Mods: []string{"u64"}, Args: []ptxast.Operand{a, base, imm(g.addr.Offset)}})
			case "b32", "u32", "s32":
				add(&ptxast.Instr{Mnemonic: "cvt", Mods: []string{"u64", "u32"}, Args: []ptxast.Operand{a, base}})
				add(&ptxast.Instr{Mnemonic: "add", Mods: []string{"u64"}, Args: []ptxast.Operand{a, a, imm(g.addr.Offset)}})
			default:
				return nil, fmt.Errorf("address register %s of type %q", base.Name, t)
			}
		case *ptxast.Sym:
			add(&ptxast.Instr{Mnemonic: "mov", Mods: []string{"u64"}, Args: []ptxast.Operand{a, &ptxast.Sym{Name: base.Name}}})
			add(&ptxast.Instr{Mnemonic: "add", Mods: []string{"u64"}, Args: []ptxast.Operand{a, a, imm(base.Offset + g.addr.Offset)}})
		case *ptxast.Imm:
			v, ok := base.Int()
			if !ok {
				return nil, fmt.Errorf("address %s", base.Text)
			}
			add(&ptxast.Instr{Mnemonic: "mov", Mods: []string{"u64"}, Args: []ptxast.Operand{a, imm(v + g.addr.Offset)}})
		default:
			return nil, fmt.Errorf("address base %T", base)
		}
	}
	hook := func(kind GKind, flags int) {
		word := int64(kind) | int64(g.size)<<8 | int64(flags)<<16
		params := []struct {
			name, typ string
			v         ptxast.Operand
		}{{"racedet_g0", "b64", a}, {"racedet_g1", "b32", imm(word)}, {"racedet_g2", "b32", imm(int64(in.Line))}}
		var body []ptxast.Stmt
		var syms []ptxast.Operand
		for _, x := range params {
			body = append(body, &ptxast.Var{Space: "param", Type: x.typ, Declared: []ptxast.Declarator{{Name: x.name}}})
		}
		for _, x := range params {
			body = append(body, &ptxast.Instr{Mnemonic: "st", Mods: []string{"param", x.typ},
				Args: []ptxast.Operand{&ptxast.Addr{Base: &ptxast.Sym{Name: x.name}}, x.v}})
			syms = append(syms, &ptxast.Sym{Name: x.name})
		}
		call := &ptxast.Instr{Mnemonic: "call", Args: []ptxast.Operand{&ptxast.Sym{Name: hookGlobal}, &ptxast.List{Elems: syms}}}
		if in.Guard != nil {
			call.Guard = &ptxast.Guard{Neg: in.Guard.Neg, Pred: in.Guard.Pred}
		}
		body = append(body, call)
		stmts = append(stmts, &ptxast.Block{Stmts: body})
	}
	if g.before != 0 {
		hook(g.before, g.beforeFlags)
	}
	stmts = append(stmts, in)
	if g.after != 0 {
		hook(g.after, g.afterFlags)
	}
	return &ptxast.Block{Stmts: stmts}, nil
}
