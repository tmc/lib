package ptxast

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"
)

// Tape is a sequential source of typed decisions for program generation.
// *fuzztape.Tape implements Tape directly.
type Tape interface {
	Byte() byte
	Bool() bool
	IntN(n int) int
	Uint64() uint64
}

// BytesTape is a zero-dependency Tape backed by a byte slice.
// Once exhausted, it yields zero values.
type BytesTape struct {
	data []byte
	pos  int
}

// NewBytesTape returns a BytesTape reading from data.
func NewBytesTape(data []byte) *BytesTape {
	return &BytesTape{data: data}
}

// Byte returns the next byte from the tape, or 0 if exhausted.
func (t *BytesTape) Byte() byte {
	if t == nil || t.pos >= len(t.data) {
		return 0
	}
	b := t.data[t.pos]
	t.pos++
	return b
}

// Bool returns the next bit decision from the tape.
func (t *BytesTape) Bool() bool {
	return t.Byte()&1 != 0
}

// IntN returns an integer in [0, n). If n <= 1, it returns 0.
func (t *BytesTape) IntN(n int) int {
	if n <= 1 {
		return 0
	}
	if n <= 256 {
		return int(t.Byte()) % n
	}
	return int(t.Uint64() % uint64(n))
}

// Uint64 returns the next 8 bytes as a little-endian uint64, zero-padded if
// fewer than 8 bytes remain.
func (t *BytesTape) Uint64() uint64 {
	if t == nil || t.pos >= len(t.data) {
		return 0
	}
	var buf [8]byte
	n := copy(buf[:], t.data[t.pos:])
	t.pos += n
	return binary.LittleEndian.Uint64(buf[:])
}

// GenConfig configures typed PTX module generation.
// Zero fields select defaults (.version 8.7 for sm_80/sm_90/sm_100a,
// .version 8.8 for sm_103a, .version 9.0 for sm_121a; .target sm_90;
// kernel name "fuzz_kernel"; 4..24 body instructions; 4 registers per pool).
type GenConfig struct {
	VersionMajor   int    // PTX ISA major version; 0 selects target default
	VersionMinor   int    // PTX ISA minor version (used when VersionMajor > 0)
	Target         string // PTX .target; "" defaults to "sm_90"
	KernelName     string // .entry kernel name; "" defaults to "fuzz_kernel"
	MinInstrs      int    // minimum body instructions; <=0 defaults to 4
	MaxInstrs      int    // maximum body instructions; <=0 defaults to 24
	NumRegs        int    // registers per typed pool; <=0 defaults to 4 (clamped to [2, 16])
	DisableControl bool   // disable structured forward branches and bounded loops
	DisableSync    bool   // disable uniform bar.sync 0 and shfl.sync.bfly.b32
}

func (c GenConfig) normalized() GenConfig {
	if c.Target == "" {
		c.Target = "sm_90"
	}
	if c.VersionMajor <= 0 {
		switch c.Target {
		case "sm_103a":
			c.VersionMajor, c.VersionMinor = 8, 8
		case "sm_121a":
			c.VersionMajor, c.VersionMinor = 9, 0
		default:
			c.VersionMajor, c.VersionMinor = 8, 7
		}
	}
	if c.KernelName == "" {
		c.KernelName = "fuzz_kernel"
	}
	if c.MinInstrs <= 0 {
		c.MinInstrs = 4
	}
	if c.MaxInstrs <= 0 {
		c.MaxInstrs = 24
	}
	if c.MaxInstrs < c.MinInstrs {
		c.MaxInstrs = c.MinInstrs
	}
	if c.NumRegs <= 0 {
		c.NumRegs = 4
	}
	if c.NumRegs < 2 {
		c.NumRegs = 2
	}
	if c.NumRegs > 16 {
		c.NumRegs = 16
	}
	return c
}

// GenerateProgram constructs a valid-by-construction typed PTX Module from the
// decision stream in tape. If tape is nil, an empty BytesTape is used.
//
// The generated module declares .version, .target, .address_size 64, and a
// .visible .entry kernel with typed register pools (.pred, .u32, .s32, .b32,
// .f32, .u64), bounds-checked global memory loads/stores, typed arithmetic,
// bitwise, float, comparison/select, conversion, optional bounded structured
// control flow, and optional uniform synchronization/shuffle instructions.
func GenerateProgram(tape Tape, cfg GenConfig) *Module {
	if tape == nil {
		tape = NewBytesTape(nil)
	}
	cfg = cfg.normalized()
	g := &programGen{
		tape: tape,
		cfg:  cfg,
	}
	return g.buildModule()
}

type programGen struct {
	tape    Tape
	cfg     GenConfig
	labelID int
}

// Register pool layout:
//
//   %p0           : in-bounds predicate (tid < n)
//   %p1           : loop condition predicate
//   %p2..%p{K+1}  : general .pred pool
//
//   %r0           : tid = ctaid.x * ntid.x + tid.x
//   %r1           : n
//   %r2           : scratch / loop counter
//   %r3           : scratch
//   %r4..%r{K+3}  : general .u32 pool
//
//   %rs0..%rs{K-1}: general .s32 pool
//   %rb0..%rb{K-1}: general .b32 pool
//   %f0..%f{K-1}  : general .f32 pool
//
//   %rd0          : in_ptr
//   %rd1          : out_ptr
//   %rd2          : byte offset (tid * 4)
//   %rd3          : effective global address
//   %rd4..%rd{K+3}: general .u64 pool

func (g *programGen) regU32() *Reg {
	return &Reg{Name: "%r" + strconv.Itoa(4+g.tape.IntN(g.cfg.NumRegs))}
}

func (g *programGen) regS32() *Reg {
	return &Reg{Name: "%rs" + strconv.Itoa(g.tape.IntN(g.cfg.NumRegs))}
}

func (g *programGen) regB32() *Reg {
	return &Reg{Name: "%rb" + strconv.Itoa(g.tape.IntN(g.cfg.NumRegs))}
}

func (g *programGen) regF32() *Reg {
	return &Reg{Name: "%f" + strconv.Itoa(g.tape.IntN(g.cfg.NumRegs))}
}

func (g *programGen) regU64() *Reg {
	return &Reg{Name: "%rd" + strconv.Itoa(4+g.tape.IntN(g.cfg.NumRegs))}
}

func (g *programGen) regPred() *Reg {
	return &Reg{Name: "%p" + strconv.Itoa(2+g.tape.IntN(g.cfg.NumRegs))}
}

func (g *programGen) nextLabel(prefix string) string {
	name := prefix + "_" + strconv.Itoa(g.labelID)
	g.labelID++
	return name
}

func (g *programGen) immU32() *Imm {
	return &Imm{Text: strconv.FormatUint(uint64(g.tape.Byte()), 10)}
}

func (g *programGen) immS32() *Imm {
	v := int8(g.tape.Byte())
	return &Imm{Text: strconv.Itoa(int(v))}
}

func (g *programGen) immShift() *Imm {
	return &Imm{Text: strconv.Itoa(g.tape.IntN(32))}
}

func (g *programGen) immF32() *Imm {
	// Choose a finite float32 hex literal so round-tripping and ptxas are exact.
	choices := []float32{0.0, 1.0, -1.0, 0.5, 2.0, -0.25, 3.5, 0.125}
	f := choices[g.tape.IntN(len(choices))]
	return &Imm{Text: fmt.Sprintf("0f%08X", math.Float32bits(f))}
}

func instr(mnemonic string, mods []string, args ...Operand) *Instr {
	return &Instr{Mnemonic: mnemonic, Mods: mods, Args: args}
}

func guardedInstr(guard *Guard, mnemonic string, mods []string, args ...Operand) *Instr {
	return &Instr{Guard: guard, Mnemonic: mnemonic, Mods: mods, Args: args}
}

func (g *programGen) buildModule() *Module {
	k := g.cfg.NumRegs
	useEarlyExit := g.cfg.DisableSync || g.tape.Bool()
	allowSync := !g.cfg.DisableSync && !useEarlyExit

	var stmts []Stmt

	// Register declarations.
	stmts = append(stmts,
		&Var{Space: "reg", Type: "pred", Declared: []Declarator{{Name: "%p", Count: k + 2}}},
		&Var{Space: "reg", Type: "u32", Declared: []Declarator{{Name: "%r", Count: k + 4}}},
		&Var{Space: "reg", Type: "s32", Declared: []Declarator{{Name: "%rs", Count: k}}},
		&Var{Space: "reg", Type: "b32", Declared: []Declarator{{Name: "%rb", Count: k}}},
		&Var{Space: "reg", Type: "f32", Declared: []Declarator{{Name: "%f", Count: k}}},
		&Var{Space: "reg", Type: "u64", Declared: []Declarator{{Name: "%rd", Count: k + 4}}},
	)

	// Load parameters and compute global thread index:
	//   tid = %ctaid.x * %ntid.x + %tid.x
	stmts = append(stmts,
		instr("ld", []string{"param", "u64"}, &Reg{Name: "%rd0"}, &Addr{Base: &Sym{Name: "in_ptr"}}),
		instr("ld", []string{"param", "u64"}, &Reg{Name: "%rd1"}, &Addr{Base: &Sym{Name: "out_ptr"}}),
		instr("ld", []string{"param", "u32"}, &Reg{Name: "%r1"}, &Addr{Base: &Sym{Name: "n"}}),
		instr("mov", []string{"u32"}, &Reg{Name: "%r2"}, &Reg{Name: "%ctaid.x"}),
		instr("mov", []string{"u32"}, &Reg{Name: "%r3"}, &Reg{Name: "%ntid.x"}),
		instr("mov", []string{"u32"}, &Reg{Name: "%r0"}, &Reg{Name: "%tid.x"}),
		instr("mad", []string{"lo", "u32"}, &Reg{Name: "%r0"}, &Reg{Name: "%r2"}, &Reg{Name: "%r3"}, &Reg{Name: "%r0"}),
		instr("setp", []string{"lt", "u32"}, &Reg{Name: "%p0"}, &Reg{Name: "%r0"}, &Reg{Name: "%r1"}),
	)

	if useEarlyExit {
		stmts = append(stmts,
			guardedInstr(&Guard{Neg: true, Pred: "%p0"}, "bra", nil, &Sym{Name: "L_exit"}),
		)
	}

	// Compute element byte offset and input address.
	stmts = append(stmts,
		instr("mul", []string{"wide", "u32"}, &Reg{Name: "%rd2"}, &Reg{Name: "%r0"}, &Imm{Text: "4"}),
		instr("add", []string{"u64"}, &Reg{Name: "%rd3"}, &Reg{Name: "%rd0"}, &Reg{Name: "%rd2"}),
	)

	// Initialize every register in every pool so no instruction reads an
	// undefined register.
	for i := range k {
		stmts = append(stmts,
			instr("add", []string{"u32"}, &Reg{Name: "%r" + strconv.Itoa(4+i)}, &Reg{Name: "%r0"}, &Imm{Text: strconv.Itoa(i + 1)}),
			instr("cvt", []string{"s32", "u32"}, &Reg{Name: "%rs" + strconv.Itoa(i)}, &Reg{Name: "%r" + strconv.Itoa(4+i)}),
			instr("mov", []string{"b32"}, &Reg{Name: "%rb" + strconv.Itoa(i)}, &Reg{Name: "%r" + strconv.Itoa(4+i)}),
			instr("cvt", []string{"rn", "f32", "s32"}, &Reg{Name: "%f" + strconv.Itoa(i)}, &Reg{Name: "%rs" + strconv.Itoa(i)}),
			instr("add", []string{"u64"}, &Reg{Name: "%rd" + strconv.Itoa(4+i)}, &Reg{Name: "%rd2"}, &Imm{Text: strconv.Itoa(i)}),
			instr("setp", []string{"ne", "u32"}, &Reg{Name: "%p" + strconv.Itoa(2+i)}, &Reg{Name: "%r" + strconv.Itoa(4+i)}, &Imm{Text: "0"}),
		)
	}

	// Bounds-checked global loads from in_ptr[tid].
	if useEarlyExit {
		stmts = append(stmts,
			instr("ld", []string{"global", "f32"}, &Reg{Name: "%f0"}, &Addr{Base: &Reg{Name: "%rd3"}}),
			instr("ld", []string{"global", "u32"}, &Reg{Name: "%r4"}, &Addr{Base: &Reg{Name: "%rd3"}}),
		)
	} else {
		inBounds := &Guard{Pred: "%p0"}
		stmts = append(stmts,
			guardedInstr(inBounds, "ld", []string{"global", "f32"}, &Reg{Name: "%f0"}, &Addr{Base: &Reg{Name: "%rd3"}}),
			guardedInstr(inBounds, "ld", []string{"global", "u32"}, &Reg{Name: "%r4"}, &Addr{Base: &Reg{Name: "%rd3"}}),
		)
	}

	// Generate body instructions.
	span := g.cfg.MaxInstrs - g.cfg.MinInstrs + 1
	nInstrs := g.cfg.MinInstrs + g.tape.IntN(span)

	for emitted := 0; emitted < nInstrs; {
		if !g.cfg.DisableControl && emitted+2 <= nInstrs && g.tape.IntN(8) == 0 {
			if g.tape.Bool() {
				// Bounded loop (1..4 iterations).
				trip := 1 + g.tape.IntN(4)
				bodyLen := 1 + g.tape.IntN(min(3, nInstrs-emitted))
				lbl := g.nextLabel("L_loop")
				stmts = append(stmts,
					instr("mov", []string{"u32"}, &Reg{Name: "%r2"}, &Imm{Text: strconv.Itoa(trip)}),
					&Label{Name: lbl},
				)
				for range bodyLen {
					stmts = append(stmts, g.genInstr(false))
					emitted++
				}
				stmts = append(stmts,
					instr("sub", []string{"u32"}, &Reg{Name: "%r2"}, &Reg{Name: "%r2"}, &Imm{Text: "1"}),
					instr("setp", []string{"ne", "u32"}, &Reg{Name: "%p1"}, &Reg{Name: "%r2"}, &Imm{Text: "0"}),
					guardedInstr(&Guard{Pred: "%p1"}, "bra", nil, &Sym{Name: lbl}),
				)
				continue
			}

			// Bounded forward branch.
			bodyLen := 1 + g.tape.IntN(min(3, nInstrs-emitted))
			lbl := g.nextLabel("L_fwd")
			cond := g.regPred()
			stmts = append(stmts,
				guardedInstr(&Guard{Pred: cond.Name}, "bra", nil, &Sym{Name: lbl}),
			)
			for range bodyLen {
				stmts = append(stmts, g.genInstr(false))
				emitted++
			}
			stmts = append(stmts, &Label{Name: lbl})
			continue
		}

		stmts = append(stmts, g.genInstr(allowSync))
		emitted++
	}

	// Fold pools into %f0 and perform bounds-checked global store to out_ptr[tid].
	stmts = append(stmts,
		instr("cvt", []string{"rn", "f32", "u32"}, &Reg{Name: "%f1"}, &Reg{Name: "%r4"}),
		instr("add", []string{"rn", "f32"}, &Reg{Name: "%f0"}, &Reg{Name: "%f0"}, &Reg{Name: "%f1"}),
		instr("cvt", []string{"rn", "f32", "s32"}, &Reg{Name: "%f1"}, &Reg{Name: "%rs0"}),
		instr("add", []string{"rn", "f32"}, &Reg{Name: "%f0"}, &Reg{Name: "%f0"}, &Reg{Name: "%f1"}),
		instr("add", []string{"u64"}, &Reg{Name: "%rd3"}, &Reg{Name: "%rd1"}, &Reg{Name: "%rd2"}),
	)
	if useEarlyExit {
		stmts = append(stmts,
			instr("st", []string{"global", "f32"}, &Addr{Base: &Reg{Name: "%rd3"}}, &Reg{Name: "%f0"}),
			&Label{Name: "L_exit"},
			instr("ret", nil),
		)
	} else {
		stmts = append(stmts,
			guardedInstr(&Guard{Pred: "%p0"}, "st", []string{"global", "f32"}, &Addr{Base: &Reg{Name: "%rd3"}}, &Reg{Name: "%f0"}),
			instr("ret", nil),
		)
	}

	fn := &Func{
		Linkage: []string{"visible"},
		Entry:   true,
		Name:    g.cfg.KernelName,
		Params: []*Var{
			{Space: "param", Type: "u64", Declared: []Declarator{{Name: "in_ptr"}}},
			{Space: "param", Type: "u64", Declared: []Declarator{{Name: "out_ptr"}}},
			{Space: "param", Type: "u32", Declared: []Declarator{{Name: "n"}}},
		},
		Body: &Block{Stmts: stmts},
	}

	return &Module{
		Decls: []Decl{
			&Version{Major: g.cfg.VersionMajor, Minor: g.cfg.VersionMinor},
			&Target{Names: []string{g.cfg.Target}},
			&AddressSize{Bits: 64},
			fn,
		},
	}
}

func (g *programGen) genInstr(allowSync bool) *Instr {
	families := 5
	if allowSync {
		families = 6
	}
	switch g.tape.IntN(families) {
	case 0:
		return g.genIntArith()
	case 1:
		return g.genBitwise()
	case 2:
		return g.genFloatArith()
	case 3:
		return g.genCompareSelect()
	case 4:
		return g.genConvert()
	default:
		return g.genSync()
	}
}

func (g *programGen) genIntArith() *Instr {
	switch g.tape.IntN(7) {
	case 0:
		var rhs Operand = g.regU32()
		if g.tape.Bool() {
			rhs = g.immU32()
		}
		return instr("add", []string{"u32"}, g.regU32(), g.regU32(), rhs)
	case 1:
		return instr("sub", []string{"u32"}, g.regU32(), g.regU32(), g.regU32())
	case 2:
		return instr("mul", []string{"lo", "u32"}, g.regU32(), g.regU32(), g.regU32())
	case 3:
		return instr("mad", []string{"lo", "u32"}, g.regU32(), g.regU32(), g.regU32(), g.regU32())
	case 4:
		var rhs Operand = g.regS32()
		if g.tape.Bool() {
			rhs = g.immS32()
		}
		return instr("min", []string{"s32"}, g.regS32(), g.regS32(), rhs)
	case 5:
		return instr("max", []string{"s32"}, g.regS32(), g.regS32(), g.regS32())
	default:
		return instr("add", []string{"u64"}, g.regU64(), g.regU64(), g.regU64())
	}
}

func (g *programGen) genBitwise() *Instr {
	switch g.tape.IntN(8) {
	case 0:
		return instr("and", []string{"b32"}, g.regB32(), g.regB32(), g.regB32())
	case 1:
		return instr("or", []string{"b32"}, g.regB32(), g.regB32(), g.regB32())
	case 2:
		return instr("xor", []string{"b32"}, g.regB32(), g.regB32(), g.regB32())
	case 3:
		var amt Operand = g.immShift()
		if g.tape.Bool() {
			amt = g.regU32()
		}
		return instr("shl", []string{"b32"}, g.regB32(), g.regB32(), amt)
	case 4:
		var amt Operand = g.immShift()
		if g.tape.Bool() {
			amt = g.regU32()
		}
		return instr("shr", []string{"u32"}, g.regU32(), g.regU32(), amt)
	case 5:
		return instr("not", []string{"b32"}, g.regB32(), g.regB32())
	case 6:
		return instr("popc", []string{"b32"}, g.regU32(), g.regB32())
	default:
		return instr("clz", []string{"b32"}, g.regU32(), g.regB32())
	}
}

func (g *programGen) genFloatArith() *Instr {
	switch g.tape.IntN(10) {
	case 0:
		var rhs Operand = g.regF32()
		if g.tape.Bool() {
			rhs = g.immF32()
		}
		return instr("add", []string{"rn", "f32"}, g.regF32(), g.regF32(), rhs)
	case 1:
		return instr("sub", []string{"rn", "f32"}, g.regF32(), g.regF32(), g.regF32())
	case 2:
		return instr("mul", []string{"rn", "f32"}, g.regF32(), g.regF32(), g.regF32())
	case 3:
		return instr("fma", []string{"rn", "f32"}, g.regF32(), g.regF32(), g.regF32(), g.regF32())
	case 4:
		return instr("min", []string{"f32"}, g.regF32(), g.regF32(), g.regF32())
	case 5:
		return instr("max", []string{"f32"}, g.regF32(), g.regF32(), g.regF32())
	case 6:
		return instr("abs", []string{"f32"}, g.regF32(), g.regF32())
	case 7:
		return instr("neg", []string{"f32"}, g.regF32(), g.regF32())
	case 8:
		return instr("rcp", []string{"approx", "ftz", "f32"}, g.regF32(), g.regF32())
	default:
		return instr("rsqrt", []string{"approx", "ftz", "f32"}, g.regF32(), g.regF32())
	}
}

func (g *programGen) genCompareSelect() *Instr {
	switch g.tape.IntN(5) {
	case 0:
		return instr("setp", []string{"lt", "s32"}, g.regPred(), g.regS32(), g.regS32())
	case 1:
		return instr("setp", []string{"eq", "u32"}, g.regPred(), g.regU32(), g.regU32())
	case 2:
		return instr("setp", []string{"lt", "f32"}, g.regPred(), g.regF32(), g.regF32())
	case 3:
		return instr("selp", []string{"f32"}, g.regF32(), g.regF32(), g.regF32(), g.regPred())
	default:
		return instr("selp", []string{"u32"}, g.regU32(), g.regU32(), g.regU32(), g.regPred())
	}
}

func (g *programGen) genConvert() *Instr {
	switch g.tape.IntN(4) {
	case 0:
		return instr("cvt", []string{"rn", "f32", "s32"}, g.regF32(), g.regS32())
	case 1:
		return instr("cvt", []string{"rzi", "s32", "f32"}, g.regS32(), g.regF32())
	case 2:
		return instr("mov", []string{"b32"}, g.regB32(), g.regU32())
	default:
		return instr("mov", []string{"b32"}, g.regU32(), g.regB32())
	}
}

func (g *programGen) genSync() *Instr {
	if g.tape.Bool() {
		return instr("bar", []string{"sync"}, &Imm{Text: "0"})
	}
	laneMask := 1 << g.tape.IntN(5) // 1, 2, 4, 8, 16
	return instr("shfl", []string{"sync", "bfly", "b32"},
		g.regB32(), g.regB32(),
		&Imm{Text: strconv.Itoa(laneMask)},
		&Imm{Text: "31"},
		&Imm{Text: "0xffffffff"},
	)
}
