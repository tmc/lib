package sass

//go:generate sh testdata/liverange/gen.sh

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// This file implements the SASS dependency and control-code model for one
// named architecture, sm_121a. Every encoding fact below was observed on that
// target with nvdisasm 13.4/13.5 and is recorded as observed, not as documented:
// NVIDIA publishes no SASS encoding reference. See testdata/roundtrip/README.md
// for the probe that produced them and for the exact commands.
//
// Nothing here generalizes to another SM version. [DecodeControl] refuses any
// architecture it was not calibrated against rather than returning a plausible
// decode, because a control-code field read at the wrong offset is worse than
// an absent one: it looks like a barrier index.

// Arch names the architecture an encoding fact was observed on.
type Arch string

// SM121a is the only architecture this model is calibrated for.
const SM121a Arch = "sm_121a"

// Control-code field positions within the 128-bit instruction word, observed on
// sm_121a across a corpus of 4,301 distinct sm_121 and sm_121a words (12 .sass
// listings and 16 .cubin.hex files; SM90, SM100, and SM120 were not swept and
// are not claimed here). The instruction is stored as two little-endian 64-bit
// words, Lo then Hi, so word bit 105 is Hi bit 41.
//
// Observed by flipping each of the 128 bits and running a 16-way sweep of
// (yield, bits[124:122]) across all 4,301 words with nvdisasm 13.5 -b SM121a -json:
//
//	bit 105-108  stall count   flipping bit 105 alone is rejected on every
//	                           instruction probed; see [ObservedStallRange]
//	bit 109      yield         clearing it suppresses the .reuse suffix that
//	                           nvdisasm prints and switches bits[124:122] to
//	                           batch_t
//	bit 110-112  write barrier index, 7 meaning none
//	bit 113-115  read barrier index, 7 meaning none
//	bit 116-121  wait mask, one bit per barrier
//	bit 122-124  3-bit reuse flags (reuse_src_a, reuse_src_b, reuse_src_c) when
//	                           Yield is set and the class has reuse slots; when
//	                           the class has no reuse slots or !Yield, bits[124:122]
//	                           encode batch_t (confirmed by 16-way sweep on all
//	                           4,301 sm_121/sm_121a corpus words)
//	bit 125      ignored       nvdisasm 13.5 ignores it (same-PC flip gives
//	                           byte-identical output, 4,301/4,301); 0 in all
//	                           4,301 compiler words and cleared to 0 by [EncodeControl]
//	bit 126-127  no observed effect on any instruction probed
const (
	ctrlShift          = 41 // within Hi: word bit 105
	stallWidth         = 4
	yieldShift         = 45
	wrtBarShift        = 46
	readBarShift       = 49
	waitShift          = 52
	reuseShift         = 58
	ignoredBit125Shift = 61 // within Hi: word bit 125
	barWidth           = 3
	waitWidth          = 6
	reuseWidth         = 3
	batchWidth         = 3
)

// NoBarrier is the write- or read-barrier index meaning the instruction sets
// no barrier. It is a real encoded value, not an absence marker.
const NoBarrier = 7

// StallRange is the range of stall values observed to be accepted for one
// instruction form on sm_121a.
//
// The stall field is four bits wide, but the accepted range is not the field
// width and is not the same for every instruction. Sweeping all sixteen values
// of the field, nvdisasm accepts every one of them on NOP and rejects 0 and
// 12-15 on IADD Rd, Ra, URb -- and ptxas itself emits NOP with stall 0. A
// range measured on one instruction is therefore a fact about that
// instruction, not about the architecture, and is recorded per form.
type StallRange struct{ Min, Max uint8 }

// observedStallRanges records what was swept, by covered form name. A form
// absent from this map has not been swept; see [ObservedStallRange].
var observedStallRanges = map[string]StallRange{
	"NOP":              {0, 15},
	"IADD Rd, Ra, URb": {1, 11},
}

// ObservedStallRange returns the stall range swept for a covered form, and
// false if that form has not been swept. Callers must not substitute the range
// of another form: the two measured so far disagree.
func ObservedStallRange(form string) (StallRange, bool) {
	r, ok := observedStallRanges[form]
	return r, ok
}

// A ControlCode is the scheduling control field of one SASS instruction.
//
// Control codes are part of correctness, not metadata. A reordering that
// preserves data dependencies but drops a barrier index, a wait mask or the
// yield flag is wrong, and the hardware does not check it.
type ControlCode struct {
	Stall         uint8 // cycles to stall before issuing the next instruction
	Yield         bool  // clearing this yields the warp; reuse is invalid when clear
	WriteBarrier  uint8 // scoreboard barrier this instruction sets on write, or NoBarrier
	ReadBarrier   uint8 // scoreboard barrier this instruction sets on read, or NoBarrier
	WaitMask      uint8 // barriers this instruction waits on, one bit each
	Reuse         uint8 // 3-bit operand-reuse cache flags (bits[124:122] when Yield and class has reuse slots)
	Batch         uint8 // 3-bit batch_t hint (bits[124:122] when class has no reuse slots or !Yield)
	IgnoredBit125 bool  // bit 125; nvdisasm 13.5 ignores it (same-PC flip gives byte-identical output, 4,301/4,301); cleared to 0 by EncodeControl
}

// Waits reports whether the instruction waits on barrier i.
func (c ControlCode) Waits(i int) bool {
	return i >= 0 && i < 6 && c.WaitMask&(1<<uint(i)) != 0
}

// Valid reports whether every field fits the width observed for it on
// sm_121a. It deliberately does not police the stall value: the accepted range
// is per-instruction, not per-architecture, so a range check belongs to the
// form being encoded. See [ObservedStallRange].
func (c ControlCode) Valid() error {
	if c.Stall >= 1<<stallWidth {
		return fmt.Errorf("stall %d wider than the %d-bit field", c.Stall, stallWidth)
	}
	if c.WriteBarrier > NoBarrier || c.ReadBarrier > NoBarrier {
		return fmt.Errorf("barrier index out of range")
	}
	if c.WaitMask >= 1<<waitWidth {
		return fmt.Errorf("wait mask %#x wider than %d bits", c.WaitMask, waitWidth)
	}
	if c.Reuse >= 1<<reuseWidth {
		return fmt.Errorf("reuse flags %#x wider than %d bits", c.Reuse, reuseWidth)
	}
	if c.Batch >= 1<<batchWidth {
		return fmt.Errorf("batch hint %#x wider than %d bits", c.Batch, batchWidth)
	}
	if c.Reuse != 0 && c.Batch != 0 {
		return fmt.Errorf("reuse flags %#x and batch hint %#x share bits 122-124", c.Reuse, c.Batch)
	}
	if c.Reuse != 0 && !c.Yield {
		return fmt.Errorf("reuse flags %#x require yield set", c.Reuse)
	}
	return nil
}

func (c ControlCode) String() string {
	b := new(strings.Builder)
	fmt.Fprintf(b, "stall=%d", c.Stall)
	if c.Yield {
		b.WriteString(" yield")
	}
	if c.WriteBarrier != NoBarrier {
		fmt.Fprintf(b, " wr=%d", c.WriteBarrier)
	}
	if c.ReadBarrier != NoBarrier {
		fmt.Fprintf(b, " rd=%d", c.ReadBarrier)
	}
	if c.WaitMask != 0 {
		fmt.Fprintf(b, " wait=%#02x", c.WaitMask)
	}
	if c.Reuse != 0 {
		fmt.Fprintf(b, " reuse=%#x", c.Reuse)
	}
	if c.Batch != 0 {
		fmt.Fprintf(b, " batch=%#x", c.Batch)
	}
	if c.IgnoredBit125 {
		b.WriteString(" bit125(ignored-by-oracle)")
	}
	return b.String()
}

// sm121aNoReuseOpcodes marks the 429 13-bit opcodes (bit 91 || bits 11:0)
// whose instruction classes on sm_121a have no reuse slots; bits[124:122] on
// these opcodes encode batch_t regardless of Yield (confirmed on sm_121/sm_121a
// corpus words via 16-way (yield, bits[124:122]) sweep with nvdisasm 13.5).
var sm121aNoReuseOpcodes = [128]uint64{
	8:   0x84001f0000000000,
	12:  0x80000056f00f03f7,
	13:  0x0001040224e84119,
	14:  0x0000078f00523fe2,
	15:  0x00000000002f0053,
	16:  0x00000e0000000004,
	20:  0x0000000020000000,
	21:  0x0000000000100000,
	22:  0x0000080000002200,
	32:  0x0900e90010082066,
	33:  0x0080000000001030,
	34:  0x0000000010000044,
	35:  0x0000000000000800,
	36:  0x000000f92f0f03f7,
	37:  0x000000003cd7f7fe,
	38:  0x028a88405505c219,
	39:  0x0000000000100008,
	44:  0x8000000020000000,
	46:  0x0000000000000004,
	61:  0x0000000000600000,
	62:  0x0000000000000200,
	73:  0x000000007e7fe600,
	74:  0xe4000070eec710a0,
	78:  0x1d74300000000000,
	79:  0x0000000000004f80,
	81:  0x0000000002301000,
	82:  0x0400001002020084,
	84:  0x8000004600000000,
	85:  0x0000000000000481,
	86:  0x0116108000000004,
	87:  0x0000000000000080,
	92:  0x8000000000000000,
	93:  0x0000000000000001,
	94:  0x0000100000000000,
	96:  0x0800800000000000,
	97:  0x010000007e6fe610,
	98:  0xf40000700ec710b8,
	100: 0x0000004000000000,
	101: 0xc000000003010498,
	102: 0x020715fc000055fb,
	103: 0x0000000000004380,
	109: 0x0000000000000001,
	110: 0x0000100000000000,
	112: 0x0100190020080004,
	113: 0x0100000000000020,
	114: 0x100000000000009c,
	116: 0x00000010040f03f7,
	117: 0x0008209224d40000,
	118: 0x6008500000038000,
	119: 0x0000000000000080,
	120: 0x00001e0000000000,
	125: 0x0019b6d900100000,
	126: 0x00084001fff81400,
}

func sm121aHasReuse(e Encoding) bool {
	op13 := uint16(((e.Hi>>27)&1)<<12 | (e.Lo & 0xfff))
	if sm121aNoReuseOpcodes[op13>>6]&(1<<uint(op13&63)) != 0 {
		return false
	}
	// Five 13-bit opcodes (0x430, 0x803, 0x83e, 0x1c3e, 0x1e30) share reuse
	// and non-reuse classes; consult compiled class tables when linked, falling
	// back to reuse-capable on synthetic test encodings.
	switch op13 {
	case 0x430, 0x803, 0x83e, 0x1c3e, 0x1e30:
		if len(isaTableSM120.dispatch) > 0 {
			if _, cands := matchTableCands(&isaTableSM120, e.Lo, e.Hi); len(cands) > 0 {
				return isaTableSM120.classes[cands[0].classIdx].flags&isaClsHasReuse != 0
			}
		}
	}
	return true
}

// A ControlDecodeError reports a refused static control-code decode. When
// MissingEncoding is false, Unwrap returns [cuda.ErrUnsupported] because the
// target architecture is uncalibrated for static control-code decoding.
type ControlDecodeError struct {
	Arch Arch // requested architecture

	// MissingEncoding is true when arch is calibrated but no encoding was captured.
	MissingEncoding bool
}

func (e *ControlDecodeError) Error() string {
	if e.MissingEncoding {
		return fmt.Sprintf("no encoding captured for control-code decode on %s", e.Arch)
	}
	return fmt.Sprintf("control-code decode is calibrated for %s only, not %q", SM121a, e.Arch)
}

// Unwrap returns [cuda.ErrUnsupported] when e reports an uncalibrated
// architecture, and nil when e reports a missing encoding on a calibrated
// architecture.
func (e *ControlDecodeError) Unwrap() error {
	if e == nil || e.MissingEncoding {
		return nil
	}
	return cuda.ErrUnsupported
}

// DecodeControl returns the control code carried by e on arch.
//
// It returns a [ControlDecodeError] for any architecture other than [SM121a],
// checked before a missing encoding. A present encoding can carry an all-zero
// ControlCode; nil error distinguishes this known value from refusal.
// The field offsets were calibrated on sm_121a only, and an encoding fact
// is not generalized across SM versions:
// decoding sm_90 bits at sm_121a offsets yields a barrier index that is
// structurally well formed and meaningless.
func DecodeControl(e Encoding, arch Arch) (ControlCode, error) {
	if arch != SM121a {
		return ControlCode{}, &ControlDecodeError{Arch: arch}
	}
	if !e.Present() {
		return ControlCode{}, &ControlDecodeError{Arch: arch, MissingEncoding: true}
	}
	raw122 := uint8(e.Hi >> reuseShift & (1<<reuseWidth - 1))
	yield := e.Hi>>yieldShift&1 != 0
	c := ControlCode{
		Stall:         uint8(e.Hi >> ctrlShift & (1<<stallWidth - 1)),
		Yield:         yield,
		WriteBarrier:  uint8(e.Hi >> wrtBarShift & (1<<barWidth - 1)),
		ReadBarrier:   uint8(e.Hi >> readBarShift & (1<<barWidth - 1)),
		WaitMask:      uint8(e.Hi >> waitShift & (1<<waitWidth - 1)),
		IgnoredBit125: e.Hi>>ignoredBit125Shift&1 != 0,
	}
	if yield && sm121aHasReuse(e) {
		c.Reuse = raw122
	} else {
		c.Batch = raw122
	}
	return c, nil
}

// EncodeControl returns e with its control field replaced by c, clearing bit
// 125 (which nvdisasm 13.5 ignores) to 0. It reports an error if c holds a
// value not observed to be legal on arch or on e's instruction class, rather
// than truncating it into the field.
func EncodeControl(e Encoding, c ControlCode, arch Arch) (Encoding, error) {
	if arch != SM121a {
		return Encoding{}, fmt.Errorf("%w: control codes are calibrated for %s only, not %s", cuda.ErrUnsupported, SM121a, arch)
	}
	if err := c.Valid(); err != nil {
		return Encoding{}, err
	}
	hasReuse := sm121aHasReuse(e)
	if c.Reuse != 0 && !hasReuse {
		return Encoding{}, fmt.Errorf("reuse flags %#x not valid on class with no reuse slots", c.Reuse)
	}
	if c.Batch != 0 && c.Yield && hasReuse {
		return Encoding{}, fmt.Errorf("batch hint %#x not valid when yield is set on class with reuse slots", c.Batch)
	}
	var mask uint64
	for _, f := range [][2]int{
		{ctrlShift, stallWidth},
		{yieldShift, 1},
		{wrtBarShift, barWidth},
		{readBarShift, barWidth},
		{waitShift, waitWidth},
		{reuseShift, reuseWidth},
		{ignoredBit125Shift, 1},
	} {
		mask |= uint64(1<<uint(f[1])-1) << uint(f[0])
	}
	hi := e.Hi &^ mask
	hi |= uint64(c.Stall) << ctrlShift
	if c.Yield {
		hi |= 1 << yieldShift
	}
	hi |= uint64(c.WriteBarrier) << wrtBarShift
	hi |= uint64(c.ReadBarrier) << readBarShift
	hi |= uint64(c.WaitMask) << waitShift
	hi |= uint64(c.Reuse|c.Batch) << reuseShift
	return Encoding{Lo: e.Lo, Hi: hi}, nil
}

// A RegisterClass distinguishes the register files a SASS operand can name.
type RegisterClass int

const (
	GPR   RegisterClass = iota // R0-R254
	Pred                       // P0-P6
	UGPR                       // UR0-UR62
	UPred                      // UP0-UP6
)

func (c RegisterClass) String() string {
	switch c {
	case GPR:
		return "R"
	case Pred:
		return "P"
	case UGPR:
		return "UR"
	case UPred:
		return "UP"
	}
	return "?"
}

// Sentinel register numbers. RZ and URZ read as zero and discard writes; PT
// and UPT read as true. A write to one of them is not a definition.
const (
	RZNum  = 255
	PTNum  = 7
	URZNum = 63
)

// A Register names one register operand.
type Register struct {
	Class RegisterClass
	Num   int
}

// Sink reports whether r discards writes and so is never a definition.
func (r Register) Sink() bool {
	switch r.Class {
	case GPR:
		return r.Num == RZNum
	case UGPR:
		return r.Num == URZNum
	case Pred, UPred:
		return r.Num == PTNum
	}
	return false
}

func (r Register) String() string { return fmt.Sprintf("%s%d", r.Class, r.Num) }

// parseRegister returns the register a bare operand token names.
func parseRegister(tok string) (Register, bool) {
	tok = strings.TrimSpace(tok)
	tok = strings.TrimPrefix(tok, "!")
	// Suffixes nvdisasm attaches to a register operand, e.g. R7.reuse.
	if i := strings.IndexByte(tok, '.'); i >= 0 {
		tok = tok[:i]
	}
	switch {
	case tok == "RZ":
		return Register{GPR, RZNum}, true
	case tok == "URZ":
		return Register{UGPR, URZNum}, true
	case tok == "PT":
		return Register{Pred, PTNum}, true
	case tok == "UPT":
		return Register{UPred, PTNum}, true
	}
	for _, p := range []struct {
		prefix string
		class  RegisterClass
	}{{"UR", UGPR}, {"UP", UPred}, {"R", GPR}, {"P", Pred}} {
		rest, ok := strings.CutPrefix(tok, p.prefix)
		if !ok {
			continue
		}
		n, err := strconv.Atoi(rest)
		if err != nil {
			continue
		}
		return Register{p.class, n}, true
	}
	return Register{}, false
}

// An OpcodeClass records how one opcode's operands map to definitions and
// uses, and which reordering rules apply to it.
//
// The table is deliberately small. A def/use model guessed from an opcode's
// spelling is the failure this lane exists to avoid: an opcode absent from the
// table is reported as unclassified, and every analysis below refuses to
// decide rather than assuming the common case.
type OpcodeClass struct {
	Defs       int  // destination operands, after any leading predicate destinations
	Loads      bool // reads memory
	Stores     bool // writes memory
	Fence      bool // orders memory operations around it
	Branch     bool // transfers control
	Indirect   bool // branch target comes from a register; see [CFG.IsDegenerate]
	FloatAccum bool // accumulates in floating point; see [Legality]

	leadPreds bool  // predicate operands before the destinations are destinations
	carryOuts bool  // predicate operands just after the destinations are destinations
	predMask  bool  // R2P PR, Ra, mask: defines P0..P6 for the mask's set bits and reads Ra
	width     width // how many consecutive registers a register operand names
}

// A width rule says how many consecutive registers one register operand
// names. A 64-bit value lives in an aligned pair Rn, Rn+1 and a 128-bit
// value in Rn..Rn+3, but the operand text names only Rn: the width is in the
// opcode's modifiers or in the opcode itself. Address registers carry their
// own width, as the .64 in [R2.64].
type width int

const (
	scalar    width = iota // every register operand names one register
	sized                  // memory operation: data and destination widths from .64, .128 or a 64-bit type modifier
	pairs                  // 64-bit arithmetic: every register operand is a pair
	pairs64                // as pairs, but only with a .64 modifier: IADD.64, MOV.64
	counter                // CS2R, CS2UR: the destination is a pair unless .32
	wide                   // IMAD.WIDE: with .WIDE, the destination and the addend are pairs; with .HI, the addend alone
	convert                // F2F.F64.F32, I2F.U64, F2I.U64.TRUNC: the destination has the first of two types' width, the source the last's
	mma                    // HMMA, IMMA, OMMA: D, A, B and C are vectors whose widths [mmaShapes] gives
	matrix                 // LDSM.16.M88.4: the destination is .1, .2 or .4 registers
	tensorMap              // UTMALDG.2D [URa], [URb]: see tensorMapRegisters
)

// mmaShapes gives, for each covered warp-level matrix multiply, the
// registers of its D, A, B and C operands, which are the fragments of
// mma.sync's PTX operands: m16n8k16 BF16 and m16n8k8 TF32 take four A
// registers and two B registers and accumulate four F32 registers, and so
// does block-scaled m16n8k64 FP4, whose further operands, the scale factors
// and their selectors, name one register each. Signed byte inputs pack
// four per register. Halving K halves the A and B fragments and leaves
// the accumulator intact. Classify covers only the listed forms.
var mmaShapes = map[string][4]int{
	"IMMA.16816.S8.S8":                     {4, 2, 1, 4},
	"IMMA.16832.S8.S8":                     {4, 4, 2, 4},
	"HMMA.16816.F32.BF16":                  {4, 4, 2, 4},
	"HMMA.1688.F32.TF32":                   {4, 4, 2, 4},
	"OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X": {4, 4, 2, 4},
}

// opcodeClasses covers the instruction subset observed in the sm_121a
// fixtures and in the sm_90 life-range fixture, the generic loads and stores
// and sleep hints of the spin loops [CFG.Waits] reads, and the branches a
// control flow graph must recognize wherever they appear. The base mnemonic is the
// part before the first dot.
//
// An opcode that also has an entry in [opcodeModifiers] is covered only
// with the modifiers listed there.
var opcodeClasses = map[string]OpcodeClass{
	"MOV":       {Defs: 1, width: pairs64},
	"S2R":       {Defs: 1},
	"S2UR":      {Defs: 1},
	"CS2R":      {Defs: 1, width: counter}, // CS2R R2, SR_GLOBALTIMERLO writes R2 and R3
	"CS2UR":     {Defs: 1, width: counter},
	"IADD":      {Defs: 1, carryOuts: true, width: pairs64}, // IADD Rd, P1, Ra, Rb: P1 is the carry-out
	"IADD3":     {Defs: 1, carryOuts: true},                 // IADD3 Rd, P0, P1, Ra, Rb, Rc: P0 and P1 are carry-outs
	"IMAD":      {Defs: 1, carryOuts: true, width: wide},    // IMAD.WIDE.U32 Rd, P1, Ra, Rb, Rc: P1 is the carry-out
	"LOP3":      {Defs: 1, leadPreds: true},                 // LOP3.LUT P0, Rd, Ra, ... or LOP3.LUT Rd, Ra, ...
	"SHF":       {Defs: 1},
	"POPC":      {Defs: 1},
	"ISETP":     {Defs: 2, width: pairs64}, // ISETP.GE.AND P0, PT, R0, R1, PT; ISETP.GE.S64.AND P0, PT, R2, UR14, PT reads R2:R3 and UR14:UR15
	"UISETP":    {Defs: 2, width: pairs64},
	"ULOP3":     {Defs: 1, leadPreds: true},
	"UIADD3":    {Defs: 1, carryOuts: true, width: pairs64},
	"UIMAD":     {Defs: 1, width: wide},
	"UMOV":      {Defs: 1, width: pairs64},
	"VIADD":     {Defs: 1},
	"PLOP3":     {Defs: 2},                 // PLOP3.LUT P0, PT, P1, PT, PT, 0x80, 0x0
	"SEL":       {Defs: 1, width: pairs64}, // SEL.64 Rd, Ra, Rb, !P1 selects pairs
	"PRMT":      {Defs: 1},
	"SHFL":      {Defs: 1, leadPreds: true}, // SHFL.BFLY PT, Rd, Ra, 0x1, 0x1f
	"FADD":      {Defs: 1, FloatAccum: true},
	"FMUL":      {Defs: 1, FloatAccum: true},
	"FFMA":      {Defs: 1, FloatAccum: true},
	"HMUL2":     {Defs: 1},
	"HFMA2":     {Defs: 1, FloatAccum: true},
	"DADD":      {Defs: 1, FloatAccum: true, width: pairs},
	"DMUL":      {Defs: 1, FloatAccum: true, width: pairs},
	"DFMA":      {Defs: 1, FloatAccum: true, width: pairs},
	"LDC":       {Defs: 1, Loads: true, width: sized},
	"LDCU":      {Defs: 1, Loads: true, width: sized},
	"ULDC":      {Defs: 1, Loads: true, width: sized},
	"LDG":       {Defs: 1, Loads: true, width: sized},
	"LDS":       {Defs: 1, Loads: true, width: sized},
	"LDL":       {Defs: 1, Loads: true, width: sized},
	"LD":        {Defs: 1, Loads: true, width: sized}, // generic address space
	"STG":       {Stores: true, width: sized},
	"STS":       {Stores: true, width: sized},
	"STL":       {Stores: true, width: sized},
	"ST":        {Stores: true, width: sized},
	"RED":       {Stores: true, width: sized},
	"REDG":      {Stores: true, width: sized},
	"ATOM":      {Defs: 1, Loads: true, Stores: true, leadPreds: true, width: sized},
	"ATOMG":     {Defs: 1, Loads: true, Stores: true, leadPreds: true, width: sized}, // ATOMG.E.ADD PT, Rd, [R2.64], Rb
	"MEMBAR":    {Fence: true},
	"ERRBAR":    {Fence: true},
	"BAR":       {Fence: true},
	"BSSY":      {Branch: true},
	"BSYNC":     {Branch: true},
	"BRA":       {Branch: true},
	"BRX":       {Branch: true, Indirect: true, width: pairs},
	"BRXU":      {Branch: true, Indirect: true, width: pairs},
	"JMP":       {Branch: true},
	"JMX":       {Branch: true, Indirect: true, width: pairs},
	"JMXU":      {Branch: true, Indirect: true, width: pairs},
	"KILL":      {Branch: true},
	"CALL":      {Branch: true},
	"RET":       {Branch: true, width: pairs}, // RET.REL.NODEC R14 returns to the address in R14:R15
	"EXIT":      {Branch: true},
	"NOP":       {},
	"NANOSLEEP": {},
	"YIELD":     {},

	// The opcodes below are covered on the witness of nvdisasm's wide
	// life ranges, which mark each register an instruction reads or
	// writes; see TestDefsUsesAgreesWithWideLifeRanges and
	// testdata/README.md. Each is covered only with the modifiers
	// [opcodeModifiers] lists.
	"LEA":      {Defs: 1, carryOuts: true},                 // LEA Rd, P0, Ra, Rb, 0x2: P0 is the carry-out; LEA.HI.X Rd, Ra, Rb, Rc, 0x2, P0 reads it
	"ULEA":     {Defs: 1, carryOuts: true},                 // ULEA URd, UP0, URa, URb, 0x3; ULEA.HI.X URd, URa, URb, URc, 0x3, UP0
	"FSETP":    {Defs: 2},                                  // FSETP.GEU.AND P0, PT, Ra, Rb, P1
	"FSEL":     {Defs: 1},                                  // FSEL Rd, Ra, Rb, !P0
	"FMNMX":    {Defs: 1},                                  // FMNMX Rd, Ra, Rb, !PT: the predicate picks max or min
	"MUFU":     {Defs: 1},                                  // MUFU.EX2 Rd, Ra
	"FCHK":     {Defs: 1},                                  // FCHK P0, Ra, Rb: P0 is set when a/b needs the slow path
	"HADD2":    {Defs: 1, FloatAccum: true},                // HADD2.F32 Rd, -RZ, Ra.H0_H0; HADD2 Rd, Ra.H0_H0, Rb.H1_H1
	"VIMNMX":   {Defs: 1},                                  // VIMNMX.S32 Rd, Ra, Rb, PT
	"UVIMNMX":  {Defs: 1},                                  // UVIMNMX.S32 URd, URa, URb, UPT
	"IMNMX":    {Defs: 1, leadPreds: true, width: pairs64}, // IMNMX.S64 PT, PT, Rd, Ra, Rb, PT, !PT; the leading predicates are PT in every listing seen
	"USHF":     {Defs: 1},                                  // USHF.L.U64.HI URd, URa, 0x2, URb: 32-bit despite .U64
	"R2UR":     {Defs: 1},                                  // R2UR URd, Ra
	"WARPSYNC": {},                                         // WARPSYNC.ALL
	"BREAK":    {},                                         // @P0 BREAK.RELIABLE P1, B1 reads P0 and P1; B1 is a convergence barrier, not a register
	"USEL":     {Defs: 1, width: pairs64},                  // USEL URd, URZ, 0x1, !UP0; USEL.64 URd, URa, URb, !UP0 selects pairs
	"CCTL":     {Fence: true},                              // CCTL.IVALL, after the load of ld.acquire.gpu, invalidates L1 and names no register

	// The opcodes below are covered on the witness of
	// testdata/liverange/convert.cu's wide life ranges, and F2I to a
	// 64-bit integer on that of f2i64.cu's, with the modifiers
	// [opcodeModifiers] lists.
	"F2FP":          {Defs: 1},                                          // F2FP.BF16.F32.PACK_AB Rd, Ra, Rb; F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C Rd, Ra, Rb, RZ
	"F2F":           {Defs: 1, width: convert},                          // F2F.F64.F32 Rd, Ra writes Rd:Rd+1; F2F.F32.F64 Rd, Ra reads Ra:Ra+1
	"F2I":           {Defs: 1, width: convert},                          // F2I.U32.TRUNC.NTZ Rd, Ra; F2I.U64.TRUNC Rd, Ra writes Rd:Rd+1
	"I2F":           {Defs: 1, width: convert},                          // I2F.S16 Rd, Ra; I2F.U64 Rd, Ra reads Ra:Ra+1
	"UI2FP":         {Defs: 1},                                          // UI2FP.F32.U32 URd, URa
	"I2FP":          {Defs: 1},                                          // I2FP.F32.S32 Rd, Ra
	"FRND":          {Defs: 1},                                          // FRND.FLOOR Rd, Ra
	"IABS":          {Defs: 1},                                          // IABS Rd, Ra
	"FLO":           {Defs: 1},                                          // FLO.U32.SH Rd, Ra
	"BREV":          {Defs: 1},                                          // BREV Rd, Ra
	"UFLO":          {Defs: 1},                                          // UFLO.U32.SH URd, URa
	"UBREV":         {Defs: 1},                                          // UBREV URd, URa
	"IDP4A":         {Defs: 1},                                          // IDP.4A.S8.S8 Rd, Ra, Rb, Rc
	"VOTE":          {Defs: 1},                                          // VOTE.ANY R6, PT, P2 writes R6, and PT is a sink; VOTE.ALL P1, P1 writes P1
	"VOTEU":         {Defs: 1},                                          // VOTEU.ANY UR14, UPT, PT writes UR14, the active mask of a warp-aggregated atomic
	"UPOPC":         {Defs: 1},                                          // UPOPC UR12, UR14
	"MATCH":         {Defs: 1},                                          // MATCH.ANY Rd, Ra
	"REDUX":         {Defs: 1},                                          // REDUX.SUM.S32 URd, Ra
	"ATOMS":         {Defs: 1, Loads: true, Stores: true, width: sized}, // ATOMS.MAX RZ, [R9+UR6], R24
	"LDGSTS":        {Loads: true, Stores: true, width: sized},          // LDGSTS.E.BYPASS.128 [R32], desc[UR10][R6.64] copies global to shared, naming no destination register
	"LDGDEPBAR":     {Fence: true},                                      // commits the LDGSTS before it as one group
	"DEPBAR":        {Fence: true},                                      // DEPBAR.LE SB0, 0x0 waits for copy groups; SB0 is a scoreboard, not a register
	"ENDCOLLECTIVE": {Branch: true},                                     // closes the WARPSYNC.COLLECTIVE region of a divergent vote; control continues after it
	"P2R":           {Defs: 1},                                          // P2R Rd, PR, RZ, mask
	"R2P":           {predMask: true},                                   // R2P PR, R2, 0x6 writes P1 and P2 from bits 1 and 2 of R2
	"CGAERRBAR":     {Fence: true},                                      // after MEMBAR.SC.GPU and ERRBAR in __threadfence; names no register

	// The opcodes below are covered on the witness of
	// testdata/liverange/mma.cu's wide life ranges: the mainloop of a
	// TMA-fed mma.sync GEMM, with the modifiers [opcodeModifiers] lists.
	"IMMA":     {Defs: 1, width: mma},                              // IMMA.16832.S8.S8 Rd, Ra.ROW, Rb.COL, Rc
	"HMMA":     {Defs: 1, FloatAccum: true, width: mma},            // HMMA.16816.F32.BF16 Rd, Ra, Rb, Rc; see mmaShapes
	"OMMA":     {Defs: 1, FloatAccum: true, width: mma},            // OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X Rd, Ra, Rb, Rc, Rsfa, Rsfb, URZ
	"LDSM":     {Defs: 1, Loads: true, width: matrix},              // LDSM.16.MT88.4 Rd, [Ra+0x800] writes Rd..Rd+3
	"UTMALDG":  {Loads: true, Stores: true, width: tensorMap},      // UTMALDG.2D [URa], [URb]: a tensor-map copy into shared memory
	"UTMACCTL": {Loads: true, width: tensorMap},                    // UTMACCTL.PF [URa] prefetches a tensor map
	"SYNCS":    {Defs: 1, Loads: true, Stores: true, width: sized}, // SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR41], R0; SYNCS.EXCH.64 URZ, [UR6], UR4
	"FENCE":    {Fence: true},                                      // FENCE.VIEW.ASYNC.S orders generic-proxy writes before async-proxy reads
	"ACQBULK":  {Fence: true},                                      // griddepcontrol.wait: waits for the grid this one depends on
	"PREEXIT":  {},                                                 // griddepcontrol.launch_dependents
	"ELECT":    {Defs: 2},                                          // ELECT P1, URZ, PT elects one lane
}

// opcodeModifiers lists, for some opcodes of [opcodeClasses], every
// modifier their entry covers. An instruction with any other modifier is
// outside the covered subset: a modifier can change an operand's width or
// make the instruction a branch, as WARPSYNC.COLLECTIVE Rm, `(target) is,
// and an entry must not cover a form nobody has looked at. [Classify] makes
// WARPSYNC.COLLECTIVE a branch: it opens the region a divergent vote runs
// in, the region ends at ENDCOLLECTIVE, and the target is where the region
// rejoins. Control falls through it, as nvdisasm's -bbcfg graph shows.
var opcodeModifiers = map[string]string{
	"LEA":           "HI X SX32",
	"ULEA":          "HI X SX32",
	"FSETP":         "F LT EQ LE GT NE GE NUM NAN LTU EQU LEU GTU NEU GEU T AND OR XOR FTZ",
	"FSEL":          "",
	"FMNMX":         "FTZ NAN",
	"MUFU":          "COS SIN EX2 LG2 RCP RSQ SQRT TANH RCP64H RSQ64H",
	"FCHK":          "",
	"HADD2":         "F32 SAT",
	"HMUL2":         "",
	"P2R":           "",
	"VIMNMX":        "S32 U32",
	"UVIMNMX":       "S32 U32",
	"IMNMX":         "S64 U64",
	"USHF":          "L R U32 S32 U64 HI",
	"R2UR":          "",
	"WARPSYNC":      "ALL COLLECTIVE",
	"BREAK":         "RELIABLE",
	"USEL":          "64",
	"CCTL":          "IVALL",
	"F2FP":          "BF16 F16 F32 PACK_AB SATFINITE E4M3 PACK_AB_MERGE_C UNPACK_B",
	"F2F":           "F32 F64 BF16",
	"F2I":           "FTZ U32 U64 S64 TRUNC NTZ FLOOR", // U64 and S64 only as [Classify] spells them
	"I2F":           "S16 U16 F16 U32 RP U64 F64 S64",
	"I2FP":          "F32 S32 U32",
	"FRND":          "FTZ FLOOR TRUNC CEIL",
	"IABS":          "",
	"FLO":           "U32 SH",
	"BREV":          "",
	"UFLO":          "U32 SH",
	"UBREV":         "",
	"IDP4A":         "4A S8",
	"VOTE":          "ANY ALL",
	"VOTEU":         "ANY",
	"UPOPC":         "",
	"MATCH":         "ANY",
	"REDUX":         "SUM S32 MAX OR",
	"ATOMS":         "MAX POPC INC 32 ADD EXCH MIN S32 CAS 64",
	"LDGSTS":        "E BYPASS 128 LTC128B 64",
	"LDSM":          "16 M88 MT88 4",
	"UTMALDG":       "2D 3D",
	"UTMACCTL":      "PF",
	"SYNCS":         "EXCH 64 ARRIVE TRANS64 PHASECHK TRYWAIT",
	"FENCE":         "VIEW ASYNC S",
	"ACQBULK":       "",
	"PREEXIT":       "",
	"ELECT":         "",
	"LDGDEPBAR":     "",
	"DEPBAR":        "LE",
	"ENDCOLLECTIVE": "",
	"R2P":           "",
	"CGAERRBAR":     "",
}

// Classify returns the class of an opcode, and false if it is not in the
// covered subset. Callers must not substitute a default for false.
func Classify(opcode string) (OpcodeClass, bool) {
	base := BaseOpcode(opcode)
	c, ok := opcodeClasses[base]
	if !ok {
		return OpcodeClass{}, false
	}
	op := strings.ToUpper(strings.TrimSpace(opcode))
	if mods, checked := opcodeModifiers[base]; checked {
		allowed := strings.Fields(mods)
		for _, m := range strings.Split(op, ".")[1:] {
			if !slices.Contains(allowed, m) {
				return OpcodeClass{}, false
			}
		}
	}
	// F2I to a 64-bit integer is covered in the two spellings
	// testdata/liverange/f2i64.cu witnesses and in no other: not with
	// another rounding, FTZ, NTZ or a second type.
	if base == "F2I" && (strings.Contains(op, ".U64") || strings.Contains(op, ".S64")) && op != "F2I.U64.TRUNC" && op != "F2I.S64.TRUNC" {
		return OpcodeClass{}, false
	}
	if base == "UI2FP" && op != "UI2FP.F32.U32" {
		return OpcodeClass{}, false
	}
	if c.width == mma {
		if _, ok := mmaShapes[strings.ToUpper(strings.TrimSpace(opcode))]; !ok {
			return OpcodeClass{}, false
		}
	}
	if base == "WARPSYNC" && strings.Contains(op, ".COLLECTIVE") {
		c.Branch = true
	}
	return c, true
}

// splitOperands splits an operand list on commas outside brackets, so that a
// memory operand such as [R2.64+0x10] stays one token.
func splitOperands(s string) []string {
	var out []string
	depth := 0
	start := 0
	for i, r := range s {
		switch r {
		case '[':
			depth++
		case ']':
			depth--
		case ',':
			if depth == 0 {
				out = append(out, strings.TrimSpace(s[start:i]))
				start = i + 1
			}
		}
	}
	if rest := strings.TrimSpace(s[start:]); rest != "" {
		out = append(out, rest)
	}
	return out
}

// registersIn returns every register named anywhere in an operand token,
// including inside a memory address such as [R2.64+0x10].
func registersIn(tok string) []Register {
	var out []Register
	for _, f := range strings.FieldsFunc(tok, func(r rune) bool {
		return !(r >= '0' && r <= '9') && !(r >= 'A' && r <= 'Z') && r != '.'
	}) {
		if reg, ok := parseRegister(f); ok {
			out = append(out, reg)
		}
	}
	return out
}

// addressRegisters returns the registers a memory operand such as
// desc[UR4][R2.64+0x10] reads, each with its width: a .64 suffix names a
// pair, and so does the uniform register of desc[URn], which holds a 64-bit
// memory descriptor.
func addressRegisters(tok string) []Register {
	var out []Register
	desc := strings.HasPrefix(tok, "desc[")
	for i, f := range strings.FieldsFunc(tok, func(r rune) bool {
		return !(r >= '0' && r <= '9') && !(r >= 'A' && r <= 'Z') && r != '.'
	}) {
		reg, ok := parseRegister(f)
		if !ok || reg.Sink() {
			continue
		}
		n := 1
		if strings.HasSuffix(f, ".64") || desc && i == 0 && reg.Class == UGPR {
			n = 2
		}
		out = appendWidth(out, reg, n)
	}
	return out
}

// tensorMapRegisters returns the uniform registers operand n of a tensor-map
// instruction reads. The last bracketed operand holds the 64-bit address of
// the tensor map. UTMALDG's first holds, from its register on, the
// shared-memory destination, the mbarrier and one coordinate per dimension.
func tensorMapRegisters(opcode string, n int, tok string) ([]Register, bool) {
	regs := registersIn(tok)
	if len(regs) != 1 || regs[0].Class != UGPR || regs[0].Sink() || strings.ContainsAny(tok, "+-") {
		return nil, false
	}
	width := 2
	if BaseOpcode(opcode) == "UTMALDG" && n == 0 {
		dims := 0
		for _, m := range strings.Split(opcode, ".")[1:] {
			if len(m) == 2 && m[1] == 'D' && m[0] >= '1' && m[0] <= '5' {
				dims = int(m[0] - '0')
			}
		}
		if dims == 0 {
			return nil, false
		}
		width = 2 + dims
	}
	return appendWidth(nil, regs[0], width), true
}

// appendWidth appends r and the n-1 registers after it in r's class.
func appendWidth(out []Register, r Register, n int) []Register {
	if r.Class == Pred || r.Class == UPred {
		n = 1
	}
	for k := 0; k < n; k++ {
		out = append(out, Register{r.Class, r.Num + k})
	}
	return out
}

// sizeOf returns the registers one data operand of a memory opcode names:
// 2 for a 64-bit access and 4 for a 128-bit one.
func sizeOf(opcode string) int {
	n := 1
	for _, m := range strings.Split(opcode, ".")[1:] {
		switch m {
		case "64", "U64", "S64", "F64":
			n = 2
		case "128":
			n = 4
		}
	}
	return n
}

// regWidth returns the registers operand n of an instruction with the
// given opcode and class names, n counting from the first destination.
func regWidth(class OpcodeClass, opcode string, n, total int) int {
	opcode = strings.ToUpper(opcode)
	switch class.width {
	case sized:
		return sizeOf(opcode)
	case pairs:
		return 2
	case pairs64:
		if sizeOf(opcode) == 2 {
			return 2
		}
	case wide:
		if strings.Contains(opcode, ".WIDE") && (n == 0 || n == total-1) {
			return 2
		}
		// IMAD.HI.U32 R11, R3, R4, R6 adds R6:R7 to the 64-bit product
		// of R3 and R4 and writes the high half: ptxas computes
		// __umulhi(a, b) + c by loading c into R7 and zeroing R6.
		if strings.Contains(opcode, ".HI") && n == total-1 {
			return 2
		}
	case mma:
		if n < 4 {
			return mmaShapes[strings.ToUpper(strings.TrimSpace(opcode))][n]
		}
	case matrix:
		if n == 0 && strings.HasSuffix(opcode, ".4") {
			return 4
		}
	case counter:
		if n == 0 && !strings.Contains(opcode, ".32") {
			return 2
		}
	case convert:
		// A lone type on F2I names the integer destination, where
		// one on I2F names the integer source.
		if BaseOpcode(opcode) == "F2I" {
			t, src := conversion(opcode, "F2I")
			if n > 0 {
				t = src
			}
			if strings.HasSuffix(t, "64") {
				return 2
			}
			return 1
		}
		var types []int
		for _, m := range strings.Split(opcode, ".")[1:] {
			switch m {
			case "F16", "BF16", "F32", "U16", "S16", "U32", "S32":
				types = append(types, 1)
			case "F64", "U64", "S64":
				types = append(types, 2)
			}
		}
		switch {
		case len(types) == 2:
			return types[min(n, 1)]
		case len(types) == 1 && n > 0:
			return types[0]
		}
	}
	return 1
}

// DefsUses returns the registers instruction i defines and uses.
//
// Each register of a multi-register operand is reported: LDG.E.64 R2 defines
// R2 and R3, LDS.128 R8 defines R8 through R11, and an address [R4.64] uses
// R4 and R5. A predicate written as a carry-out (IADD3 Rd, P0, ...) or ahead
// of the destination (LOP3.LUT P0, Rd, ...) is a definition, not a use.
//
// It reports false if i's opcode is outside the covered subset. A caller that
// treats an unclassified instruction as defining nothing will reorder across a
// definition it could not see, so the boolean is not advisory.
func DefsUses(i Instruction) (defs, uses []Register, ok bool) {
	class, ok := Classify(i.Opcode)
	if !ok {
		return nil, nil, false
	}
	// A guarding predicate is a use, whether or not it is negated.
	if p := strings.TrimSpace(i.Predicate); p != "" {
		if reg, ok := parseRegister(strings.TrimPrefix(p, "@")); ok && !reg.Sink() {
			uses = append(uses, reg)
		}
	}
	ops := splitOperands(i.Operands)
	// nvdisasm omits PR from its life ranges. Like blockExec.p2r,
	// charge only the predicates named by the immediate mask.
	if strings.EqualFold(strings.TrimSpace(i.Opcode), "P2R") {
		if len(ops) != 4 || ops[1] != "PR" || ops[2] != "RZ" {
			return nil, nil, false
		}
		rd, ok := parseRegister(ops[0])
		if !ok || rd.Class != GPR || rd.Sink() {
			return nil, nil, false
		}
		mask, err := strconv.ParseUint(ops[3], 0, 8)
		if err != nil || mask > 0x7f {
			return nil, nil, false
		}
		for k := range 7 {
			if mask&(1<<k) != 0 {
				uses = append(uses, Register{Class: Pred, Num: k})
			}
		}
		return []Register{rd}, uses, true
	}
	if class.predMask {
		if len(ops) != 3 || strings.TrimSpace(ops[0]) != "PR" {
			return nil, nil, false
		}
		mask, err := strconv.ParseUint(strings.TrimPrefix(strings.TrimSpace(ops[2]), "0x"), 16, 8)
		if err != nil || mask > 0x7f {
			return nil, nil, false
		}
		for k := range 7 {
			if mask&(1<<k) != 0 {
				defs = append(defs, Register{Class: Pred, Num: k})
			}
		}
		for _, r := range registersIn(ops[1]) {
			if !r.Sink() {
				uses = append(uses, r)
			}
		}
		return defs, uses, true
	}
	isPred := func(tok string) bool {
		r, ok := parseRegister(tok)
		return ok && (r.Class == Pred || r.Class == UPred) && !strings.HasPrefix(strings.TrimSpace(tok), "!")
	}
	// Destinations: leading predicates, then Defs operands, then carry-outs.
	ndef := 0
	if class.Defs > 0 && class.leadPreds {
		for ndef < len(ops)-1 && isPred(ops[ndef]) {
			ndef++
		}
	}
	ndef += class.Defs
	if class.carryOuts {
		for ndef < len(ops) && isPred(ops[ndef]) {
			ndef++
		}
	}
	first := ndef - class.Defs // index of the first non-predicate destination
	if class.carryOuts {
		first = 0
	}
	for n, tok := range ops {
		if strings.Contains(tok, "[") && class.width == tensorMap {
			regs, ok := tensorMapRegisters(i.Opcode, n, tok)
			if !ok {
				return nil, nil, false
			}
			uses = append(uses, regs...)
			continue
		}
		if strings.Contains(tok, "[") {
			// A memory operand, destination or not, is an address
			// computation: its registers are uses.
			uses = append(uses, addressRegisters(tok)...)
			continue
		}
		w := regWidth(class, i.Opcode, n-first, len(ops)-first)
		for _, r := range registersIn(tok) {
			if r.Sink() {
				continue
			}
			if n < ndef {
				defs = appendWidth(defs, r, w)
			} else {
				uses = appendWidth(uses, r, w)
			}
		}
	}
	return defs, uses, true
}

// A BasicBlock is a maximal straight-line run of instructions: control enters
// only at the first and leaves only after the last.
type BasicBlock struct {
	Start, End   uint64 // address of the first instruction, and one past the last
	Instructions []Instruction
}

// BasicBlocks reconstructs the basic blocks of fn.
//
// A block ends after any branch, and begins at any address named as a branch
// target. Targets are taken from the operand text nvdisasm prints, which in an
// ELF section is a label reference such as `(.L_x_0), resolved through
// [Function.Labels], and in a raw binary is a 0x-prefixed address. An operand
// that is neither, such as the barrier register B0 of a BSSY or the register
// of an indirect branch, names no target. [Disassembler.ControlFlowGraph] is
// nvdisasm's own answer and is what TestBasicBlockReconstructionAgainstNvdisasm
// compares against.
func BasicBlocks(fn *Function) []BasicBlock {
	if fn == nil || len(fn.Instructions) == 0 {
		return nil
	}
	leaders := map[uint64]bool{fn.Instructions[0].Address: true}
	for n, inst := range fn.Instructions {
		class, ok := Classify(inst.Opcode)
		if !ok || !class.Branch {
			continue
		}
		if n+1 < len(fn.Instructions) {
			leaders[fn.Instructions[n+1].Address] = true
		}
		for _, tok := range splitOperands(inst.Operands) {
			if a, ok := fn.target(tok); ok {
				leaders[a] = true
			}
		}
		if targets, ok := fn.branchTargets(inst); ok {
			for _, a := range targets {
				leaders[a] = true
			}
		}
	}
	var blocks []BasicBlock
	cur := BasicBlock{Start: fn.Instructions[0].Address}
	for n, inst := range fn.Instructions {
		if n > 0 && leaders[inst.Address] {
			cur.End = inst.Address
			blocks = append(blocks, cur)
			cur = BasicBlock{Start: inst.Address}
		}
		cur.Instructions = append(cur.Instructions, inst)
	}
	last := fn.Instructions[len(fn.Instructions)-1]
	cur.End = last.Address + 16
	blocks = append(blocks, cur)
	return blocks
}

// target returns the address a branch operand names: a 0x-prefixed address,
// bare or quoted as nvdisasm prints it (0x180, `0x180`, `(0x180)), or a label
// in fn.Labels (`(.L_x_0)).
func (fn *Function) target(tok string) (uint64, bool) {
	tok = strings.Trim(strings.TrimSpace(tok), "`()")
	if hex, ok := strings.CutPrefix(tok, "0x"); ok {
		a, err := strconv.ParseUint(hex, 16, 64)
		return a, err == nil
	}
	a, ok := fn.Labels[tok]
	return a, ok
}

// A DepKind names the reason one instruction must precede another.
type DepKind int

const (
	RAW     DepKind = iota // read after write: the later reads what the earlier wrote
	WAR                    // write after read: the later overwrites what the earlier read
	WAW                    // write after write: both write the same register
	Memory                 // both touch memory and their order is observable
	Fence                  // one is a fence and the other touches memory
	Barrier                // the later waits on a scoreboard barrier the earlier sets
)

func (k DepKind) String() string {
	return [...]string{"RAW", "WAR", "WAW", "Memory", "Fence", "Barrier"}[k]
}

// An Edge records that instruction From must issue before instruction To.
// From and To are indices into the block the edge was computed over.
type Edge struct {
	From, To int
	Kind     DepKind
	Reg      Register // the register involved, for RAW, WAR and WAW
}

// Dependencies returns the ordering edges within one basic block.
//
// It reports an error naming the first unclassified opcode rather than
// returning a partial graph: an edge set that silently omits the dependencies
// of an instruction nobody modelled is indistinguishable from one that proves
// a swap is safe.
func Dependencies(b BasicBlock, arch Arch) ([]Edge, error) {
	if arch != SM121a {
		return nil, fmt.Errorf("dependency model: %w", &ControlDecodeError{Arch: arch})
	}
	type rw struct{ defs, uses []Register }
	info := make([]rw, len(b.Instructions))
	for n, inst := range b.Instructions {
		d, u, ok := DefsUses(inst)
		if !ok {
			return nil, fmt.Errorf("instruction %d at %#x: opcode %q is outside the covered subset", n, inst.Address, inst.Opcode)
		}
		info[n] = rw{d, u}
	}
	var edges []Edge
	has := func(rs []Register, r Register) bool {
		for _, x := range rs {
			if x == r {
				return true
			}
		}
		return false
	}
	for later := range b.Instructions {
		for earlier := 0; earlier < later; earlier++ {
			for _, r := range info[later].uses {
				if has(info[earlier].defs, r) {
					edges = append(edges, Edge{earlier, later, RAW, r})
				}
			}
			for _, r := range info[later].defs {
				if has(info[earlier].uses, r) {
					edges = append(edges, Edge{earlier, later, WAR, r})
				}
				if has(info[earlier].defs, r) {
					edges = append(edges, Edge{earlier, later, WAW, r})
				}
			}
			ec, _ := Classify(b.Instructions[earlier].Opcode)
			lc, _ := Classify(b.Instructions[later].Opcode)
			switch {
			case ec.Fence && (lc.Loads || lc.Stores), (ec.Loads || ec.Stores) && lc.Fence:
				edges = append(edges, Edge{earlier, later, Fence, Register{}})
			case (ec.Stores && (lc.Loads || lc.Stores)), (ec.Loads && lc.Stores):
				edges = append(edges, Edge{earlier, later, Memory, Register{}})
			}
			// A barrier the earlier instruction sets and the later waits on.
			eCtl, err1 := DecodeControl(b.Instructions[earlier].Encoding, arch)
			lCtl, err2 := DecodeControl(b.Instructions[later].Encoding, arch)
			if err1 == nil && err2 == nil {
				for _, set := range []uint8{eCtl.WriteBarrier, eCtl.ReadBarrier} {
					if set != NoBarrier && lCtl.Waits(int(set)) {
						edges = append(edges, Edge{earlier, later, Barrier, Register{}})
					}
				}
			}
		}
	}
	sort.SliceStable(edges, func(i, j int) bool {
		if edges[i].From != edges[j].From {
			return edges[i].From < edges[j].From
		}
		return edges[i].To < edges[j].To
	})
	return edges, nil
}

// A NumericalPolicy states whether floating-point accumulation order may be
// changed for the kernel under analysis.
//
// Reordering is not semantics-preserving in general. The default zero value
// forbids it, because a kernel that has not declared a policy has not
// permitted the change.
type NumericalPolicy struct {
	// AllowFloatReassociation permits swapping instructions that accumulate
	// in floating point. It must come from the kernel's declared policy, not
	// from an observation that the result happened to match.
	AllowFloatReassociation bool
}

// A Legality is the verdict on one proposed reordering.
//
// Legal is true only if every check ran and passed. A check that could not be
// decided sets Undecided and leaves Legal false: a reordering this model
// cannot reason about is refused, never permitted by default.
type Legality struct {
	Legal     bool
	Undecided bool
	Reasons   []string
}

func (l Legality) String() string {
	switch {
	case l.Legal:
		return "legal"
	case l.Undecided:
		return "undecided: " + strings.Join(l.Reasons, "; ")
	default:
		return "illegal: " + strings.Join(l.Reasons, "; ")
	}
}

// CanSwap reports whether the instructions at positions i and j of b, which
// must be adjacent, may exchange places.
//
// Legality is decided statically, on host, with no device. A true verdict is a
// claim about data dependencies, memory ordering and control codes only; it is
// not a claim that the resulting sequence is faster, and not a claim that it
// loads, which is what the step 4 feasibility gate decides.
func CanSwap(b BasicBlock, i, j int, arch Arch, policy NumericalPolicy) Legality {
	if i < 0 || i >= len(b.Instructions) || j < 0 || j >= len(b.Instructions) {
		return Legality{Reasons: []string{"position out of range"}}
	}
	if j != i+1 {
		if i == j+1 {
			i, j = j, i
		} else {
			return Legality{Reasons: []string{fmt.Sprintf("positions %d and %d are not adjacent", i, j)}}
		}
	}
	edges, err := Dependencies(b, arch)
	if err != nil {
		return Legality{Undecided: true, Reasons: []string{err.Error()}}
	}
	var reasons []string
	for _, e := range edges {
		if e.From == i && e.To == j {
			switch e.Kind {
			case RAW, WAR, WAW:
				reasons = append(reasons, fmt.Sprintf("%s dependency on %s", e.Kind, e.Reg))
			default:
				reasons = append(reasons, fmt.Sprintf("%s ordering edge", e.Kind))
			}
		}
	}
	a, c := b.Instructions[i], b.Instructions[j]
	ac, ok1 := Classify(a.Opcode)
	cc, ok2 := Classify(c.Opcode)
	if !ok1 || !ok2 {
		return Legality{Undecided: true, Reasons: []string{"an opcode is outside the covered subset"}}
	}
	if (ac.FloatAccum || cc.FloatAccum) && !policy.AllowFloatReassociation {
		reasons = append(reasons, "floating-point accumulation order is not reassociable under the declared policy")
	}
	// Control codes must survive the move. A barrier the earlier instruction
	// sets and the later waits on is already an edge above; RecomputeSwap
	// checks scoreboard waits and recomputes differing stall counts against
	// [SM121aLatencies] and block-boundary live-in/live-out distances.
	if _, _, err := RecomputeSwap(b, i, j, arch); err != nil {
		reasons = append(reasons, "control codes cannot be recomputed: "+err.Error())
	}
	if len(reasons) > 0 {
		return Legality{Reasons: reasons}
	}
	return Legality{Legal: true}
}

// RecomputeControl returns the control codes the two instructions must carry
// after a and c exchange places without surrounding block context, or an error
// if they cannot be recomputed from the pair alone.
//
// A barrier index that an instruction sets travels with that instruction; a
// wait mask travels with the waiter. When stall counts differ, the stall each
// instruction needs depends on surrounding producers, readers, and block
// boundaries, which an isolated pair does not carry; use [RecomputeSwap] to
// recompute differing stall counts across a [BasicBlock] with [SM121aLatencies].
func RecomputeControl(a, c Instruction, arch Arch) (aAfter, cAfter ControlCode, err error) {
	ca, err1 := DecodeControl(a.Encoding, arch)
	cc, err2 := DecodeControl(c.Encoding, arch)
	if err1 != nil || err2 != nil {
		return ControlCode{}, ControlCode{}, fmt.Errorf("decode controls for both instructions on %s: %w", arch, errors.Join(err1, err2))
	}
	if ca.Stall != cc.Stall {
		return ControlCode{}, ControlCode{}, fmt.Errorf("stall counts differ (%d and %d); recomputing stalls requires block context (use RecomputeSwap)", ca.Stall, cc.Stall)
	}
	if ca.WaitMask != 0 || cc.WaitMask != 0 {
		return ControlCode{}, ControlCode{}, fmt.Errorf("one instruction waits on a scoreboard barrier; moving it changes when the wait is observed")
	}
	// The codes travel with their instructions.
	return ca, cc, nil
}

// A LiveSet is a set of registers live at one point.
type LiveSet map[Register]bool

// Contains reports whether r is in the set.
func (s LiveSet) Contains(r Register) bool { return s[r] }

// Registers returns the set's members sorted by class then number, so that
// output is stable.
func (s LiveSet) Registers() []Register {
	out := make([]Register, 0, len(s))
	for r := range s {
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Class != out[j].Class {
			return out[i].Class < out[j].Class
		}
		return out[i].Num < out[j].Num
	})
	return out
}

// Liveness returns the set of registers live immediately after each
// instruction of b, given the registers live on exit from the block.
//
// This is a within-block backward pass: liveOut is the caller's claim about
// what the block's successors read, and Liveness does not compute it. A caller
// that passes nil is asserting the block's successors read nothing, which is
// true only for a block ending in EXIT.
//
// A write kills a register only if the instruction always executes: it is
// unguarded or guarded by @PT or @UPT. Any other guard makes the write a
// may-def. On the path where the guard is false the old value survives, so a
// register live after a guarded write is still live before it. This includes
// @!PT and @!UPT, which never execute and so write nothing, and a guard this
// package cannot parse, which is never taken to be unconditional. The
// registers an instruction reads, including its guard, are live before it
// whatever its guard, which over-approximates liveness for an instruction that
// never executes.
//
// It reports an error for the same reason [Dependencies] does: an unclassified
// opcode makes every set after it wrong, and a liveness set that is quietly
// wrong is worse than none, because it is what a reordering is checked against.
func Liveness(b BasicBlock, liveOut LiveSet, arch Arch) ([]LiveSet, error) {
	if arch != SM121a {
		return nil, fmt.Errorf("liveness is calibrated for %s only, not %s", SM121a, arch)
	}
	n := len(b.Instructions)
	out := make([]LiveSet, n)
	live := LiveSet{}
	for r, ok := range liveOut {
		if ok {
			live[r] = true
		}
	}
	for i := n - 1; i >= 0; i-- {
		cur := LiveSet{}
		for r := range live {
			cur[r] = true
		}
		out[i] = cur
		defs, uses, ok := DefsUses(b.Instructions[i])
		if !ok && b.Instructions[i].Encoding.Present() {
			if di, err := Decode(string(arch), b.Instructions[i].Encoding.Bytes()); err == nil && BaseOpcode(di.Opcode) == BaseOpcode(b.Instructions[i].Opcode) {
				defs, uses = di.DefsUses()
				ok = true
			}
		}
		if !ok {
			return nil, fmt.Errorf("instruction %d at %#x: opcode %q is outside the covered subset",
				i, b.Instructions[i].Address, b.Instructions[i].Opcode)
		}
		next := LiveSet{}
		for r := range live {
			next[r] = true
		}
		if always, _ := guard(b.Instructions[i].Predicate); always {
			for _, d := range defs {
				delete(next, d)
			}
		}
		for _, u := range uses {
			next[u] = true
		}
		live = next
	}
	return out, nil
}

// StallSampleUnavailable is the percentage [StallProfile] carries when no
// sampler measured the instruction. It is not zero: an instruction that was
// never sampled and an instruction sampled at zero percent are different
// facts, and only the second is a measurement. The sentinel follows
// cudaroofline's FloorUnavailable.
const StallSampleUnavailable = -1.0

// A StallProfile is a measured stall percentage for one instruction.
//
// This package measures nothing. It disassembles, models dependencies and
// re-encodes, all on host, and none of that observes a warp stalling. A
// profile therefore reaches this package only from a sampler that ran on the
// device, carrying the sampler's name in Source; a profile with no Source is
// absent, never zero.
type StallProfile struct {
	Reason   string  // the stall reason the sampler named, e.g. "long_scoreboard"
	Percent  float64 // percentage of samples, or StallSampleUnavailable
	Measured bool    // whether a sampler produced Percent
	Source   string  // the sampler that measured it; empty when absent
}

// Valid reports whether the profile is internally consistent. It rejects both
// a measurement with no source and an absence carrying a plausible number,
// because a synthesized percentage is indistinguishable from a measured one
// once it is past this check.
func (p StallProfile) Valid() error {
	if p.Measured {
		if p.Source == "" {
			return fmt.Errorf("stall profile %q claims a measurement with no source", p.Reason)
		}
		if !(0 <= p.Percent && p.Percent <= 100) {
			return fmt.Errorf("stall profile %q: measured percentage %g outside 0-100", p.Reason, p.Percent)
		}
		return nil
	}
	if p.Percent != StallSampleUnavailable {
		return fmt.Errorf("stall profile %q is unmeasured but carries percentage %g; unmeasured is %g",
			p.Reason, p.Percent, StallSampleUnavailable)
	}
	if p.Source != "" {
		return fmt.Errorf("stall profile %q is unmeasured but names source %q", p.Reason, p.Source)
	}
	return nil
}

// InstructionStalls returns the stall profiles this package holds for inst,
// and false when it holds none.
//
// It always returns false. The function exists so that a caller asking for
// stall percentages receives an explicit absence rather than discovering there
// is no accessor and reaching for the control code's [ControlCode.Stall],
// which is a static issue delay in cycles chosen by ptxas, not a measured
// fraction of sampled warps.
func InstructionStalls(inst Instruction) ([]StallProfile, bool) {
	return nil, false
}
