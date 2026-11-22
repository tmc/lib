package sass

// OperandRole classifies how a decoded instruction uses one operand slot.
type OperandRole uint8

const (
	OperandOther      OperandRole = iota
	OperandDef                    // register or predicate written by the instruction
	OperandUse                    // register or predicate read by the instruction
	OperandAddress                // bracketed memory address ([R2.64+0x10], desc[UR4][R2.64], tmem[UR6])
	OperandCBank                  // constant-bank operand (c[0x0][0x380])
	OperandImmediate              // integer, bitset, or floating-point immediate
	OperandTarget                 // PC-relative branch or call target
	OperandBarrier                // convergence barrier or scoreboard token (B0, SB0)
	OperandSpecialReg             // special register (SR_TID.X, SR_GLOBALTIMERLO, ...)
)

func (r OperandRole) String() string {
	switch r {
	case OperandDef:
		return "def"
	case OperandUse:
		return "use"
	case OperandAddress:
		return "address"
	case OperandCBank:
		return "cbank"
	case OperandImmediate:
		return "immediate"
	case OperandTarget:
		return "target"
	case OperandBarrier:
		return "barrier"
	case OperandSpecialReg:
		return "sreg"
	default:
		return "other"
	}
}

const (
	isaFKConst uint8 = iota
	isaFKSlot
	isaFKFlag
	isaFKTable
	isaFKIdentical
	isaFKConvFloat
)

const (
	isaFlagNot    uint8 = 1 << 0
	isaFlagNegate uint8 = 1 << 1
	isaFlagAbs    uint8 = 1 << 2
	isaFlagInvert uint8 = 1 << 3
	isaFlagHidden uint8 = 1 << 4
)

const (
	isaVKEnum uint8 = iota
	isaVKUImm
	isaVKSImm
	isaVKRSImm
	isaVKBitset
	isaVKF16
	isaVKE8M7
	isaVKE6M9
	isaVKF32
	isaVKF64
)

const (
	isaOpNormal uint8 = iota
	isaOpAddr
	isaOpCBank
	isaOpPCRel
)

const (
	isaPrefixNone uint8 = iota
	isaPrefixDesc
	isaPrefixTmem
	isaPrefixCBank
	isaPrefixCXBank
)

const (
	isaPartForce     uint8 = 1 << 0
	isaPartHasDefImm uint8 = 1 << 1
)

const (
	isaClsAlternate uint8 = 1 << 0
	isaClsImadRRR   uint8 = 1 << 1
	isaClsImadRRsI  uint8 = 1 << 2
	isaClsImadRsIR  uint8 = 1 << 3
	isaClsHasReuse  uint8 = 1 << 4
)

type isaEnumEntry struct {
	val int32
	sym uint16
}

type isaEnumSpan struct {
	off       uint32
	n         uint16
	singleSym uint16
}

type isaTableAssign struct {
	slot uint16
	flag uint8
	raw  int32
	sym  uint16
}

type isaTableRow struct {
	out uint16
	off uint32
	n   uint8
}

type isaTableSpan struct {
	off uint32
	n   uint16
}

type isaBitRange struct {
	hi, lo uint8
}

type isaConvFloatCase struct {
	slot   uint16
	rawVal uint16
	vk     uint8
}

type isaConvFloat struct {
	caseOff   uint16
	caseLen   uint8
	defaultVK uint8
}

type isaField struct {
	name     uint16
	rangeOff uint32
	rangeLen uint8
	width    uint8
	kind     uint8
	flags    uint8
	scale    uint8
	slot     uint16
	aux      uint16
	enumID   uint16
	constVal uint64
}

type isaMod struct {
	slot    uint16
	enumID  uint16
	omitSym uint16
	force   bool
}

type isaPart struct {
	slot      uint16
	valKind   uint8
	role      OperandRole
	baseWidth uint8
	enumID    uint16
	omitSym   uint16
	reuseSlot uint16
	subModOff uint32
	subModLen uint8
	flags     uint8
	defImm    int64
}

type isaOp struct {
	kind    uint8
	prefix  uint8
	auxSlot uint16
	auxEnum uint16
	partOff uint32
	partLen uint8
}

type isaClass struct {
	name      uint16
	guardSlot uint16
	flags     uint8
	fieldOff  uint32
	fieldLen  uint8
	modOff    uint32
	modLen    uint8
	opOff     uint32
	opLen     uint8
}

type isaDispatch struct {
	classIdx uint16
	mnem     uint16
}

type isaArchTable struct {
	arch         string
	numSlots     int
	strBlob      string
	strOff       []uint32
	slotNames    []uint16
	enumEntries  []isaEnumEntry
	enums        []isaEnumSpan
	tableAssigns []isaTableAssign
	tableRows    []isaTableRow
	tables       []isaTableSpan
	ranges       []isaBitRange
	convCases    []isaConvFloatCase
	convFloats   []isaConvFloat
	fields       []isaField
	mods         []isaMod
	parts        []isaPart
	ops          []isaOp
	classes      []isaClass
	dispatch     []isaDispatch
	bucketOff    [8193]uint32
}

func (t *isaArchTable) str(id uint16) string {
	if id == 0 || int(id) >= len(t.strOff)-1 {
		return ""
	}
	return t.strBlob[t.strOff[id]:t.strOff[id+1]]
}

func (t *isaArchTable) slotName(slot uint16) string {
	if slot == 0 || int(slot) >= len(t.slotNames) {
		return ""
	}
	return t.str(t.slotNames[slot])
}

func (t *isaArchTable) enumSymbol(enumID uint16, v uint64) uint16 {
	if enumID == 0 || int(enumID) >= len(t.enums) {
		return 0
	}
	sp := t.enums[enumID]
	entries := t.enumEntries[sp.off : sp.off+uint32(sp.n)]
	// Binary search when sorted? Enum values are sorted by generator!
	lo, hi := 0, len(entries)
	iv := int32(v)
	if uint64(uint32(iv)) != v && int64(iv) != int64(v) {
		return 0
	}
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if entries[mid].val < iv {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo < len(entries) && entries[lo].val == iv {
		return entries[lo].sym
	}
	return 0
}
