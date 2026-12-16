package sass

//go:generate go run ./internal/gensasstables

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A DecodedOperand is one structured operand of a natively decoded SASS word.
type DecodedOperand struct {
	Name     string
	Role     OperandRole
	Text     string
	Reg      Register
	HasReg   bool
	Width    int // consecutive 32-bit registers spanned (1, 2, or 4)
	Negated  bool
	Inverted bool
	Abs      bool
	Reuse    bool
	Imm      int64
	Raw      uint64
	BitWidth int

	addrRegs     []Register
	relOff       int64 // byte offset relative to (PC + 16) when Role == OperandTarget or hasRelTarget
	hasRelTarget bool
}

// A DecodedField is one bit-field extracted from a 128-bit SASS word.
type DecodedField struct {
	Name    string
	Hi, Lo  int // outermost bit bounds; Width is total bits across ranges
	Width   int
	Raw     uint64
	Operand string
	Symbol  string
}

// A DecodedInst is the native decode of one 128-bit SASS instruction word.
type DecodedInst struct {
	Arch       string // table architecture ("SM90", "SM100", "SM120")
	Class      string // descriptor class identifier
	Alternate  bool
	Mnemonic   string // base mnemonic from OPCODES
	Opcode     string // full opcode with modifiers as printed by nvdisasm
	Predicate  string // guard predicate ("@P0", "@!UP0", or "" when unguarded)
	Operands   []DecodedOperand
	Fields     []DecodedField
	Control    ControlCode // populated when HasControl is true (calibrated on sm_121/sm_121a only)
	HasControl bool        // true only on sm_121/sm_121a; SM90, SM100, and SM120 were not swept
	Fixed      int
	Unnamed    int
	Candidates int
}

// Instruction formats d at hardware offset addr with raw encoding word.
func (d DecodedInst) Instruction(addr uint64, word Encoding) Instruction {
	return d.instructionWithLabels(addr, word, nil, "")
}

func (d DecodedInst) instructionWithLabels(addr uint64, word Encoding, labels map[uint64]string, extraSuffix string) Instruction {
	var ops []string
	for _, op := range d.Operands {
		if op.Role == OperandTarget {
			target := uint64(int64(addr) + 16 + op.relOff)
			if labels != nil {
				if lbl, ok := labels[target]; ok {
					ops = append(ops, fmt.Sprintf("`(%s)", lbl))
					continue
				}
				ops = append(ops, fmt.Sprintf("`(%#x)", target))
				continue
			}
			ops = append(ops, fmt.Sprintf("%#x", target))
			continue
		}
		if op.hasRelTarget {
			regPart, _, _ := strings.Cut(op.Text, " ")
			target := uint64(int64(addr) + 16 + op.relOff)
			if labels != nil {
				if lbl, ok := labels[target]; ok {
					ops = append(ops, fmt.Sprintf("%s `(%s)", regPart, lbl))
					continue
				}
				ops = append(ops, fmt.Sprintf("%s `(%#x)", regPart, target))
				continue
			}
			ops = append(ops, fmt.Sprintf("%s %#x", regPart, target))
			continue
		}
		ops = append(ops, op.Text)
	}
	opStr := strings.Join(ops, ", ")
	if extraSuffix != "" {
		if opStr != "" {
			opStr += " " + extraSuffix
		} else {
			opStr = extraSuffix
		}
	}
	return Instruction{
		Address:   addr,
		Predicate: d.Predicate,
		Opcode:    d.Opcode,
		Operands:  opStr,
		Encoding:  word,
	}
}

// DefsUses returns the registers d defines and uses from its decoded operand
// roles and widths.
func (d DecodedInst) DefsUses() (defs, uses []Register) {
	if p := strings.TrimSpace(d.Predicate); p != "" {
		if reg, ok := parseRegister(strings.TrimPrefix(p, "@")); ok && !reg.Sink() {
			uses = append(uses, reg)
		}
	}
	if d.Mnemonic == "R2P" {
		mask := uint64(0x7f)
		for _, op := range d.Operands {
			switch op.Role {
			case OperandUse:
				if op.HasReg && !op.Reg.Sink() {
					uses = appendWidth(uses, op.Reg, max(1, op.Width))
				}
			case OperandImmediate:
				mask = op.Raw & 0x7f
			}
		}
		for k := range 7 {
			if mask&(1<<k) != 0 {
				defs = append(defs, Register{Class: Pred, Num: k})
			}
		}
		return defs, uses
	}
	if d.Mnemonic == "P2R" {
		for _, op := range d.Operands {
			switch op.Role {
			case OperandDef:
				if op.HasReg && !op.Reg.Sink() {
					defs = appendWidth(defs, op.Reg, max(1, op.Width))
				}
			case OperandUse:
				if op.HasReg && !op.Reg.Sink() {
					uses = appendWidth(uses, op.Reg, max(1, op.Width))
				} else if op.Text == "PR" {
					for k := range 7 {
						uses = append(uses, Register{Class: Pred, Num: k})
					}
				}
			}
		}
		return defs, uses
	}
	for _, op := range d.Operands {
		switch op.Role {
		case OperandDef:
			if op.HasReg && !op.Reg.Sink() {
				defs = appendWidth(defs, op.Reg, max(1, op.Width))
			}
		case OperandUse:
			if op.HasReg && !op.Reg.Sink() {
				uses = appendWidth(uses, op.Reg, max(1, op.Width))
			}
		case OperandAddress, OperandCBank:
			uses = append(uses, op.addrRegs...)
		}
	}
	return defs, uses
}

// ErrNoISATables reports that native SASS ISA decoder tables are not compiled
// into the binary, as in a release module archive; run
// "go generate -run gensasstables ./x/isa/sass" to generate isa_sm*.gen.go
// locally, or disassemble via [DisassembleCUBIN] or [Parse]. It wraps
// [cuda.ErrUnsupported].
var ErrNoISATables = fmt.Errorf("%w: native SASS ISA tables not generated; run go generate -run gensasstables ./x/isa/sass", cuda.ErrUnsupported)

// isaTableSM90, isaTableSM100, and isaTableSM120 hold the compiled native ISA
// decoder tables when isa_sm*.gen.go are present (generated by
// "go generate -run gensasstables ./x/isa/sass"). In a tree without them,
// such as a release module archive, they remain zero-valued and [Decode]
// returns [ErrNoISATables] (wrapping [cuda.ErrUnsupported]).
var (
	isaTableSM90  isaArchTable
	isaTableSM100 isaArchTable
	isaTableSM120 isaArchTable
)

func hasNativeISATables() bool {
	return len(isaTableSM90.dispatch) > 0 && len(isaTableSM100.dispatch) > 0 && len(isaTableSM120.dispatch) > 0
}

func hasAnyNativeISATable() bool {
	return len(isaTableSM90.dispatch) > 0 || len(isaTableSM100.dispatch) > 0 || len(isaTableSM120.dispatch) > 0
}

func tableForSM(sm string) (*isaArchTable, error) {
	tbl, _, err := tableForTarget(sm)
	return tbl, err
}

func tableForTarget(sm string) (*isaArchTable, Target, error) {
	s := strings.ToLower(strings.TrimSpace(sm))
	if strings.HasPrefix(s, "sm") && !strings.HasPrefix(s, "sm_") {
		s = "sm_" + s[2:]
	}
	t, err := ParseTarget(s)
	if err != nil {
		return nil, Target{}, fmt.Errorf("decode %q: %w", sm, cuda.ErrUnsupported)
	}
	var (
		tbl  *isaArchTable
		arch string
	)
	switch t.SM {
	case 90:
		tbl, arch = &isaTableSM90, "SM90"
	case 100, 103:
		tbl, arch = &isaTableSM100, "SM100"
	case 120, 121:
		tbl, arch = &isaTableSM120, "SM120"
	default:
		return nil, Target{}, fmt.Errorf("decode %s: %w", sm, cuda.ErrUnsupported)
	}
	if len(tbl.dispatch) == 0 {
		if cached := loadCachedISATable(arch); cached != nil {
			return cached, t, nil
		}
		return nil, Target{}, fmt.Errorf("decode %s: %w", sm, ErrNoISATables)
	}
	return tbl, t, nil
}

func extractWordField(lo, hi uint64, ranges []isaBitRange) uint64 {
	var v uint64
	for _, r := range ranges {
		for b := int(r.hi); b >= int(r.lo); b-- {
			var bit uint64
			if b < 64 {
				bit = (lo >> uint(b)) & 1
			} else {
				bit = (hi >> uint(b-64)) & 1
			}
			v = (v << 1) | bit
		}
	}
	return v
}

type decodeSlotVal struct {
	present bool
	raw     uint64
	width   uint8
	scale   uint8
	symID   uint16
	flags   uint8
	hasConv bool
	convIdx uint16
}

type matchedCand struct {
	classIdx uint16
	mnemID   uint16
	fixed    int
	unnamed  int
	invalid  int
}

func matchTableCands(tab *isaArchTable, lo, hi uint64) (op13 uint16, cands []matchedCand) {
	op13 = uint16(((hi>>27)&1)<<12 | (lo & 0xfff))
	disp := tab.dispatch[tab.bucketOff[op13]:tab.bucketOff[op13+1]]
	if len(disp) == 0 {
		return op13, nil
	}
	for _, dc := range disp {
		cls := tab.classes[dc.classIdx]
		flds := tab.fields[cls.fieldOff : cls.fieldOff+uint32(cls.fieldLen)]
		fixed, unnamed, invalid := 0, 0, 0
		ok := true
		for i := range flds {
			f := &flds[i]
			rs := tab.ranges[f.rangeOff : f.rangeOff+uint32(f.rangeLen)]
			raw := extractWordField(lo, hi, rs)
			switch f.kind {
			case isaFKConst:
				if raw != f.constVal {
					ok = false
				} else {
					fixed++
				}
			case isaFKTable:
				ts := tab.tables[f.aux]
				if ts.n > 0 {
					rows := tab.tableRows[ts.off : ts.off+uint32(ts.n)]
					matchedRow := false
					wantOut := uint16(raw)
					for r := range rows {
						if rows[r].out == wantOut {
							matchedRow = true
							break
						}
					}
					if !matchedRow {
						ok = false
					}
				}
			case isaFKSlot, isaFKIdentical:
				if f.enumID != 0 && tab.enums[f.enumID].n > 0 {
					symID := tab.enumSymbol(f.enumID, raw)
					if symID == 0 {
						if f.flags&isaFlagHidden != 0 {
							ok = false
						} else {
							unnamed++
						}
					} else if strings.HasPrefix(tab.str(symID), "INVALID") {
						if f.flags&isaFlagHidden != 0 {
							ok = false
						} else {
							invalid++
						}
					}
				}
			}
			if !ok {
				break
			}
		}
		if ok {
			cands = append(cands, matchedCand{
				classIdx: dc.classIdx,
				mnemID:   dc.mnem,
				fixed:    fixed,
				unnamed:  unnamed,
				invalid:  invalid,
			})
		}
	}
	if len(cands) > 1 {
		sort.SliceStable(cands, func(i, j int) bool {
			a, b := cands[i], cands[j]
			if a.unnamed != b.unnamed {
				return a.unnamed < b.unnamed
			}
			ca := tab.classes[a.classIdx].flags&isaClsAlternate != 0
			cb := tab.classes[b.classIdx].flags&isaClsAlternate != 0
			if ca != cb {
				return !ca
			}
			if a.invalid != b.invalid {
				return a.invalid < b.invalid
			}
			return a.fixed > b.fixed
		})
	}
	return op13, cands
}

// Decode decodes a 16-byte little-endian SASS instruction word (Lo in word[0:8],
// Hi in word[8:16]) for target sm ("sm_90", "sm_90a", "sm_100a", "sm_120",
// "sm_121", "sm_121a", ...). Unsupported targets wrap [cuda.ErrUnsupported];
// builds without locally generated ISA tables wrap [ErrNoISATables].
func Decode(sm string, word [16]byte) (DecodedInst, error) {
	tab, tgt, err := tableForTarget(sm)
	if err != nil {
		return DecodedInst{}, err
	}
	lo := binary.LittleEndian.Uint64(word[0:8])
	hi := binary.LittleEndian.Uint64(word[8:16])
	if lo == 0 && hi == 0 {
		return DecodedInst{}, fmt.Errorf("decode %s: zero instruction word", sm)
	}

	op13 := uint16(((hi>>27)&1)<<12 | (lo & 0xfff))
	if tab.bucketOff[op13] == tab.bucketOff[op13+1] {
		return DecodedInst{}, fmt.Errorf("decode %s: no class matches opcode %#x in %016x%016x", sm, op13, hi, lo)
	}
	_, cands := matchTableCands(tab, lo, hi)
	if len(cands) == 0 {
		return DecodedInst{}, fmt.Errorf("decode %s: no class matches word %016x%016x", sm, hi, lo)
	}

	best := cands[0]
	cls := tab.classes[best.classIdx]
	mnem := tab.str(best.mnemID)

	slots := make([]decodeSlotVal, tab.numSlots)
	flds := tab.fields[cls.fieldOff : cls.fieldOff+uint32(cls.fieldLen)]
	decodedFields := make([]DecodedField, 0, len(flds)+1)
	decodedFields = append(decodedFields, DecodedField{
		Name:    "opcode",
		Hi:      91,
		Lo:      0,
		Width:   13,
		Raw:     uint64(op13),
		Operand: "Opcode",
		Symbol:  mnem,
	})

	for i := range flds {
		f := &flds[i]
		rs := tab.ranges[f.rangeOff : f.rangeOff+uint32(f.rangeLen)]
		raw := extractWordField(lo, hi, rs)
		outerHi, outerLo := int(rs[0].hi), int(rs[0].lo)
		for _, r := range rs[1:] {
			if int(r.hi) > outerHi {
				outerHi = int(r.hi)
			}
			if int(r.lo) < outerLo {
				outerLo = int(r.lo)
			}
		}
		df := DecodedField{
			Name:  tab.str(f.name),
			Hi:    outerHi,
			Lo:    outerLo,
			Width: int(f.width),
			Raw:   raw,
		}
		switch f.kind {
		case isaFKSlot:
			symID := tab.enumSymbol(f.enumID, raw)
			s := &slots[f.slot]
			s.present = true
			s.raw = raw
			s.width = f.width
			s.scale = f.scale
			s.symID = symID
			df.Operand = tab.slotName(f.slot)
			df.Symbol = tab.str(symID)
		case isaFKIdentical:
			symID := tab.enumSymbol(f.enumID, raw)
			for _, sl := range [2]uint16{f.slot, f.aux} {
				s := &slots[sl]
				s.present = true
				s.raw = raw
				s.width = f.width
				s.scale = 1
				s.symID = symID
			}
			df.Operand = tab.slotName(f.slot)
			df.Symbol = tab.str(symID)
		case isaFKFlag:
			if raw != 0 {
				slots[f.slot].flags |= f.flags &^ isaFlagHidden
			}
			df.Operand = tab.slotName(f.slot)
		case isaFKConvFloat:
			s := &slots[f.slot]
			s.present = true
			s.raw = raw
			s.width = f.width
			s.scale = 1
			s.hasConv = true
			s.convIdx = f.aux
			df.Operand = tab.slotName(f.slot)
		case isaFKTable:
			ts := tab.tables[f.aux]
			rows := tab.tableRows[ts.off : ts.off+uint32(ts.n)]
			wantOut := uint16(raw)
			for r := range rows {
				if rows[r].out != wantOut {
					continue
				}
				asgs := tab.tableAssigns[rows[r].off : rows[r].off+uint32(rows[r].n)]
				for _, a := range asgs {
					if a.flag != 0 {
						slots[a.slot].flags |= a.flag
					} else {
						s := &slots[a.slot]
						s.present = true
						s.raw = uint64(uint32(a.raw))
						s.scale = 1
						s.symID = a.sym
					}
				}
				break
			}
		}
		decodedFields = append(decodedFields, df)
	}

	resolveSym := func(slot, enumID uint16) string {
		if slot != 0 && slots[slot].present {
			if slots[slot].symID != 0 {
				return tab.str(slots[slot].symID)
			}
			if id := tab.enumSymbol(enumID, slots[slot].raw); id != 0 {
				return tab.str(id)
			}
			return ""
		}
		if enumID != 0 && int(enumID) < len(tab.enums) && tab.enums[enumID].singleSym != 0 {
			return tab.str(tab.enums[enumID].singleSym)
		}
		return ""
	}

	findSlotByName := func(name string) uint16 {
		for idx := 1; idx < len(tab.slotNames); idx++ {
			if tab.str(tab.slotNames[idx]) == name {
				return uint16(idx)
			}
		}
		return 0
	}

	// 1. Guard predicate
	pred := ""
	if cls.guardSlot != 0 && slots[cls.guardSlot].present {
		gs := &slots[cls.guardSlot]
		sym := tab.str(gs.symID)
		notFlag := gs.flags&isaFlagNot != 0
		if sym != "" && !((sym == "PT" || sym == "UPT") && !notFlag) {
			if notFlag {
				pred = "@!" + sym
			} else {
				pred = "@" + sym
			}
		}
	}

	// 2. Opcode + modifiers (including IMAD display pseudo-ops)
	fullOpcode := mnem
	imadPseudo := ""
	if cls.flags&(clsClsMaskImad) != 0 {
		raSlot := findSlotByName("Ra")
		raSym := ""
		if raSlot != 0 {
			raSym = tab.str(slots[raSlot].symID)
		}
		switch {
		case cls.flags&(isaClsImadRRR|isaClsImadRRsI) != 0:
			rbSlot := findSlotByName("Rb")
			rbSym := ""
			if rbSlot != 0 {
				rbSym = tab.str(slots[rbSlot].symID)
			}
			if raSym == "RZ" || rbSym == "RZ" {
				imadPseudo = "MOV"
			}
		case cls.flags&isaClsImadRsIR != 0:
			sbSlot := findSlotByName("Sb")
			rcSlot := findSlotByName("Rc")
			var sb int64
			if sbSlot != 0 && slots[sbSlot].present {
				sb = signExtendBits(slots[sbSlot].raw, int(slots[sbSlot].width))
			}
			rcSym := ""
			if rcSlot != 0 {
				rcSym = tab.str(slots[rcSlot].symID)
			}
			u := uint32(sb)
			switch {
			case raSym == "RZ" || u == 0 || (u == 1 && rcSym == "RZ"):
				imadPseudo = "MOV"
			case u == 1:
				imadPseudo = "IADD"
			case rcSym == "RZ" && u > 1 && u < 0x80000000 && (u&(u-1)) == 0:
				imadPseudo = "SHL"
			}
		}
	}

	fmtSlot := uint16(0)
	if imadPseudo != "" {
		fmtSlot = findSlotByName("fmt")
	}
	cMods := tab.mods[cls.modOff : cls.modOff+uint32(cls.modLen)]
	for _, m := range cMods {
		if imadPseudo != "" && m.slot == fmtSlot {
			fullOpcode += "." + imadPseudo
			imadPseudo = ""
		}
		sym := strings.TrimPrefix(resolveSym(m.slot, m.enumID), "_")
		if sym == "" {
			continue
		}
		if !m.force && sym == tab.str(m.omitSym) {
			continue
		}
		fullOpcode += "." + sym
	}
	if imadPseudo != "" {
		fullOpcode += "." + imadPseudo
	}

	// 3. Operands
	cOps := tab.ops[cls.opOff : cls.opOff+uint32(cls.opLen)]
	var decodedOps []DecodedOperand
	for _, op := range cOps {
		ps := tab.parts[op.partOff : op.partOff+uint32(op.partLen)]
		switch op.kind {
		case isaOpCBank:
			inner, regs := renderTableAddrInner(tab, slots, ps, resolveSym, false)
			var txt string
			var bank uint64
			if op.prefix == isaPrefixCXBank {
				bSym := resolveSym(op.auxSlot, op.auxEnum)
				if r, ok := parseRegister(bSym); ok && !r.Sink() {
					regs = append([]Register{r}, regs...)
				}
				if op.auxSlot != 0 && slots[op.auxSlot].present {
					bank = slots[op.auxSlot].raw
				}
				txt = fmt.Sprintf("cx[%s][%s]", bSym, inner)
			} else {
				if op.auxSlot != 0 && slots[op.auxSlot].present {
					sc := uint64(max(1, int(slots[op.auxSlot].scale)))
					bank = slots[op.auxSlot].raw * sc
				}
				txt = fmt.Sprintf("c[%#x][%s]", bank, inner)
			}
			decodedOps = append(decodedOps, DecodedOperand{
				Name:     tab.slotName(op.auxSlot),
				Role:     OperandCBank,
				Text:     txt,
				Raw:      bank,
				addrRegs: regs,
			})
		case isaOpAddr:
			inner, regs := renderTableAddrInner(tab, slots, ps, resolveSym, false)
			var txt string
			switch op.prefix {
			case isaPrefixDesc:
				dSym := resolveSym(op.auxSlot, op.auxEnum)
				if r, ok := parseRegister(dSym); ok && !r.Sink() {
					regs = append(appendWidth(nil, r, 2), regs...)
				}
				txt = fmt.Sprintf("desc[%s][%s]", dSym, inner)
			case isaPrefixTmem:
				txt = fmt.Sprintf("tmem[%s]", inner)
			default:
				txt = fmt.Sprintf("[%s]", inner)
			}
			decodedOps = append(decodedOps, DecodedOperand{
				Name:     "addr",
				Role:     OperandAddress,
				Text:     txt,
				addrRegs: regs,
			})
		case isaOpPCRel:
			p := ps[0]
			var off int64
			var raw uint64
			var bw int
			if p.slot != 0 && slots[p.slot].present {
				sv := &slots[p.slot]
				raw = sv.raw
				bw = int(sv.width)
				off = signExtendBits(sv.raw, int(sv.width)) * int64(max(1, int(sv.scale)))
			}
			decodedOps = append(decodedOps, DecodedOperand{
				Name:     tab.slotName(p.slot),
				Role:     OperandTarget,
				Text:     fmt.Sprintf("%#x", uint64(16+off)),
				Imm:      off,
				Raw:      raw,
				BitWidth: bw,
				relOff:   off,
			})
		case isaOpNormal:
			if len(ps) == 1 {
				if dop, ok := renderTablePart(tab, slots, ps[0], resolveSym); ok {
					decodedOps = append(decodedOps, dop)
				}
			} else {
				// Multi-part space-separated operand (e.g. RET: Ra RSImm, BRX: Ra SImm)
				var toks []string
				var primary DecodedOperand
				hasPrimary := false
				for _, p := range ps {
					dop, ok := renderTablePart(tab, slots, p, resolveSym)
					if !ok {
						continue
					}
					toks = append(toks, dop.Text)
					if !hasPrimary {
						primary = dop
						hasPrimary = true
					} else if p.valKind == isaVKRSImm {
						primary.relOff = dop.relOff
						primary.hasRelTarget = true
					}
				}
				if len(toks) == 2 && (toks[0] == "gdesc" || toks[0] == "idesc") {
					regBase, modRest, hasDot := strings.Cut(toks[1], ".")
					txt := fmt.Sprintf("%s[%s]", toks[0], regBase)
					if hasDot {
						txt += "." + modRest
					}
					var regs []Register
					if r, ok := parseRegister(regBase); ok && !r.Sink() {
						w := 1
						if toks[0] == "gdesc" {
							w = 2
							if strings.HasSuffix(mnem, "GMMA") && len(decodedOps) == 1 {
								w = 4
							}
						}
						regs = appendWidth(nil, r, w)
					}
					decodedOps = append(decodedOps, DecodedOperand{
						Name:     toks[0],
						Role:     OperandAddress,
						Text:     txt,
						addrRegs: regs,
					})
				} else if len(toks) > 0 {
					primary.Text = strings.Join(toks, " ")
					decodedOps = append(decodedOps, primary)
				}
			}
		}
	}

	refineOperandWidths(mnem, fullOpcode, decodedOps)

	var ctrl ControlCode
	hasCtrl := tgt.SM == 121
	if hasCtrl {
		raw122 := uint8(hi >> reuseShift & (1<<reuseWidth - 1))
		yield := hi>>yieldShift&1 != 0
		ctrl = ControlCode{
			Stall:         uint8(hi >> ctrlShift & (1<<stallWidth - 1)),
			Yield:         yield,
			WriteBarrier:  uint8(hi >> wrtBarShift & (1<<barWidth - 1)),
			ReadBarrier:   uint8(hi >> readBarShift & (1<<barWidth - 1)),
			WaitMask:      uint8(hi >> waitShift & (1<<waitWidth - 1)),
			IgnoredBit125: hi>>ignoredBit125Shift&1 != 0,
		}
		if yield && cls.flags&isaClsHasReuse != 0 {
			ctrl.Reuse = raw122
		} else {
			ctrl.Batch = raw122
		}
	}

	return DecodedInst{
		Arch:       tab.arch,
		Class:      tab.str(cls.name),
		Alternate:  cls.flags&isaClsAlternate != 0,
		Mnemonic:   mnem,
		Opcode:     fullOpcode,
		Predicate:  pred,
		Operands:   decodedOps,
		Fields:     decodedFields,
		Control:    ctrl,
		HasControl: hasCtrl,
		Fixed:      best.fixed,
		Unnamed:    best.unnamed,
		Candidates: len(cands),
	}, nil
}

const clsClsMaskImad = isaClsImadRRR | isaClsImadRRsI | isaClsImadRsIR

func renderTableAddrInner(
	tab *isaArchTable,
	slots []decodeSlotVal,
	ps []isaPart,
	resolveSym func(uint16, uint16) string,
	_ bool,
) (string, []Register) {
	var segs []string
	var regs []Register
	for _, p := range ps {
		var sv *decodeSlotVal
		if p.slot != 0 {
			sv = &slots[p.slot]
		}
		force := p.flags&isaPartForce != 0
		hasDef := p.flags&isaPartHasDefImm != 0
		switch p.valKind {
		case isaVKSImm, isaVKUImm:
			var val int64
			if sv != nil && sv.present {
				sc := int64(max(1, int(sv.scale)))
				if p.valKind == isaVKSImm {
					val = signExtendBits(sv.raw, int(sv.width)) * sc
				} else {
					val = int64(sv.raw) * sc
				}
			}
			if !force && hasDef && val == p.defImm {
				continue
			}
			if val < 0 {
				segs = append(segs, fmt.Sprintf("-%#x", uint64(-val)))
			} else {
				segs = append(segs, fmt.Sprintf("%#x", uint64(val)))
			}
		default:
			sym := resolveSym(p.slot, p.enumID)
			if sym == "" {
				continue
			}
			baseSym := sym
			omitStr := tab.str(p.omitSym)
			hasUnary := sv != nil && sv.flags&(isaFlagNot|isaFlagNegate|isaFlagAbs|isaFlagInvert) != 0
			baseReg, isReg := parseRegister(sym)
			w := max(1, int(p.baseWidth))
			subMods := tab.mods[p.subModOff : p.subModOff+uint32(p.subModLen)]
			hasSubMod := false
			for _, sm := range subMods {
				ms := strings.TrimPrefix(resolveSym(sm.slot, sm.enumID), "_")
				if ms != "" && (sm.force || ms != tab.str(sm.omitSym)) {
					sym += "." + ms
					hasSubMod = true
					if ms == "64" {
						w = max(w, 2)
					} else if ms == "128" {
						w = max(w, 4)
					}
				}
			}
			if !force && omitStr != "" && baseSym == omitStr && !hasUnary && !hasSubMod {
				continue
			}
			if isReg && !baseReg.Sink() {
				regs = appendWidth(regs, baseReg, w)
			}
			if sv != nil {
				if sv.flags&isaFlagAbs != 0 {
					sym = "|" + sym + "|"
				}
				if sv.flags&isaFlagNegate != 0 {
					sym = "-" + sym
				}
				if sv.flags&isaFlagInvert != 0 {
					sym = "~" + sym
				}
			}
			segs = append(segs, sym)
		}
	}
	if len(segs) == 0 {
		if len(ps) > 0 && ps[0].omitSym != 0 {
			return tab.str(ps[0].omitSym), regs
		}
		return "0x0", regs
	}
	return strings.Join(segs, "+"), regs
}

func renderTablePart(
	tab *isaArchTable,
	slots []decodeSlotVal,
	p isaPart,
	resolveSym func(uint16, uint16) string,
) (DecodedOperand, bool) {
	var sv *decodeSlotVal
	if p.slot != 0 {
		sv = &slots[p.slot]
	}
	force := p.flags&isaPartForce != 0
	hasDef := p.flags&isaPartHasDefImm != 0
	name := tab.slotName(p.slot)

	switch p.valKind {
	case isaVKRSImm:
		var off int64
		var raw uint64
		var bw int
		if sv != nil && sv.present {
			raw = sv.raw
			bw = int(sv.width)
			off = signExtendBits(sv.raw, int(sv.width)) * int64(max(1, int(sv.scale)))
		}
		return DecodedOperand{
			Name:     name,
			Role:     OperandTarget,
			Text:     fmt.Sprintf("%#x", uint64(16+off)),
			Imm:      off,
			Raw:      raw,
			BitWidth: bw,
			relOff:   off,
		}, true

	case isaVKUImm:
		var val uint64
		var raw uint64
		var bw int
		if sv != nil && sv.present {
			raw = sv.raw
			bw = int(sv.width)
			val = sv.raw * uint64(max(1, int(sv.scale)))
		}
		if !force && hasDef && int64(val) == p.defImm {
			return DecodedOperand{}, false
		}
		return DecodedOperand{
			Name:     name,
			Role:     OperandImmediate,
			Text:     fmt.Sprintf("%#x", val),
			Imm:      int64(val),
			Raw:      raw,
			BitWidth: bw,
		}, true

	case isaVKSImm:
		var val int64
		var raw uint64
		var bw int
		if sv != nil && sv.present {
			raw = sv.raw
			bw = int(sv.width)
			val = signExtendBits(sv.raw, int(sv.width)) * int64(max(1, int(sv.scale)))
		}
		if !force && hasDef && val == p.defImm {
			return DecodedOperand{}, false
		}
		txt := fmt.Sprintf("%#x", uint64(val))
		if val < 0 {
			txt = fmt.Sprintf("-%#x", uint64(-val))
		}
		return DecodedOperand{
			Name:     name,
			Role:     OperandImmediate,
			Text:     txt,
			Imm:      val,
			Raw:      raw,
			BitWidth: bw,
		}, true

	case isaVKBitset:
		var val uint64
		var bw int
		if sv != nil && sv.present {
			val = sv.raw
			bw = int(sv.width)
		}
		if !force && hasDef && int64(val) == p.defImm {
			return DecodedOperand{}, false
		}
		var bits []string
		for b := range 16 {
			if (val>>uint(b))&1 != 0 {
				bits = append(bits, strconv.Itoa(b))
			}
		}
		return DecodedOperand{
			Name:     name,
			Role:     OperandImmediate,
			Text:     "{" + strings.Join(bits, ",") + "}",
			Imm:      int64(val),
			Raw:      val,
			BitWidth: bw,
		}, true

	case isaVKF16, isaVKE8M7, isaVKE6M9, isaVKF32, isaVKF64:
		if sv == nil || !sv.present {
			return DecodedOperand{
				Name: name,
				Role: OperandImmediate,
				Text: "0",
			}, true
		}
		vk := p.valKind
		if sv.hasConv && int(sv.convIdx) < len(tab.convFloats) {
			cf := tab.convFloats[sv.convIdx]
			vk = cf.defaultVK
			for _, cc := range tab.convCases[cf.caseOff : cf.caseOff+uint16(cf.caseLen)] {
				if cc.slot != 0 && slots[cc.slot].present && uint16(slots[cc.slot].raw) == cc.rawVal {
					vk = cc.vk
					break
				}
			}
		}
		txt := formatDecodedFloat(vk, sv.raw, int(sv.width))
		abs := sv.flags&isaFlagAbs != 0
		neg := sv.flags&isaFlagNegate != 0
		if abs {
			txt = "|" + txt + "|"
		}
		if neg && !strings.HasPrefix(txt, "-") {
			txt = "-" + txt
		}
		return DecodedOperand{
			Name:     name,
			Role:     OperandImmediate,
			Text:     txt,
			Negated:  neg,
			Abs:      abs,
			Raw:      sv.raw,
			BitWidth: int(sv.width),
		}, true

	default:
		sym := resolveSym(p.slot, p.enumID)
		if sym == "" {
			return DecodedOperand{}, false
		}
		omitStr := tab.str(p.omitSym)
		var neg, inv, abs, not bool
		var raw uint64
		var bw int
		if sv != nil {
			neg = sv.flags&isaFlagNegate != 0
			inv = sv.flags&isaFlagInvert != 0
			abs = sv.flags&isaFlagAbs != 0
			not = sv.flags&isaFlagNot != 0
			raw = sv.raw
			bw = int(sv.width)
		}
		if !force && omitStr != "" && sym == omitStr && !(neg || inv || abs || not) {
			return DecodedOperand{}, false
		}
		reg, hasReg := parseRegister(sym)
		reuse := p.reuseSlot != 0 && resolveSym(p.reuseSlot, 0) == "reuse"

		var subSuffix string
		subMods := tab.mods[p.subModOff : p.subModOff+uint32(p.subModLen)]
		for _, sm := range subMods {
			ms := strings.TrimPrefix(resolveSym(sm.slot, sm.enumID), "_")
			if ms != "" && (sm.force || ms != tab.str(sm.omitSym)) {
				subSuffix += "." + ms
			}
		}
		txt := sym
		if abs {
			txt = "|" + txt + "|"
		}
		if neg {
			txt = "-" + txt
		}
		if inv {
			txt = "~" + txt
		}
		if not {
			txt = "!" + txt
		}
		if reuse {
			txt += ".reuse"
		}
		txt += subSuffix

		w := 0
		if hasReg {
			w = max(1, int(p.baseWidth))
			if reg.Class == Pred || reg.Class == UPred {
				w = 1
			}
		}
		return DecodedOperand{
			Name:     name,
			Role:     p.role,
			Text:     txt,
			Reg:      reg,
			HasReg:   hasReg,
			Width:    w,
			Negated:  neg,
			Inverted: inv,
			Abs:      abs,
			Reuse:    reuse,
			Raw:      raw,
			BitWidth: bw,
		}, true
	}
}

func refineOperandWidths(mnem, fullOpcode string, ops []DecodedOperand) {
	base := BaseOpcode(fullOpcode)
	mods := strings.Split(fullOpcode, ".")[1:]
	hasMod := func(want ...string) bool {
		for _, m := range mods {
			for _, w := range want {
				if m == w {
					return true
				}
			}
		}
		return false
	}

	memWidth := 1
	switch {
	case hasMod("128", "x4"):
		memWidth = 4
	case hasMod("64", "U64", "S64", "F64", "x2"):
		memWidth = 2
	}

	switch base {
	case "LDC", "LDCU", "ULDC", "LDG", "LDS", "LDL", "LD", "LDTM", "ATOM", "ATOMG", "ATOMS":
		if memWidth > 1 {
			for i := range ops {
				if ops[i].HasReg && (ops[i].Reg.Class == GPR || ops[i].Reg.Class == UGPR) {
					if ops[i].Role == OperandDef || (strings.HasPrefix(base, "ATOM") && ops[i].Role == OperandUse) {
						ops[i].Width = max(ops[i].Width, memWidth)
					}
				}
			}
		}
	case "STG", "STS", "STL", "ST", "STTM", "RED", "REDG":
		if memWidth > 1 {
			for i := range ops {
				if ops[i].Role == OperandUse && ops[i].HasReg && (ops[i].Reg.Class == GPR || ops[i].Reg.Class == UGPR) {
					ops[i].Width = max(ops[i].Width, memWidth)
				}
			}
		}
	case "IMAD", "UIMAD":
		if hasMod("WIDE") {
			for i := range ops {
				if ops[i].HasReg && (ops[i].Reg.Class == GPR || ops[i].Reg.Class == UGPR) {
					if ops[i].Role == OperandDef || ops[i].Name == "Rc" || ops[i].Name == "URc" {
						ops[i].Width = 2
					}
				}
			}
		} else if hasMod("HI") {
			for i := range ops {
				if ops[i].HasReg && (ops[i].Name == "Rc" || ops[i].Name == "URc") {
					ops[i].Width = 2
				}
			}
		}
	case "IADD", "UIADD", "IADD3", "UIADD3", "MOV", "UMOV", "SEL", "USEL", "ISETP", "UISETP", "IMNMX", "UIMNMX":
		if hasMod("64", "S64", "U64") {
			for i := range ops {
				if ops[i].HasReg && (ops[i].Reg.Class == GPR || ops[i].Reg.Class == UGPR) {
					ops[i].Width = 2
				}
			}
		}
	case "DADD", "DMUL", "DFMA", "DMNMX", "DSETP":
		for i := range ops {
			if ops[i].HasReg && (ops[i].Reg.Class == GPR || ops[i].Reg.Class == UGPR) {
				ops[i].Width = max(ops[i].Width, 2)
			}
		}
	case "LDSM", "STSM":
		if dw := dstWidth(fullOpcode, base); dw > 1 {
			for i := range ops {
				if ops[i].HasReg && ops[i].Reg.Class == GPR {
					ops[i].Width = max(ops[i].Width, dw)
				}
			}
		}
	case "HMMA":
		dw := dstWidth(fullOpcode, base)
		raW, rbW := 1, 1
		switch {
		case strings.HasPrefix(fullOpcode, "HMMA.16816"):
			raW, rbW = 4, 2
		case strings.HasPrefix(fullOpcode, "HMMA.1688"):
			raW, rbW = 2, 1
		}
		useIdx := 0
		for i := range ops {
			if !ops[i].HasReg || ops[i].Reg.Class != GPR {
				continue
			}
			if ops[i].Role == OperandDef && dw > 0 {
				ops[i].Width = max(ops[i].Width, dw)
			} else if ops[i].Role == OperandUse {
				switch useIdx {
				case 0:
					ops[i].Width = max(ops[i].Width, raW)
				case 1:
					ops[i].Width = max(ops[i].Width, rbW)
				case 2:
					if dw > 0 {
						ops[i].Width = max(ops[i].Width, dw)
					}
				}
				useIdx++
			}
		}
	case "HGMMA", "QGMMA", "IGMMA", "BGMMA":
		if dw := dstWidth(fullOpcode, base); dw > 0 {
			lastGPRUse := -1
			firstGPRUse := -1
			for i := range ops {
				if ops[i].HasReg && ops[i].Reg.Class == GPR {
					if ops[i].Role == OperandDef {
						ops[i].Width = max(ops[i].Width, dw)
					} else if ops[i].Role == OperandUse {
						if firstGPRUse < 0 {
							firstGPRUse = i
						}
						lastGPRUse = i
					}
				}
			}
			if firstGPRUse >= 0 && firstGPRUse != lastGPRUse {
				ops[firstGPRUse].Width = max(ops[firstGPRUse].Width, 4)
			}
			if lastGPRUse >= 0 {
				ops[lastGPRUse].Width = max(ops[lastGPRUse].Width, dw)
			}
		}
	case "CS2R", "CS2UR":
		if !hasMod("32") {
			for i := range ops {
				if ops[i].Role == OperandDef && ops[i].HasReg {
					ops[i].Width = 2
				}
			}
		}
	case "RET":
		for i := range ops {
			if ops[i].Role == OperandUse && ops[i].HasReg && ops[i].Reg.Class == GPR {
				ops[i].Width = 2
			}
		}
	case "F2F", "I2F", "F2I", "F2FP", "I2FP", "F2IP", "UI2F", "UF2F", "UF2I", "UI2FP", "UI2IP", "UF2FP", "UF2IP":
		dst, src := conversion(fullOpcode, strings.TrimPrefix(base, "U"))
		dstW, srcW := 1, 1
		if strings.HasSuffix(dst, "64") {
			dstW = 2
		}
		if strings.HasSuffix(src, "64") {
			srcW = 2
		}
		for i := range ops {
			if !ops[i].HasReg || (ops[i].Reg.Class != GPR && ops[i].Reg.Class != UGPR) {
				continue
			}
			if ops[i].Role == OperandDef {
				ops[i].Width = dstW
			} else if ops[i].Role == OperandUse {
				ops[i].Width = srcW
			}
		}
	}
	_ = mnem
}

func signExtendBits(raw uint64, width int) int64 {
	if width <= 0 || width >= 64 {
		return int64(raw)
	}
	if (raw>>uint(width-1))&1 != 0 {
		raw |= ^uint64(0) << uint(width)
	}
	return int64(raw)
}

func binary16ToFloat64(bits uint16) float64 {
	sign := uint64(bits>>15) & 1
	exp := int((bits >> 10) & 0x1f)
	mant := uint64(bits & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			if sign != 0 {
				return math.Copysign(0, -1)
			}
			return 0
		}
		v := math.Ldexp(float64(mant), -24)
		if sign != 0 {
			return -v
		}
		return v
	case 31:
		if mant == 0 {
			if sign != 0 {
				return math.Inf(-1)
			}
			return math.Inf(1)
		}
		return math.NaN()
	default:
		v := math.Ldexp(float64((1<<10)|mant), exp-15-10)
		if sign != 0 {
			return -v
		}
		return v
	}
}

func formatDecodedFloat(vk uint8, raw uint64, width int) string {
	var v float64
	var signBit bool
	switch vk {
	case isaVKF16:
		b := uint16(raw)
		signBit = b&0x8000 != 0
		if (b & 0x7c00) == 0x7c00 {
			if (b & 0x03ff) == 0 {
				if signBit {
					return "-INF "
				}
				return "+INF "
			}
			if signBit {
				return "-QNAN "
			}
			return "+QNAN "
		}
		v = binary16ToFloat64(b)
	case isaVKE8M7:
		b := uint32(raw&0xffff) << 16
		signBit = b&0x80000000 != 0
		f32 := math.Float32frombits(b)
		if math.IsInf(float64(f32), 1) {
			return "+INF "
		}
		if math.IsInf(float64(f32), -1) {
			return "-INF "
		}
		if math.IsNaN(float64(f32)) {
			if signBit {
				return "-QNAN "
			}
			return "+QNAN "
		}
		v = float64(f32)
	case isaVKE6M9:
		b := uint16(raw)
		signBit = b&0x8000 != 0
		exp := int((b >> 9) & 0x3f)
		mant := uint64(b & 0x1ff)
		switch exp {
		case 0:
			if mant == 0 {
				if signBit {
					v = math.Copysign(0, -1)
				}
			} else {
				v = math.Ldexp(float64(mant), -39)
				if signBit {
					v = -v
				}
			}
		case 63:
			if mant == 0 {
				if signBit {
					return "-INF "
				}
				return "+INF "
			}
			if signBit {
				return "-QNAN "
			}
			return "+QNAN "
		default:
			v = math.Ldexp(float64((1<<9)|mant), exp-31-9)
			if signBit {
				v = -v
			}
		}
	case isaVKF32:
		u32 := uint32(raw)
		signBit = u32&0x80000000 != 0
		f32 := math.Float32frombits(u32)
		if math.IsInf(float64(f32), 1) {
			return "+INF "
		}
		if math.IsInf(float64(f32), -1) {
			return "-INF "
		}
		if math.IsNaN(float64(f32)) {
			if signBit {
				return "-QNAN "
			}
			return "+QNAN "
		}
		v = float64(f32)
	case isaVKF64:
		var u64 uint64
		if width == 32 {
			u64 = raw << 32
		} else {
			u64 = raw
		}
		signBit = u64&0x8000000000000000 != 0
		f64 := math.Float64frombits(u64)
		if math.IsInf(f64, 1) {
			return "+INF "
		}
		if math.IsInf(f64, -1) {
			return "-INF "
		}
		if math.IsNaN(f64) {
			if signBit {
				return "-QNAN "
			}
			return "+QNAN "
		}
		v = f64
	}
	if v == 0 {
		if math.Signbit(v) {
			return "-0"
		}
		return "0"
	}
	if math.Abs(v) >= 1e16 {
		return strconv.FormatFloat(v, 'e', 20, 64)
	}
	return strconv.FormatFloat(v, 'g', 20, 64)
}
