package sass

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"sort"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

const (
	// FlightCfgSymbol is the ABI-preserving .nv.global symbol for live tracing control.
	FlightCfgSymbol = "__iket_flight_cfg"

	// FlightCfgSize is the exact 16-byte size of the __iket_flight_cfg struct.
	FlightCfgSize = 16

	// GlobalSection is the ELF section name for initialized device globals.
	GlobalSection = ".nv.global.init"

	// FlightModeOff disables instrumentation (uniform fast path bypass).
	FlightModeOff uint32 = 0

	// FlightModeEntryExit traces entry and exit flight boundaries only.
	FlightModeEntryExit uint32 = 1

	// FlightModeFull traces full instructions/events.
	FlightModeFull uint32 = 2

	// attrExitInstrOffsets is EIATTR_EXIT_INSTR_OFFSETS (0x1c) in .nv.info.
	attrExitInstrOffsets = 0x1c

	// maxArchGPR is the highest allocatable GPR index on sm_121a (R255 is RZ).
	maxArchGPR = 255
)

var (
	// ErrRegCountExceeded reports that allocating cave scratch registers would
	// exceed the architecture's GPR limit.
	ErrRegCountExceeded = errors.New("cudasass: kernel register count exceeds architecture limit")

	// ErrUnsupportedDisplacedOp reports that a displaced entry or exit
	// instruction is not in the trampoline replay allowlist.
	ErrUnsupportedDisplacedOp = errors.New("cudasass: displaced instruction is not in the trampoline allowlist")

	// ErrDisplacedPCRelative reports that a displaced instruction is PC-relative
	// and cannot be relocated into the trampoline cave.
	ErrDisplacedPCRelative = errors.New("cudasass: displaced instruction is PC-relative")

	// ErrDisplacedWaitBarrier reports that a displaced instruction waits on a
	// scoreboard barrier set prior to the trampoline.
	ErrDisplacedWaitBarrier = errors.New("cudasass: displaced instruction waits on a pre-existing scoreboard barrier")

	// ErrNoExitInstruction reports that no EXIT instruction was found in the kernel.
	ErrNoExitInstruction = errors.New("cudasass: no EXIT instruction found")

	// ErrUnsupportedMachine reports that the ELF e_machine is not EM_CUDA.
	ErrUnsupportedMachine = errors.New("cudasass: unsupported ELF e_machine")

	// ErrKernelSymbolAbsent reports that the kernel symbol is missing from .symtab.
	ErrKernelSymbolAbsent = errors.New("cudasass: kernel symbol not found")

	// ErrMissingConstant0Offset reports that the kernel's .nv.constant0 section
	// is missing or too small for the cave's constant-bank descriptor offset.
	ErrMissingConstant0Offset = errors.New("cudasass: missing .nv.constant0 offset")

	// ErrUnsupportedFlightMode reports that the requested flight recorder mode
	// is not supported by the entry/exit trampoline patcher.
	ErrUnsupportedFlightMode = errors.New("cudasass: unsupported flight mode")
)

var allowedEntryOpcodes = map[uint64]string{
	0x918: "NOP",
	0xb82: "LDC",
	0x7ac: "LDCU",
	0x919: "S2R",
	0x9c3: "S2UR",
	0xc35: "IADD",
}

func validateDisplacedEntry(offset uint64, rawBytes []byte) error {
	enc := Encoding{
		Lo: binary.LittleEndian.Uint64(rawBytes[0:8]),
		Hi: binary.LittleEndian.Uint64(rawBytes[8:16]),
	}
	if _, ok := DecodeBranchTarget(Instruction{Address: offset, Encoding: enc}); ok {
		return fmt.Errorf("%w: entry offset %#x", ErrDisplacedPCRelative, offset)
	}
	op := enc.Lo & 0xfff
	if _, ok := allowedEntryOpcodes[op]; !ok {
		return fmt.Errorf("%w: entry opcode %#03x at %#x", ErrUnsupportedDisplacedOp, op, offset)
	}
	ctrl, err := DecodeControl(enc, SM121a)
	if err != nil {
		return fmt.Errorf("cudasass: decode entry control at %#x: %w", offset, err)
	}
	if ctrl.WaitMask != 0 {
		return fmt.Errorf("%w: entry wait mask %#x at %#x", ErrDisplacedWaitBarrier, ctrl.WaitMask, offset)
	}
	return nil
}

func validateDisplacedExit(offset uint64, rawBytes []byte) error {
	enc := Encoding{
		Lo: binary.LittleEndian.Uint64(rawBytes[0:8]),
		Hi: binary.LittleEndian.Uint64(rawBytes[8:16]),
	}
	op := enc.Lo & 0xfff
	if op != 0x94d {
		return fmt.Errorf("%w: exit opcode %#03x at %#x", ErrUnsupportedDisplacedOp, op, offset)
	}
	ctrl, err := DecodeControl(enc, SM121a)
	if err != nil {
		return fmt.Errorf("cudasass: decode exit control at %#x: %w", offset, err)
	}
	if ctrl.WaitMask != 0 {
		return fmt.Errorf("%w: exit wait mask %#x at %#x", ErrDisplacedWaitBarrier, ctrl.WaitMask, offset)
	}
	return nil
}

// PatchConfig specifies the initial or runtime values for __iket_flight_cfg.
type PatchConfig struct {
	RingPtr uint64 // device pointer to ring buffer
	Mode    uint32 // 0 = off, 1 = entry_exit only, 2 = full
	Mask    uint32 // filter mask
}

// Bytes serializes PatchConfig into a 16-byte little-endian byte slice.
func (c PatchConfig) Bytes() []byte {
	b := make([]byte, FlightCfgSize)
	binary.LittleEndian.PutUint64(b[0:8], c.RingPtr)
	binary.LittleEndian.PutUint32(b[8:12], c.Mode)
	binary.LittleEndian.PutUint32(b[12:16], c.Mask)
	return b
}

// ParsePatchConfig parses a 16-byte slice into a PatchConfig.
func ParsePatchConfig(b []byte) (PatchConfig, error) {
	if len(b) < FlightCfgSize {
		return PatchConfig{}, fmt.Errorf("cudasass: flight config buffer too short (%d < %d)", len(b), FlightCfgSize)
	}
	return PatchConfig{
		RingPtr: binary.LittleEndian.Uint64(b[0:8]),
		Mode:    binary.LittleEndian.Uint32(b[8:12]),
		Mask:    binary.LittleEndian.Uint32(b[12:16]),
	}, nil
}

// EncodeBRA encodes a 128-bit BRA instruction on sm_121a.
func EncodeBRA(pc, target uint64, pred string, c ControlCode) (Encoding, error) {
	delta := int64(target) - int64(pc)
	imm := (delta - 16) / 4

	predReg := uint64(PTNum)
	predNeg := uint64(0)
	if strings.TrimSpace(pred) != "" {
		p := strings.TrimSpace(pred)
		p = strings.TrimPrefix(p, "@")
		if strings.HasPrefix(p, "!") {
			predNeg = 1
			p = p[1:]
		}
		r, ok := parseRegister(p)
		if !ok || r.Class != Pred {
			return Encoding{}, fmt.Errorf("unsupported predicate %q", pred)
		}
		predReg = uint64(r.Num)
	}

	lo := uint64(0x947) // opcode
	lo |= (predReg & 0x7) << fPred
	lo |= (predNeg & 0x1) << fPredNeg
	lo |= uint64(imm&0xff) << 16

	imm8Plus := uint64(imm >> 8)
	lo |= (imm8Plus & 0x3fffffff) << 34

	hi := uint64((imm8Plus >> 30) & 0xffff)
	if delta > 0 {
		hi |= uint64(0x0380) << 16
	} else {
		hi |= uint64(0x0383) << 16
	}

	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// DecodeBranchTarget extracts the branch target address from a BRA instruction.
func DecodeBranchTarget(inst Instruction) (uint64, bool) {
	if !inst.Encoding.Present() {
		return 0, false
	}
	if inst.Encoding.Lo&0xfff != 0x947 {
		return 0, false
	}
	w128Lo := inst.Encoding.Lo
	w128Hi := inst.Encoding.Hi
	w128Rest := (w128Hi << 30) | (w128Lo >> 34)
	imm0_7 := int64((w128Lo >> 16) & 0xff)
	imm8_63 := int64(w128Rest & ((1 << 46) - 1))
	if imm8_63&(1<<45) != 0 {
		imm8_63 -= (1 << 46)
	}
	imm := imm0_7 | (imm8_63 << 8)
	delta := imm*4 + 16
	return uint64(int64(inst.Address) + delta), true
}

// PatchCubinEntryExit injects 128-bit entry and pre-EXIT BRA trampolines into the cubin,
// creates/updates .nv.global __iket_flight_cfg, and adjusts .nv.info metadata.
// Kernel launch parameters in .nv.constant0 remain untouched.
func PatchCubinEntryExit(cubin []byte, kernelName string) ([]byte, error) {
	return PatchCubinEntryExitWithConfig(cubin, kernelName, PatchConfig{})
}

// PatchCubinEntryExitWithConfig injects entry and pre-EXIT BRA trampolines into the cubin
// with the provided initial PatchConfig in __iket_flight_cfg.
func PatchCubinEntryExitWithConfig(cubin []byte, kernelName string, cfg PatchConfig) ([]byte, error) {
	if cfg.Mode != FlightModeOff && cfg.Mode != FlightModeEntryExit {
		return nil, fmt.Errorf("%w: %d", ErrUnsupportedFlightMode, cfg.Mode)
	}
	raw, err := parseRawELF(cubin)
	if err != nil {
		return nil, fmt.Errorf("cudasass: parse cubin: %w", err)
	}

	textName := TextSectionName(kernelName)
	textSec := raw.findSection(textName)
	if textSec == nil {
		return nil, fmt.Errorf("%w: %s", ErrTextSectionAbsent, textName)
	}
	if textSec.shFlags&uint64(elf.SHF_EXECINSTR) == 0 {
		return nil, fmt.Errorf("%w: %s", ErrSectionNotCode, textName)
	}
	if textSec.shType == uint32(elf.SHT_NOBITS) || len(textSec.data) == 0 {
		return nil, fmt.Errorf("%w: %s", ErrSectionNotInFile, textName)
	}
	if len(textSec.data)%instructionSize != 0 {
		return nil, fmt.Errorf("%w: %s size %d is not a multiple of instruction size", ErrPatchUnaligned, textName, len(textSec.data))
	}
	if raw.symtabIdx < 0 || raw.strtabIdx < 0 || raw.strtabIdx >= len(raw.sections) {
		return nil, fmt.Errorf("%w: missing symbol table", ErrKernelSymbolAbsent)
	}
	if raw.findSymbol(kernelName) == nil {
		return nil, fmt.Errorf("%w: %s", ErrKernelSymbolAbsent, kernelName)
	}
	const caveDescConstEnd = 0x360
	c0Name := ".nv.constant0." + kernelName
	c0Sec := raw.findSection(c0Name)
	if c0Sec == nil || c0Sec.shType == uint32(elf.SHT_NOBITS) || len(c0Sec.data) < caveDescConstEnd {
		gotLen := 0
		if c0Sec != nil {
			gotLen = len(c0Sec.data)
		}
		return nil, fmt.Errorf("%w: %s size %#x < %#x", ErrMissingConstant0Offset, c0Name, gotLen, caveDescConstEnd)
	}

	// Locate and validate entry instruction at offset 0.
	entryDisplaced := make([]byte, instructionSize)
	copy(entryDisplaced, textSec.data[0:instructionSize])
	if err := validateDisplacedEntry(0, entryDisplaced); err != nil {
		return nil, err
	}

	// Locate and validate all EXIT instructions.
	exits, err := raw.locateExits(kernelName, textSec)
	if err != nil {
		return nil, fmt.Errorf("cudasass: locate exits for %s: %w", kernelName, err)
	}

	// Validate register budget against sm_121a arch limit.
	currRegs, _ := raw.readRegCount(kernelName)
	const scratchRegsNeeded = 1
	if currRegs+scratchRegsNeeded > maxArchGPR {
		return nil, fmt.Errorf("%w: kernel %s needs %d + %d > %d", ErrRegCountExceeded, kernelName, currRegs, scratchRegsNeeded, maxArchGPR)
	}
	newRegCount := currRegs + scratchRegsNeeded
	if newRegCount < caveMinRegs {
		newRegCount = caveMinRegs
	}

	// Build unconditional EXIT replay bytes because each EXIT site's BRA carries
	// that site's original guarding predicate.
	uncondExit := append([]byte(nil), exits[0].displaced...)
	exitLo := binary.LittleEndian.Uint64(uncondExit[0:8])
	exitLo = put(exitLo, fPred, fPredW, PTNum)
	exitLo = put(exitLo, fPredNeg, 1, 0)
	binary.LittleEndian.PutUint64(uncondExit[0:8], exitLo)

	// Assemble sm_121a flight recorder code cave.
	origTextLen := uint64(len(textSec.data))
	caveOffset := origTextLen
	cave, err := AssembleFlightCave(caveOffset, entryDisplaced, uncondExit)
	if err != nil {
		return nil, err
	}

	// 3. Patch entry instruction at 0x0000 with BRA caveOffset + EntryOffset.
	braEntry, err := EncodeBRA(0x0000, caveOffset+cave.EntryOffset, "", ControlCode{Stall: 10, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier})
	if err != nil {
		return nil, fmt.Errorf("cudasass: encode entry BRA: %w", err)
	}
	braEntryBytes := braEntry.Bytes()
	copy(textSec.data[0:instructionSize], braEntryBytes[:])

	// 4. Patch all EXIT sites with BRA caveOffset + ExitOffset, preserving each
	// exit's guarding predicate.
	newExitOffsets := make([]uint32, len(exits))
	sharedExitReplay := uint32(caveOffset + cave.ExitReplayOffset)
	for i, ex := range exits {
		predStr := ""
		if ex.predReg != PTNum {
			if ex.predNeg == 1 {
				predStr = fmt.Sprintf("!P%d", ex.predReg)
			} else {
				predStr = fmt.Sprintf("P%d", ex.predReg)
			}
		}
		braExit, err := EncodeBRA(ex.offset, caveOffset+cave.ExitOffset, predStr, ControlCode{Stall: 10, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier})
		if err != nil {
			return nil, fmt.Errorf("cudasass: encode exit BRA[%d]: %w", i, err)
		}
		braExitBytes := braExit.Bytes()
		copy(textSec.data[ex.offset:ex.offset+instructionSize], braExitBytes[:])
		newExitOffsets[i] = sharedExitReplay
	}

	// 5. Append cave to text section.
	raw.insertBytesAt(textSec.shOffset+textSec.shSize, cave.Code, textSec.index)

	// 6. Update .nv.info.<kernelName> EIATTR_EXIT_INSTR_OFFSETS for all exits.
	raw.updateExitOffsets(kernelName, newExitOffsets)

	// 7. Update .nv.info AttrRegCount.
	raw.updateRegCount(kernelName, newRegCount)

	// 8. Update symbol table kernel function size.
	raw.updateKernelSymbolSize(kernelName, uint64(len(cave.Code)))

	// 8. Add or update .nv.global symbol __iket_flight_cfg
	raw.ensureFlightConfig(cfg)

	// 10. Emit .rela.text.<kernelName> relocations for __iket_flight_cfg
	if err := raw.ensureRelaTextSection(kernelName, cave.Relocs); err != nil {
		return nil, fmt.Errorf("cudasass: emit relocations for %s: %w", kernelName, err)
	}

	return raw.data, nil
}

// ReadFlightConfig reads the current __iket_flight_cfg from a patched cubin.
func ReadFlightConfig(cubin []byte) (PatchConfig, error) {
	raw, err := parseRawELF(cubin)
	if err != nil {
		return PatchConfig{}, fmt.Errorf("cudasass: parse cubin: %w", err)
	}
	sym := raw.findSymbol(FlightCfgSymbol)
	if sym == nil {
		return PatchConfig{}, fmt.Errorf("cudasass: symbol %s not found", FlightCfgSymbol)
	}
	if int(sym.stShndx) >= len(raw.sections) {
		return PatchConfig{}, fmt.Errorf("cudasass: invalid section index %d for %s", sym.stShndx, FlightCfgSymbol)
	}
	sec := raw.sections[sym.stShndx]
	if sym.stValue+FlightCfgSize > uint64(len(sec.data)) {
		return PatchConfig{}, fmt.Errorf("cudasass: flight config data out of range in %s", sec.name)
	}
	return ParsePatchConfig(sec.data[sym.stValue : sym.stValue+FlightCfgSize])
}

// WriteFlightConfig updates __iket_flight_cfg in place within a patched cubin.
func WriteFlightConfig(cubin []byte, cfg PatchConfig) ([]byte, error) {
	raw, err := parseRawELF(cubin)
	if err != nil {
		return nil, fmt.Errorf("cudasass: parse cubin: %w", err)
	}
	sym := raw.findSymbol(FlightCfgSymbol)
	if sym == nil {
		return nil, fmt.Errorf("cudasass: symbol %s not found", FlightCfgSymbol)
	}
	if int(sym.stShndx) >= len(raw.sections) {
		return nil, fmt.Errorf("cudasass: invalid section index %d for %s", sym.stShndx, FlightCfgSymbol)
	}
	sec := raw.sections[sym.stShndx]
	fileOff := sec.shOffset + sym.stValue
	if fileOff+FlightCfgSize > uint64(len(raw.data)) {
		return nil, fmt.Errorf("cudasass: flight config file offset out of range")
	}
	cfgBytes := cfg.Bytes()
	copy(raw.data[fileOff:fileOff+FlightCfgSize], cfgBytes)
	copy(sec.data[sym.stValue:sym.stValue+FlightCfgSize], cfgBytes)
	return raw.data, nil
}

// ---------------------------------------------------------------------------
// Low-level raw ELF manipulation engine
// ---------------------------------------------------------------------------

type rawSection struct {
	index       int
	name        string
	shName      uint32
	shType      uint32
	shFlags     uint64
	shAddr      uint64
	shOffset    uint64
	shSize      uint64
	shLink      uint32
	shInfo      uint32
	shAddralign uint64
	shEntsize   uint64
	data        []byte
}

type rawSymbol struct {
	name    string
	stName  uint32
	stInfo  byte
	stOther byte
	stShndx uint16
	stValue uint64
	stSize  uint64
}

type rawELF struct {
	data       []byte
	ePhoff     uint64
	ePhentsize uint16
	ePhnum     uint16
	eShoff     uint64
	eShentsize uint16
	eShnum     uint16
	eShstrndx  uint16
	sections   []*rawSection
	symtabIdx  int
	strtabIdx  int
}

func parseRawELF(cubin []byte) (*rawELF, error) {
	if len(cubin) < 64 || string(cubin[:4]) != elf.ELFMAG {
		return nil, errors.New("not a valid ELF image")
	}
	if cubin[elf.EI_CLASS] != byte(elf.ELFCLASS64) {
		return nil, errors.New("only 64-bit ELF images supported")
	}
	if cubin[elf.EI_DATA] != byte(elf.ELFDATA2LSB) {
		return nil, errors.New("only little-endian ELF images supported")
	}
	if m := elf.Machine(binary.LittleEndian.Uint16(cubin[18:20])); m != elf.EM_CUDA {
		return nil, fmt.Errorf("%w: got %v, want %v", ErrUnsupportedMachine, m, elf.EM_CUDA)
	}

	data := make([]byte, len(cubin))
	copy(data, cubin)

	ePhoff := binary.LittleEndian.Uint64(data[32:40])
	eShoff := binary.LittleEndian.Uint64(data[40:48])
	ePhentsize := binary.LittleEndian.Uint16(data[54:56])
	ePhnum := binary.LittleEndian.Uint16(data[56:58])
	eShentsize := binary.LittleEndian.Uint16(data[58:60])
	eShnum := binary.LittleEndian.Uint16(data[60:62])
	eShstrndx := binary.LittleEndian.Uint16(data[62:64])

	if eShentsize < 64 {
		return nil, fmt.Errorf("unexpected section header size %d", eShentsize)
	}
	if eShnum == 0 || eShstrndx >= eShnum {
		return nil, errors.New("invalid section header string table index")
	}
	shTableSize := uint64(eShnum) * uint64(eShentsize)
	if eShoff > uint64(len(data)) || shTableSize > uint64(len(data))-eShoff {
		return nil, errors.New("section header table truncated")
	}
	if ePhnum > 0 {
		if ePhentsize < 56 {
			return nil, fmt.Errorf("unexpected program header size %d", ePhentsize)
		}
		phTableSize := uint64(ePhnum) * uint64(ePhentsize)
		if ePhoff > uint64(len(data)) || phTableSize > uint64(len(data))-ePhoff {
			return nil, errors.New("program header table truncated")
		}
	}

	// Read shstrtab first
	shstrHdr := eShoff + uint64(eShstrndx)*uint64(eShentsize)
	shstrOff := binary.LittleEndian.Uint64(data[shstrHdr+24 : shstrHdr+32])
	shstrSz := binary.LittleEndian.Uint64(data[shstrHdr+32 : shstrHdr+40])
	if shstrOff > uint64(len(data)) || shstrSz > uint64(len(data))-shstrOff {
		return nil, errors.New("shstrtab section truncated")
	}
	shstrData := data[shstrOff : shstrOff+shstrSz]
	getShstr := func(off uint32) string {
		if int(off) >= len(shstrData) {
			return ""
		}
		end := bytes.IndexByte(shstrData[off:], 0)
		if end < 0 {
			return string(shstrData[off:])
		}
		return string(shstrData[off : int(off)+end])
	}

	var sections []*rawSection
	symtabIdx := -1
	for i := 0; i < int(eShnum); i++ {
		h := eShoff + uint64(i)*uint64(eShentsize)
		shName := binary.LittleEndian.Uint32(data[h : h+4])
		shType := binary.LittleEndian.Uint32(data[h+4 : h+8])
		shFlags := binary.LittleEndian.Uint64(data[h+8 : h+16])
		shAddr := binary.LittleEndian.Uint64(data[h+16 : h+24])
		shOffset := binary.LittleEndian.Uint64(data[h+24 : h+32])
		shSize := binary.LittleEndian.Uint64(data[h+32 : h+40])
		shLink := binary.LittleEndian.Uint32(data[h+40 : h+44])
		shInfo := binary.LittleEndian.Uint32(data[h+44 : h+48])
		shAddralign := binary.LittleEndian.Uint64(data[h+48 : h+56])
		shEntsize := binary.LittleEndian.Uint64(data[h+56 : h+64])

		var secData []byte
		if shType != uint32(elf.SHT_NOBITS) && shSize > 0 {
			if shOffset > uint64(len(data)) || shSize > uint64(len(data))-shOffset {
				return nil, fmt.Errorf("section %d data out of range", i)
			}
			secData = data[shOffset : shOffset+shSize]
		}
		s := &rawSection{
			index:       i,
			name:        getShstr(shName),
			shName:      shName,
			shType:      shType,
			shFlags:     shFlags,
			shAddr:      shAddr,
			shOffset:    shOffset,
			shSize:      shSize,
			shLink:      shLink,
			shInfo:      shInfo,
			shAddralign: shAddralign,
			shEntsize:   shEntsize,
			data:        secData,
		}
		sections = append(sections, s)
		if shType == uint32(elf.SHT_SYMTAB) {
			symtabIdx = i
		}
	}

	strtabIdx := -1
	if symtabIdx >= 0 {
		strtabIdx = int(sections[symtabIdx].shLink)
	}

	return &rawELF{
		data:       data,
		ePhoff:     ePhoff,
		ePhentsize: ePhentsize,
		ePhnum:     ePhnum,
		eShoff:     eShoff,
		eShentsize: eShentsize,
		eShnum:     eShnum,
		eShstrndx:  eShstrndx,
		sections:   sections,
		symtabIdx:  symtabIdx,
		strtabIdx:  strtabIdx,
	}, nil
}

func (e *rawELF) findSection(name string) *rawSection {
	for _, s := range e.sections {
		if s.name == name {
			return s
		}
	}
	return nil
}

func (e *rawELF) findSymbol(name string) *rawSymbol {
	if e.symtabIdx < 0 || e.strtabIdx < 0 {
		return nil
	}
	symSec := e.sections[e.symtabIdx]
	strSec := e.sections[e.strtabIdx]
	if symSec == nil || strSec == nil {
		return nil
	}
	numSyms := len(symSec.data) / 24
	for i := 0; i < numSyms; i++ {
		ent := symSec.data[i*24 : (i+1)*24]
		stName := binary.LittleEndian.Uint32(ent[0:4])
		stInfo := ent[4]
		stOther := ent[5]
		stShndx := binary.LittleEndian.Uint16(ent[6:8])
		stValue := binary.LittleEndian.Uint64(ent[8:16])
		stSize := binary.LittleEndian.Uint64(ent[16:24])

		if int(stName) >= len(strSec.data) {
			continue
		}
		end := bytes.IndexByte(strSec.data[stName:], 0)
		var symName string
		if end >= 0 {
			symName = string(strSec.data[stName : int(stName)+end])
		} else {
			symName = string(strSec.data[stName:])
		}
		if symName == name {
			return &rawSymbol{
				name:    symName,
				stName:  stName,
				stInfo:  stInfo,
				stOther: stOther,
				stShndx: stShndx,
				stValue: stValue,
				stSize:  stSize,
			}
		}
	}
	return nil
}

// insertBytesAt inserts extra bytes at offset in the raw ELF image, adjusting
// section offsets, section sizes, and section header table pointers.
func (e *rawELF) insertBytesAt(offset uint64, extra []byte, containingSecIdx int) {
	n := uint64(len(extra))
	if n == 0 {
		return
	}

	var origSecOff, origSecSize uint64
	if containingSecIdx >= 0 && containingSecIdx < len(e.sections) {
		origSecOff = e.sections[containingSecIdx].shOffset
		origSecSize = e.sections[containingSecIdx].shSize
	}

	newData := make([]byte, uint64(len(e.data))+n)
	copy(newData[:offset], e.data[:offset])
	copy(newData[offset:offset+n], extra)
	copy(newData[offset+n:], e.data[offset:])
	e.data = newData

	// Update program header table offset in ELF header if it shifted
	if e.ePhoff >= offset {
		e.ePhoff += n
		binary.LittleEndian.PutUint64(e.data[32:40], e.ePhoff)
	}

	// Update program headers
	if e.ePhoff > 0 && e.ePhnum > 0 && e.ePhentsize >= 56 {
		for i := 0; i < int(e.ePhnum); i++ {
			ph := e.ePhoff + uint64(i)*uint64(e.ePhentsize)
			if ph+56 > uint64(len(e.data)) {
				break
			}
			pOff := binary.LittleEndian.Uint64(e.data[ph+8 : ph+16])
			pFilesz := binary.LittleEndian.Uint64(e.data[ph+32 : ph+40])
			pMemsz := binary.LittleEndian.Uint64(e.data[ph+40 : ph+48])
			if containingSecIdx >= 0 && pFilesz > 0 && pOff <= origSecOff && origSecOff+origSecSize <= pOff+pFilesz {
				binary.LittleEndian.PutUint64(e.data[ph+32:ph+40], pFilesz+n)
				binary.LittleEndian.PutUint64(e.data[ph+40:ph+48], pMemsz+n)
			} else if pOff >= offset {
				binary.LittleEndian.PutUint64(e.data[ph+8:ph+16], pOff+n)
			}
		}
	}

	// Update section table offset in ELF header if it shifted
	if e.eShoff >= offset {
		e.eShoff += n
		binary.LittleEndian.PutUint64(e.data[40:48], e.eShoff)
	}

	// Update section headers
	for i, s := range e.sections {
		h := e.eShoff + uint64(i)*uint64(e.eShentsize)
		if containingSecIdx >= 0 && i == containingSecIdx {
			s.shSize += n
			binary.LittleEndian.PutUint64(e.data[h+32:h+40], s.shSize)
			s.data = e.data[s.shOffset : s.shOffset+s.shSize]
		} else if s.shType != uint32(elf.SHT_NOBITS) && s.shOffset >= offset {
			s.shOffset += n
			binary.LittleEndian.PutUint64(e.data[h+24:h+32], s.shOffset)
			if s.shSize > 0 {
				s.data = e.data[s.shOffset : s.shOffset+s.shSize]
			}
		}
	}
}

type exitSite struct {
	offset    uint64
	displaced []byte
	predReg   uint64
	predNeg   uint64
}

func (e *rawELF) locateExits(kernelName string, textSec *rawSection) ([]exitSite, error) {
	seen := make(map[uint64]bool)
	var offsets []uint64

	infoName := ".nv.info." + kernelName
	infoSec := e.findSection(infoName)
	if infoSec != nil && len(infoSec.data) > 0 {
		recs, err := elfinspect.NVInfoRecords(infoSec.data)
		if err == nil {
			for _, r := range recs {
				if r.Attr == attrExitInstrOffsets && r.Format == elfinspect.FormatSVal {
					for off := 0; off+4 <= len(r.Value); off += 4 {
						exitOff := uint64(binary.LittleEndian.Uint32(r.Value[off : off+4]))
						if exitOff+instructionSize <= uint64(len(textSec.data)) && !seen[exitOff] {
							seen[exitOff] = true
							offsets = append(offsets, exitOff)
						}
					}
				}
			}
		}
	}

	// Fall back to scanning the text section for EXIT opcode (0x94d)
	if len(offsets) == 0 {
		for off := 0; off+instructionSize <= len(textSec.data); off += instructionSize {
			lo := binary.LittleEndian.Uint64(textSec.data[off : off+8])
			if lo&0xfff == 0x94d {
				uoff := uint64(off)
				if !seen[uoff] {
					seen[uoff] = true
					offsets = append(offsets, uoff)
				}
			}
		}
	}

	if len(offsets) == 0 {
		return nil, fmt.Errorf("%w in %s", ErrNoExitInstruction, textSec.name)
	}
	sort.Slice(offsets, func(i, j int) bool { return offsets[i] < offsets[j] })

	sites := make([]exitSite, 0, len(offsets))
	for _, exitOff := range offsets {
		displaced := make([]byte, instructionSize)
		copy(displaced, textSec.data[exitOff:exitOff+instructionSize])
		if err := validateDisplacedExit(exitOff, displaced); err != nil {
			return nil, err
		}
		exitLo := binary.LittleEndian.Uint64(displaced[0:8])
		sites = append(sites, exitSite{
			offset:    exitOff,
			displaced: displaced,
			predReg:   (exitLo >> fPred) & 0x7,
			predNeg:   (exitLo >> fPredNeg) & 0x1,
		})
	}
	return sites, nil
}

func (e *rawELF) updateExitOffsets(kernelName string, newExitOffsets []uint32) {
	infoName := ".nv.info." + kernelName
	infoSec := e.findSection(infoName)
	if infoSec == nil || len(infoSec.data) == 0 || len(newExitOffsets) == 0 {
		return
	}
	idx := 0
	for i := 0; i+4 <= len(infoSec.data); {
		fmtVal := infoSec.data[i]
		attrVal := infoSec.data[i+1]
		if inHValOrBVal(fmtVal) {
			i += 4
			continue
		}
		if fmtVal == elfinspect.FormatSVal {
			if i+4 > len(infoSec.data) {
				break
			}
			sz := int(binary.LittleEndian.Uint16(infoSec.data[i+2 : i+4]))
			if i+4+sz > len(infoSec.data) {
				break
			}
			if attrVal == attrExitInstrOffsets {
				for off := 0; off+4 <= sz && idx < len(newExitOffsets); off += 4 {
					fileOff := infoSec.shOffset + uint64(i+4+off)
					binary.LittleEndian.PutUint32(e.data[fileOff:fileOff+4], newExitOffsets[idx])
					binary.LittleEndian.PutUint32(infoSec.data[i+4+off:i+8+off], newExitOffsets[idx])
					idx++
				}
			}
			i += 4 + sz
		} else {
			break
		}
	}
}

func inHValOrBVal(fmtVal byte) bool {
	return fmtVal == elfinspect.FormatNVal || fmtVal == elfinspect.FormatBVal || fmtVal == elfinspect.FormatHVal
}

func (e *rawELF) readRegCount(kernelName string) (uint32, bool) {
	infoSec := e.findSection(".nv.info")
	if infoSec == nil || len(infoSec.data) == 0 {
		return 0, false
	}
	sym := e.findSymbol(kernelName)
	if sym == nil {
		return 0, false
	}
	symIdx := uint32(0)
	symSec := e.sections[e.symtabIdx]
	numSyms := len(symSec.data) / 24
	for i := 0; i < numSyms; i++ {
		ent := symSec.data[i*24 : (i+1)*24]
		stName := binary.LittleEndian.Uint32(ent[0:4])
		if stName == sym.stName {
			symIdx = uint32(i)
			break
		}
	}
	if symIdx == 0 {
		return 0, false
	}
	for i := 0; i+4 <= len(infoSec.data); {
		fmtVal := infoSec.data[i]
		attrVal := infoSec.data[i+1]
		if inHValOrBVal(fmtVal) {
			i += 4
			continue
		}
		if fmtVal == elfinspect.FormatSVal {
			if i+4 > len(infoSec.data) {
				break
			}
			sz := int(binary.LittleEndian.Uint16(infoSec.data[i+2 : i+4]))
			if i+4+sz > len(infoSec.data) {
				break
			}
			if attrVal == elfinspect.AttrRegCount && sz == 8 {
				targetSym := binary.LittleEndian.Uint32(infoSec.data[i+4 : i+8])
				if targetSym == symIdx {
					return binary.LittleEndian.Uint32(infoSec.data[i+8 : i+12]), true
				}
			}
			i += 4 + sz
		} else {
			break
		}
	}
	return 0, false
}

func (e *rawELF) updateRegCount(kernelName string, minRegs uint32) {
	infoSec := e.findSection(".nv.info")
	if infoSec == nil || len(infoSec.data) == 0 {
		return
	}
	sym := e.findSymbol(kernelName)
	if sym == nil {
		return
	}

	// Determine 1-based symbol index
	symIdx := uint32(0)
	symSec := e.sections[e.symtabIdx]
	numSyms := len(symSec.data) / 24
	for i := 0; i < numSyms; i++ {
		ent := symSec.data[i*24 : (i+1)*24]
		stName := binary.LittleEndian.Uint32(ent[0:4])
		if stName == sym.stName {
			symIdx = uint32(i)
			break
		}
	}
	if symIdx == 0 {
		return
	}

	for i := 0; i+4 <= len(infoSec.data); {
		fmtVal := infoSec.data[i]
		attrVal := infoSec.data[i+1]
		if inHValOrBVal(fmtVal) {
			i += 4
			continue
		}
		if fmtVal == elfinspect.FormatSVal {
			if i+4 > len(infoSec.data) {
				break
			}
			sz := int(binary.LittleEndian.Uint16(infoSec.data[i+2 : i+4]))
			if i+4+sz > len(infoSec.data) {
				break
			}
			if attrVal == elfinspect.AttrRegCount && sz == 8 {
				targetSym := binary.LittleEndian.Uint32(infoSec.data[i+4 : i+8])
				if targetSym == symIdx {
					curr := binary.LittleEndian.Uint32(infoSec.data[i+8 : i+12])
					if curr < minRegs {
						fileOff := infoSec.shOffset + uint64(i+8)
						binary.LittleEndian.PutUint32(e.data[fileOff:fileOff+4], minRegs)
						binary.LittleEndian.PutUint32(infoSec.data[i+8:i+12], minRegs)
					}
				}
			}
			i += 4 + sz
		} else {
			break
		}
	}
}

func (e *rawELF) updateKernelSymbolSize(kernelName string, extraSize uint64) {
	if e.symtabIdx < 0 {
		return
	}
	symSec := e.sections[e.symtabIdx]
	strSec := e.sections[e.strtabIdx]
	numSyms := len(symSec.data) / 24
	for i := 0; i < numSyms; i++ {
		ent := symSec.data[i*24 : (i+1)*24]
		stName := binary.LittleEndian.Uint32(ent[0:4])
		if int(stName) >= len(strSec.data) {
			continue
		}
		end := bytes.IndexByte(strSec.data[stName:], 0)
		var symName string
		if end >= 0 {
			symName = string(strSec.data[stName : int(stName)+end])
		} else {
			symName = string(strSec.data[stName:])
		}
		if symName == kernelName {
			stSize := binary.LittleEndian.Uint64(ent[16:24])
			newSize := stSize + extraSize
			fileOff := symSec.shOffset + uint64(i*24+16)
			binary.LittleEndian.PutUint64(e.data[fileOff:fileOff+8], newSize)
			binary.LittleEndian.PutUint64(symSec.data[i*24+16:i*24+24], newSize)
			break
		}
	}
}

func (e *rawELF) ensureFlightConfig(cfg PatchConfig) {
	cfgBytes := cfg.Bytes()
	sym := e.findSymbol(FlightCfgSymbol)
	globalSec := e.findSection(GlobalSection)

	if sym != nil && globalSec != nil {
		fileOff := globalSec.shOffset + sym.stValue
		copy(e.data[fileOff:fileOff+FlightCfgSize], cfgBytes)
		copy(globalSec.data[sym.stValue:sym.stValue+FlightCfgSize], cfgBytes)
		return
	}

	// If .nv.global exists but symbol is missing:
	if globalSec != nil && sym == nil {
		symOffset := uint64(len(globalSec.data))
		e.insertBytesAt(globalSec.shOffset+globalSec.shSize, cfgBytes, globalSec.index)
		// Add symbol in strtab and symtab
		strSec := e.sections[e.strtabIdx]
		strOffset := uint32(len(strSec.data))
		e.insertBytesAt(strSec.shOffset+strSec.shSize, []byte(FlightCfgSymbol+"\x00"), e.strtabIdx)

		symEnt := make([]byte, 24)
		binary.LittleEndian.PutUint32(symEnt[0:4], strOffset)
		symEnt[4] = (byte(elf.STB_GLOBAL) << 4) | byte(elf.STT_OBJECT)
		binary.LittleEndian.PutUint16(symEnt[6:8], uint16(globalSec.index))
		binary.LittleEndian.PutUint64(symEnt[8:16], symOffset)
		binary.LittleEndian.PutUint64(symEnt[16:24], FlightCfgSize)

		symSec := e.sections[e.symtabIdx]
		e.insertBytesAt(symSec.shOffset+symSec.shSize, symEnt, e.symtabIdx)
		return
	}

	// Neither .nv.global.init nor symbol exist: create section and symbol
	shstrSec := e.sections[e.eShstrndx]
	shstrNameOff := uint32(len(shstrSec.data))
	nameBytes := []byte(GlobalSection + "\x00")
	for len(nameBytes)%8 != 0 {
		nameBytes = append(nameBytes, 0)
	}
	e.insertBytesAt(shstrSec.shOffset+shstrSec.shSize, nameBytes, int(e.eShstrndx))

	strSec := e.sections[e.strtabIdx]
	strNameOff := uint32(len(strSec.data))
	e.insertBytesAt(strSec.shOffset+strSec.shSize, []byte(FlightCfgSymbol+"\x00"), e.strtabIdx)

	newSecIdx := len(e.sections)

	// Add symbol entry to symtab
	symEnt := make([]byte, 24)
	binary.LittleEndian.PutUint32(symEnt[0:4], strNameOff)
	symEnt[4] = (byte(elf.STB_GLOBAL) << 4) | byte(elf.STT_OBJECT)
	binary.LittleEndian.PutUint16(symEnt[6:8], uint16(newSecIdx))
	binary.LittleEndian.PutUint64(symEnt[8:16], 0)
	binary.LittleEndian.PutUint64(symEnt[16:24], FlightCfgSize)

	symSec := e.sections[e.symtabIdx]
	e.insertBytesAt(symSec.shOffset+symSec.shSize, symEnt, e.symtabIdx)

	// Align to 8 bytes for global data before section headers
	pad := (8 - (e.eShoff % 8)) % 8
	if pad > 0 {
		e.insertBytesAt(e.eShoff, make([]byte, pad), -1)
	}

	globalDataOff := e.eShoff
	e.insertBytesAt(e.eShoff, cfgBytes, -1)

	// Create section header for .nv.global
	shdr := make([]byte, 64)
	binary.LittleEndian.PutUint32(shdr[0:4], shstrNameOff)
	binary.LittleEndian.PutUint32(shdr[4:8], uint32(elf.SHT_PROGBITS))
	binary.LittleEndian.PutUint64(shdr[8:16], uint64(elf.SHF_ALLOC|elf.SHF_WRITE))
	binary.LittleEndian.PutUint64(shdr[16:24], 0)
	binary.LittleEndian.PutUint64(shdr[24:32], globalDataOff)
	binary.LittleEndian.PutUint64(shdr[32:40], FlightCfgSize)
	binary.LittleEndian.PutUint32(shdr[40:44], 0)
	binary.LittleEndian.PutUint32(shdr[44:48], 0)
	binary.LittleEndian.PutUint64(shdr[48:56], 8)
	binary.LittleEndian.PutUint64(shdr[56:64], 0)

	shdrInsertPos := e.eShoff + uint64(len(e.sections))*uint64(e.eShentsize)
	e.insertBytesAt(shdrInsertPos, shdr, -1)

	// Update e_shnum in ELF header
	e.eShnum++
	binary.LittleEndian.PutUint16(e.data[60:62], e.eShnum)

	newSec := &rawSection{
		index:       newSecIdx,
		name:        GlobalSection,
		shName:      shstrNameOff,
		shType:      uint32(elf.SHT_PROGBITS),
		shFlags:     uint64(elf.SHF_ALLOC | elf.SHF_WRITE),
		shAddr:      0,
		shOffset:    globalDataOff,
		shSize:      FlightCfgSize,
		shAddralign: 8,
		data:        e.data[globalDataOff : globalDataOff+FlightCfgSize],
	}
	e.sections = append(e.sections, newSec)

	// Map .nv.global in a PT_LOAD (RW) program header so the CUDA loader allocates device memory for it.
	if e.ePhoff != 0 && e.ePhentsize == 56 && e.ePhnum > 0 {
		phOff := e.ePhoff
		phSz := uint64(e.ePhentsize)
		for i := uint16(0); i < e.ePhnum; i++ {
			off := phOff + uint64(i)*phSz
			if off+phSz > uint64(len(e.data)) {
				break
			}
			pType := elf.ProgType(binary.LittleEndian.Uint32(e.data[off : off+4]))
			pOffset := binary.LittleEndian.Uint64(e.data[off+8 : off+16])
			if pType == elf.PT_PHDR || (pType == elf.PT_LOAD && pOffset == phOff) {
				filesz := binary.LittleEndian.Uint64(e.data[off+32 : off+40])
				memsz := binary.LittleEndian.Uint64(e.data[off+40 : off+48])
				binary.LittleEndian.PutUint64(e.data[off+32:off+40], filesz+phSz)
				binary.LittleEndian.PutUint64(e.data[off+40:off+48], memsz+phSz)
			}
		}
		phdr := make([]byte, phSz)
		binary.LittleEndian.PutUint32(phdr[0:4], uint32(elf.PT_LOAD))
		binary.LittleEndian.PutUint32(phdr[4:8], uint32(elf.PF_R|elf.PF_W))
		binary.LittleEndian.PutUint64(phdr[8:16], globalDataOff)
		binary.LittleEndian.PutUint64(phdr[32:40], FlightCfgSize)
		binary.LittleEndian.PutUint64(phdr[40:48], FlightCfgSize)
		binary.LittleEndian.PutUint64(phdr[48:56], 8)
		e.insertBytesAt(phOff+uint64(e.ePhnum)*phSz, phdr, -1)
		e.ePhnum++
		binary.LittleEndian.PutUint16(e.data[56:58], e.ePhnum)
	}
}
