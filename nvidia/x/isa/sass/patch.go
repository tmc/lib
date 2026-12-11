package sass

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/cubin"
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

func validateDisplacedEntry(offset uint64, rawBytes []byte, arch Arch) error {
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
	ctrl, err := DecodeControl(enc, arch)
	if err != nil {
		return fmt.Errorf("cudasass: decode entry control at %#x: %w", offset, err)
	}
	if ctrl.WaitMask != 0 {
		return fmt.Errorf("%w: entry wait mask %#x at %#x", ErrDisplacedWaitBarrier, ctrl.WaitMask, offset)
	}
	return nil
}

func validateDisplacedExit(offset uint64, rawBytes []byte, arch Arch) error {
	enc := Encoding{
		Lo: binary.LittleEndian.Uint64(rawBytes[0:8]),
		Hi: binary.LittleEndian.Uint64(rawBytes[8:16]),
	}
	op := enc.Lo & 0xfff
	if op != 0x94d {
		return fmt.Errorf("%w: exit opcode %#03x at %#x", ErrUnsupportedDisplacedOp, op, offset)
	}
	ctrl, err := DecodeControl(enc, arch)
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
//
// The cave is appended to .text.<kernelName> through [cubin.File.ReplaceText],
// which updates the section and symbol sizes and lays out the sections after
// it. The kernel's .nv.capmerc.text.<kernelName> section, which the new code
// would leave stale, is stripped.
func PatchCubinEntryExitWithConfig(image []byte, kernelName string, cfg PatchConfig) ([]byte, error) {
	if cfg.Mode != FlightModeOff && cfg.Mode != FlightModeEntryExit {
		return nil, fmt.Errorf("%w: %d", ErrUnsupportedFlightMode, cfg.Mode)
	}
	f, err := cubin.Parse(image)
	if err != nil {
		return nil, fmt.Errorf("cudasass: parse cubin: %w", err)
	}
	if f.Header.Machine != elf.EM_CUDA {
		return nil, fmt.Errorf("%w: %v", ErrUnsupportedMachine, f.Header.Machine)
	}
	sm := cubinHeaderSM(f)
	if sm == 0 {
		return nil, fmt.Errorf("cudasass: PatchCubinEntryExit cubin e_flags %#x records no SM: %w", f.Header.Flags, cuda.ErrUnsupported)
	}
	arch := archFromSMNumber(sm)
	if err := CheckPatchCubinArch(arch); err != nil {
		return nil, err
	}

	textName := TextSectionName(kernelName)
	textSec := f.Section(textName)
	if textSec == nil {
		return nil, fmt.Errorf("%w: %s", ErrTextSectionAbsent, textName)
	}
	if textSec.Flags&elf.SHF_EXECINSTR == 0 {
		return nil, fmt.Errorf("%w: %s", ErrSectionNotCode, textName)
	}
	if textSec.Type == elf.SHT_NOBITS || len(textSec.Data) == 0 {
		return nil, fmt.Errorf("%w: %s", ErrSectionNotInFile, textName)
	}
	if len(textSec.Data)%instructionSize != 0 {
		return nil, fmt.Errorf("%w: %s size %d is not a multiple of instruction size", ErrPatchUnaligned, textName, len(textSec.Data))
	}
	if f.SymbolIndex(kernelName) < 0 {
		return nil, fmt.Errorf("%w: %s", ErrKernelSymbolAbsent, kernelName)
	}
	const caveDescConstEnd = 0x360
	c0Name := ".nv.constant0." + kernelName
	if c0 := f.Section(c0Name); c0 == nil || len(c0.Data) < caveDescConstEnd {
		gotLen := 0
		if c0 != nil {
			gotLen = len(c0.Data)
		}
		return nil, fmt.Errorf("%w: %s size %#x < %#x", ErrMissingConstant0Offset, c0Name, gotLen, caveDescConstEnd)
	}
	if _, err := f.StripCapmercForDriver(elfinspect.ActiveDriverVersion(), kernelName); err != nil {
		return nil, fmt.Errorf("cudasass: %w", err)
	}
	tx, err := f.Text(kernelName)
	if err != nil {
		return nil, fmt.Errorf("cudasass: %w", err)
	}
	code := tx.Code

	// Locate and validate entry instruction at offset 0.
	entryDisplaced := bytes.Clone(code[:instructionSize])
	if err := validateDisplacedEntry(0, entryDisplaced, arch); err != nil {
		return nil, err
	}

	// Locate and validate all EXIT instructions.
	exits, err := locateExits(textName, code, tx.CodeAttrs[cubin.AttrExitOffsets], arch)
	if err != nil {
		return nil, fmt.Errorf("cudasass: locate exits for %s: %w", kernelName, err)
	}

	// Validate register budget against sm_121a arch limit.
	currRegs := regCount(f, kernelName)
	const scratchRegsNeeded = 1
	if currRegs+scratchRegsNeeded > maxArchGPR {
		return nil, fmt.Errorf("%w: kernel %s needs %d + %d > %d", ErrRegCountExceeded, kernelName, currRegs, scratchRegsNeeded, maxArchGPR)
	}
	newRegCount := max(currRegs+scratchRegsNeeded, caveMinRegs)

	// Build unconditional EXIT replay bytes because each EXIT site's BRA carries
	// that site's original guarding predicate.
	uncondExit := bytes.Clone(exits[0].displaced)
	exitLo := binary.LittleEndian.Uint64(uncondExit[0:8])
	exitLo = put(exitLo, fPred, fPredW, PTNum)
	exitLo = put(exitLo, fPredNeg, 1, 0)
	binary.LittleEndian.PutUint64(uncondExit[0:8], exitLo)

	// Assemble sm_121a flight recorder code cave.
	caveOffset := uint64(len(code))
	cave, err := AssembleFlightCave(caveOffset, entryDisplaced, uncondExit)
	if err != nil {
		return nil, err
	}

	// Patch entry instruction at 0x0000 with BRA caveOffset + EntryOffset.
	braEntry, err := EncodeBRA(0x0000, caveOffset+cave.EntryOffset, "", ControlCode{Stall: 10, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier})
	if err != nil {
		return nil, fmt.Errorf("cudasass: encode entry BRA: %w", err)
	}
	b := braEntry.Bytes()
	copy(code[0:instructionSize], b[:])

	// Patch all EXIT sites with BRA caveOffset + ExitOffset, preserving each
	// exit's guarding predicate. Every exit now leaves through the cave's
	// replayed EXIT.
	newExitOffsets := make([]byte, 0, 4*len(exits))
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
		b := braExit.Bytes()
		copy(code[ex.offset:ex.offset+instructionSize], b[:])
		newExitOffsets = binary.LittleEndian.AppendUint32(newExitOffsets, sharedExitReplay)
	}
	tx.Code = append(code, cave.Code...)
	if _, ok := tx.CodeAttrs[cubin.AttrExitOffsets]; ok {
		tx.CodeAttrs[cubin.AttrExitOffsets] = newExitOffsets
	}

	if err := ensureFlightConfig(f, cfg); err != nil {
		return nil, err
	}
	for _, r := range cave.Relocs {
		sym := f.SymbolIndex(r.Symbol)
		if sym < 0 {
			return nil, fmt.Errorf("cudasass: relocation symbol %q not found in .symtab", r.Symbol)
		}
		tx.Relocs = append(tx.Relocs, cubin.Reloc{Offset: r.Offset, Sym: uint32(sym), Type: r.Type, Addend: r.Addend})
	}
	if err := f.ReplaceText(kernelName, tx); err != nil {
		return nil, fmt.Errorf("cudasass: %w", err)
	}
	if currRegs < newRegCount && regCount(f, kernelName) > 0 {
		if err := f.SetModuleAttr(kernelName, cubin.AttrRegCount, newRegCount); err != nil {
			return nil, fmt.Errorf("cudasass: %w", err)
		}
	}
	return f.Bytes()
}

// regCount returns kernel's EIATTR_REGCOUNT, or 0.
func regCount(f *cubin.File, kernel string) uint32 {
	info, sym := f.Section(".nv.info"), f.SymbolIndex(kernel)
	if info == nil || sym < 0 {
		return 0
	}
	for _, r := range info.Attrs {
		if r.Attr == cubin.AttrRegCount && r.Format == elfinspect.FormatSVal && len(r.Value) == 8 && binary.LittleEndian.Uint32(r.Value) == uint32(sym) {
			return binary.LittleEndian.Uint32(r.Value[4:])
		}
	}
	return 0
}

type exitSite struct {
	offset    uint64
	displaced []byte
	predReg   uint64
	predNeg   uint64
}

// locateExits returns the EXIT instructions of code: those the kernel's
// EIATTR_EXIT_INSTR_OFFSETS payload lists, or, without one, those a scan
// for the EXIT opcode finds.
func locateExits(textName string, code, attr []byte, arch Arch) ([]exitSite, error) {
	seen := make(map[uint64]bool)
	var offsets []uint64
	for off := 0; off+4 <= len(attr); off += 4 {
		exitOff := uint64(binary.LittleEndian.Uint32(attr[off:]))
		if exitOff+instructionSize <= uint64(len(code)) && !seen[exitOff] {
			seen[exitOff] = true
			offsets = append(offsets, exitOff)
		}
	}
	if len(offsets) == 0 {
		for off := 0; off+instructionSize <= len(code); off += instructionSize {
			if binary.LittleEndian.Uint64(code[off:])&0xfff == 0x94d {
				offsets = append(offsets, uint64(off))
			}
		}
	}
	if len(offsets) == 0 {
		return nil, fmt.Errorf("%w in %s", ErrNoExitInstruction, textName)
	}
	sort.Slice(offsets, func(i, j int) bool { return offsets[i] < offsets[j] })

	sites := make([]exitSite, 0, len(offsets))
	for _, exitOff := range offsets {
		displaced := bytes.Clone(code[exitOff : exitOff+instructionSize])
		if err := validateDisplacedExit(exitOff, displaced, arch); err != nil {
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

// ensureFlightConfig sets __iket_flight_cfg to cfg, adding the symbol, and
// the .nv.global.init section and a read-write segment for it, when f
// lacks them.
func ensureFlightConfig(f *cubin.File, cfg PatchConfig) error {
	b := cfg.Bytes()
	if sym := f.SymbolIndex(FlightCfgSymbol); sym >= 0 {
		return writeFlightConfig(f, sym, cfg)
	}
	sec := f.SectionIndex(GlobalSection)
	var value uint64
	if sec >= 0 {
		s := f.Sections[sec]
		if s.Data == nil {
			return fmt.Errorf("cudasass: %s has no file bytes", GlobalSection)
		}
		value = uint64(len(s.Data))
		s.Data = append(s.Data, b...)
	} else {
		sec = f.AddSection(&cubin.Section{
			Name:  GlobalSection,
			Type:  elf.SHT_PROGBITS,
			Flags: elf.SHF_ALLOC | elf.SHF_WRITE,
			Align: 8,
			Data:  b,
		})
		// The CUDA loader allocates device memory for .nv.global.init
		// only when a PT_LOAD segment maps it.
		if len(f.Progs) > 0 {
			if _, err := f.AddSegment(elf.PT_LOAD, elf.PF_R|elf.PF_W, sec); err != nil {
				return fmt.Errorf("cudasass: %w", err)
			}
		}
	}
	_, err := f.AddSymbol(cubin.Symbol{
		Name:  FlightCfgSymbol,
		Info:  elf.ST_INFO(elf.STB_GLOBAL, elf.STT_OBJECT),
		Shndx: elf.SectionIndex(sec),
		Value: value,
		Size:  FlightCfgSize,
	})
	if err != nil {
		return fmt.Errorf("cudasass: %w", err)
	}
	return nil
}

// flightConfigData returns the bytes of __iket_flight_cfg in f.
func flightConfigData(f *cubin.File, sym int) ([]byte, error) {
	s := f.Symbols[sym]
	if int(s.Shndx) >= len(f.Sections) || s.Shndx == elf.SHN_UNDEF {
		return nil, fmt.Errorf("cudasass: invalid section index %d for %s", s.Shndx, FlightCfgSymbol)
	}
	sec := f.Sections[s.Shndx]
	if s.Value+FlightCfgSize > uint64(len(sec.Data)) {
		return nil, fmt.Errorf("cudasass: flight config data out of range in %s", sec.Name)
	}
	return sec.Data[s.Value : s.Value+FlightCfgSize], nil
}

func writeFlightConfig(f *cubin.File, sym int, cfg PatchConfig) error {
	data, err := flightConfigData(f, sym)
	if err != nil {
		return err
	}
	copy(data, cfg.Bytes())
	return nil
}

// ReadFlightConfig reads the current __iket_flight_cfg from a patched cubin.
func ReadFlightConfig(image []byte) (PatchConfig, error) {
	f, err := cubin.Parse(image)
	if err != nil {
		return PatchConfig{}, fmt.Errorf("cudasass: parse cubin: %w", err)
	}
	sym := f.SymbolIndex(FlightCfgSymbol)
	if sym < 0 {
		return PatchConfig{}, fmt.Errorf("cudasass: symbol %s not found", FlightCfgSymbol)
	}
	data, err := flightConfigData(f, sym)
	if err != nil {
		return PatchConfig{}, err
	}
	return ParsePatchConfig(data)
}

// WriteFlightConfig updates __iket_flight_cfg in place within a patched
// cubin. Only the 16 bytes of the configuration change.
func WriteFlightConfig(image []byte, cfg PatchConfig) ([]byte, error) {
	f, err := cubin.Parse(image)
	if err != nil {
		return nil, fmt.Errorf("cudasass: parse cubin: %w", err)
	}
	sym := f.SymbolIndex(FlightCfgSymbol)
	if sym < 0 {
		return nil, fmt.Errorf("cudasass: symbol %s not found", FlightCfgSymbol)
	}
	if err := writeFlightConfig(f, sym, cfg); err != nil {
		return nil, err
	}
	return f.Bytes()
}
