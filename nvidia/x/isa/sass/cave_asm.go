package sass

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
)

// CUDA ELF64 relocation types for sm_121a UMOV 32-bit immediate instructions.
const (
	// RCudaAbs32Lo32 patches the low 32 bits of a 64-bit symbol address into
	// a UMOV URd, 32@lo(sym) instruction (0x38 = 56).
	RCudaAbs32Lo32 uint32 = 56

	// RCudaAbs32Hi32 patches the high 32 bits of a 64-bit symbol address into
	// a UMOV URd, 32@hi(sym) instruction (0x39 = 57).
	RCudaAbs32Hi32 uint32 = 57
)

// IStepCmp selects the integer comparison in EncodeISETP.
type IStepCmp uint8

const (
	CmpLT IStepCmp = 1
	CmpEQ IStepCmp = 2
	CmpLE IStepCmp = 3
	CmpGT IStepCmp = 4
	CmpNE IStepCmp = 5
	CmpGE IStepCmp = 6
)

// FlightEventSlotBytes is the stride of each flight recorder event slot in bytes
// (matching iket.FlightRecordSize).
const FlightEventSlotBytes = 32

// Cave register allocation (R8..R15, so kernels need at least 16 registers).
const (
	caveRegCfgLo  uint8 = 8 // R8:R9 holds __iket_flight_cfg address, later reused for slotAddr
	caveRegCfgHi  uint8 = 9
	caveRegRingLo uint8 = 10 // R10:R11 holds RingPtr
	caveRegRingHi uint8 = 11
	caveRegMode   uint8 = 12 // R12 holds Mode, later reused for ATOMG slot index
	caveRegClock  uint8 = 13 // R13 holds SR_CLOCKLO
	caveRegCTAID  uint8 = 14 // R14 holds SR_CTAID.X
	caveRegOne    uint8 = 15 // R15 holds constant 1 for ATOMG.E.ADD and Flags
	caveRegSlotLo uint8 = 8  // alias for R8:R9 after RingPtr is loaded into R10:R11
	caveRegSlotHi uint8 = 9
	caveRegOutLo  uint8 = 16 // R16:R17 holds target FlightRecord slot address for STG.E
	caveRegOutHi  uint8 = 17
	caveDescUR    uint8 = 4 // UR4 holds global memory descriptor from c[0x0][0x358]
	caveCfgURLo   uint8 = 6 // UR6:UR7 holds __iket_flight_cfg / scratch uniform values
	caveCfgURHi   uint8 = 7
	caveMinRegs         = 20
)

// Scoreboard barrier indices used inside the flight recorder cave.
const (
	sbMode  uint8 = 0 // LDG.E Mode -> ISETP
	sbRing  uint8 = 1 // LDG.E.64 RingPtr -> ATOMG, IMAD.WIDE
	sbIndex uint8 = 2 // ATOMG.E.ADD slotIdx -> IMAD.WIDE
	sbClock uint8 = 3 // S2R SR_CLOCK -> STG.E
	sbCTAID uint8 = 4 // S2R SR_CTAID.X -> STG.E
	sbStore uint8 = 5 // STG.E read barrier -> pre-replay drain NOP
)

// CaveReloc describes a single Elf64_Rela relocation to emit in .rela.text.<kernel>.
type CaveReloc struct {
	Offset uint64 // byte offset within .text.<kernel>
	Symbol string // target symbol name (e.g. FlightCfgSymbol)
	Type   uint32 // relocation type (e.g. RCudaAbs32Lo32, RCudaAbs32Hi32)
	Addend int64
}

// FlightCave is the assembled sm_121a entry/exit trampoline code cave.
type FlightCave struct {
	Code             []byte
	EntryOffset      uint64      // offset within cave of entry sequence
	ExitOffset       uint64      // offset within cave of exit sequence
	ExitReplayOffset uint64      // offset within cave of replayed EXIT instruction
	Relocs           []CaveReloc // relocations relative to cave start (caller adds caveOffset)
}

func predLoBase(opcode uint64, pred string) (uint64, error) {
	inst := Instruction{Predicate: pred}
	pReg, pNeg, err := predicateBits(inst)
	if err != nil {
		return 0, err
	}
	lo := put(0, fOpcode, fOpcodeW, opcode)
	lo = put(lo, fPred, fPredW, pReg)
	lo = put(lo, fPredNeg, 1, pNeg)
	return lo, nil
}

// EncodeNOP encodes a 128-bit sm_121a NOP instruction.
func EncodeNOP(pred string, c ControlCode) (Encoding, error) {
	lo, err := predLoBase(0x918, pred)
	if err != nil {
		return Encoding{}, err
	}
	return EncodeControl(Encoding{Lo: lo}, c, SM121a)
}

// EncodeMOVImm32 encodes a 128-bit sm_121a MOV Rd, imm32 instruction.
func EncodeMOVImm32(rd uint8, imm uint32, pred string, c ControlCode) (Encoding, error) {
	lo, err := predLoBase(0x802, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	lo |= uint64(imm) << 32
	hi := uint64(0x00000f00)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeUMOVImm32 encodes a 128-bit sm_121a UMOV URd, imm32 instruction.
func EncodeUMOVImm32(urd uint8, imm uint32, pred string, c ControlCode) (Encoding, error) {
	lo, err := predLoBase(0x882, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(urd))
	lo |= uint64(imm) << 32
	return EncodeControl(Encoding{Lo: lo, Hi: 0}, c, SM121a)
}

// EncodeMOVUR encodes a 128-bit sm_121a MOV Rd, URs instruction.
func EncodeMOVUR(rd, urs uint8, pred string, c ControlCode) (Encoding, error) {
	lo, err := predLoBase(0xc02, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	lo |= uint64(urs) << 32
	hi := uint64(0x08000f00)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeLDCU64 encodes a 128-bit sm_121a LDCU.64 URd, c[0x0][cbankOffset] instruction.
func EncodeLDCU64(urd uint8, cbankOffset uint32, pred string, c ControlCode) (Encoding, error) {
	if cbankOffset%8 != 0 {
		return Encoding{}, fmt.Errorf("cudasass: LDCU.64 constant offset %#x must be 8-byte aligned", cbankOffset)
	}
	lo, err := predLoBase(0x7ac, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(urd))
	lo = put(lo, fSrcA, fRegW, uint64(RZNum))
	lo |= uint64(cbankOffset<<5) << 32
	hi := uint64(0x08000a00)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeS2UR encodes a 128-bit sm_121a S2UR URd, SR instruction using specialRegisters.
func EncodeS2UR(urd uint8, srName string, pred string, c ControlCode) (Encoding, error) {
	sel, ok := specialRegisters[srName]
	if !ok {
		return Encoding{}, fmt.Errorf("cudasass: unknown special register %q", srName)
	}
	lo, err := predLoBase(0x9c3, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(urd))
	hi := put(0, fSpecial, fSpecialW, sel)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeCS2RClockLo encodes a 128-bit sm_121a CS2R.32 Rd, SR_CLOCKLO instruction.
func EncodeCS2RClockLo(rd uint8, pred string, c ControlCode) (Encoding, error) {
	lo, err := predLoBase(0x805, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	hi := uint64(0x5000)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeS2R encodes a 128-bit sm_121a S2R Rd, SR instruction using specialRegisters.
func EncodeS2R(rd uint8, srName string, pred string, c ControlCode) (Encoding, error) {
	sel, ok := specialRegisters[srName]
	if !ok {
		return Encoding{}, fmt.Errorf("cudasass: unknown special register %q", srName)
	}
	lo, err := predLoBase(0x919, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	hi := put(0, fSpecial, fSpecialW, sel)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeLDG encodes a 128-bit sm_121a LDG.E / LDG.E.64 instruction.
// Pass descUR = URZNum when no uniform descriptor is used.
func EncodeLDG(rd, ra uint8, offset int32, widthBits int, descUR uint8, pred string, c ControlCode) (Encoding, error) {
	if offset < -(1<<23) || offset >= (1<<23) {
		return Encoding{}, fmt.Errorf("cudasass: LDG offset %d out of signed 24-bit range", offset)
	}
	var widthTag uint64
	switch widthBits {
	case 32:
		widthTag = 0x19
	case 64:
		widthTag = 0x1b
	default:
		return Encoding{}, fmt.Errorf("cudasass: unsupported LDG width %d", widthBits)
	}
	lo, err := predLoBase(0x981, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	lo = put(lo, fSrcA, fRegW, uint64(ra))
	lo = put(lo, fSrcB, fRegW, uint64(descUR))
	lo |= (uint64(offset) & 0xffffff) << 40
	hi := uint64(0x000c1e0000) | (widthTag << 8)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeSTG encodes a 128-bit sm_121a STG.E / STG.E.64 instruction.
// Pass descUR = URZNum when no uniform descriptor is used.
func EncodeSTG(ra, rb uint8, offset int32, widthBits int, descUR uint8, pred string, c ControlCode) (Encoding, error) {
	if offset < -(1<<23) || offset >= (1<<23) {
		return Encoding{}, fmt.Errorf("cudasass: STG offset %d out of signed 24-bit range", offset)
	}
	var widthTag uint64
	switch widthBits {
	case 32:
		widthTag = 0x19
	case 64:
		widthTag = 0x1b
	default:
		return Encoding{}, fmt.Errorf("cudasass: unsupported STG width %d", widthBits)
	}
	lo, err := predLoBase(0x986, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fSrcA, fRegW, uint64(ra))
	lo = put(lo, fSrcB, fRegW, uint64(rb))
	lo |= (uint64(offset) & 0xffffff) << 40
	hi := uint64(0x000c100000) | (widthTag << 8) | uint64(descUR)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeISETP encodes a 128-bit sm_121a ISETP.<cmp>.<type>.AND Pd, PT, Ra, Rb, Pc instruction.
func EncodeISETP(cmp IStepCmp, pd, ra, rb, pc uint8, signed bool, pred string, c ControlCode) (Encoding, error) {
	if cmp < CmpLT || cmp > CmpGE {
		return Encoding{}, fmt.Errorf("cudasass: invalid ISETP comparison %d", cmp)
	}
	lo, err := predLoBase(0x20c, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fSrcA, fRegW, uint64(ra))
	lo = put(lo, fSrcB, fRegW, uint64(rb))
	hi := uint64(0x03f00000) | (uint64(pd&0x7) << 17) | (uint64(cmp&0x7) << 12) | (uint64(pc&0x7) << 4)
	if signed {
		hi |= 0x0200
	}
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeATOMGAdd encodes a 128-bit sm_121a ATOMG.E.ADD.STRONG.GPU PT, Rd, desc[URz][Ra.64], Rb instruction.
func EncodeATOMGAdd(rd, ra, rb uint8, offset int32, widthBits int, descUR uint8, pred string, c ControlCode) (Encoding, error) {
	if offset != 0 {
		return Encoding{}, fmt.Errorf("cudasass: ATOMG offset %d unsupported on sm_121a 0x9a8 form (want 0)", offset)
	}
	if widthBits != 32 {
		return Encoding{}, fmt.Errorf("cudasass: unsupported ATOMG width %d (want 32)", widthBits)
	}
	lo, err := predLoBase(0x9a8, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	lo = put(lo, fSrcA, fRegW, uint64(ra))
	lo = put(lo, fSrcB, fRegW, uint64(rb))
	lo |= 1 << 63
	hi := uint64(0x081ef100) | uint64(descUR)
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// EncodeIMADWideImm encodes a 128-bit sm_121a IMAD.WIDE Rd, Ra, imm32, Rc instruction.
func EncodeIMADWideImm(rd, ra uint8, imm uint32, rc uint8, signed bool, pred string, c ControlCode) (Encoding, error) {
	lo, err := predLoBase(0x825, pred)
	if err != nil {
		return Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	lo = put(lo, fSrcA, fRegW, uint64(ra))
	lo |= uint64(imm) << 32
	hi := uint64(0x078e0000) | uint64(rc)
	if signed {
		hi |= 0x0200
	}
	return EncodeControl(Encoding{Lo: lo, Hi: hi}, c, SM121a)
}

// AssembleFlightCave builds the sm_121a entry and exit trampoline code cave for
// caveOffset in .text.<kernel>. Both entry and exit sequences:
//  1. Materialize __iket_flight_cfg into R8:R9 via UMOV + ELF relocations,
//  2. Load Mode at [R8.64+8], test Mode == 0, and uniform @P0 BRA bypass,
//  3. Read SR_CLOCK and SR_CTAID.X, ATOMG.E.ADD the ring cursor, load Capacity
//     at [RingPtr+16] and skip the stores when idx >= Capacity (writeIdx keeps
//     counting), compute slotAddr = RingPtr + idx * 32 via IMAD.WIDE.U32, and
//     STG.E the event,
//  4. Drain store read barriers and replay the displaced entry/exit instruction.
func AssembleFlightCave(caveOffset uint64, entryDisplaced, exitDisplaced []byte) (FlightCave, error) {
	if caveOffset%instructionSize != 0 {
		return FlightCave{}, fmt.Errorf("%w: cave offset %#x is not %d-byte aligned", ErrPatchUnaligned, caveOffset, instructionSize)
	}
	if len(entryDisplaced) != instructionSize || len(exitDisplaced) != instructionSize {
		return FlightCave{}, fmt.Errorf("cudasass: displaced instructions must be %d bytes", instructionSize)
	}

	var buf []byte
	var relocs []CaveReloc

	emit := func(enc Encoding) {
		b := enc.Bytes()
		buf = append(buf, b[:]...)
	}

	emitProbe := func(isExit bool, displaced []byte) (replayOff uint64, err error) {
		seqStart := uint64(len(buf))
		// Bypass lands on the drain NOP right before the displaced instruction.
		const probeInstrs = 59
		bypassTarget := caveOffset + seqStart + probeInstrs*instructionSize

		noBar := func(stall uint8, wait uint8) ControlCode {
			return ControlCode{
				Stall:        stall,
				Yield:        true,
				WriteBarrier: NoBarrier,
				ReadBarrier:  NoBarrier,
				WaitMask:     wait,
			}
		}

		// +0x00: LDCU.64 UR4, c[0x0][0x358] (load global memory descriptor into UR4, set sbStore)
		ldcuDesc, err := EncodeLDCU64(caveDescUR, 0x358, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sbStore,
			ReadBarrier:  NoBarrier,
		})
		if err != nil {
			return 0, err
		}
		emit(ldcuDesc)

		// +0x10: UMOV UR6, 32@lo(__iket_flight_cfg) (reloc 0x38)
		umovLo, err := EncodeUMOVImm32(caveCfgURLo, 0, "", noBar(1, 0))
		if err != nil {
			return 0, err
		}
		relocs = append(relocs, CaveReloc{
			Offset: caveOffset + uint64(len(buf)),
			Symbol: FlightCfgSymbol,
			Type:   RCudaAbs32Lo32,
		})
		emit(umovLo)

		// +0x20: UMOV UR7, 32@hi(__iket_flight_cfg) (reloc 0x39)
		umovHi, err := EncodeUMOVImm32(caveCfgURHi, 0, "", noBar(1, 0))
		if err != nil {
			return 0, err
		}
		relocs = append(relocs, CaveReloc{
			Offset: caveOffset + uint64(len(buf)),
			Symbol: FlightCfgSymbol,
			Type:   RCudaAbs32Hi32,
		})
		emit(umovHi)

		// +0x30: MOV R12, UR6
		movLo, err := EncodeMOVUR(caveRegCfgLo, caveCfgURLo, "", noBar(6, 0))
		if err != nil {
			return 0, err
		}
		emit(movLo)

		// +0x40: MOV R13, UR7
		movHi, err := EncodeMOVUR(caveRegCfgHi, caveCfgURHi, "", noBar(6, 0))
		if err != nil {
			return 0, err
		}
		emit(movHi)

		// +0x30: LDG.E R14, desc[UR4][R12.64+0x8] (wait sbStore from LDCU, load Mode, set sbMode)
		ldgMode, err := EncodeLDG(caveRegMode, caveRegCfgLo, 8, 32, caveDescUR, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sbMode,
			ReadBarrier:  NoBarrier,
			WaitMask:     1 << sbStore,
		})
		if err != nil {
			return 0, err
		}
		emit(ldgMode)
		for range 16 {
			n, _ := EncodeNOP("", ControlCode{Stall: 15, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier})
			emit(n)
		}

		// +0x40: ISETP.EQ.U32.AND P0, PT, R14, RZ, PT (wait sbMode; stall 13 so P0 settles before @P0 BRA)
		isetp, err := EncodeISETP(CmpEQ, 0, caveRegMode, RZNum, PTNum, false, "", ControlCode{
			Stall:        13,
			Yield:        false,
			WriteBarrier: NoBarrier,
			ReadBarrier:  NoBarrier,
			WaitMask:     1 << sbMode,
		})
		if err != nil {
			return 0, err
		}
		emit(isetp)

		// +0x50: @P0 BRA bypassTarget (uniform fast-path bypass when Mode == 0)
		braBypass, err := EncodeBRA(caveOffset+uint64(len(buf)), bypassTarget, "P0", noBar(5, 0))
		if err != nil {
			return 0, err
		}
		emit(braBypass)

		// +0x60: LDG.E.64 R16, desc[UR4][R12.64+0x0] (load RingPtr, set sbRing)
		ldgRing, err := EncodeLDG(caveRegRingLo, caveRegCfgLo, 0, 64, caveDescUR, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sbRing,
			ReadBarrier:  NoBarrier,
		})
		if err != nil {
			return 0, err
		}
		emit(ldgRing)

		// +0x90: CS2R.32 R15, SR_CLOCKLO (set sbClock)
		s2rClk, err := EncodeCS2RClockLo(caveRegClock, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sbClock,
			ReadBarrier:  NoBarrier,
		})
		if err != nil {
			return 0, err
		}
		emit(s2rClk)

		// +0xa0: S2UR UR6, SR_CTAID.X (set sbCTAID)
		s2urCTA, err := EncodeS2UR(caveCfgURLo, "SR_CTAID.X", "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sbCTAID,
			ReadBarrier:  NoBarrier,
		})
		if err != nil {
			return 0, err
		}
		emit(s2urCTA)
		for range 4 {
			n, _ := EncodeNOP("", ControlCode{Stall: 15, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier})
			emit(n)
		}

		// +0xb0: MOV R20, UR6 (wait sbCTAID)
		movCTA, err := EncodeMOVUR(caveRegCTAID, caveCfgURLo, "", noBar(6, 1<<sbCTAID))
		if err != nil {
			return 0, err
		}
		emit(movCTA)

		// +0xc0: UMOV UR6, 0x1
		umovOne, err := EncodeUMOVImm32(caveCfgURLo, 1, "", noBar(6, 0))
		if err != nil {
			return 0, err
		}
		emit(umovOne)

		// +0xd0: MOV R15, UR6
		movOne, err := EncodeMOVUR(caveRegOne, caveCfgURLo, "", noBar(6, 0))
		if err != nil {
			return 0, err
		}
		emit(movOne)

		// +0xe0: IMAD.WIDE.U32 R8, R15, 0x8, R10 (R8:R9 = RingPtr + WriteIdx offset 0x08, wait sbRing)
		imadIdx, err := EncodeIMADWideImm(caveRegSlotLo, caveRegOne, 8, caveRegRingLo, false, "", noBar(6, 1<<sbRing))
		if err != nil {
			return 0, err
		}
		emit(imadIdx)

		// +0xf0: ATOMG.E.ADD.STRONG.GPU PT, R12, desc[UR4][R8.64], R15 (set sbIndex)
		atomg, err := EncodeATOMGAdd(caveRegMode, caveRegSlotLo, caveRegOne, 0, 32, caveDescUR, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sbIndex,
			ReadBarrier:  NoBarrier,
		})
		if err != nil {
			return 0, err
		}
		emit(atomg)

		// +0x100: LDG.E R8, desc[UR4][R10.64+0x10] (load Capacity uint32 from RingHeader+16 into R8, reuse sbMode)
		ldgCap, err := EncodeLDG(caveRegSlotLo, caveRegRingLo, 0x10, 32, caveDescUR, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sbMode,
			ReadBarrier:  NoBarrier,
		})
		if err != nil {
			return 0, err
		}
		emit(ldgCap)
		for range 16 {
			n, _ := EncodeNOP("", ControlCode{Stall: 15, WriteBarrier: NoBarrier, ReadBarrier: NoBarrier})
			emit(n)
		}

		// ISETP.GE.U32.AND P0, PT, R12, R8, PT (wait sbIndex and sbMode; stall 13 so P0 settles before @P0 BRA)
		isetpCap, err := EncodeISETP(CmpGE, 0, caveRegMode, caveRegSlotLo, PTNum, false, "", ControlCode{
			Stall:        13,
			Yield:        false,
			WriteBarrier: NoBarrier,
			ReadBarrier:  NoBarrier,
			WaitMask:     (1 << sbIndex) | (1 << sbMode),
		})
		if err != nil {
			return 0, err
		}
		emit(isetpCap)

		// @P0 BRA bypassTarget (skip stores when idx >= capacity; writeIdx keeps counting)
		braCap, err := EncodeBRA(caveOffset+uint64(len(buf)), bypassTarget, "P0", noBar(5, 0))
		if err != nil {
			return 0, err
		}
		emit(braCap)

		// IMAD.WIDE.U32 R16, R12, 32, R10 (sbIndex already waited on by ISETP)
		imad, err := EncodeIMADWideImm(caveRegOutLo, caveRegMode, FlightEventSlotBytes, caveRegRingLo, false, "", noBar(6, 0))
		if err != nil {
			return 0, err
		}
		emit(imad)

		// +0xd0: STG.E desc[UR4][R16.64+0x40], R13 (FlightRecord.Clock, wait sbClock, set read barrier sbStore)
		stgClk, err := EncodeSTG(caveRegOutLo, caveRegClock, 0x40, 32, caveDescUR, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: NoBarrier,
			ReadBarrier:  sbStore,
			WaitMask:     1 << sbClock,
		})
		if err != nil {
			return 0, err
		}
		emit(stgClk)

		// +0xe0: STG.E desc[UR4][R16.64+0x4c], R15/RZ (FlightRecord.Flags: 0=entry, 1=exit, set read barrier sbStore)
		flagReg := uint8(RZNum)
		if isExit {
			flagReg = caveRegOne
		}
		stgFlag, err := EncodeSTG(caveRegOutLo, flagReg, 0x4c, 32, caveDescUR, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: NoBarrier,
			ReadBarrier:  sbStore,
		})
		if err != nil {
			return 0, err
		}
		emit(stgFlag)

		// +0xf0: STG.E desc[UR4][R16.64+0x54], R14 (FlightRecord.CTAID, wait sbCTAID, set read barrier sbStore)
		stgCTA, err := EncodeSTG(caveRegOutLo, caveRegCTAID, 0x54, 32, caveDescUR, "", ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: NoBarrier,
			ReadBarrier:  sbStore,
			WaitMask:     1 << sbCTAID,
		})
		if err != nil {
			return 0, err
		}
		emit(stgCTA)

		// +0xf0 (bypassTarget): NOP draining sbStore before replaying displaced instruction
		if uint64(len(buf))+caveOffset != bypassTarget {
			return 0, fmt.Errorf("cudasass: internal cave layout mismatch at %#x != %#x", uint64(len(buf))+caveOffset, bypassTarget)
		}
		drainNop, err := EncodeNOP("", noBar(1, (1<<sbStore)|(1<<sbClock)))
		if err != nil {
			return 0, err
		}
		emit(drainNop)

		// +0xe0: Replay displaced instruction
		replayOff = uint64(len(buf))
		buf = append(buf, displaced...)

		if !isExit {
			// +0xf0: BRA back to 0x0010
			braBack, err := EncodeBRA(caveOffset+uint64(len(buf)), 0x0010, "", noBar(10, 0))
			if err != nil {
				return 0, err
			}
			emit(braBack)
		}

		return replayOff, nil
	}

	entryOffset := uint64(len(buf))
	if _, err := emitProbe(false, entryDisplaced); err != nil {
		return FlightCave{}, err
	}

	exitOffset := uint64(len(buf))
	exitReplayOffset, err := emitProbe(true, exitDisplaced)
	if err != nil {
		return FlightCave{}, err
	}

	return FlightCave{
		Code:             buf,
		EntryOffset:      entryOffset,
		ExitOffset:       exitOffset,
		ExitReplayOffset: exitReplayOffset,
		Relocs:           relocs,
	}, nil
}

func (e *rawELF) findSymbolIndex(name string) (uint32, bool) {
	if e.symtabIdx < 0 || e.strtabIdx < 0 {
		return 0, false
	}
	symSec := e.sections[e.symtabIdx]
	strSec := e.sections[e.strtabIdx]
	if symSec == nil || strSec == nil {
		return 0, false
	}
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
		if symName == name {
			return uint32(i), true
		}
	}
	return 0, false
}

// ensureRelaTextSection writes relocs into .rela.text.<kernelName>, creating the
// SHT_RELA section if absent or appending to an existing one.
func (e *rawELF) ensureRelaTextSection(kernelName string, relocs []CaveReloc) error {
	if len(relocs) == 0 {
		return nil
	}
	if e.symtabIdx < 0 {
		return fmt.Errorf("missing .symtab section")
	}
	textName := TextSectionName(kernelName)
	textSec := e.findSection(textName)
	if textSec == nil {
		return fmt.Errorf("%w: %s", ErrTextSectionAbsent, textName)
	}

	relaBytes := make([]byte, len(relocs)*24)
	for i, r := range relocs {
		symIdx, ok := e.findSymbolIndex(r.Symbol)
		if !ok {
			return fmt.Errorf("relocation symbol %q not found in .symtab", r.Symbol)
		}
		off := i * 24
		rInfo := (uint64(symIdx) << 32) | uint64(r.Type)
		binary.LittleEndian.PutUint64(relaBytes[off:off+8], r.Offset)
		binary.LittleEndian.PutUint64(relaBytes[off+8:off+16], rInfo)
		binary.LittleEndian.PutUint64(relaBytes[off+16:off+24], uint64(r.Addend))
	}

	relaName := ".rela" + textName
	if relaSec := e.findSection(relaName); relaSec != nil {
		e.insertBytesAt(relaSec.shOffset+relaSec.shSize, relaBytes, relaSec.index)
		h := e.eShoff + uint64(relaSec.index)*uint64(e.eShentsize)
		relaSec.shLink = uint32(e.symtabIdx)
		relaSec.shInfo = uint32(textSec.index)
		relaSec.shAddralign = 8
		relaSec.shEntsize = 24
		binary.LittleEndian.PutUint32(e.data[h+40:h+44], relaSec.shLink)
		binary.LittleEndian.PutUint32(e.data[h+44:h+48], relaSec.shInfo)
		binary.LittleEndian.PutUint64(e.data[h+48:h+56], relaSec.shAddralign)
		binary.LittleEndian.PutUint64(e.data[h+56:h+64], relaSec.shEntsize)
		return nil
	}

	shstrSec := e.sections[e.eShstrndx]
	shstrNameOff := uint32(len(shstrSec.data))
	nameEntry := []byte(relaName + "\x00")
	if rem := len(nameEntry) % 8; rem != 0 {
		nameEntry = append(nameEntry, make([]byte, 8-rem)...)
	}
	e.insertBytesAt(shstrSec.shOffset+shstrSec.shSize, nameEntry, int(e.eShstrndx))

	pad := (8 - (e.eShoff % 8)) % 8
	if pad > 0 {
		e.insertBytesAt(e.eShoff, make([]byte, pad), -1)
	}
	relaDataOff := e.eShoff
	e.insertBytesAt(e.eShoff, relaBytes, -1)

	newSecIdx := len(e.sections)
	shdr := make([]byte, 64)
	binary.LittleEndian.PutUint32(shdr[0:4], shstrNameOff)
	binary.LittleEndian.PutUint32(shdr[4:8], uint32(elf.SHT_RELA))
	binary.LittleEndian.PutUint64(shdr[8:16], uint64(elf.SHF_INFO_LINK))
	binary.LittleEndian.PutUint64(shdr[16:24], 0)
	binary.LittleEndian.PutUint64(shdr[24:32], relaDataOff)
	binary.LittleEndian.PutUint64(shdr[32:40], uint64(len(relaBytes)))
	binary.LittleEndian.PutUint32(shdr[40:44], uint32(e.symtabIdx))
	binary.LittleEndian.PutUint32(shdr[44:48], uint32(textSec.index))
	binary.LittleEndian.PutUint64(shdr[48:56], 8)
	binary.LittleEndian.PutUint64(shdr[56:64], 24)

	shdrInsertPos := e.eShoff + uint64(len(e.sections))*uint64(e.eShentsize)
	e.insertBytesAt(shdrInsertPos, shdr, -1)

	e.eShnum++
	binary.LittleEndian.PutUint16(e.data[60:62], e.eShnum)

	e.sections = append(e.sections, &rawSection{
		index:       newSecIdx,
		name:        relaName,
		shName:      shstrNameOff,
		shType:      uint32(elf.SHT_RELA),
		shFlags:     uint64(elf.SHF_INFO_LINK),
		shOffset:    relaDataOff,
		shSize:      uint64(len(relaBytes)),
		shLink:      uint32(e.symtabIdx),
		shInfo:      uint32(textSec.index),
		shAddralign: 8,
		shEntsize:   24,
		data:        e.data[relaDataOff : relaDataOff+uint64(len(relaBytes))],
	})
	return nil
}
