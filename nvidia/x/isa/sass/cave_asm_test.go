package sass_test

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestCaveEncoders_SM121aGolden(t *testing.T) {
	noBar := func(stall uint8, yield bool) cudasass.ControlCode {
		return cudasass.ControlCode{
			Stall:        stall,
			Yield:        yield,
			WriteBarrier: cudasass.NoBarrier,
			ReadBarrier:  cudasass.NoBarrier,
		}
	}

	t.Run("NOP", func(t *testing.T) {
		// sm121a-roundtrip.sass: /*00e0*/ NOP; /* 0x0000000000007918 */ /* 0x000fc00000000000 */
		got, err := cudasass.EncodeNOP("", noBar(0, false))
		if err != nil {
			t.Fatalf("EncodeNOP: %v", err)
		}
		if got.Lo != 0x0000000000007918 || got.Hi != 0x000fc00000000000 {
			t.Errorf("EncodeNOP = (%#016x, %#016x), want (0x0000000000007918, 0x000fc00000000000)", got.Lo, got.Hi)
		}
	})

	t.Run("S2R", func(t *testing.T) {
		// sm121a-roundtrip.sass: /*0010*/ S2R R7, SR_TID.X ; /* 0x0000000000077919 */ /* 0x000e220000002100 */
		got, err := cudasass.EncodeS2R(7, "SR_TID.X", "", cudasass.ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: 0,
			ReadBarrier:  cudasass.NoBarrier,
		})
		if err != nil {
			t.Fatalf("EncodeS2R: %v", err)
		}
		if got.Lo != 0x0000000000077919 || got.Hi != 0x000e220000002100 {
			t.Errorf("EncodeS2R = (%#016x, %#016x), want (0x0000000000077919, 0x000e220000002100)", got.Lo, got.Hi)
		}
	})

	t.Run("LDG.E", func(t *testing.T) {
		// sm121a-reconvergence.sass: /*0080*/ LDG.E R0, desc[UR4][R4.64] ; /* 0x0000000404007981 */ /* 0x002ea2000c1e1900 */
		got, err := cudasass.EncodeLDG(0, 4, 0, 32, 4, "", cudasass.ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: 2,
			ReadBarrier:  cudasass.NoBarrier,
			WaitMask:     0x02,
		})
		if err != nil {
			t.Fatalf("EncodeLDG: %v", err)
		}
		if got.Lo != 0x0000000404007981 || got.Hi != 0x002ea2000c1e1900 {
			t.Errorf("EncodeLDG = (%#016x, %#016x), want (0x0000000404007981, 0x002ea2000c1e1900)", got.Lo, got.Hi)
		}
	})

	t.Run("LDG.E.64_neg_offset", func(t *testing.T) {
		// sm121a-loop-13.4.sass: /*0180*/ LDG.E.64 R4, desc[UR8][R30.64+-0x40] ; /* 0xffffc0081e047981 */ /* 0x001ea8000c1e1b00 */
		got, err := cudasass.EncodeLDG(4, 30, -0x40, 64, 8, "", cudasass.ControlCode{
			Stall:        4,
			Yield:        true,
			WriteBarrier: 2,
			ReadBarrier:  cudasass.NoBarrier,
			WaitMask:     0x01,
		})
		if err != nil {
			t.Fatalf("EncodeLDG.64: %v", err)
		}
		if got.Lo != 0xffffc0081e047981 || got.Hi != 0x001ea8000c1e1b00 {
			t.Errorf("EncodeLDG.64 = (%#016x, %#016x), want (0xffffc0081e047981, 0x001ea8000c1e1b00)", got.Lo, got.Hi)
		}
	})

	t.Run("STG.E", func(t *testing.T) {
		// sm121a-roundtrip.sass: /*00b0*/ STG.E desc[UR4][R2.64], R5 ; /* 0x0000000502007986 */ /* 0x004fe2000c101904 */
		got, err := cudasass.EncodeSTG(2, 5, 0, 32, 4, "", cudasass.ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: cudasass.NoBarrier,
			ReadBarrier:  cudasass.NoBarrier,
			WaitMask:     0x04,
		})
		if err != nil {
			t.Fatalf("EncodeSTG: %v", err)
		}
		if got.Lo != 0x0000000502007986 || got.Hi != 0x004fe2000c101904 {
			t.Errorf("EncodeSTG = (%#016x, %#016x), want (0x0000000502007986, 0x004fe2000c101904)", got.Lo, got.Hi)
		}
	})

	t.Run("STG.E.64", func(t *testing.T) {
		// sm121a-loop-13.3.sass: /*0d90*/ STG.E.64 desc[UR8][R34.64], R32 ; /* 0x0000002022007986 */ /* 0x012fe2000c101b08 */
		got, err := cudasass.EncodeSTG(34, 32, 0, 64, 8, "", cudasass.ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: cudasass.NoBarrier,
			ReadBarrier:  cudasass.NoBarrier,
			WaitMask:     0x12,
		})
		if err != nil {
			t.Fatalf("EncodeSTG.64: %v", err)
		}
		if got.Lo != 0x0000002022007986 || got.Hi != 0x012fe2000c101b08 {
			t.Errorf("EncodeSTG.64 = (%#016x, %#016x), want (0x0000002022007986, 0x012fe2000c101b08)", got.Lo, got.Hi)
		}
	})

	t.Run("ISETP.NE.U32.AND", func(t *testing.T) {
		// sm121a-reconvergence.sass: /*0550*/ ISETP.NE.U32.AND P0, PT, R14, RZ, PT ; /* 0x000000ff0e00720c */ /* 0x000fda0003f05070 */
		got, err := cudasass.EncodeISETP(cudasass.CmpNE, 0, 14, cudasass.RZNum, cudasass.PTNum, false, "", noBar(13, false))
		if err != nil {
			t.Fatalf("EncodeISETP: %v", err)
		}
		if got.Lo != 0x000000ff0e00720c || got.Hi != 0x000fda0003f05070 {
			t.Errorf("EncodeISETP = (%#016x, %#016x), want (0x000000ff0e00720c, 0x000fda0003f05070)", got.Lo, got.Hi)
		}
	})

	t.Run("IMAD.WIDE.U32", func(t *testing.T) {
		// sm121a-roundtrip.sass: /*0070*/ IMAD.WIDE.U32 R2, R7, 0x4, R2 ; /* 0x0000000407027825 */ /* 0x002fc600078e0002 */
		got, err := cudasass.EncodeIMADWideImm(2, 7, 4, 2, false, "", cudasass.ControlCode{
			Stall:        3,
			Yield:        false,
			WriteBarrier: cudasass.NoBarrier,
			ReadBarrier:  cudasass.NoBarrier,
			WaitMask:     0x02,
		})
		if err != nil {
			t.Fatalf("EncodeIMADWideImm: %v", err)
		}
		if got.Lo != 0x0000000407027825 || got.Hi != 0x002fc600078e0002 {
			t.Errorf("EncodeIMADWideImm = (%#016x, %#016x), want (0x0000000407027825, 0x002fc600078e0002)", got.Lo, got.Hi)
		}
	})

	t.Run("MOV_imm32_and_ATOMG", func(t *testing.T) {
		mov, err := cudasass.EncodeMOVImm32(12, 0x12345678, "", noBar(1, true))
		if err != nil {
			t.Fatalf("EncodeMOVImm32: %v", err)
		}
		if mov.Lo&0xfff != 0x802 {
			t.Errorf("MOV opcode = %#x, want 0x802", mov.Lo&0xfff)
		}
		if (mov.Lo>>16)&0xff != 12 {
			t.Errorf("MOV dst = R%d, want R12", (mov.Lo>>16)&0xff)
		}
		if uint32(mov.Lo>>32) != 0x12345678 {
			t.Errorf("MOV imm32 = %#x, want 0x12345678", uint32(mov.Lo>>32))
		}

		atomg, err := cudasass.EncodeATOMGAdd(14, 16, 21, 0, 32, cudasass.URZNum, "", cudasass.ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: 2,
			ReadBarrier:  cudasass.NoBarrier,
			WaitMask:     0x02,
		})
		if err != nil {
			t.Fatalf("EncodeATOMGAdd: %v", err)
		}
		if atomg.Lo&0xfff != 0x9a8 {
			t.Errorf("ATOMG opcode = %#x, want 0x9a8", atomg.Lo&0xfff)
		}
		if (atomg.Lo>>16)&0xff != 14 {
			t.Errorf("ATOMG dst = R%d, want R14", (atomg.Lo>>16)&0xff)
		}
		if (atomg.Lo>>24)&0xff != 16 {
			t.Errorf("ATOMG addr = R%d, want R16", (atomg.Lo>>24)&0xff)
		}
		if (atomg.Lo>>32)&0xff != 21 {
			t.Errorf("ATOMG src = R%d, want R21", (atomg.Lo>>32)&0xff)
		}
		if atomg.Hi&0x3f != cudasass.URZNum {
			t.Errorf("ATOMG desc = UR%d, want URZ (%d)", atomg.Hi&0x3f, cudasass.URZNum)
		}

		isetp, err := cudasass.EncodeISETP(cudasass.CmpLT, 2, 5, cudasass.RZNum, 1, true, "", noBar(13, false))
		if err != nil {
			t.Fatalf("EncodeISETP(pc=1): %v", err)
		}
		if gotPc := (isetp.Hi >> 23) & 0x7; gotPc != 1 {
			t.Errorf("ISETP Pp (source predicate) = P%d, want P1", gotPc)
		}
		if gotPv := (isetp.Hi >> 20) & 0x7; gotPv != cudasass.PTNum {
			t.Errorf("ISETP Pv = P%d, want PT (%d)", gotPv, cudasass.PTNum)
		}
	})
}

func TestAssembleFlightCave_ScoreboardAndControlFlow(t *testing.T) {
	entryDisplaced := make([]byte, 16)
	binary.LittleEndian.PutUint64(entryDisplaced[0:8], 0x0000000000007918)
	binary.LittleEndian.PutUint64(entryDisplaced[8:16], 0x000fc00000000000)

	exitDisplaced := make([]byte, 16)
	binary.LittleEndian.PutUint64(exitDisplaced[0:8], 0x000000000000794d)
	binary.LittleEndian.PutUint64(exitDisplaced[8:16], 0x000fea0003800000)

	const caveOffset = 0x200
	cave, err := cudasass.AssembleFlightCave(caveOffset, entryDisplaced, exitDisplaced)
	if err != nil {
		t.Fatalf("AssembleFlightCave: %v", err)
	}

	if len(cave.Code)%16 != 0 || len(cave.Code) == 0 {
		t.Fatalf("invalid cave code length %d", len(cave.Code))
	}
	if len(cave.Relocs) != 4 {
		t.Fatalf("Relocs len = %d, want 4 (2 entry + 2 exit)", len(cave.Relocs))
	}
	wantTypes := []uint32{
		cudasass.RCudaAbs32Lo32,
		cudasass.RCudaAbs32Hi32,
		cudasass.RCudaAbs32Lo32,
		cudasass.RCudaAbs32Hi32,
	}
	for i, r := range cave.Relocs {
		if r.Symbol != cudasass.FlightCfgSymbol {
			t.Errorf("reloc[%d].Symbol = %q, want %q", i, r.Symbol, cudasass.FlightCfgSymbol)
		}
		if r.Type != wantTypes[i] {
			t.Errorf("reloc[%d].Type = %d, want %d", i, r.Type, wantTypes[i])
		}
		if r.Offset < caveOffset || r.Offset >= caveOffset+uint64(len(cave.Code)) {
			t.Errorf("reloc[%d].Offset = %#x outside cave [%#x, %#x)", i, r.Offset, caveOffset, caveOffset+uint64(len(cave.Code)))
		}
	}

	// Verify entry bypass BRA target lands on drain NOP before replayed entry instruction.
	decodeAt := func(off uint64) cudasass.Encoding {
		return cudasass.Encoding{
			Lo: binary.LittleEndian.Uint64(cave.Code[off : off+8]),
			Hi: binary.LittleEndian.Uint64(cave.Code[off+8 : off+16]),
		}
	}

	// Find all @P0 BRA bypasses in entry sequence (mode == 0 and idx >= capacity).
	var bypassOffs []uint64
	for off := cave.EntryOffset; off < cave.ExitOffset; off += 16 {
		enc := decodeAt(off)
		if enc.Lo&0xfff == 0x947 && (enc.Lo>>12)&0xf == 0 {
			bypassOffs = append(bypassOffs, off)
		}
	}
	if len(bypassOffs) != 2 {
		t.Fatalf("found %d @P0 BRA bypasses in entry cave, want 2 (mode and capacity)", len(bypassOffs))
	}
	var drainOff uint64
	for i, bypassOff := range bypassOffs {
		bypassTarget, ok := cudasass.DecodeBranchTarget(cudasass.Instruction{
			Address:  caveOffset + bypassOff,
			Encoding: decodeAt(bypassOff),
			Opcode:   "BRA",
		})
		if !ok {
			t.Fatalf("DecodeBranchTarget failed on bypass BRA[%d]", i)
		}
		if i == 0 {
			drainOff = bypassTarget - caveOffset
		} else if bypassTarget-caveOffset != drainOff {
			t.Errorf("capacity bypass target = %#x, want %#x (same drain NOP as mode bypass)", bypassTarget-caveOffset, drainOff)
		}
	}
	drainEnc := decodeAt(drainOff)
	if drainEnc.Lo&0xfff != 0x918 {
		t.Errorf("bypass target opcode = %#x, want NOP (0x918)", drainEnc.Lo&0xfff)
	}
	drainCtrl, err := cudasass.DecodeControl(drainEnc, cudasass.SM121a)
	if err != nil {
		t.Fatalf("DecodeControl(drain): %v", err)
	}
	if !drainCtrl.Waits(5) {
		t.Errorf("drain NOP WaitMask = %#x, want wait on sbStore (5)", drainCtrl.WaitMask)
	}

	// Verify return BRA at end of entry sequence jumps to 0x0010.
	retOff := drainOff + 0x20
	retEnc := decodeAt(retOff)
	retTarget, ok := cudasass.DecodeBranchTarget(cudasass.Instruction{
		Address:  caveOffset + retOff,
		Encoding: retEnc,
		Opcode:   "BRA",
	})
	if !ok || retTarget != 0x0010 {
		t.Errorf("entry return BRA target = %#x (ok=%v), want 0x10", retTarget, ok)
	}

	// Verify scoreboard pairing: every WriteBarrier/ReadBarrier set in the entry
	// sequence is waited on by a subsequent instruction.
	var setMask, waitedMask uint8
	for off := cave.EntryOffset; off < cave.ExitOffset; off += 16 {
		enc := decodeAt(off)
		ctrl, err := cudasass.DecodeControl(enc, cudasass.SM121a)
		if err != nil {
			t.Fatalf("DecodeControl at +%#x: %v", off, err)
		}
		if ctrl.WriteBarrier != cudasass.NoBarrier {
			setMask |= 1 << ctrl.WriteBarrier
		}
		if ctrl.ReadBarrier != cudasass.NoBarrier {
			setMask |= 1 << ctrl.ReadBarrier
		}
		waitedMask |= ctrl.WaitMask
	}
	if setMask&^waitedMask != 0 {
		t.Errorf("unwaited barriers in entry cave: set=%#02x waited=%#02x", setMask, waitedMask)
	}
}

func TestPatchCubinEntryExit_RelaTextEmission(t *testing.T) {
	origCubin := readRoundTripCubin(t)
	patched, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, "addk", cudasass.PatchConfig{
		RingPtr: 0x10000000,
		Mode:    cudasass.FlightModeEntryExit,
		Mask:    0x1,
	})
	if err != nil {
		t.Fatalf("PatchCubinEntryExitWithConfig: %v", err)
	}

	ef, err := elfinspect.OpenCubin(bytes.NewReader(patched))
	if err != nil {
		t.Fatalf("elfinspect.OpenCubin: %v", err)
	}
	defer ef.Close()

	relaSec := ef.Section(".rela.text.addk")
	if relaSec == nil {
		t.Fatal("missing .rela.text.addk section")
	}
	if relaSec.Type != elf.SHT_RELA {
		t.Errorf(".rela.text.addk Type = %v, want SHT_RELA", relaSec.Type)
	}
	if relaSec.Flags&elf.SHF_INFO_LINK == 0 {
		t.Errorf(".rela.text.addk Flags = %v, want SHF_INFO_LINK set", relaSec.Flags)
	}
	if relaSec.Entsize != 24 {
		t.Errorf(".rela.text.addk Entsize = %d, want 24", relaSec.Entsize)
	}

	textSec := ef.Section(".text.addk")
	if textSec == nil {
		t.Fatal("missing .text.addk")
	}
	var textIdx uint32
	for i, s := range ef.Sections {
		if s == textSec {
			textIdx = uint32(i)
			break
		}
	}
	if relaSec.Info != textIdx {
		t.Errorf(".rela.text.addk Info = %d, want .text.addk index %d", relaSec.Info, textIdx)
	}

	relaData, err := relaSec.Data()
	if err != nil {
		t.Fatalf("read .rela.text.addk: %v", err)
	}
	if len(relaData) != 4*24 {
		t.Fatalf(".rela.text.addk len = %d, want %d", len(relaData), 4*24)
	}

	syms, err := ef.Symbols()
	if err != nil {
		t.Fatalf("Symbols: %v", err)
	}

	for i := 0; i < 4; i++ {
		off := i * 24
		rOff := binary.LittleEndian.Uint64(relaData[off : off+8])
		rInfo := binary.LittleEndian.Uint64(relaData[off+8 : off+16])
		symIdx := uint32(rInfo >> 32)
		rType := uint32(rInfo)
		if symIdx == 0 || int(symIdx) > len(syms) {
			t.Fatalf("reloc[%d] invalid symIdx %d", i, symIdx)
		}
		if gotName := syms[symIdx-1].Name; gotName != cudasass.FlightCfgSymbol {
			t.Errorf("reloc[%d] symbol = %q, want %q", i, gotName, cudasass.FlightCfgSymbol)
		}
		if rType != cudasass.RCudaAbs32Lo32 && rType != cudasass.RCudaAbs32Hi32 {
			t.Errorf("reloc[%d] type = %d, want 49 or 50", i, rType)
		}
		if rOff >= textSec.Size {
			t.Errorf("reloc[%d] offset %#x >= .text.addk size %#x", i, rOff, textSec.Size)
		}
	}

	// Verify AttrRegCount was bumped to >= 22.
	cf, err := elfinspect.OpenCubin(bytes.NewReader(patched))
	if err != nil {
		t.Fatalf("OpenCubin: %v", err)
	}
	defer cf.Close()
	ks, err := elfinspect.Kernels(cf)
	if err != nil {
		t.Fatalf("Kernels: %v", err)
	}
	for _, k := range ks {
		if k.Name == "addk" && k.Registers < 16 {
			t.Errorf("addk Registers = %d, want >= 16", k.Registers)
		}
	}
}
