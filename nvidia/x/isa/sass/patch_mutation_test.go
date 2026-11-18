package sass_test

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func verifyPatchedCaveInvariants(patched []byte, kernelName string, origTextLen uint64) error {
	f, err := elfinspect.OpenCubin(bytes.NewReader(patched))
	if err != nil {
		return fmt.Errorf("open cubin: %w", err)
	}
	defer f.Close()

	textSec := f.Section(cudasass.TextSectionName(kernelName))
	if textSec == nil {
		return fmt.Errorf("missing %s", cudasass.TextSectionName(kernelName))
	}
	textData, err := textSec.Data()
	if err != nil {
		return err
	}
	if uint64(len(textData)) <= origTextLen {
		return errors.New("cave not appended")
	}

	// 0. Verify entry BRA at offset 0 targets cave.
	if len(textData) < 16 {
		return errors.New("text section too short")
	}
	entryLo := binary.LittleEndian.Uint64(textData[0:8])
	entryHi := binary.LittleEndian.Uint64(textData[8:16])
	if entryLo&0xfff != 0x947 {
		return errors.New("mutation detected: entry instruction is not BRA")
	}
	entryTgt, ok := cudasass.DecodeBranchTarget(cudasass.Instruction{
		Address:  0,
		Encoding: cudasass.Encoding{Lo: entryLo, Hi: entryHi},
	})
	if !ok || entryTgt < origTextLen {
		return errors.New("mutation detected: entry BRA does not target cave")
	}

	// 1. Verify mode check: LDG.E (0x981) -> ISETP.NE/EQ (0x20c) -> @P0 BRA (0x947)
	// bypassing the store to the drain NOP.
	modeCheckFound := false
	modeBypassTargets := map[uint64]bool{}
	storeFound := false
	slotAddrCount := 0
	braBackFound := false
	for off := origTextLen; off+16 <= uint64(len(textData)); off += 16 {
		lo := binary.LittleEndian.Uint64(textData[off : off+8])
		hi := binary.LittleEndian.Uint64(textData[off+8 : off+16])
		inst := cudasass.Instruction{
			Address:  off,
			Encoding: cudasass.Encoding{Lo: lo, Hi: hi},
		}
		op := lo & 0xfff
		if op == 0x20c && off+32 <= uint64(len(textData)) {
			nextLo := binary.LittleEndian.Uint64(textData[off+16 : off+24])
			nextHi := binary.LittleEndian.Uint64(textData[off+24 : off+32])
			nextInst := cudasass.Instruction{
				Address:  off + 16,
				Encoding: cudasass.Encoding{Lo: nextLo, Hi: nextHi},
			}
			if nextLo&0xfff == 0x947 {
				if tgt, ok := cudasass.DecodeBranchTarget(nextInst); ok && tgt > off+16 {
					modeCheckFound = true
					modeBypassTargets[tgt] = true
				}
			}
		}
		if op == 0x825 { // IMAD.WIDE.U32 (slot address computation)
			slotAddrCount++
		}
		if op == 0x986 { // STG.E
			storeFound = true
		}
		if op == 0x947 {
			if tgt, ok := cudasass.DecodeBranchTarget(inst); ok && tgt == 0x10 {
				braBackFound = true
			}
		}
	}

	if !modeCheckFound {
		return errors.New("mutation detected: cave mode-check uniform branch missing or broken")
	}
	if slotAddrCount < 4 {
		return errors.New("mutation detected: cave slot address IMAD computation missing or broken")
	}
	if !storeFound {
		return errors.New("mutation detected: cave ring STG.E store missing or broken")
	}
	if len(modeBypassTargets) == 0 {
		return errors.New("mutation detected: no mode bypass targets found")
	}
	for tgt := range modeBypassTargets {
		if tgt+8 > uint64(len(textData)) {
			return errors.New("mutation detected: mode bypass target out of range")
		}
		tgtLo := binary.LittleEndian.Uint64(textData[tgt : tgt+8])
		if tgtLo&0xfff != 0x918 {
			return errors.New("mutation detected: cave drain NOP at mode bypass target missing or broken")
		}
	}
	if !braBackFound {
		return errors.New("mutation detected: cave BRA-back to 0x10 missing or broken")
	}
	return nil
}

func TestPatchCubinEntryExit_MutationsDetected(t *testing.T) {
	origCubin := readRoundTripCubin(t)
	origELF, err := elfinspect.OpenCubin(bytes.NewReader(origCubin))
	if err != nil {
		t.Fatalf("OpenCubin(orig): %v", err)
	}
	defer origELF.Close()
	origTextLen := origELF.Section(cudasass.TextSectionName("intmix")).Size

	patched, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, "intmix", cudasass.PatchConfig{
		RingPtr: 0x10002000,
		Mode:    cudasass.FlightModeEntryExit,
		Mask:    1,
	})
	if err != nil {
		t.Fatalf("PatchCubinEntryExitWithConfig: %v", err)
	}
	if err := verifyPatchedCaveInvariants(patched, "intmix", origTextLen); err != nil {
		t.Fatalf("unmutated patched cubin failed invariant check: %v", err)
	}

	pf, err := elfinspect.OpenCubin(bytes.NewReader(patched))
	if err != nil {
		t.Fatalf("OpenCubin(patched): %v", err)
	}
	defer pf.Close()
	pSec := pf.Section(cudasass.TextSectionName("intmix"))
	pData, err := pSec.Data()
	if err != nil {
		t.Fatalf("read patched text: %v", err)
	}

	var braBackOff, stgOff, modeBranchOff, slotAddrOff, drainNopOff uint64
	for off := origTextLen; off+16 <= uint64(len(pData)); off += 16 {
		lo := binary.LittleEndian.Uint64(pData[off : off+8])
		hi := binary.LittleEndian.Uint64(pData[off+8 : off+16])
		op := lo & 0xfff
		if op == 0x947 {
			tgt, ok := cudasass.DecodeBranchTarget(cudasass.Instruction{
				Address:  off,
				Encoding: cudasass.Encoding{Lo: lo, Hi: hi},
			})
			if ok && tgt == 0x10 && braBackOff == 0 {
				braBackOff = off
			} else if ok && tgt > off && modeBranchOff == 0 {
				modeBranchOff = off
				drainNopOff = tgt
			}
		}
		if op == 0x825 && slotAddrOff == 0 {
			slotAddrOff = off
		}
		if op == 0x986 && stgOff == 0 {
			stgOff = off
		}
	}
	if braBackOff == 0 || stgOff == 0 || modeBranchOff == 0 || slotAddrOff == 0 || drainNopOff == 0 {
		t.Fatalf("failed to locate cave targets (braBack=%#x stg=%#x modeBr=%#x slotAddr=%#x drainNop=%#x)",
			braBackOff, stgOff, modeBranchOff, slotAddrOff, drainNopOff)
	}

	t.Run("break_entry_bra", func(t *testing.T) {
		mut := append([]byte(nil), patched...)
		// Corrupt entry BRA at offset 0 to jump to 0x00 instead of cave.
		badBRA, err := cudasass.EncodeBRA(0, 0x00, "", cudasass.ControlCode{
			Stall: 1, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier,
		})
		if err != nil {
			t.Fatalf("EncodeBRA: %v", err)
		}
		b := badBRA.Bytes()
		copy(mut[pSec.Offset:pSec.Offset+16], b[:])
		if err := verifyPatchedCaveInvariants(mut, "intmix", origTextLen); err == nil {
			t.Fatal("expected broken entry BRA to fail invariant check")
		}
	})

	t.Run("break_slot_address", func(t *testing.T) {
		mut := append([]byte(nil), patched...)
		// Replace IMAD.WIDE slot address calculation in cave with NOP (0x918).
		lo := binary.LittleEndian.Uint64(pData[slotAddrOff : slotAddrOff+8])
		binary.LittleEndian.PutUint64(mut[pSec.Offset+slotAddrOff:pSec.Offset+slotAddrOff+8], (lo&^0xfff)|0x918)
		if err := verifyPatchedCaveInvariants(mut, "intmix", origTextLen); err == nil {
			t.Fatal("expected broken slot address computation to fail invariant check")
		}
	})

	t.Run("break_drain_nop", func(t *testing.T) {
		mut := append([]byte(nil), patched...)
		// Corrupt drain NOP at bypass target with STG.E opcode (0x986).
		lo := binary.LittleEndian.Uint64(pData[drainNopOff : drainNopOff+8])
		binary.LittleEndian.PutUint64(mut[pSec.Offset+drainNopOff:pSec.Offset+drainNopOff+8], (lo&^0xfff)|0x986)
		if err := verifyPatchedCaveInvariants(mut, "intmix", origTextLen); err == nil {
			t.Fatal("expected broken drain NOP to fail invariant check")
		}
	})

	t.Run("break_bra_back_target", func(t *testing.T) {
		badBRA, err := cudasass.EncodeBRA(braBackOff, 0x00, "", cudasass.ControlCode{
			Stall: 1, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier,
		})
		if err != nil {
			t.Fatalf("EncodeBRA: %v", err)
		}
		mut := append([]byte(nil), patched...)
		b := badBRA.Bytes()
		copy(mut[pSec.Offset+braBackOff:pSec.Offset+braBackOff+16], b[:])
		if err := verifyPatchedCaveInvariants(mut, "intmix", origTextLen); err == nil {
			t.Fatal("expected broken BRA-back target to fail invariant check")
		}
	})

	t.Run("break_ring_store", func(t *testing.T) {
		// Replace every STG.E in the cave with NOP (0x918).
		mut := append([]byte(nil), patched...)
		for off := origTextLen; off+16 <= uint64(len(pData)); off += 16 {
			lo := binary.LittleEndian.Uint64(pData[off : off+8])
			if lo&0xfff == 0x986 {
				binary.LittleEndian.PutUint64(mut[pSec.Offset+off:pSec.Offset+off+8], (lo&^0xfff)|0x918)
			}
		}
		if err := verifyPatchedCaveInvariants(mut, "intmix", origTextLen); err == nil {
			t.Fatal("expected broken ring store to fail invariant check")
		}
	})

	t.Run("break_mode_check", func(t *testing.T) {
		// Replace every mode-check @P0 BRA in the cave with NOP (0x918).
		mut := append([]byte(nil), patched...)
		for off := origTextLen; off+16 <= uint64(len(pData)); off += 16 {
			lo := binary.LittleEndian.Uint64(pData[off : off+8])
			hi := binary.LittleEndian.Uint64(pData[off+8 : off+16])
			if lo&0xfff == 0x947 {
				if tgt, ok := cudasass.DecodeBranchTarget(cudasass.Instruction{
					Address:  off,
					Encoding: cudasass.Encoding{Lo: lo, Hi: hi},
				}); ok && tgt > off {
					binary.LittleEndian.PutUint64(mut[pSec.Offset+off:pSec.Offset+off+8], (lo&^0xfff)|0x918)
				}
			}
		}
		if err := verifyPatchedCaveInvariants(mut, "intmix", origTextLen); err == nil {
			t.Fatal("expected broken mode check to fail invariant check")
		}
	})

	t.Run("structural_mutations", func(t *testing.T) {
		cfg := cudasass.PatchConfig{
			RingPtr: 0x10002000,
			Mode:    cudasass.FlightModeEntryExit,
			Mask:    1,
		}

		// Helper to locate a section header in a raw ELF64 image.
		findShdr := func(t *testing.T, img []byte, name string) (shdrOff uint64, shNameOff uint32, shOffset, shSize uint64) {
			t.Helper()
			eShoff := binary.LittleEndian.Uint64(img[40:48])
			eShentsize := binary.LittleEndian.Uint16(img[58:60])
			eShnum := binary.LittleEndian.Uint16(img[60:62])
			eShstrndx := binary.LittleEndian.Uint16(img[62:64])
			strHdr := eShoff + uint64(eShstrndx)*uint64(eShentsize)
			strOff := binary.LittleEndian.Uint64(img[strHdr+24 : strHdr+32])
			strSz := binary.LittleEndian.Uint64(img[strHdr+32 : strHdr+40])
			strtab := img[strOff : strOff+strSz]
			for i := uint16(0); i < eShnum; i++ {
				h := eShoff + uint64(i)*uint64(eShentsize)
				no := binary.LittleEndian.Uint32(img[h : h+4])
				if int(no) < len(strtab) {
					end := bytes.IndexByte(strtab[no:], 0)
					var sname string
					if end >= 0 {
						sname = string(strtab[no : int(no)+end])
					} else {
						sname = string(strtab[no:])
					}
					if sname == name {
						return h, no, binary.LittleEndian.Uint64(img[h+24 : h+32]), binary.LittleEndian.Uint64(img[h+32 : h+40])
					}
				}
			}
			t.Fatalf("section %q not found", name)
			return 0, 0, 0, 0
		}

		t.Run("truncated_elf", func(t *testing.T) {
			eShoff := binary.LittleEndian.Uint64(origCubin[40:48])
			truncPoints := []struct {
				name    string
				cut     int
				wantSub string
			}{
				{"empty", 0, "not a valid ELF image"},
				{"partial_ehdr", 32, "not a valid ELF image"},
				{"mid_shdr_table", int(eShoff) + 32, "section header table truncated"},
				{"mid_phdr_table", len(origCubin) - 16, "program header table truncated"},
			}
			for _, tc := range truncPoints {
				t.Run(tc.name, func(t *testing.T) {
					if tc.cut > len(origCubin) {
						t.Skip("cut beyond image")
					}
					_, err := cudasass.PatchCubinEntryExitWithConfig(origCubin[:tc.cut], "intmix", cfg)
					if err == nil {
						t.Fatalf("expected error for truncated ELF (%s, len=%d)", tc.name, tc.cut)
					}
					if !bytes.Contains([]byte(err.Error()), []byte(tc.wantSub)) {
						t.Fatalf("truncated ELF (%s) err = %q, want substring %q", tc.name, err.Error(), tc.wantSub)
					}
				})
			}

			t.Run("bad_shstrndx", func(t *testing.T) {
				mut := append([]byte(nil), origCubin...)
				binary.LittleEndian.PutUint16(mut[62:64], 0xffff)
				_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
				if err == nil || !bytes.Contains([]byte(err.Error()), []byte("invalid section header string table index")) {
					t.Fatalf("out-of-range e_shstrndx err = %v, want invalid section header string table index", err)
				}
			})
		})

		t.Run("wrong_e_machine", func(t *testing.T) {
			for _, m := range []elf.Machine{elf.EM_X86_64, elf.EM_AARCH64} {
				mut := append([]byte(nil), origCubin...)
				binary.LittleEndian.PutUint16(mut[18:20], uint16(m))
				_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
				if !errors.Is(err, cudasass.ErrUnsupportedMachine) {
					t.Fatalf("e_machine=%v err = %v, want ErrUnsupportedMachine", m, err)
				}
			}
		})

		t.Run("missing_kernel_symbol", func(t *testing.T) {
			mut := append([]byte(nil), origCubin...)
			_, _, strOff, strSz := findShdr(t, mut, ".strtab")
			idx := bytes.Index(mut[strOff:strOff+strSz], []byte("\x00intmix\x00"))
			if idx < 0 {
				t.Fatal("intmix symbol not found in .strtab")
			}
			// Corrupt the symbol name in .strtab while leaving .text.intmix intact.
			mut[strOff+uint64(idx)+1] = 'X'
			_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
			if !errors.Is(err, cudasass.ErrKernelSymbolAbsent) {
				t.Fatalf("missing kernel symbol err = %v, want ErrKernelSymbolAbsent", err)
			}
		})

		t.Run("unaligned_cave", func(t *testing.T) {
			mut := append([]byte(nil), origCubin...)
			shdr, _, _, shSize := findShdr(t, mut, cudasass.TextSectionName("intmix"))
			binary.LittleEndian.PutUint64(mut[shdr+32:shdr+40], shSize-4)
			_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
			if !errors.Is(err, cudasass.ErrPatchUnaligned) {
				t.Fatalf("unaligned text section err = %v, want ErrPatchUnaligned", err)
			}

			dummyInst := make([]byte, 16)
			if _, err := cudasass.AssembleFlightCave(0x18, dummyInst, dummyInst); !errors.Is(err, cudasass.ErrPatchUnaligned) {
				t.Fatalf("AssembleFlightCave(0x18) err = %v, want ErrPatchUnaligned", err)
			}
		})

		t.Run("missing_constant0_offset", func(t *testing.T) {
			t.Run("truncated_constant0", func(t *testing.T) {
				mut := append([]byte(nil), origCubin...)
				shdr, _, _, _ := findShdr(t, mut, ".nv.constant0.intmix")
				binary.LittleEndian.PutUint64(mut[shdr+32:shdr+40], 0x100)
				_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
				if !errors.Is(err, cudasass.ErrMissingConstant0Offset) {
					t.Fatalf("truncated .nv.constant0 err = %v, want ErrMissingConstant0Offset", err)
				}
			})

			t.Run("absent_constant0", func(t *testing.T) {
				mut := append([]byte(nil), origCubin...)
				_, shNameOff, _, _ := findShdr(t, mut, ".nv.constant0.intmix")
				_, _, shstrOff, _ := findShdr(t, mut, ".shstrtab")
				mut[shstrOff+uint64(shNameOff)+1] = 'X'
				_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
				if !errors.Is(err, cudasass.ErrMissingConstant0Offset) {
					t.Fatalf("absent .nv.constant0 err = %v, want ErrMissingConstant0Offset", err)
				}
			})
		})

		t.Run("bar_only_kernel", func(t *testing.T) {
			mut := append([]byte(nil), origCubin...)
			_, _, textOff, textSz := findShdr(t, mut, cudasass.TextSectionName("intmix"))
			// Replace every instruction after entry (0x00) with BAR.SYNC (0x91d) / NOP (0x918),
			// removing all EXIT instructions.
			for off := uint64(16); off+16 <= textSz; off += 16 {
				lo := binary.LittleEndian.Uint64(mut[textOff+off : textOff+off+8])
				binary.LittleEndian.PutUint64(mut[textOff+off:textOff+off+8], (lo&^0xfff)|0x91d)
			}
			// Clear EIATTR_EXIT_INSTR_OFFSETS in .nv.info.intmix so metadata doesn't point to BAR.
			_, _, infoOff, infoSz := findShdr(t, mut, ".nv.info.intmix")
			for i := uint64(0); i+4 <= infoSz; i++ {
				if mut[infoOff+i] == elfinspect.FormatSVal && mut[infoOff+i+1] == 0x1c {
					mut[infoOff+i+1] = 0x00
				}
			}
			_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
			if !errors.Is(err, cudasass.ErrNoExitInstruction) {
				t.Fatalf("BAR-only kernel err = %v, want ErrNoExitInstruction", err)
			}
		})

		t.Run("exit_only_kernel", func(t *testing.T) {
			mut := append([]byte(nil), origCubin...)
			shdr, _, textOff, _ := findShdr(t, mut, cudasass.TextSectionName("intmix"))
			// Shrink .text.intmix to a single 16-byte EXIT (0x94d) instruction at 0x00.
			binary.LittleEndian.PutUint64(mut[shdr+32:shdr+40], 16)
			lo := binary.LittleEndian.Uint64(mut[textOff : textOff+8])
			binary.LittleEndian.PutUint64(mut[textOff:textOff+8], (lo&^0xfff)|0x94d)
			_, err := cudasass.PatchCubinEntryExitWithConfig(mut, "intmix", cfg)
			if !errors.Is(err, cudasass.ErrUnsupportedDisplacedOp) {
				t.Fatalf("EXIT-only kernel err = %v, want ErrUnsupportedDisplacedOp", err)
			}
		})
	})
}
