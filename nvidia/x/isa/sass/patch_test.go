package sass_test

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"os/exec"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestPatchConfig_ABI(t *testing.T) {
	if cudasass.FlightCfgSize != 16 {
		t.Fatalf("FlightCfgSize = %d, want 16", cudasass.FlightCfgSize)
	}
	if cudasass.FlightCfgSymbol != "__iket_flight_cfg" {
		t.Fatalf("FlightCfgSymbol = %q, want __iket_flight_cfg", cudasass.FlightCfgSymbol)
	}
	if cudasass.FlightModeOff != 0 || cudasass.FlightModeEntryExit != 1 || cudasass.FlightModeFull != 2 {
		t.Fatalf("FlightMode constants mismatch: off=%d, entry_exit=%d, full=%d",
			cudasass.FlightModeOff, cudasass.FlightModeEntryExit, cudasass.FlightModeFull)
	}

	tests := []struct {
		name    string
		cfg     cudasass.PatchConfig
		wantHex string
	}{
		{
			name:    "zero_default",
			cfg:     cudasass.PatchConfig{},
			wantHex: "00000000000000000000000000000000",
		},
		{
			name: "mode1_entry_exit",
			cfg: cudasass.PatchConfig{
				RingPtr: 0x00007fff12345678,
				Mode:    cudasass.FlightModeEntryExit,
				Mask:    0xffffffff,
			},
			wantHex: "78563412ff7f000001000000ffffffff",
		},
		{
			name: "mode2_full",
			cfg: cudasass.PatchConfig{
				RingPtr: 0xdeadbeefcafebabe,
				Mode:    cudasass.FlightModeFull,
				Mask:    0x0000000f,
			},
			wantHex: "bebafecaefbeadde020000000f000000",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := tt.cfg.Bytes()
			if gotHex := hex.EncodeToString(b); gotHex != tt.wantHex {
				t.Errorf("Bytes() hex = %s, want %s", gotHex, tt.wantHex)
			}
			parsed, err := cudasass.ParsePatchConfig(b)
			if err != nil {
				t.Fatalf("ParsePatchConfig() error: %v", err)
			}
			if parsed != tt.cfg {
				t.Errorf("ParsePatchConfig() = %+v, want %+v", parsed, tt.cfg)
			}
		})
	}

	if _, err := cudasass.ParsePatchConfig(make([]byte, 15)); err == nil {
		t.Error("ParsePatchConfig accepted short 15-byte buffer")
	}
}

func TestEncodeBRA_TableDriven(t *testing.T) {
	tests := []struct {
		name      string
		pc        uint64
		target    uint64
		pred      string
		ctrl      cudasass.ControlCode
		wantLo    uint64
		wantHiTop uint64 // bits 32-63 of Hi
	}{
		{
			name:      "self_branch_00d0",
			pc:        0x00d0,
			target:    0x00d0,
			pred:      "",
			ctrl:      cudasass.ControlCode{Stall: 0, Yield: false, WriteBarrier: 7, ReadBarrier: 7, WaitMask: 0},
			wantLo:    0xfffffffc00fc7947,
			wantHiTop: 0x000fc000,
		},
		{
			name:      "forward_branch_00d0_to_0ae0",
			pc:        0x00d0,
			target:    0x0ae0,
			pred:      "!P0",
			ctrl:      cudasass.ControlCode{Stall: 5, Yield: true, WriteBarrier: 7, ReadBarrier: 7, WaitMask: 0},
			wantLo:    0x0000000800808947,
			wantHiTop: 0x000fea00,
		},
		{
			name:      "forward_branch_0130_to_0590",
			pc:        0x0130,
			target:    0x0590,
			pred:      "!P0",
			ctrl:      cudasass.ControlCode{Stall: 5, Yield: true, WriteBarrier: 7, ReadBarrier: 7, WaitMask: 0},
			wantLo:    0x0000000400148947,
			wantHiTop: 0x000fea00,
		},
		{
			name:      "backward_branch_0520_to_01e0",
			pc:        0x0520,
			target:    0x01e0,
			pred:      "P1",
			ctrl:      cudasass.ControlCode{Stall: 6, Yield: true, WriteBarrier: 7, ReadBarrier: 7, WaitMask: 0},
			wantLo:    0xfffffffc002c1947,
			wantHiTop: 0x000fec00,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			enc, err := cudasass.EncodeBRA(tt.pc, tt.target, tt.pred, tt.ctrl)
			if err != nil {
				t.Fatalf("EncodeBRA() error: %v", err)
			}
			if enc.Lo != tt.wantLo {
				t.Errorf("EncodeBRA() Lo = 0x%016x, want 0x%016x", enc.Lo, tt.wantLo)
			}
			gotHiTop := enc.Hi >> 32
			if gotHiTop != tt.wantHiTop {
				t.Errorf("EncodeBRA() Hi[32:64] = 0x%08x, want 0x%08x", gotHiTop, tt.wantHiTop)
			}

			// Verify target recovery via DecodeBranchTarget
			inst := cudasass.Instruction{
				Address:  tt.pc,
				Encoding: enc,
				Opcode:   "BRA",
			}
			recovered, ok := cudasass.DecodeBranchTarget(inst)
			if !ok {
				t.Errorf("DecodeBranchTarget failed for %s", tt.name)
			} else if recovered != tt.target {
				t.Errorf("DecodeBranchTarget = 0x%x, want 0x%x", recovered, tt.target)
			}
		})
	}
}

func TestPatchCubinEntryExit_RoundTrip(t *testing.T) {
	origCubin := readRoundTripCubin(t)

	// Verify original cubin parses and extract baseline facts
	origELF, err := elfinspect.OpenCubin(bytes.NewReader(origCubin))
	if err != nil {
		t.Fatalf("OpenCubin(orig): %v", err)
	}
	defer origELF.Close()

	origKernels, err := elfinspect.Kernels(origELF)
	if err != nil {
		t.Fatalf("Kernels(orig): %v", err)
	}

	tests := []struct {
		kernelName string
		initialCfg cudasass.PatchConfig
	}{
		{
			kernelName: "intmix",
			initialCfg: cudasass.PatchConfig{
				RingPtr: 0x10002000,
				Mode:    cudasass.FlightModeEntryExit,
				Mask:    0x1,
			},
		},
		{
			kernelName: "addk",
			initialCfg: cudasass.PatchConfig{
				RingPtr: 0x20004000,
				Mode:    cudasass.FlightModeOff,
				Mask:    0xff,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.kernelName, func(t *testing.T) {
			// Find original kernel facts
			var origKernel *elfinspect.Kernel
			for i := range origKernels {
				if origKernels[i].Name == tt.kernelName {
					origKernel = &origKernels[i]
					break
				}
			}
			if origKernel == nil {
				t.Fatalf("kernel %s not in fixture", tt.kernelName)
			}

			// Read original .nv.constant0 section data
			c0Name := ".nv.constant0." + tt.kernelName
			c0Sec := origELF.Section(c0Name)
			if c0Sec == nil {
				t.Fatalf("missing section %s", c0Name)
			}
			origC0Data, err := c0Sec.Data()
			if err != nil {
				t.Fatalf("read %s: %v", c0Name, err)
			}

			// Execute genuine patch
			patched, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, tt.kernelName, tt.initialCfg)
			if err != nil {
				t.Fatalf("PatchCubinEntryExit(%s): %v", tt.kernelName, err)
			}

			// 1. Verify patched image parses as ELF
			f, err := elfinspect.OpenCubin(bytes.NewReader(patched))
			if err != nil {
				t.Fatalf("OpenCubin(patched): %v", err)
			}
			defer f.Close()

			// 2. Verify .nv.constant0 kernel launch parameters remain untouched
			patchedC0 := f.Section(c0Name)
			if patchedC0 == nil {
				t.Fatalf("patched image missing %s", c0Name)
			}
			patchedC0Data, err := patchedC0.Data()
			if err != nil {
				t.Fatalf("read patched %s: %v", c0Name, err)
			}
			if !bytes.Equal(patchedC0Data, origC0Data) {
				t.Errorf(".nv.constant0 was mutated! Lengths: orig=%d, patched=%d", len(origC0Data), len(patchedC0Data))
			}

			// 3. Verify .nv.global exists and contains __iket_flight_cfg
			globalSec := f.Section(cudasass.GlobalSection)
			if globalSec == nil {
				t.Fatalf("patched image missing section %s", cudasass.GlobalSection)
			}
			if globalSec.Flags&elf.SHF_ALLOC == 0 || globalSec.Flags&elf.SHF_WRITE == 0 {
				t.Errorf("%s flags = %v, want SHF_ALLOC|SHF_WRITE", cudasass.GlobalSection, globalSec.Flags)
			}

			// 4. Verify ReadFlightConfig matches initialCfg
			readCfg, err := cudasass.ReadFlightConfig(patched)
			if err != nil {
				t.Fatalf("ReadFlightConfig: %v", err)
			}
			if readCfg != tt.initialCfg {
				t.Errorf("ReadFlightConfig = %+v, want %+v", readCfg, tt.initialCfg)
			}

			// 5. Verify live toggling via WriteFlightConfig
			newCfg := cudasass.PatchConfig{
				RingPtr: 0x99998888,
				Mode:    cudasass.FlightModeOff,
				Mask:    0x42,
			}
			updated, err := cudasass.WriteFlightConfig(patched, newCfg)
			if err != nil {
				t.Fatalf("WriteFlightConfig: %v", err)
			}
			readUpdatedCfg, err := cudasass.ReadFlightConfig(updated)
			if err != nil {
				t.Fatalf("ReadFlightConfig(updated): %v", err)
			}
			if readUpdatedCfg != newCfg {
				t.Errorf("live config update failed: got %+v, want %+v", readUpdatedCfg, newCfg)
			}

			// 6. Verify .nv.info AttrRegCount updated
			ks, err := elfinspect.Kernels(f)
			if err != nil {
				t.Fatalf("Kernels(patched): %v", err)
			}
			var patchedKernel *elfinspect.Kernel
			for i := range ks {
				if ks[i].Name == tt.kernelName {
					patchedKernel = &ks[i]
					break
				}
			}
			if patchedKernel == nil {
				t.Fatalf("patched kernel %s not found in Kernels()", tt.kernelName)
			}
			if patchedKernel.Registers <= origKernel.Registers {
				t.Errorf("patched kernel registers = %d, want > orig (%d)", patchedKernel.Registers, origKernel.Registers)
			}
			if patchedKernel.ParamBytes != origKernel.ParamBytes {
				t.Errorf("kernel ParamBytes changed: %d -> %d", origKernel.ParamBytes, patchedKernel.ParamBytes)
			}

			// 7. Verify text section has entry BRA trampoline
			textSec := f.Section(cudasass.TextSectionName(tt.kernelName))
			if textSec == nil {
				t.Fatalf("patched image missing %s", cudasass.TextSectionName(tt.kernelName))
			}
			textData, err := textSec.Data()
			if err != nil {
				t.Fatalf("read patched text: %v", err)
			}
			if len(textData) <= 128 {
				t.Fatalf("patched text size %d not expanded", len(textData))
			}
			entryLo := cudasass.Encoding{
				Lo: binary.LittleEndian.Uint64(textData[0:8]),
				Hi: binary.LittleEndian.Uint64(textData[8:16]),
			}
			if entryLo.Lo&0xfff != 0x947 { // BRA opcode
				t.Errorf("entry instruction opcode is not BRA: 0x%016x", entryLo.Lo)
			}

			// 8. nvdisasm round-trip test
			tool, err := exec.LookPath(cudasass.ToolName)
			if err != nil {
				t.Logf("%s not in PATH; skipping live nvdisasm subprocess call (pure-Go ELF/SASS checks passed)", cudasass.ToolName)
				return
			}

			d := cudasass.Disassembler{Path: tool}
			out, err := d.Disassemble(context.Background(), patched, cudasass.Options{
				PrintCode: true,
				PrintHex:  true,
			})
			if err != nil {
				t.Fatalf("nvdisasm failed on patched cubin: %v\nstderr: %s", err, out.Stderr)
			}
			if !strings.Contains(string(out.Stdout), tt.kernelName) {
				t.Errorf("nvdisasm stdout missing %s\n%s", tt.kernelName, out.Stdout)
			}
			if !strings.Contains(string(out.Stdout), "BRA") {
				t.Errorf("nvdisasm stdout missing BRA trampoline\n%s", out.Stdout)
			}
			t.Logf("nvdisasm disassembled patched %s cleanly with zero errors", tt.kernelName)
		})
	}
}

func TestPatchCubinEntryExit_InvalidCases(t *testing.T) {
	origCubin := readRoundTripCubin(t)

	// Missing kernel section
	if _, err := cudasass.PatchCubinEntryExit(origCubin, "nonexistent_kernel"); !errors.Is(err, cudasass.ErrTextSectionAbsent) {
		t.Errorf("PatchCubinEntryExit(nonexistent) = %v, want ErrTextSectionAbsent", err)
	}

	// Truncated image
	if _, err := cudasass.PatchCubinEntryExit(origCubin[:32], "intmix"); err == nil {
		t.Error("PatchCubinEntryExit accepted truncated 32-byte header")
	}

	// Non-ELF
	if _, err := cudasass.PatchCubinEntryExit([]byte("not an elf binary at all"), "intmix"); err == nil {
		t.Error("PatchCubinEntryExit accepted invalid magic")
	}
}

func TestPatchCubinEntryExit_MultiExitAndValidation(t *testing.T) {
	origCubin := readRoundTripCubin(t)

	// 1. Multi-EXIT coverage on addk (which has @P0 EXIT at 0x70 and EXIT at 0x130).
	patched, err := cudasass.PatchCubinEntryExit(origCubin, "addk")
	if err != nil {
		t.Fatalf("PatchCubinEntryExit(addk): %v", err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(patched))
	if err != nil {
		t.Fatalf("OpenCubin(patched): %v", err)
	}
	defer f.Close()

	textSec := f.Section(cudasass.TextSectionName("addk"))
	textData, err := textSec.Data()
	if err != nil {
		t.Fatalf("read .text.addk: %v", err)
	}
	for _, exitOff := range []uint64{0x70, 0x130} {
		lo := binary.LittleEndian.Uint64(textData[exitOff : exitOff+8])
		if lo&0xfff != 0x947 {
			t.Errorf("addk offset %#x opcode = %#03x, want BRA (0x947)", exitOff, lo&0xfff)
		}
	}

	// Verify EIATTR_EXIT_INSTR_OFFSETS in .nv.info.addk has 2 updated offsets pointing to EXIT.
	infoSec := f.Section(".nv.info.addk")
	if infoSec == nil {
		t.Fatal("missing .nv.info.addk")
	}
	infoData, err := infoSec.Data()
	if err != nil {
		t.Fatalf("read .nv.info.addk: %v", err)
	}
	recs, err := elfinspect.NVInfoRecords(infoData)
	if err != nil {
		t.Fatalf("NVInfoRecords: %v", err)
	}
	var updatedExits []uint32
	for _, r := range recs {
		if r.Attr == 0x1c && r.Format == elfinspect.FormatSVal {
			for off := 0; off+4 <= len(r.Value); off += 4 {
				updatedExits = append(updatedExits, binary.LittleEndian.Uint32(r.Value[off:off+4]))
			}
		}
	}
	if len(updatedExits) != 2 {
		t.Fatalf("updated EIATTR_EXIT_INSTR_OFFSETS count = %d, want 2 (%v)", len(updatedExits), updatedExits)
	}
	for i, off := range updatedExits {
		if int(off)+16 > len(textData) {
			t.Fatalf("exit[%d] offset %#x out of range (%d)", i, off, len(textData))
		}
		lo := binary.LittleEndian.Uint64(textData[off : off+8])
		if lo&0xfff != 0x94d {
			t.Errorf("exit[%d] at %#x opcode = %#03x, want EXIT (0x94d)", i, off, lo&0xfff)
		}
	}

	// 2. Scoreboard pairing check on cave S2R instruction.
	origELF, err := elfinspect.OpenCubin(bytes.NewReader(origCubin))
	if err != nil {
		t.Fatalf("OpenCubin(orig): %v", err)
	}
	defer origELF.Close()
	origTextLen := uint64(origELF.Section(cudasass.TextSectionName("addk")).Size)
	foundS2R := false
	for off := origTextLen; off+16 <= uint64(len(textData)); off += 16 {
		lo := binary.LittleEndian.Uint64(textData[off : off+8])
		op := lo & 0xfff
		if op == 0x919 || op == 0x805 || op == 0x9c3 {
			foundS2R = true
			enc := cudasass.Encoding{Lo: lo, Hi: binary.LittleEndian.Uint64(textData[off+8 : off+16])}
			ctrl, err := cudasass.DecodeControl(enc, cudasass.SM121a)
			if err != nil {
				t.Fatalf("DecodeControl(cave S2R at %#x): %v", off, err)
			}
			if ctrl.WriteBarrier == cudasass.NoBarrier {
				t.Errorf("cave S2R at %#x WriteBarrier = %d (NoBarrier), want valid barrier index", off, ctrl.WriteBarrier)
			}
		}
	}
	if !foundS2R {
		t.Error("expected at least one S2R instruction in appended cave")
	}

	// 3. Displaced entry validation refusals.
	origTextSec := origELF.Section(cudasass.TextSectionName("intmix"))
	intmixFileOff := origTextSec.Offset

	// 3a. PC-relative BRA at entry -> ErrDisplacedPCRelative
	mutPCRel := append([]byte(nil), origCubin...)
	braEnc, err := cudasass.EncodeBRA(0, 0x20, "", cudasass.ControlCode{Stall: 1, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier})
	if err != nil {
		t.Fatalf("EncodeBRA: %v", err)
	}
	braBytes := braEnc.Bytes()
	copy(mutPCRel[intmixFileOff:intmixFileOff+16], braBytes[:])
	if _, err := cudasass.PatchCubinEntryExit(mutPCRel, "intmix"); !errors.Is(err, cudasass.ErrDisplacedPCRelative) {
		t.Errorf("PC-relative entry err = %v, want ErrDisplacedPCRelative", err)
	}

	// 3b. Unsupported opcode at entry -> ErrUnsupportedDisplacedOp
	mutUnsupported := append([]byte(nil), origCubin...)
	binary.LittleEndian.PutUint64(mutUnsupported[intmixFileOff:intmixFileOff+8], 0xdead000000000fff)
	if _, err := cudasass.PatchCubinEntryExit(mutUnsupported, "intmix"); !errors.Is(err, cudasass.ErrUnsupportedDisplacedOp) {
		t.Errorf("unsupported entry opcode err = %v, want ErrUnsupportedDisplacedOp", err)
	}

	// 3c. Pre-entry WaitMask != 0 -> ErrDisplacedWaitBarrier
	mutWait := append([]byte(nil), origCubin...)
	entryEnc := cudasass.Encoding{
		Lo: binary.LittleEndian.Uint64(mutWait[intmixFileOff : intmixFileOff+8]),
		Hi: binary.LittleEndian.Uint64(mutWait[intmixFileOff+8 : intmixFileOff+16]),
	}
	ctrl, err := cudasass.DecodeControl(entryEnc, cudasass.SM121a)
	if err != nil {
		t.Fatalf("DecodeControl(entry): %v", err)
	}
	ctrl.WaitMask = 0x1
	waitEnc, err := cudasass.EncodeControl(entryEnc, ctrl, cudasass.SM121a)
	if err != nil {
		t.Fatalf("EncodeControl(entry): %v", err)
	}
	waitBytes := waitEnc.Bytes()
	copy(mutWait[intmixFileOff:intmixFileOff+16], waitBytes[:])
	if _, err := cudasass.PatchCubinEntryExit(mutWait, "intmix"); !errors.Is(err, cudasass.ErrDisplacedWaitBarrier) {
		t.Errorf("entry WaitMask!=0 err = %v, want ErrDisplacedWaitBarrier", err)
	}

	// 4. Register limit refusal (AttrRegCount == 255 -> ErrRegCountExceeded).
	mutReg := append([]byte(nil), origCubin...)
	nvInfoSec := origELF.Section(".nv.info")
	nvInfoData, err := nvInfoSec.Data()
	if err != nil {
		t.Fatalf("read .nv.info: %v", err)
	}
	// Find intmix's AttrRegCount value (10) in .nv.info and set it to 255.
	patchedReg := false
	for off := 0; off+12 <= len(nvInfoData); off++ {
		if nvInfoData[off] == elfinspect.FormatSVal && nvInfoData[off+1] == elfinspect.AttrRegCount &&
			binary.LittleEndian.Uint16(nvInfoData[off+2:off+4]) == 8 &&
			binary.LittleEndian.Uint32(nvInfoData[off+8:off+12]) == 10 {
			binary.LittleEndian.PutUint32(mutReg[nvInfoSec.Offset+uint64(off+8):nvInfoSec.Offset+uint64(off+12)], 255)
			patchedReg = true
			break
		}
	}
	if !patchedReg {
		t.Fatal("failed to locate intmix AttrRegCount=10 in .nv.info")
	}
	if _, err := cudasass.PatchCubinEntryExit(mutReg, "intmix"); !errors.Is(err, cudasass.ErrRegCountExceeded) {
		t.Errorf("reg count=255 err = %v, want ErrRegCountExceeded", err)
	}
}

func TestPatchCubinEntryExitWithConfig_RejectsFlightModeFull(t *testing.T) {
	origCubin := readRoundTripCubin(t)
	_, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, "addk", cudasass.PatchConfig{
		RingPtr: 0x20004000,
		Mode:    cudasass.FlightModeFull,
		Mask:    0xff,
	})
	if !errors.Is(err, cudasass.ErrUnsupportedFlightMode) {
		t.Fatalf("PatchCubinEntryExitWithConfig(FlightModeFull) err = %v, want ErrUnsupportedFlightMode", err)
	}
}
