package sass_test

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func cloneCubinWithSM(t *testing.T, abiVersion uint8, flags uint32) []byte {
	t.Helper()
	img := bytes.Clone(readRoundTripCubin(t))
	if len(img) < 52 {
		t.Fatalf("fixture cubin too short: %d", len(img))
	}
	img[elf.EI_ABIVERSION] = abiVersion
	binary.LittleEndian.PutUint32(img[48:52], flags)
	return img
}

func TestCheckPatchCubinArch(t *testing.T) {
	if err := cudasass.CheckPatchCubinArch(cudasass.SM121a); err != nil {
		t.Fatalf("CheckPatchCubinArch(SM121a) = %v, want nil", err)
	}
	if gaps := cudasass.PatchCubinArchGaps(cudasass.SM121a); len(gaps) != 0 {
		t.Errorf("PatchCubinArchGaps(SM121a) = %v, want empty", gaps)
	}

	for _, arch := range []cudasass.Arch{"sm_103", cudasass.SM103a, "sm_103a", "gb300"} {
		err := cudasass.CheckPatchCubinArch(arch)
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Errorf("CheckPatchCubinArch(%q) = %v, want ErrHardwarePending", arch, err)
		}
		if err != nil && !strings.Contains(err.Error(), "sm_103a silicon") {
			t.Errorf("CheckPatchCubinArch(%q) error %q should document live sm_103a silicon qualification gap", arch, err.Error())
		}
		gaps := cudasass.PatchCubinArchGaps(arch)
		if len(gaps) != 1 {
			t.Errorf("PatchCubinArchGaps(%q) returned %d gaps (%v), want 1 remaining live-silicon gap", arch, len(gaps), gaps)
		}
		joined := strings.Join(gaps, "\n")
		for _, wantSub := range []string{"live sm_103a silicon execution", "cuModuleLoadData", "R_CUDA_ABS32_LO_32/HI_32"} {
			if !strings.Contains(joined, wantSub) {
				t.Errorf("PatchCubinArchGaps(%q) missing expected gap %q in:\n%s", arch, wantSub, joined)
			}
		}
		for _, verifiedSub := range []string{"0x358", "displaced-entry opcode allowlist", "DecodeControl/EncodeControl", "isaTableSM103", "RCudaAbs32Lo32=56"} {
			if strings.Contains(joined, verifiedSub) {
				t.Errorf("PatchCubinArchGaps(%q) still lists already-verified item %q in:\n%s", arch, verifiedSub, joined)
			}
		}
	}

	if err := cudasass.CheckPatchCubinArch("sm_250"); !errors.Is(err, cuda.ErrUnsupported) {
		t.Errorf("CheckPatchCubinArch(sm_250) = %v, want ErrUnsupported", err)
	}
}

func TestPatchCubinEntryExit_ArchGate(t *testing.T) {
	t.Run("sm_121a_abi8_succeeds", func(t *testing.T) {
		img := cloneCubinWithSM(t, 8, 121<<8)
		arch, err := cudasass.CubinArch(img)
		if err != nil || arch != cudasass.SM121a {
			t.Fatalf("CubinArch = (%q, %v), want (%q, nil)", arch, err, cudasass.SM121a)
		}
		patched, err := cudasass.PatchCubinEntryExit(img, "intmix")
		if err != nil {
			t.Fatalf("PatchCubinEntryExit(sm_121a) unexpected err: %v", err)
		}
		if len(patched) <= len(img) {
			t.Errorf("patched cubin len %d <= original %d", len(patched), len(img))
		}
	})

	t.Run("sm_103a_abi8_fails_closed_pending", func(t *testing.T) {
		img := cloneCubinWithSM(t, 8, 103<<8)
		arch, err := cudasass.CubinArch(img)
		if err != nil || arch != cudasass.SM103a {
			t.Fatalf("CubinArch = (%q, %v), want (%q, nil)", arch, err, cudasass.SM103a)
		}
		_, err = cudasass.PatchCubinEntryExit(img, "intmix")
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("PatchCubinEntryExit(sm_103a) err = %v, want ErrHardwarePending", err)
		}
	})

	t.Run("sm_103_legacy_abi_fails_closed_pending", func(t *testing.T) {
		img := cloneCubinWithSM(t, 7, 103)
		_, err := cudasass.PatchCubinEntryExit(img, "intmix")
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("PatchCubinEntryExit(sm_103 legacy) err = %v, want ErrHardwarePending", err)
		}
	})

	t.Run("unknown_sm_fails_closed_unsupported", func(t *testing.T) {
		img := cloneCubinWithSM(t, 8, 250<<8)
		_, err := cudasass.PatchCubinEntryExit(img, "intmix")
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("PatchCubinEntryExit(sm_250) err = %v, want ErrUnsupported", err)
		}
	})
}

func TestSM103APrologueAndConstantOffsetFromFixture(t *testing.T) {
	f, err := os.Open("testdata/mnemonics/sm_103a.sass")
	if err != nil {
		t.Fatalf("open sm_103a fixture: %v", err)
	}
	defer f.Close()

	dis, err := cudasass.Parse(f)
	if err != nil {
		t.Fatalf("Parse(sm_103a.sass): %v", err)
	}
	if dis.Target != string(cudasass.SM103a) {
		t.Fatalf("fixture target = %q, want %q", dis.Target, cudasass.SM103a)
	}
	fn := dis.Function("mnemonic_probe")
	if fn == nil {
		t.Fatal("fixture missing function mnemonic_probe")
	}

	// 1. Verify .nv.constant0 global descriptor load LDCU.64 UR4, c[0x0][0x358].
	foundConstDesc := false
	for _, inst := range fn.Instructions {
		if inst.Opcode == "LDCU.64" && strings.TrimSpace(inst.Operands) == "UR4, c[0x0][0x358]" {
			foundConstDesc = true
			break
		}
	}
	if !foundConstDesc {
		t.Error("sm_103a fixture missing LDCU.64 UR4, c[0x0][0x358] global memory descriptor load")
	}

	// 2. Verify entry prologue opcodes (LDC, S2R, LDC.64, LDCU.64) appear and
	// are permitted by the displaced-entry allowlist.
	wantPrologue := []string{"LDC", "S2R", "LDC.64", "LDCU.64"}
	if len(fn.Instructions) < len(wantPrologue) {
		t.Fatalf("mnemonic_probe has %d instructions, want >= %d", len(fn.Instructions), len(wantPrologue))
	}
	for i, wantOp := range wantPrologue {
		gotOp := fn.Instructions[i].Opcode
		if gotOp != wantOp {
			t.Errorf("prologue[%d] opcode = %q, want %q", i, gotOp, wantOp)
		}
		if !cudasass.AllowedDisplacedEntryOpcode(gotOp) {
			t.Errorf("AllowedDisplacedEntryOpcode(%q) = false, want true", gotOp)
		}
	}
	for _, disallowed := range []string{"BRA", "EXIT", "STG.E"} {
		if cudasass.AllowedDisplacedEntryOpcode(disallowed) {
			t.Errorf("AllowedDisplacedEntryOpcode(%q) = true, want false", disallowed)
		}
	}

	// 3. Verify MnemonicsFor(SM103a) returns ACQBULK / PREEXIT / LDG.E.CONSTANT
	// and each appears in the fixture.
	m, err := cudasass.MnemonicsFor(cudasass.SM103a)
	if err != nil {
		t.Fatalf("MnemonicsFor(SM103a): %v", err)
	}
	if m.Wait != "ACQBULK" || m.Trigger != "PREEXIT" || m.NCLoad != "LDG.E.CONSTANT" {
		t.Fatalf("MnemonicsFor(SM103a) = %+v, want Wait=ACQBULK Trigger=PREEXIT NCLoad=LDG.E.CONSTANT", m)
	}
	for _, wantMnem := range []string{m.Wait, m.Trigger, m.NCLoad} {
		found := false
		for _, inst := range fn.Instructions {
			if cudasass.Matches(inst.Opcode, wantMnem) {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("sm_103a fixture missing instruction matching %q", wantMnem)
		}
	}
}

func TestSM103ACalibrationProbeSource(t *testing.T) {
	src := cudasass.SM103ACalibrationProbeSource()
	if strings.TrimSpace(src) == "" {
		t.Fatal("SM103ACalibrationProbeSource returned empty source")
	}
	if strings.Contains(src, "#include") {
		t.Error("calibration probe should be self-contained without #include directives")
	}

	// Must cover all 3 calibration commands/targets and the 13 trampoline instructions.
	wantSubstrings := []string{
		"nvcc -arch=sm_103a -cubin",
		"nvdisasm -b SM103a -json",
		"readelf -rW",
		"__device__ FlightCfg " + cudasass.FlightCfgSymbol,
		`extern "C" __global__ void sm103a_flight_cave_probe`,
		"threadIdx.x",
		"blockIdx.x",
		"%%clock",
		"atomicAdd",
		"if (mode == 0u)",
		"if (idx < cap)",
		"* 32ull",
		"BRA",
		"NOP",
		"EXIT",
		"LDCU.64",
		"UMOV",
		"MOV",
		"LDG.E",
		"STG.E",
		"ISETP",
		"ATOMG.E.ADD",
		"IMAD.WIDE",
		"CS2R",
		"S2UR",
	}
	for _, sub := range wantSubstrings {
		if !strings.Contains(src, sub) {
			t.Errorf("SM103ACalibrationProbeSource missing %q", sub)
		}
	}

	// Confirm the remaining sm_103a gap is narrowed to live silicon execution and fails closed.
	if gaps := cudasass.PatchCubinArchGaps(cudasass.SM103a); len(gaps) != 1 {
		t.Errorf("PatchCubinArchGaps(SM103a) has %d gaps, want 1", len(gaps))
	}
}
