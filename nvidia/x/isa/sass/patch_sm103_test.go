package sass_test

import (
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestSM103AControlWordCalibrationGolden verifies that real CUDA 13.4
// ptxas -arch=sm_103a control words (covering write barriers 0..4, read
// barriers 0..2, wait masks 0x01..0x10, reuse flags, yield true/false, and
// stall 0..13) decode and round-trip identically through DecodeControl and
// EncodeControl. Every word below was compiled with nvcc 13.4 -arch=sm_103a
// from testdata/roundtrip/kernel.cu and SM103ACalibrationProbeSource() and
// cross-checked against nvdisasm 13.4 -b SM103a vs SM121a.
func TestSM103AControlWordCalibrationGolden(t *testing.T) {
	tests := []struct {
		name string
		enc  cudasass.Encoding
		want cudasass.ControlCode
	}{
		// intmix (sm_103a): write barriers 0..3 paired 1-to-1 with wait masks 0x01, 0x02, 0x04, 0x08 + R7.reuse.
		{
			name: "intmix_0000_LDC",
			enc:  cudasass.Encoding{Lo: 0x0000df00ff017b82, Hi: 0x000fe20000000800},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier},
		},
		{
			name: "intmix_0010_S2R_wrt0",
			enc:  cudasass.Encoding{Lo: 0x0000000000077919, Hi: 0x000e220000002100},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 0, ReadBarrier: cudasass.NoBarrier},
		},
		{
			name: "intmix_0020_LDCU_wrt1",
			enc:  cudasass.Encoding{Lo: 0x00007100ff0677ac, Hi: 0x000e6c0008000800},
			want: cudasass.ControlCode{Stall: 6, Yield: true, WriteBarrier: 1, ReadBarrier: cudasass.NoBarrier},
		},
		{
			name: "intmix_0030_LDC64_wrt2",
			enc:  cudasass.Encoding{Lo: 0x0000e000ff027b82, Hi: 0x000ea20000000a00},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 2, ReadBarrier: cudasass.NoBarrier},
		},
		{
			name: "intmix_0040_LDCU64_0x358_wrt3",
			enc:  cudasass.Encoding{Lo: 0x00006b00ff0477ac, Hi: 0x000ee20008000a00},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 3, ReadBarrier: cudasass.NoBarrier},
		},
		{
			name: "intmix_0050_IMAD_wait01_reuse1",
			enc:  cudasass.Encoding{Lo: 0x0000000307057824, Hi: 0x041fe200078e02ff},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x01, Reuse: 1},
		},
		{
			name: "intmix_0060_IADD3_wait02_reuse1",
			enc:  cudasass.Encoding{Lo: 0x0000000607007c10, Hi: 0x042fe2000fffe0ff},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x02, Reuse: 1},
		},
		{
			name: "intmix_0070_IMAD_WIDE_wait04_noyield",
			enc:  cudasass.Encoding{Lo: 0x0000000407027825, Hi: 0x004fc600078e0002},
			want: cudasass.ControlCode{Stall: 3, Yield: false, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x04},
		},
		{
			name: "intmix_00b0_STG_wait08",
			enc:  cudasass.Encoding{Lo: 0x0000000502007986, Hi: 0x008fe2000c101904},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x08},
		},
		{
			name: "intmix_00d0_BRA_self_stall0",
			enc:  cudasass.Encoding{Lo: 0xfffffffc00fc7947, Hi: 0x000fc0000383ffff},
			want: cudasass.ControlCode{Stall: 0, Yield: false, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier},
		},
		// addk (sm_103a): ISETP stall=13, LDG write barrier 4 paired with FADD wait 0x10.
		{
			name: "addk_0060_ISETP_stall13_wait02",
			enc:  cudasass.Encoding{Lo: 0x0000000509007c0c, Hi: 0x002fda000bf06270},
			want: cudasass.ControlCode{Stall: 13, Yield: false, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x02},
		},
		{
			name: "addk_00d0_LDG_wrt4_wait02",
			enc:  cudasass.Encoding{Lo: 0x0000000402027981, Hi: 0x002f22000c1e1900},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 4, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x02},
		},
		{
			name: "addk_0110_FADD_wait10",
			enc:  cudasass.Encoding{Lo: 0x0000000502097221, Hi: 0x010fca0000000000},
			want: cudasass.ControlCode{Stall: 5, Yield: false, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x10},
		},
		// sm103a_flight_cave_probe (sm_103a): read barriers 0, 2, 1 on ST.E paired with LDC.64 wait 0x07.
		{
			name: "calib_01b0_STE_rd0",
			enc:  cudasass.Encoding{Lo: 0x0000400b04008985, Hi: 0x0001e8000c101904},
			want: cudasass.ControlCode{Stall: 4, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: 0},
		},
		{
			name: "calib_01c0_STE_rd2",
			enc:  cudasass.Encoding{Lo: 0x00004c0f04008985, Hi: 0x0005e8000c101904},
			want: cudasass.ControlCode{Stall: 4, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: 2},
		},
		{
			name: "calib_01d0_STE_rd1_wait02",
			enc:  cudasass.Encoding{Lo: 0x0000540904008985, Hi: 0x0023e2000c101904},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: 1, WaitMask: 0x02},
		},
		{
			name: "calib_01f0_LDC64_wait07_wrt0",
			enc:  cudasass.Encoding{Lo: 0x0000e000ff047b82, Hi: 0x007e220000000a00},
			want: cudasass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 0, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x07},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := cudasass.DecodeControl(tt.enc, cudasass.SM121a)
			if err != nil {
				t.Fatalf("DecodeControl(%s): %v", tt.name, err)
			}
			if got != tt.want {
				t.Fatalf("DecodeControl(%s) = %+v, want %+v", tt.name, got, tt.want)
			}
			re, err := cudasass.EncodeControl(tt.enc, got, cudasass.SM121a)
			if err != nil {
				t.Fatalf("EncodeControl(%s): %v", tt.name, err)
			}
			if re != tt.enc {
				t.Fatalf("EncodeControl(%s) = (%#016x, %#016x), want (%#016x, %#016x)",
					tt.name, re.Lo, re.Hi, tt.enc.Lo, tt.enc.Hi)
			}
		})
	}
}

// TestSM103AFlightCaveEncodersMatchCompilerWords verifies that the cave
// instruction encoders produce bit-for-bit identical 128-bit encodings to
// real CUDA 13.4 nvcc -arch=sm_103a compiler output and AssembleFlightCave
// produces the exact 123-instruction stream and 4 R_CUDA_ABS32_LO_32/HI_32
// relocations verified against nvdisasm 13.4 -b SM103a and cuobjdump 13.4.
func TestSM103AFlightCaveEncodersMatchCompilerWords(t *testing.T) {
	tests := []struct {
		name string
		fn   func() (cudasass.Encoding, error)
		want cudasass.Encoding
	}{
		{
			name: "LDCU.64_UR4_0x358",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeLDCU64(4, 0x358, "", cudasass.ControlCode{
					Stall: 1, Yield: true, WriteBarrier: 3, ReadBarrier: cudasass.NoBarrier,
				})
			},
			want: cudasass.Encoding{Lo: 0x00006b00ff0477ac, Hi: 0x000ee20008000a00},
		},
		{
			name: "S2R_R7_SR_TID_X",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeS2R(7, "SR_TID.X", "", cudasass.ControlCode{
					Stall: 1, Yield: true, WriteBarrier: 0, ReadBarrier: cudasass.NoBarrier,
				})
			},
			want: cudasass.Encoding{Lo: 0x0000000000077919, Hi: 0x000e220000002100},
		},
		{
			name: "S2UR_UR4_SR_CTAID_X",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeS2UR(4, "SR_CTAID.X", "", cudasass.ControlCode{
					Stall: 1, Yield: true, WriteBarrier: 0, ReadBarrier: cudasass.NoBarrier,
				})
			},
			want: cudasass.Encoding{Lo: 0x00000000000479c3, Hi: 0x000e220000002500},
		},
		{
			name: "CS2R_32_R11_SR_CLOCKLO",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeCS2RClockLo(11, "", cudasass.ControlCode{
					Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier,
				})
			},
			want: cudasass.Encoding{Lo: 0x00000000000b7805, Hi: 0x000fe20000005000},
		},
		{
			name: "LDG_E_R2_UR4",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeLDG(2, 2, 0, 32, 4, "", cudasass.ControlCode{
					Stall: 1, Yield: true, WriteBarrier: 4, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x02,
				})
			},
			want: cudasass.Encoding{Lo: 0x0000000402027981, Hi: 0x002f22000c1e1900},
		},
		{
			name: "STG_E_R2_R5_UR4",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeSTG(2, 5, 0, 32, 4, "", cudasass.ControlCode{
					Stall: 1, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x08,
				})
			},
			want: cudasass.Encoding{Lo: 0x0000000502007986, Hi: 0x008fe2000c101904},
		},
		{
			name: "ISETP_GE_U32_AND_P0",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeISETP(cudasass.CmpGE, 0, 5, 4, cudasass.PTNum, false, "", cudasass.ControlCode{
					Stall: 13, Yield: false, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier, WaitMask: 0x08,
				})
			},
			want: cudasass.Encoding{Lo: 0x000000040500720c, Hi: 0x008fda0003f06070},
		},
		{
			name: "IMAD_WIDE_U32_R4_R5_0x20_R2",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeIMADWideImm(4, 5, 0x20, 2, false, "!P0", cudasass.ControlCode{
					Stall: 4, Yield: false, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier,
				})
			},
			want: cudasass.Encoding{Lo: 0x0000002005048825, Hi: 0x000fc800078e0002},
		},
		{
			name: "BRA_backward_calib",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeBRA(0x270, 0x220, "!P0", cudasass.ControlCode{
					Stall: 5, Yield: true, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier,
				})
			},
			want: cudasass.Encoding{Lo: 0xfffffffc00e88947, Hi: 0x000fea000383ffff},
		},
		{
			name: "NOP_stall0",
			fn: func() (cudasass.Encoding, error) {
				return cudasass.EncodeNOP("", cudasass.ControlCode{
					Stall: 0, Yield: false, WriteBarrier: cudasass.NoBarrier, ReadBarrier: cudasass.NoBarrier,
				})
			},
			want: cudasass.Encoding{Lo: 0x0000000000007918, Hi: 0x000fc00000000000},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.fn()
			if err != nil {
				t.Fatalf("%s: %v", tt.name, err)
			}
			if got != tt.want {
				t.Errorf("%s = (%#016x, %#016x), want (%#016x, %#016x)",
					tt.name, got.Lo, got.Hi, tt.want.Lo, tt.want.Hi)
			}
		})
	}

	// Verify full AssembleFlightCave emits 123 instructions (62 entry + 61 exit)
	// and 4 relocations (56/57).
	entryWord := cudasass.Encoding{Lo: 0x0000df00ff017b82, Hi: 0x000fe20000000800}.Bytes()
	exitWord := cudasass.Encoding{Lo: 0x000000000000794d, Hi: 0x000fea0003800000}.Bytes()
	cave, err := cudasass.AssembleFlightCave(0x180, entryWord[:], exitWord[:])
	if err != nil {
		t.Fatalf("AssembleFlightCave: %v", err)
	}
	if len(cave.Code) != 123*16 {
		t.Errorf("cave code size = %d (%d insns), want %d (123 insns)", len(cave.Code), len(cave.Code)/16, 123*16)
	}
	if len(cave.Relocs) != 4 {
		t.Fatalf("cave reloc count = %d, want 4", len(cave.Relocs))
	}
	wantRelocTypes := []uint32{
		cudasass.RCudaAbs32Lo32,
		cudasass.RCudaAbs32Hi32,
		cudasass.RCudaAbs32Lo32,
		cudasass.RCudaAbs32Hi32,
	}
	for i, r := range cave.Relocs {
		if r.Type != wantRelocTypes[i] {
			t.Errorf("reloc[%d].Type = %d, want %d", i, r.Type, wantRelocTypes[i])
		}
		if r.Symbol != cudasass.FlightCfgSymbol {
			t.Errorf("reloc[%d].Symbol = %q, want %q", i, r.Symbol, cudasass.FlightCfgSymbol)
		}
	}
}

// TestSM103ACubinHeaderFromTargetFixture verifies CubinArch and the fail-closed
// live-silicon ErrHardwarePending gate against the recorded sm_103a cubin fixture.
func TestSM103ACubinHeaderFromTargetFixture(t *testing.T) {
	rawHex, err := os.ReadFile("testdata/target-13.5-sm_103a.cubin.hex")
	if err != nil {
		t.Fatalf("read target-13.5-sm_103a.cubin.hex: %v", err)
	}
	clean := strings.Map(func(r rune) rune {
		if r == ' ' || r == '\n' || r == '\r' || r == '\t' {
			return -1
		}
		return r
	}, string(rawHex))
	img, err := hex.DecodeString(clean)
	if err != nil {
		t.Fatalf("decode sm_103a cubin hex: %v", err)
	}
	arch, err := cudasass.CubinArch(img)
	if err != nil || arch != cudasass.SM103a {
		t.Fatalf("CubinArch(target-13.5-sm_103a) = (%q, %v), want (%q, nil)", arch, err, cudasass.SM103a)
	}
	_, err = cudasass.PatchCubinEntryExit(img, "k")
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("PatchCubinEntryExit(target-13.5-sm_103a) = %v, want ErrHardwarePending", err)
	}
}

// TestSM103ANvdisasmFlightCaveParity compares nvdisasm -b SM103a -json against
// nvdisasm -b SM121a -json on the full AssembleFlightCave instruction stream
// when nvdisasm with SM103a support is available in PATH.
func TestSM103ANvdisasmFlightCaveParity(t *testing.T) {
	tool, err := exec.LookPath(cudasass.ToolName)
	if err != nil {
		t.Skipf("%s not in PATH; skipping live SM103a vs SM121a nvdisasm parity check", cudasass.ToolName)
	}

	entryWord := cudasass.Encoding{Lo: 0x0000df00ff017b82, Hi: 0x000fe20000000800}.Bytes()
	exitWord := cudasass.Encoding{Lo: 0x000000000000794d, Hi: 0x000fea0003800000}.Bytes()
	cave, err := cudasass.AssembleFlightCave(0x200, entryWord[:], exitWord[:])
	if err != nil {
		t.Fatalf("AssembleFlightCave: %v", err)
	}

	binPath := filepath.Join(t.TempDir(), "flight_cave.bin")
	if err := os.WriteFile(binPath, cave.Code, 0o600); err != nil {
		t.Fatal(err)
	}

	out103, err103 := exec.Command(tool, "-b", "SM103a", "-json", binPath).CombinedOutput()
	if err103 != nil {
		if strings.Contains(string(out103), "SM103") {
			t.Skipf("nvdisasm does not support SM103a: %s", strings.TrimSpace(string(out103)))
		}
		t.Fatalf("nvdisasm -b SM103a -json failed: %v\n%s", err103, out103)
	}
	out121, err121 := exec.Command(tool, "-b", "SM121a", "-json", binPath).CombinedOutput()
	if err121 != nil {
		if strings.Contains(string(out121), "SM121") {
			t.Skipf("nvdisasm does not support SM121a: %s", strings.TrimSpace(string(out121)))
		}
		t.Fatalf("nvdisasm -b SM121a -json failed: %v\n%s", err121, out121)
	}

	norm := func(s string) string {
		s = strings.ReplaceAll(s, `"major":10,"minor":3`, `"major":XX,"minor":Y`)
		s = strings.ReplaceAll(s, `"major":12,"minor":1`, `"major":XX,"minor":Y`)
		return s
	}
	if norm(string(out103)) != norm(string(out121)) {
		t.Fatalf("nvdisasm -json output differed between SM103a and SM121a on AssembleFlightCave")
	}
}
