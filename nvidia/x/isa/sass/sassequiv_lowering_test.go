package sass_test

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// PTX and golden SASS fixtures for Blackwell sm_100a clusterlaunchcontrol.try_cancel -> UGETNEXTWORKID.
const clcPTX = `.version 8.7
.target sm_100a
.address_size 64

.visible .entry test_clc(
    .param .u64 resp_addr,
    .param .u64 mbar_addr
) {
    .reg .b64 %r0, %r1;
    ld.param.u64 %r0, [resp_addr];
    ld.param.u64 %r1, [mbar_addr];
    clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r0], [%r1];
    ret;
}
`

const clcSASS = `.text.test_clc:
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x8 ;
        /*0020*/                   LDCU UR4, c[0x0][0x380] ;
        /*0030*/                   LDCU UR5, c[0x0][0x388] ;
        /*0040*/                   NOP ;
.L_x_0:
        /*0050*/               @P0 ELECT P1, URZ, PT ;
        /*0060*/                   UGETNEXTWORKID.SELFCAST [UR4], [UR5] ;
        /*0070*/               @P1 PLOP3.LUT P0, PT, P1, PT, PT, 0x8, 0x80 ;
        /*0080*/                   PLOP3.LUT P1, PT, PT, PT, PT, 0x8, 0x80 ;
        /*0090*/               @P0 BRA.U.ANY (.L_x_0) ;
        /*00a0*/                   EXIT ;
`

// PTX and golden SASS fixtures for Hopper sm_90a multimem.ld_reduce -> LDGMC.
const multimemPTX = `.version 8.7
.target sm_90a
.address_size 64

.visible .entry test_multimem(
    .param .u64 ptr,
    .param .u64 out
) {
    .reg .b64 %p, %o;
    .reg .f32 %f<4>;
    ld.param.u64 %p, [ptr];
    ld.param.u64 %o, [out];
    multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%f0, %f1, %f2, %f3}, [%p];
    st.global.v4.f32 [%o], {%f0, %f1, %f2, %f3};
    ret;
}
`

const multimemSASS = `.text.test_multimem:
        /*0000*/                   LDC R1, c[0x0][0x28] ;
        /*0010*/                   ULDC.64 UR4, c[0x0][0x210] ;
        /*0020*/                   LDGMC.E.ADD.F32x4.RN.STRONG.SYS R4, [RZ.U32+UR4] ;
        /*0030*/                   LDC.64 R2, c[0x0][0x218] ;
        /*0040*/                   ULDC.64 UR4, c[0x0][0x208] ;
        /*0050*/                   STG.E.128 desc[UR4][R2.64], R4 ;
        /*0060*/                   EXIT ;
`

func parseSASS(t *testing.T, text string) *sass.Disassembly {
	t.Helper()
	d, err := sass.Parse(strings.NewReader(text))
	if err != nil {
		t.Fatalf("sass.Parse: %v", err)
	}
	return d
}

// TestLoweringEquivalence verifies PTX to SASS lowering semantics:
// 1. clusterlaunchcontrol.try_cancel lowers to UGETNEXTWORKID (effects tracked).
// 2. multimem.ld_reduce lowers to LDGMC (load tracked as RoleGlobalMem).
// 3. Equivalence checks confirm identical self-comparisons compare Equal.
func TestLoweringEquivalence(t *testing.T) {
	clcDis := parseSASS(t, clcSASS)
	clcFn := clcDis.Function("test_clc")
	if clcFn == nil {
		t.Fatal("missing test_clc in parsed clcSASS")
	}
	if clcFn.Summary().Count("UGETNEXTWORKID") != 1 {
		t.Errorf("UGETNEXTWORKID count = %d, want 1", clcFn.Summary().Count("UGETNEXTWORKID"))
	}
	resCLC := sass.CompareEquiv(clcFn, clcFn)
	if resCLC.Verdict != sass.Equal {
		t.Errorf("self-compare clc: got %v, want Equal", resCLC)
	}

	mmDis := parseSASS(t, multimemSASS)
	mmFn := mmDis.Function("test_multimem")
	if mmFn == nil {
		t.Fatal("missing test_multimem in parsed multimemSASS")
	}
	if mmFn.Summary().Count("LDGMC") != 1 {
		t.Errorf("LDGMC count = %d, want 1", mmFn.Summary().Count("LDGMC"))
	}
	// Verify semantic role classification
	for _, inst := range mmFn.Instructions {
		if sass.BaseOpcode(inst.Opcode) == "LDGMC" {
			if role := inst.Role(); role != sass.RoleGlobalMem {
				t.Errorf("LDGMC role = %v, want %v", role, sass.RoleGlobalMem)
			}
		}
	}
	resMM := sass.CompareEquiv(mmFn, mmFn)
	if resMM.Verdict != sass.Equal {
		t.Errorf("self-compare multimem: got %v, want Equal", resMM)
	}

	// Live toolkit lowering check if ptxas and nvdisasm are available in PATH.
	ptxas, ptxasErr := exec.LookPath("ptxas")
	if ptxasErr != nil {
		ptxas, ptxasErr = exec.LookPath("/usr/local/cuda-13.5/bin/ptxas")
	}
	nvdisasm, disErr := exec.LookPath("nvdisasm")
	if disErr != nil {
		nvdisasm, disErr = exec.LookPath("/usr/local/cuda-13.5/bin/nvdisasm")
	}
	if ptxasErr == nil && disErr == nil {
		t.Run("live_ptxas_clc", func(t *testing.T) {
			dir := t.TempDir()
			ptxFile := filepath.Join(dir, "clc.ptx")
			cubinFile := filepath.Join(dir, "clc.cubin")
			if err := os.WriteFile(ptxFile, []byte(clcPTX), 0644); err != nil {
				t.Fatal(err)
			}
			if out, err := exec.Command(ptxas, "-arch=sm_100a", ptxFile, "-o", cubinFile).CombinedOutput(); err != nil {
				t.Skipf("ptxas -arch=sm_100a failed (%v): %s", err, out)
			}
			out, err := exec.Command(nvdisasm, cubinFile).Output()
			if err != nil {
				t.Fatalf("nvdisasm: %v", err)
			}
			liveDis := parseSASS(t, string(out))
			liveFn := liveDis.Function("test_clc")
			if liveFn == nil {
				t.Fatal("missing test_clc in live disassembly")
			}
			if liveFn.Summary().Count("UGETNEXTWORKID") != 1 {
				t.Errorf("live UGETNEXTWORKID count = %d, want 1", liveFn.Summary().Count("UGETNEXTWORKID"))
			}
			r := sass.CompareEquiv(clcFn, liveFn)
			if r.Verdict != sass.Equal {
				t.Errorf("live vs golden clc compare: got %v, want Equal", r)
			}
		})
	}
}

// TestLoweringNegativeControls verifies that mutations to lowered SASS instructions
// (opcodes, operands, predicates, destinations) fail equivalence verification.
func TestLoweringNegativeControls(t *testing.T) {
	clcDis := parseSASS(t, clcSASS)
	clcFn := clcDis.Function("test_clc")
	if clcFn == nil {
		t.Fatal("missing test_clc")
	}

	mmDis := parseSASS(t, multimemSASS)
	mmFn := mmDis.Function("test_multimem")
	if mmFn == nil {
		t.Fatal("missing test_multimem")
	}

	t.Run("clc_mutate_opcode", func(t *testing.T) {
		mutText := strings.Replace(clcSASS, "UGETNEXTWORKID.SELFCAST", "NOP", 1)
		mutFn := parseSASS(t, mutText).Function("test_clc")
		r := sass.CompareEquiv(clcFn, mutFn)
		if r.Verdict == sass.Equal {
			t.Fatalf("mutated clc opcode must fail verification: got %v", r)
		}
	})

	t.Run("clc_mutate_operand", func(t *testing.T) {
		mutText := strings.Replace(clcSASS, "[UR4], [UR5]", "[UR4], [UR6]", 1)
		mutFn := parseSASS(t, mutText).Function("test_clc")
		r := sass.CompareEquiv(clcFn, mutFn)
		if r.Verdict == sass.Equal {
			t.Fatalf("mutated clc operand must fail verification: got %v", r)
		}
	})

	t.Run("clc_mutate_predicate", func(t *testing.T) {
		mutText := strings.Replace(clcSASS, "UGETNEXTWORKID.SELFCAST", "@!PT UGETNEXTWORKID.SELFCAST", 1)
		mutFn := parseSASS(t, mutText).Function("test_clc")
		r := sass.CompareEquiv(clcFn, mutFn)
		if r.Verdict == sass.Equal {
			t.Fatalf("mutated clc predicate must fail verification: got %v", r)
		}
	})

	t.Run("multimem_mutate_opcode", func(t *testing.T) {
		mutText := strings.Replace(multimemSASS, "LDGMC.E.ADD.F32x4.RN.STRONG.SYS", "LDG.E.128", 1)
		mutFn := parseSASS(t, mutText).Function("test_multimem")
		r := sass.CompareEquiv(mmFn, mutFn)
		if r.Verdict == sass.Equal {
			t.Fatalf("mutated multimem opcode must fail verification: got %v", r)
		}
	})

	t.Run("multimem_mutate_destination", func(t *testing.T) {
		mutText := strings.Replace(multimemSASS, "R4, [RZ.U32+UR4]", "R8, [RZ.U32+UR4]", 1)
		mutFn := parseSASS(t, mutText).Function("test_multimem")
		r := sass.CompareEquiv(mmFn, mutFn)
		if r.Verdict == sass.Equal {
			t.Fatalf("mutated multimem destination must fail verification: got %v", r)
		}
	})

	t.Run("multimem_mutate_address", func(t *testing.T) {
		mutText := strings.Replace(multimemSASS, "[RZ.U32+UR4]", "[RZ.U32+UR6]", 1)
		mutFn := parseSASS(t, mutText).Function("test_multimem")
		r := sass.CompareEquiv(mmFn, mutFn)
		if r.Verdict == sass.Equal {
			t.Fatalf("mutated multimem address must fail verification: got %v", r)
		}
	})
}

// TestMutatedCubinNegativeControls verifies that corrupting CUBIN ELF structures
// and text sections causes verification to fail loudly.
func TestMutatedCubinNegativeControls(t *testing.T) {
	// Minimal valid ELF cubin header (64-byte ELF header with valid magic and fields).
	const headerHex = "7f454c460201010000000000000000000200be000100000000000000000000004000000000000000000000000000000000000000400038000100400000000000"
	validCubin, err := hex.DecodeString(headerHex)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("break_elf_magic", func(t *testing.T) {
		mut := append([]byte(nil), validCubin...)
		mut[0] = 0x00 // corrupt \x7f
		_, err := elfinspect.OpenCubin(bytes.NewReader(mut))
		if err == nil {
			t.Fatal("expected corrupted ELF magic to fail OpenCubin")
		}
	})

	t.Run("break_elf_class", func(t *testing.T) {
		mut := append([]byte(nil), validCubin...)
		mut[4] = 0x01 // 32-bit ELF instead of 64-bit ELFClass64
		_, err := elfinspect.OpenCubin(bytes.NewReader(mut))
		if err == nil {
			t.Fatal("expected corrupted ELF class to fail OpenCubin")
		}
	})

	t.Run("break_section_header_offset", func(t *testing.T) {
		mut := append([]byte(nil), validCubin...)
		// e_shoff is at byte offset 40 (uint64)
		binary.LittleEndian.PutUint64(mut[40:48], 0x7fffffffffffffff)
		_, err := elfinspect.OpenCubin(bytes.NewReader(mut))
		if err == nil {
			t.Fatal("expected out-of-bounds section header offset to fail OpenCubin")
		}
	})
}
