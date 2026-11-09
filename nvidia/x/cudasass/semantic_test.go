package cudasass

import (
	"errors"
	"strings"
	"testing"
)

func TestClassifyRole(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  InstructionRole
	}{
		{name: "LDL bare", input: "LDL", want: RoleLocalMem},
		{name: "LDL.E.64", input: "LDL.E.64", want: RoleLocalMem},
		{name: "STL bare", input: "STL", want: RoleLocalMem},
		{name: "STL.E.128", input: "STL.E.128", want: RoleLocalMem},
		{name: "LDLK", input: "LDLK", want: RoleLocalMem},
		{name: "LDLK.E", input: "LDLK.E", want: RoleLocalMem},
		{name: "STLK", input: "STLK", want: RoleLocalMem},
		{name: "STLK.E", input: "STLK.E", want: RoleLocalMem},
		{name: "LD.LOCAL", input: "LD.E.LOCAL", want: RoleLocalMem},
		{name: "ST.LOCAL", input: "ST.E.LOCAL", want: RoleLocalMem},
		{name: "full SASS line STL", input: "/*0040*/ @P0 STL.E [R1+0x10], R2 ;", want: RoleLocalMem},
		{name: "full SASS line LDLK", input: "/*0050*/ LDLK R4, [R1+0x20] ;", want: RoleLocalMem},

		{name: "LDG", input: "LDG.E.128", want: RoleGlobalMem},
		{name: "STG", input: "STG.E.64", want: RoleGlobalMem},
		{name: "LDGSTS", input: "LDGSTS.E.BYPASS.128", want: RoleGlobalMem},
		{name: "RED", input: "RED.E.ADD.F32.FTZ.RN", want: RoleGlobalMem},
		{name: "ATOM", input: "ATOM.E.ADD.U32", want: RoleGlobalMem},
		{name: "ATOMG", input: "ATOMG.E.CAS", want: RoleGlobalMem},
		{name: "full SASS line LDG", input: "/*0020*/ LDG.E.128 R8, [R2.64] ;", want: RoleGlobalMem},

		{name: "LDS", input: "LDS.U.128", want: RoleSharedMem},
		{name: "STS", input: "STS.64", want: RoleSharedMem},
		{name: "LDSM", input: "LDSM.16.M88.4", want: RoleSharedMem},
		{name: "LDMATRIX", input: "LDMATRIX.SYNC.ALIGNED.M8N8.X4.B16", want: RoleSharedMem},
		{name: "STMATRIX", input: "STMATRIX.SYNC.ALIGNED.M8N8.X2.B16", want: RoleSharedMem},

		{name: "LDC", input: "LDC.64", want: RoleConstantMem},
		{name: "ULDC", input: "ULDC.64", want: RoleConstantMem},

		{name: "HMMA", input: "HMMA.16816.F32", want: RoleTensorMMA},
		{name: "IMMA", input: "IMMA.16832.S32", want: RoleTensorMMA},
		{name: "QMMA", input: "QMMA.16832.F32.E4M3.E4M3", want: RoleTensorMMA},
		{name: "WGMMA", input: "WGMMA.MMA_ASYNC", want: RoleTensorMMA},

		{name: "BAR.SYNC", input: "BAR.SYNC", want: RoleBarrier},
		{name: "DEPBAR", input: "DEPBAR.LE", want: RoleBarrier},
		{name: "MEMBAR", input: "MEMBAR.CTA", want: RoleBarrier},

		{name: "BRA", input: "BRA", want: RoleBranch},
		{name: "EXIT", input: "EXIT", want: RoleBranch},

		{name: "FFMA", input: "FFMA", want: RoleALU},
		{name: "IADD3", input: "IADD3", want: RoleALU},
		{name: "NOP", input: "NOP", want: RoleUnknown},
		{name: "empty", input: "", want: RoleUnknown},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := ClassifyRole(tc.input)
			if got != tc.want {
				t.Fatalf("ClassifyRole(%q) = %q, want %q", tc.input, got, tc.want)
			}
		})
	}
}

func TestInstructionRoleSpillSeparation(t *testing.T) {
	// Mutant test: local memory opcodes (LDL, STL, LDLK, STLK) must NEVER be
	// classified as RoleGlobalMem, and global memory opcodes (LDG, STG, LDGSTS,
	// RED, ATOM, ATOMG) must NEVER be classified as RoleLocalMem.
	for _, localOp := range []string{"LDL", "STL", "LDLK", "STLK", "LDL.E.64", "STL.E.128"} {
		inst := Instruction{Opcode: localOp}
		if got := inst.Role(); got != RoleLocalMem {
			t.Fatalf("Instruction{Opcode: %q}.Role() = %q, want %q", localOp, got, RoleLocalMem)
		}
		if inst.Role() == RoleGlobalMem {
			t.Fatalf("local spill opcode %q misclassified as RoleGlobalMem", localOp)
		}
	}
	for _, globalOp := range []string{"LDG", "STG", "LDGSTS", "RED", "ATOM", "ATOMG"} {
		inst := Instruction{Opcode: globalOp}
		if got := inst.Role(); got != RoleGlobalMem {
			t.Fatalf("Instruction{Opcode: %q}.Role() = %q, want %q", globalOp, got, RoleGlobalMem)
		}
		if inst.Role() == RoleLocalMem {
			t.Fatalf("global memory opcode %q misclassified as RoleLocalMem", globalOp)
		}
	}
}

func TestProveDisassemblyCatchesLDLKAndSTLKSpills(t *testing.T) {
	const listing = `
	.headerflags	@"EF_CUDA_SM90"
	.section	.text.spill_kernel,"ax",@progbits
.text.spill_kernel:
	/*0000*/                   MOV R1, c[0x0][0x28] ;
	/*0010*/                   STLK [R1+0x10], R2 ;
	/*0020*/                   LDLK R3, [R1+0x10] ;
	/*0030*/                   EXIT ;
`
	d, err := Parse(strings.NewReader(listing))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	reports, err := ProveDisassembly(d, nil, CubinConstraint{ForbidSpills: true, MaxRedundantWaits: -1})
	if !errors.Is(err, ErrConstraint) {
		t.Fatalf("ProveDisassembly err = %v, want ErrConstraint", err)
	}
	if len(reports) != 1 {
		t.Fatalf("len(reports) = %d, want 1", len(reports))
	}
	if reports[0].STL != 1 || reports[0].LDL != 1 {
		t.Fatalf("reports[0] STL=%d LDL=%d, want STL=1 LDL=1", reports[0].STL, reports[0].LDL)
	}
}
