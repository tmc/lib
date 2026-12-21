package sass

import (
	"errors"
	"testing"
)

func redteamParseListing(t *testing.T, name, body string) *Function {
	t.Helper()
	text := "\t.section\t.text." + name + ",\"ax\",@progbits\n" + name + ":\n.text." + name + ":\n" + body
	d, err := ParseString(text)
	if err != nil {
		t.Fatalf("parse %s: %v", name, err)
	}
	fn := d.Function(name)
	if fn == nil || len(fn.Instructions) == 0 {
		t.Fatalf("listing for %s parsed to no instructions", name)
	}
	return fn
}

// TestRedTeamSharedBounds runs 24 adversarial OOB SASS cases against
// CheckSharedBounds. Every case MUST fail closed (no SharedInBounds on any
// OOB/invalid access; ErrDegenerate counts as fail-closed for indirect BRX).
func TestRedTeamSharedBounds(t *testing.T) {
	type check struct {
		name            string
		body            string
		lim             SharedLimit
		allowDegenerate bool
		wantMinAccess   int // minimum number of accesses expected when err == nil
	}

	cases := []check{
		// --- Cases 1–4: The 4 proven 3b41a90da0 BLOCKER reproducers ---
		{
			name: "01_vimnmx_u32_src1_const_collision",
			body: `
        /*0000*/                   LDG.E R9, [R8.64] ;
        /*0010*/                   VIMNMX.U32 R4, R9, 0x10000, PT ;
        /*0020*/                   LDG.E R9, [R10.64] ;
        /*0030*/                   VIMNMX.U32 R5, R9, 0x10000, PT ;
        /*0040*/                   IADD3 R6, R4, -R5, RZ ;
        /*0050*/                   STS [R6], RZ ;
        /*0060*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "02_vimnmx_u32_src0_const_collision",
			body: `
        /*0000*/                   LDG.E R9, [R8.64] ;
        /*0010*/                   VIMNMX.U32 R4, 0x10000, R9, PT ;
        /*0020*/                   LDG.E R9, [R10.64] ;
        /*0030*/                   VIMNMX.U32 R5, 0x10000, R9, PT ;
        /*0040*/                   IADD3 R6, R4, -R5, RZ ;
        /*0050*/                   STS [R6], RZ ;
        /*0060*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "03_underguard_int64_end_wrap",
			body: `
        /*0000*/                   S2R R0, SR_TID.Y ;
        /*0010*/                   MOV R1, 0x1 ;
        /*0020*/                   IMAD R0, R0, 0x7fffffff, R1 ;
        /*0030*/                   LDG.E R13, [R8.64] ;
        /*0040*/                   ISETP.GT.U32.AND P0, PT, R13, 0xfffffffe, PT ;
        /*0050*/              @!P0 IMAD R6, R13, 0x7fffffff, R0 ;
        /*0060*/              @!P0 LDS R7, [R6] ;
        /*0070*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x1400, BlockX: 32, MaxBlockY: 5},
			wantMinAccess: 1,
		},
		{
			name: "04_postinc_phi_int64_end_wrap",
			body: `
        /*0000*/                   S2R R0, SR_TID.Y ;
        /*0010*/                   MOV R1, 0x1 ;
        /*0020*/                   IMAD R0, R0, 0x7fffffff, R1 ;
        /*0030*/                   MOV R2, RZ ;
.L_loop:
        /*0040*/                   IMAD R6, R2, 0x7fffffff, R0 ;
        /*0050*/                   LDS R7, [R6] ;
        /*0060*/                   IADD3 R2, R2, 0x1, RZ ;
        /*0070*/                   ISETP.LT.U32.AND P0, PT, R2, 0xffffffff, PT ;
        /*0080*/               @P0 BRA ` + "`" + `(.L_loop) ;
        /*0090*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x1400, BlockX: 32, MaxBlockY: 5},
			wantMinAccess: 1,
		},

		// --- Cases 5–24: 20 ruthless adversarial mutants ---
		{
			name: "05_loop_reexec_vimnmx_same_pc_subtract",
			body: `
        /*0000*/                   MOV R5, RZ ;
        /*0010*/                   MOV R4, RZ ;
        /*0020*/                   MOV R2, RZ ;
.L_loop:
        /*0030*/                   LDG.E R9, [R8.64] ;
        /*0040*/                   VIMNMX.U32 R4, R9, 0x10000, PT ;
        /*0050*/                   IADD3 R6, R5, -R4, RZ ;
        /*0060*/                   STS [R6], RZ ;
        /*0070*/                   MOV R5, R4 ;
        /*0080*/                   IADD3 R2, R2, 0x1, RZ ;
        /*0090*/                   ISETP.LT.U32.AND P0, PT, R2, 0x4, PT ;
        /*00a0*/               @P0 BRA ` + "`" + `(.L_loop) ;
        /*00b0*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "06_guarded_address_alias_reload_same_block",
			body: `
        /*0000*/                   MOV R0, 0x400 ;
        /*0010*/                   LDG.E R13, [R8.64] ;
        /*0020*/                   ISETP.GT.U32.AND P0, PT, R13, 0x1000, PT ;
        /*0030*/              @!P0 IMAD R6, R13, 0x4, R0 ;
        /*0040*/                   LDG.E R13, [R10.64] ;
        /*0050*/                   ISETP.GT.U32.AND P0, PT, R13, 0x1000, PT ;
        /*0060*/              @!P0 IMAD R7, R13, 0x4, R0 ;
        /*0070*/              @!P0 IADD3 R12, R6, -R7, RZ ;
        /*0080*/              @!P0 STS [R12], RZ ;
        /*0090*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "07_guarded_address_across_blocks",
			body: `
        /*0000*/                   MOV R0, 0x400 ;
        /*0010*/                   LDG.E R13, [R8.64] ;
        /*0020*/                   ISETP.GT.U32.AND P0, PT, R13, 0xff, PT ;
        /*0030*/              @!P0 IMAD R6, R13, 0x4, R0 ;
        /*0040*/                   BRA ` + "`" + `(.L_next) ;
.L_next:
        /*0050*/                   LDG.E R6, [R10.64] ;
        /*0060*/              @!P0 LDS R7, [R6] ;
        /*0070*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x800, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "08_counted_shared_upper_boundary_overflow",
			body: `
        /*0000*/                   UMOV UR4, 0x0 ;
        /*0010*/                   UMOV UR5, 0x0 ;
.L_loop:
        /*0020*/                   STS.128 [UR5], R4 ;
        /*0030*/                   UIADD3 UR5, UPT, UPT, UR5, 0x10, URZ ;
        /*0040*/                   UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ ;
        /*0050*/                   UISETP.NE.U32.AND UP0, UPT, UR4, 0x10, UPT ;
        /*0060*/              @UP0 BRA.U ` + "`" + `(.L_loop) ;
        /*0070*/                   EXIT ;
`,
			// Last iteration writes [0xf0, 0x100); Bytes=0xfc is 4 bytes short!
			lim:           SharedLimit{Bytes: 0xfc, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "09_phispan_int64_sum_overflow",
			body: `
        /*0000*/                   LDG.E R9, [R8.64] ;
        /*0010*/                   VIMNMX.U32 R4, R9, 0xfffffffe, PT ;
        /*0020*/                   IMAD R4, R4, 0x7fffffff, RZ ;
        /*0030*/                   MOV R2, RZ ;
.L_loop:
        /*0040*/                   IMAD R6, R2, 0x7fffffff, R4 ;
        /*0050*/                   LDS R7, [R6] ;
        /*0060*/                   IADD3 R2, R2, 0x1, RZ ;
        /*0070*/                   ISETP.LT.U32.AND P0, PT, R2, 0xffffffff, PT ;
        /*0080*/               @P0 BRA ` + "`" + `(.L_loop) ;
        /*0090*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x1400, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "10_span_splitTidMasked_int64_overflow",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   S2R R1, SR_TID.Y ;
        /*0020*/                   IMAD R1, R1, 0x7fffffff, 0x1 ;
        /*0030*/                   LDG.E R9, [R8.64] ;
        /*0040*/                   VIMNMX.U32 R4, R9, 0xfffffffe, PT ;
        /*0050*/                   IMAD R4, R4, 0x7fffffff, R1 ;
        /*0060*/                   IADD3 R6, R4, R0, RZ ;
        /*0070*/                   LDS R7, [R6] ;
        /*0080*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x1400, BlockX: 32, MaxBlockY: 5},
			wantMinAccess: 1,
		},
		{
			name: "11_oob_loop_int64_end_overflow",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   S2R R1, SR_TID.Y ;
        /*0020*/                   MOV R2, 0x1 ;
        /*0030*/                   IMAD R1, R1, 0x7fffffff, R2 ;
        /*0040*/                   LDG.E R9, [R8.64] ;
        /*0050*/                   VIMNMX.U32 R4, R9, 0xfffffffe, PT ;
        /*0060*/                   IMAD R6, R4, 0x7fffffff, R1 ;
        /*0070*/                   LDS.128 R12, [R6] ;
        /*0080*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x1400, BlockX: 32, MaxBlockY: 5},
			wantMinAccess: 1,
		},
		{
			name: "12_negative_int64_stride_mul_wrap",
			body: `
        /*0000*/                   LDG.E R9, [R8.64] ;
        /*0010*/                   VIMNMX.U32 R4, R9, 0xfffffffe, PT ;
        /*0020*/                   LDG.E R10, [R12.64] ;
        /*0030*/                   VIMNMX.U32 R5, R10, 0xfffffffe, PT ;
        /*0040*/                   IMAD R6, R4, -0x80000000, RZ ;
        /*0050*/                   IMAD R6, R5, -0x80000000, R6 ;
        /*0060*/                   LDS R7, [R6] ;
        /*0070*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x1400, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "13_iadd64_32bit_wrap_hi_clobber",
			body: `
        /*0000*/                   MOV R5, 0x0 ;
        /*0010*/                   MOV R2, 0xfffffff0 ;
        /*0020*/                   MOV R3, 0x0 ;
        /*0030*/                   MOV R6, 0x20 ;
        /*0040*/                   MOV R7, 0x0 ;
        /*0050*/                   IADD.64 R4, R2, R6 ;
        /*0060*/                   LDS R8, [R5] ;
        /*0070*/                   EXIT ;
`,
			// R5 is the high word of IADD.64 R4:R5; it becomes 1 (or clobbered unknown), NOT 0!
			lim:           SharedLimit{Bytes: 0x4, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "14_imad_wide_hi_clobber_and_leahi_carry",
			body: `
        /*0000*/                   MOV R5, 0x0 ;
        /*0010*/                   LDG.E R2, [R8.64] ;
        /*0020*/                   MOV R6, 0x0 ;
        /*0030*/                   MOV R7, 0x0 ;
        /*0040*/                   IMAD.WIDE.U32 R4, R2, 0x10000, R6 ;
        /*0050*/                   LEA.HI R10, R4, RZ, R5, 0x2 ;
        /*0060*/                   LDS R11, [R5] ;
        /*0070*/                   LDS R12, [R10] ;
        /*0080*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 2,
		},
		{
			name: "15_leahi_carry_in_dot_x",
			body: `
        /*0000*/                   MOV R2, 0x0 ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   LEA.HI.X R6, R0, R2, RZ, 0x2 ;
        /*0030*/                   LDS R7, [R6] ;
        /*0040*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "16_leahi_s32_shift32_nonsink_hi",
			body: `
        /*0000*/                   MOV R2, 0x0 ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   LEA.HI.SX32 R6, R0, R2, RZ, 0x2 ;
        /*0030*/                   LDS R7, [R6] ;
        /*0040*/                   LEA.HI R8, R0, R2, RZ, 0x20 ;
        /*0050*/                   LDS R9, [R8] ;
        /*0060*/                   LEA.HI R10, R0, R2, R15, 0x2 ;
        /*0070*/                   LDS R11, [R10] ;
        /*0080*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 3,
		},
		{
			name: "17_nested_call_clobbers_wide_regs",
			body: `
        /*0000*/                   MOV R4, 0x0 ;
        /*0010*/                   MOV R5, 0x0 ;
        /*0020*/                   MOV R6, 0x0 ;
        /*0030*/                   MOV R7, 0x0 ;
        /*0040*/                   CALL.REL.NOINC ` + "`" + `(.L_mid) ;
        /*0050*/                   LDS R10, [R5] ;
        /*0060*/                   LDS R11, [R6] ;
        /*0070*/                   LDS R12, [R7] ;
        /*0080*/                   EXIT ;
.L_mid:
        /*0090*/                   CALL.REL.NOINC ` + "`" + `(.L_leaf) ;
        /*00a0*/                   RET.ABS.NODEC R20 0x0 ;
.L_leaf:
        /*00b0*/                   LDG.E.128 R4, [R8.64] ;
        /*00c0*/                   RET.ABS.NODEC R20 0x0 ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 3,
		},
		{
			name: "18_nested_call_clobbers_pred_via_r2p",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.LT.U32.AND P0, PT, R0, 0x8, PT ;
        /*0020*/                   IMAD R2, R0, 0x4, RZ ;
        /*0030*/                   CALL.REL.NOINC ` + "`" + `(.L_mid) ;
        /*0040*/               @P0 STS [R2], RZ ;
        /*0050*/                   EXIT ;
.L_mid:
        /*0060*/                   CALL.REL.NOINC ` + "`" + `(.L_leaf) ;
        /*0070*/                   RET.ABS.NODEC R20 0x0 ;
.L_leaf:
        /*0080*/                   R2P PR, R20, 0x1 ;
        /*0090*/                   RET.ABS.NODEC R20 0x0 ;
`,
			lim:           SharedLimit{Bytes: 0x20, BlockX: 256},
			wantMinAccess: 1,
		},
		{
			name: "19_nested_call_indirect_brx",
			body: `
        /*0000*/                   MOV R4, 0x0 ;
        /*0010*/                   CALL.REL.NOINC ` + "`" + `(.L_mid) ;
        /*0020*/                   LDS R7, [R4] ;
        /*0030*/                   EXIT ;
.L_mid:
        /*0040*/                   CALL.REL.NOINC ` + "`" + `(.L_leaf) ;
        /*0050*/                   RET.ABS.NODEC R20 0x0 ;
.L_leaf:
        /*0060*/                   BRX R12 ;
        /*0070*/                   RET.ABS.NODEC R20 0x0 ;
`,
			lim:             SharedLimit{Bytes: 0x100, BlockX: 32},
			allowDegenerate: true,
			wantMinAccess:   1,
		},
		{
			name: "20_underguard_inverted_polarity",
			body: `
        /*0000*/                   MOV R0, 0x0 ;
        /*0010*/                   LDG.E R13, [R8.64] ;
        /*0020*/                   ISETP.LT.U32.AND P0, PT, R13, 0x10, PT ;
        /*0030*/              @!P0 IMAD R6, R13, 0x4, R0 ;
        /*0040*/              @!P0 LDS R7, [R6] ;
        /*0050*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x40, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "21_underguard_or_combiner_unknown_p1",
			body: `
        /*0000*/                   MOV R0, 0x0 ;
        /*0010*/                   LDG.E R13, [R8.64] ;
        /*0020*/                   ISETP.LT.U32.OR P0, PT, R13, 0x10, P1 ;
        /*0030*/               @P0 IMAD R6, R13, 0x4, R0 ;
        /*0040*/               @P0 LDS R7, [R6] ;
        /*0050*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x40, BlockX: 32},
			wantMinAccess: 1,
		},
		{
			name: "22_maxblocky_maxblockz_zero_fail_closed",
			body: `
        /*0000*/                   S2R R0, SR_TID.Y ;
        /*0010*/                   IMAD R1, R0, 0x4, RZ ;
        /*0020*/                   LDS R2, [R1] ;
        /*0030*/                   S2R R3, SR_TID.Z ;
        /*0040*/                   IMAD R4, R3, 0x4, RZ ;
        /*0050*/                   LDS R5, [R4] ;
        /*0060*/                   EXIT ;
`,
			// Bytes=0x2000 would cover 1024*4 and 64*4 if Y/Z defaulted to 1024/64!
			lim:           SharedLimit{Bytes: 0x2000, BlockX: 32, MaxBlockY: 0, MaxBlockZ: 0},
			wantMinAccess: 2,
		},
		{
			name: "23_block_dims_exceed_limits_fail_closed",
			body: `
        /*0000*/                   S2R R0, SR_TID.Y ;
        /*0010*/                   IMAD R1, R0, 0x4, RZ ;
        /*0020*/                   LDS R2, [R1] ;
        /*0030*/                   S2R R3, SR_TID.Z ;
        /*0040*/                   IMAD R4, R3, 0x4, RZ ;
        /*0050*/                   LDS R5, [R4] ;
        /*0060*/                   EXIT ;
`,
			// BlockX*BlockY*BlockZ = 512*4*1 = 2048 > 1024!
			// Sub-checks for BlockY > 1024 and BlockZ > 64 also verified below.
			lim:           SharedLimit{Bytes: 0x2000, BlockX: 512, BlockY: 4, BlockZ: 1},
			wantMinAccess: 2,
		},
		{
			name: "24_postinc_uint32_wraparound",
			body: `
        /*0000*/                   MOV R2, RZ ;
.L_loop:
        /*0010*/                   IADD3 R2, R2, 0x80000000, RZ ;
        /*0020*/                   LDS R7, [R2] ;
        /*0030*/                   ISETP.LT.U32.AND P0, PT, R2, 0x10, PT ;
        /*0040*/               @P0 BRA ` + "`" + `(.L_loop) ;
        /*0050*/                   EXIT ;
`,
			lim:           SharedLimit{Bytes: 0x100, BlockX: 32},
			wantMinAccess: 1,
		},
	}

	if len(cases) != 24 {
		t.Fatalf("expected 24 red-team cases, got %d", len(cases))
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fn := redteamParseListing(t, tc.name, tc.body)
			got, err := CheckSharedBounds(fn, tc.lim)
			if err != nil {
				if tc.allowDegenerate && errors.Is(err, ErrDegenerate) {
					return
				}
				t.Fatalf("unexpected error: %v", err)
			}
			if len(got) < tc.wantMinAccess {
				t.Fatalf("got %d accesses, want at least %d", len(got), tc.wantMinAccess)
			}
			for _, a := range got {
				if a.Verdict == SharedInBounds {
					t.Errorf("FALSE PASS: %s returned SharedInBounds (%v)", tc.name, a)
				}
			}
		})
	}

	// Extra sub-checks for BlockY > 1024 and BlockZ > 64 (paired with Case 23).
	t.Run("23b_blocky_gt_1024_fail_closed", func(t *testing.T) {
		fn := redteamParseListing(t, "blocky_gt_1024", `
        /*0000*/                   S2R R0, SR_TID.Y ;
        /*0010*/                   IMAD R1, R0, 0x4, RZ ;
        /*0020*/                   LDS R2, [R1] ;
        /*0030*/                   EXIT ;
`)
		got, err := CheckSharedBounds(fn, SharedLimit{Bytes: 0x4000, BlockX: 1, BlockY: 1025, BlockZ: 1})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		for _, a := range got {
			if a.Verdict == SharedInBounds {
				t.Errorf("FALSE PASS: BlockY=1025 returned SharedInBounds (%v)", a)
			}
		}
	})
	t.Run("23c_blockz_gt_64_fail_closed", func(t *testing.T) {
		fn := redteamParseListing(t, "blockz_gt_64", `
        /*0000*/                   S2R R0, SR_TID.Z ;
        /*0010*/                   IMAD R1, R0, 0x4, RZ ;
        /*0020*/                   LDS R2, [R1] ;
        /*0030*/                   EXIT ;
`)
		got, err := CheckSharedBounds(fn, SharedLimit{Bytes: 0x4000, BlockX: 1, BlockY: 1, BlockZ: 65})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		for _, a := range got {
			if a.Verdict == SharedInBounds {
				t.Errorf("FALSE PASS: BlockZ=65 returned SharedInBounds (%v)", a)
			}
		}
	})
}
