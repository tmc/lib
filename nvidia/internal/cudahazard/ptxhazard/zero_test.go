package ptxhazard

import (
	"strings"
	"testing"
)

// The fixtures follow two upstream reports, written from their
// descriptions. FlashAttention issue 3142: with an empty page table,
// n_block_max = ceil_div(cols*page_size, 176) is 0 and the kernel loads
// page_table[n_block_max-1]. Issue 3184: blocks_per_sm =
// int(ceilf(total_blocks * 1.1 * heads / num_sm)) is 0 when no batch has
// a key, and the kernel divides by it.
func TestPTXZero(t *testing.T) {
	const header = `.version 8.3
.target sm_90
.address_size 64
.visible .entry zero(.param .u32 cols, .param .u32 page_size, .param .u64 table) {
.reg .pred %p<4>;
.reg .b32 %r<16>;
.reg .f32 %f<4>;
.reg .b64 %rd<8>;
.shared .u32 total;
ld.param.u32 %r0, [cols];
ld.param.u32 %r1, [page_size];
ld.param.u64 %rd0, [table];
cvta.to.global.u64 %rd1, %rd0;
mul.lo.s32 %r2, %r0, %r1;
add.s32 %r3, %r2, 175;
mul.hi.s32 %r4, %r3, 780903145;
shr.s32 %r5, %r4, 5;
`
	// load reads table[%r6].
	const load = `cvt.s64.s32 %rd2, %r6;
shl.b64 %rd3, %rd2, 2;
add.s64 %rd4, %rd1, %rd3;
ld.global.u32 %r7, [%rd4];
`
	const divisor = `ld.shared.u32 %r8, [total];
cvt.rn.f32.s32 %f0, %r8;
mul.ftz.f32 %f1, %f0, 0f3F8CCCCD;
cvt.rpi.ftz.f32.f32 %f2, %f1;
cvt.rzi.ftz.s32.f32 %r9, %f2;
`
	for _, tt := range []struct {
		name string
		body string
		rule string
		want string // instruction at which to report, or "" for none
	}{
		{"3142", "add.s32 %r6, %r5, -1;\n" + load, ruleZeroIndex, "add.s32 %r6"},
		{"3142-sub", "sub.s32 %r6, %r5, 1;\n" + load, ruleZeroIndex, "sub.s32 %r6"},
		{"3142-divmod", "add.s32 %r6, %r5, -1;\nmul.hi.u32 %r10, %r6, 3;\nshr.u32 %r6, %r10, 1;\n" + load, ruleZeroIndex, "add.s32 %r6"},
		{"3142-early-exit", "setp.lt.s32 %p0, %r5, 1;\n@%p0 bra done;\nadd.s32 %r6, %r5, -1;\n" + load, ruleZeroIndex, ""},
		{"3142-hoisted-exit", "add.s32 %r6, %r5, -1;\nsetp.gt.s32 %p0, %r5, 0;\n@!%p0 bra done;\n" + load, ruleZeroIndex, ""},
		{"3142-checked-index", "add.s32 %r6, %r5, -1;\nsetp.lt.s32 %p0, %r6, 0;\n@%p0 bra done;\n" + load, ruleZeroIndex, ""},
		{"3142-root-guard", "mov.u32 %r11, %tid.x;\nsetp.ge.s32 %p0, %r11, %r5;\n@%p0 bra done;\nadd.s32 %r6, %r5, -1;\n" + load, ruleZeroIndex, ""},
		{"3142-or-guard", "mov.u32 %r11, %ctaid.y;\nshl.b32 %r12, %r11, 3;\nsetp.ge.s32 %p0, %r12, %r5;\nmov.u32 %r13, %ntid.x;\nsetp.ne.s32 %p1, %r13, 256;\nor.pred %p2, %p1, %p0;\n@%p2 bra done;\nadd.s32 %r6, %r5, -1;\n" + load, ruleZeroIndex, ""},
		{"3142-and-guard", "mov.u32 %r11, %ctaid.y;\nshl.b32 %r12, %r11, 3;\nsetp.ge.s32 %p0, %r12, %r5;\nmov.u32 %r13, %ntid.x;\nsetp.ne.s32 %p1, %r13, 256;\nand.pred %p2, %p1, %p0;\n@%p2 bra done;\nadd.s32 %r6, %r5, -1;\n" + load, ruleZeroIndex, "add.s32 %r6"},
		{"3142-reloaded-guard", "setp.lt.s32 %p0, %r0, 1;\n@%p0 bra done;\nld.param.u32 %r14, [cols];\nadd.s32 %r6, %r14, -1;\n" + load, ruleZeroIndex, ""},
		{"3142-reloaded-other", "setp.lt.s32 %p0, %r0, 1;\n@%p0 bra done;\nld.param.u32 %r14, [page_size];\nadd.s32 %r6, %r14, -1;\n" + load, ruleZeroIndex, "add.s32 %r6"},
		{"3142-max", "max.s32 %r5, %r5, 1;\nadd.s32 %r6, %r5, -1;\n" + load, ruleZeroIndex, ""},
		{"ceil-div", "mov.u32 %r11, %tid.x;\nadd.s32 %r12, %r5, -1;\nadd.s32 %r13, %r12, %r11;\ndiv.s32 %r6, %r13, %r11;\n" + load, ruleZeroIndex, ""},
		{"shared-only", "add.s32 %r6, %r5, -1;\nld.shared.u32 %r7, [%r6];\n", ruleZeroIndex, ""},
		{"loaded-extent", "ld.global.u32 %r5, [%rd1];\nadd.s32 %r6, %r5, -1;\n" + load, ruleZeroIndex, ""},
		{"3184", divisor + "div.s32 %r10, %r0, %r9;\n", ruleZeroDiv, "div.s32 %r10"},
		{"3184-rem", divisor + "rem.u32 %r10, %r0, %r9;\n", ruleZeroDiv, "rem.u32 %r10"},
		{"3184-global", "ld.global.u32 %r9, [%rd1];\ndiv.u32 %r10, %r0, %r9;\n", ruleZeroDiv, "div.u32 %r10"},
		{"3184-max", divisor + "max.s32 %r9, %r9, 1;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"3184-selp", divisor + "setp.eq.s32 %p1, %r9, 0;\nselp.b32 %r9, 1, %r9, %p1;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"3184-selp-ne", divisor + "setp.ne.s32 %p1, %r9, 0;\nselp.b32 %r9, %r9, 1, %p1;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"3184-selp-not", divisor + "setp.eq.s32 %p1, %r9, 0;\nselp.b32 %r9, %r9, 1, !%p1;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"3184-selp-swapped", divisor + "setp.eq.s32 %p1, %r9, 0;\nselp.b32 %r9, %r9, 1, %p1;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, "div.s32 %r10"},
		{"3184-selp-zero", divisor + "setp.eq.s32 %p1, %r9, 0;\nselp.b32 %r9, 0, %r9, %p1;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, "div.s32 %r10"},
		{"3184-guard", divisor + "setp.eq.s32 %p1, %r9, 0;\n@%p1 bra done;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"3184-guard-taken", divisor + "setp.ne.s32 %p1, %r9, 0;\n@%p1 bra ok;\nbra done;\nok:\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"3184-root-guard", divisor + "shl.b32 %r11, %r9, 4;\nsetp.lt.s32 %p1, %r11, 1;\n@%p1 bra done;\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"param-divisor", "div.s32 %r10, %r0, %r1;\n", ruleZeroDiv, ""},
		{"generic-load", "ld.u32 %r9, [%rd1+144];\ndiv.s32 %r10, %r0, %r9;\n", ruleZeroDiv, ""},
		{"float-divide", divisor + "div.approx.ftz.f32 %f3, %f1, %f2;\n", ruleZeroDiv, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := header + tt.body + "done:\nret;\n}\n"
			findings, err := CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			var got []PTXFinding
			for _, f := range findings {
				if f.Rule == ruleZeroIndex || f.Rule == ruleZeroDiv {
					got = append(got, f)
				}
			}
			if tt.want == "" {
				if len(got) != 0 {
					t.Fatalf("got %+v, want no findings", got)
				}
				return
			}
			line := 1 + strings.Count(src[:strings.Index(src, tt.want)], "\n")
			if len(got) != 1 || got[0].Rule != tt.rule || got[0].Line != line {
				t.Fatalf("got %+v, want one %s finding at line %d", got, tt.rule, line)
			}
		})
	}
}
