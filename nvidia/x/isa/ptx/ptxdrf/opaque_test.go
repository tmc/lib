package ptxdrf

import (
	"strings"
	"testing"
)

// TestCheckOpaque checks that a pure instruction whose inputs are the
// same unknown in every thread gives the same unknown each time it is
// computed: two copies compare equal, so the store they guard runs in
// every thread and races.
func TestCheckOpaque(t *testing.T) {
	tests := []struct{ op, in string }{
		{"add", "add.f32 %r3, %r6, %r6;"},
		{"sub", "sub.f32 %r3, %r6, %r6;"},
		{"mul", "mul.lo.u32 %r3, %r6, %r6;"},
		{"mad", "mad.lo.u32 %r3, %r6, %r6, %r6;"},
		{"div", "div.u32 %r3, %r6, %r6;"},
		{"rem", "rem.u32 %r3, %r6, %r6;"},
		{"min", "min.u32 %r3, %r6, 7;"},
		{"max", "max.u32 %r3, %r6, 7;"},
		{"abs", "abs.s32 %r3, %r6;"},
		{"neg", "neg.f32 %r3, %r6;"},
		{"and", "and.b32 %r3, %r6, 7;"},
		{"or", "or.b32 %r3, %r6, 7;"},
		{"xor", "xor.b32 %r3, %r6, 7;"},
		{"not", "not.b32 %r3, %r6;"},
		{"shl", "shl.b32 %r3, 1, %r6;"},
		{"shr", "shr.u32 %r3, 1024, %r6;"},
		{"shf", "shf.l.wrap.b32 %r3, %r6, %r6, %r6;"},
		{"bfe", "bfe.u32 %r3, %r6, %r6, %r6;"},
		{"bfi", "bfi.b32 %r3, %r6, %r6, %r6, %r6;"},
		{"clz", "clz.b32 %r3, %r6;"},
		{"popc", "popc.b32 %r3, %r6;"},
		{"prmt", "prmt.b32 %r3, %r6, %r6, %r6;"},
		{"cvt", "cvt.rn.f32.u32 %r3, %r6;"},
		{"selp", "selp.u32 %r3, %r6, 1, %p6;"},
		{"slct", "slct.u32.s32 %r3, %r6, 1, %r6;"},
		{"mul24", "mul24.lo.u32 %r3, %r6, %r6;"},
		{"mad24", "mad24.lo.u32 %r3, %r6, %r6, %r6;"},
		{"brev", "brev.b32 %r3, %r6;"},
		{"bfind", "bfind.u32 %r3, %r6;"},
	}
	for _, tt := range tests {
		t.Run(tt.op, func(t *testing.T) {
			second := strings.Replace(tt.in, "%r3,", "%r7,", 1)
			src := orderingHead + `
	ld.param.u32 %r6, [k_src];
	setp.eq.u32 %p6, %r6, 0;
	` + tt.in + `
	` + second + `
	setp.ne.u32 %p5, %r3, %r7;
	@%p5 bra $L_done;
	st.shared.u32 [x], %r1;
$L_done:
	ret;
}
`
			rs, err := Check([]byte(src), Options{Solver: solver(t)})
			if err != nil {
				t.Fatal(err)
			}
			if r := rs[0]; r.Verdict != Racy {
				t.Fatalf("verdict %v, want race; unknown %v", r.Verdict, r.Unknown)
			}
		})
	}
}
