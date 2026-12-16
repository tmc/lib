package ptxdrf

import (
	"fmt"
	"strings"
	"testing"
)

// TestCheckArithmetic checks the values the checker computes: thread 32
// computes from its %tid.x (32) an offset or a predicate, and stores to
// tile at that offset, or under that predicate, while thread 0 stores
// to tile+8 with no synchronization. The pair races exactly when the
// value is computed correctly; a wrong value hides the race or invents
// one.
func TestCheckArithmetic(t *testing.T) {
	// Each offset computes %r3 = 8 from %r1 = 32.
	offsets := []struct{ name, code string }{
		{"add", "add.s32 %r3, %r1, -24;"},
		{"sub", "sub.s32 %r3, %r1, 24;"},
		{"neg", "mov.s32 %r3, -8;\n\tneg.s32 %r3, %r3;"},
		{"mul", "shr.u32 %r3, %r1, 4;\n\tmul.lo.s32 %r3, %r3, 4;"},
		{"mul_wide", "shr.u32 %r3, %r1, 4;\n\tmul.wide.u32 %rd3, %r3, 4;\n\tcvt.u32.u64 %r3, %rd3;"},
		{"mad", "shr.u32 %r3, %r1, 4;\n\tmad.lo.s32 %r3, %r3, 3, 2;"},
		{"shl", "shr.u32 %r3, %r1, 4;\n\tshl.b32 %r3, %r3, 2;"},
		{"shr", "shr.u32 %r3, %r1, 2;"},
		{"shr_signed", "mov.s32 %r3, -32;\n\tshr.s32 %r3, %r3, 2;\n\tadd.s32 %r3, %r3, 16;"},
		{"and", "add.u32 %r3, %r1, 8;\n\tand.b32 %r3, %r3, 15;"},
		{"or", "or.b32 %r3, %r1, 8;\n\tsub.u32 %r3, %r3, 32;"},
		{"xor", "xor.b32 %r3, %r1, 40;"},
		{"not", "mov.u32 %r3, -9;\n\tnot.b32 %r3, %r3;"},
		{"min", "min.u32 %r3, %r1, 8;"},
		{"min_signed", "mov.s32 %r3, -24;\n\tmin.s32 %r3, %r3, 8;\n\tadd.s32 %r3, %r3, 32;"},
		{"min_unsigned", "mov.s32 %r3, -1;\n\tmin.u32 %r3, %r3, 8;"},
		{"max", "sub.s32 %r3, %r1, 32;\n\tmax.s32 %r3, %r3, 8;"},
		{"max_unsigned", "mov.s32 %r3, -1;\n\tmax.u32 %r3, %r3, 8;\n\tadd.s32 %r3, %r3, 9;"},
		{"div", "div.u32 %r3, %r1, 4;"},
		{"rem", "rem.u32 %r3, %r1, 12;"},
		{"selp", "setp.eq.u32 %p5, %r1, 32;\n\tselp.u32 %r3, 8, 12, %p5;"},
		{"selp_false", "setp.ne.u32 %p5, %r1, 32;\n\tselp.u32 %r3, 12, 8, %p5;"},
		{"cvt", "cvt.u64.u32 %rd3, %r1;\n\tshr.u64 %rd3, %rd3, 2;\n\tcvt.u32.u64 %r3, %rd3;"},
	}
	// Each predicate computes %p5 = true from %r1 = 32.
	preds := []struct{ name, code string }{
		{"eq", "setp.eq.u32 %p5, %r1, 32;"},
		{"ne", "setp.ne.u32 %p5, %r1, 31;"},
		{"lt", "setp.lt.u32 %p5, %r1, 33;"},
		{"le", "setp.le.u32 %p5, %r1, 32;"},
		{"gt", "setp.gt.u32 %p5, %r1, 31;"},
		{"ge", "setp.ge.u32 %p5, %r1, 32;"},
		{"lt_signed", "mov.s32 %r3, -1;\n\tsetp.lt.s32 %p5, %r3, 0;"},
		{"gt_unsigned", "mov.s32 %r3, -1;\n\tsetp.gt.u32 %p5, %r3, 0;"},
		{"and", "setp.eq.u32 %p6, %r1, 32;\n\tsetp.ne.u32 %p7, %r1, 0;\n\tand.pred %p5, %p6, %p7;"},
		{"or", "setp.eq.u32 %p6, %r1, 0;\n\tsetp.eq.u32 %p7, %r1, 32;\n\tor.pred %p5, %p6, %p7;"},
		{"xor", "setp.eq.u32 %p6, %r1, 0;\n\tsetp.eq.u32 %p7, %r1, 32;\n\txor.pred %p5, %p6, %p7;"},
		{"not", "setp.eq.u32 %p6, %r1, 0;\n\tnot.pred %p5, %p6;"},
		{"setp_and", "setp.eq.u32 %p6, %r1, 32;\n\tsetp.ne.and.u32 %p5, %r1, 0, %p6;"},
		{"setp_or", "setp.eq.u32 %p6, %r1, 32;\n\tsetp.eq.or.u32 %p5, %r1, 0, %p6;"},
	}
	run := func(t *testing.T, src string, want Verdict) {
		t.Helper()
		rs, err := Check([]byte(src), Options{Solver: solver(t)})
		if err != nil {
			t.Fatal(err)
		}
		r := rs[0]
		if r.Verdict != want {
			t.Fatalf("verdict %v, want %v; races %+v; unknown %v\n%s", r.Verdict, want, r.Races, r.Unknown, src)
		}
	}
	for _, tt := range offsets {
		store := "\t%s\n\tmov.u32 %%r6, tile;\n\tadd.u32 %%r6, %%r6, %%r3;\n\tst.shared.u32 [%%r6], 2;\n"
		b := fmt.Sprintf(store, tt.code)
		t.Run("offset_"+tt.name, func(t *testing.T) {
			run(t, twoThreads("\tst.shared.u32 [tile+8], 1;\n", b), Racy)
		})
		t.Run("offset_"+tt.name+"_apart", func(t *testing.T) {
			run(t, twoThreads("\tst.shared.u32 [tile+4], 1;\n", b), Vacuous)
		})
	}
	for _, tt := range preds {
		b := "\t" + tt.code + "\n\t@%p5 st.shared.u32 [tile+8], 2;\n"
		t.Run("pred_"+tt.name, func(t *testing.T) {
			run(t, twoThreads("\tst.shared.u32 [tile+8], 1;\n", b), Racy)
		})
		t.Run("pred_"+tt.name+"_negated", func(t *testing.T) {
			run(t, twoThreads("\tst.shared.u32 [tile+8], 1;\n", strings.Replace(b, "@%p5", "@!%p5", 1)), Vacuous)
		})
	}
}
