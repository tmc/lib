package ptxdischarge

import (
	"context"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

// The loop fixtures have the shape of a loop unrolled by two: an up
// counter steps +2 and indexes memory, and a down counter, started at n
// rounded down to even, steps -2 to zero. They take n (p1) and a base
// pointer (p0), and load from global memory a value the range pass and
// the slice know nothing about.

// counted indexes 10240*up inside the loop. With n <= 2^17 the index
// stays below 2^31; with any n it does not.
const counted = `.visible .entry counted(.param .u64 counted_param_0, .param .u32 counted_param_1) {
.reg .pred %p<4>;
.reg .b32 %r<12>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [counted_param_0];
ld.param.u32 %r0, [counted_param_1];
setp.lt.s32 %p0, %r0, 2;
@%p0 bra $Ldone;
and.b32 %r1, %r0, -2;
mov.u32 %r2, 0;
$Lloop:
mul.lo.s32 %r3, %r2, 10240;
cvt.s64.s32 %rd1, %r3;
add.s64 %rd2, %rd0, %rd1;
ld.global.u8 %r4, [%rd2];
add.s32 %r2, %r2, 2;
add.s32 %r1, %r1, -2;
setp.ne.s32 %p1, %r1, 0;
@%p1 bra $Lloop;
$Ldone:
ret;
}
`

// odd starts the down counter at n itself: for odd n it steps past zero
// and the loop runs until up wraps.
var odd = strings.Replace(strings.ReplaceAll(counted, "counted", "odd"), "and.b32 %r1, %r0, -2;", "mov.u32 %r1, %r0;", 1)

// twice adds 2 back to the down counter, after the exit test, on the
// iterations that load 0: it is not an induction variable, and the loop
// need not end.
var twice = strings.Replace(strings.ReplaceAll(counted, "counted", "twice"), "@%p1 bra $Lloop;",
	"setp.eq.s32 %p2, %r4, 0;\n@%p2 add.s32 %r1, %r1, 2;\n@%p1 bra $Lloop;", 1)

// bypass indexes x*m after the loop, where m is 10240 if n < 2 and 0
// otherwise. The loop leaves x at most n, but with n < 2 it is skipped:
// then x is the loaded value and m is not 0. On that path the loop's
// facts (its down counter positive and at most n rounded down to even)
// contradict each other, so they must not be assumed there.
const bypass = `.visible .entry bypass(.param .u64 bypass_param_0, .param .u32 bypass_param_1) {
.reg .pred %p<4>;
.reg .b32 %r<12>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [bypass_param_0];
ld.param.u32 %r0, [bypass_param_1];
ld.global.u32 %r5, [%rd0];
setp.lt.s32 %p0, %r0, 2;
@%p0 bra $Ldone;
and.b32 %r1, %r0, -2;
mov.u32 %r5, 0;
$Lloop:
add.s32 %r5, %r5, 2;
add.s32 %r1, %r1, -2;
setp.ne.s32 %p1, %r1, 0;
@%p1 bra $Lloop;
$Ldone:
selp.b32 %r6, 10240, 0, %p0;
mul.lo.s32 %r3, %r5, %r6;
cvt.s64.s32 %rd1, %r3;
add.s64 %rd2, %rd0, %rd1;
ld.global.u8 %r4, [%rd2];
ret;
}
`

// TestSlice checks the slice's verdicts on loop sites the range pass
// leaves unranged. Each negative fixture can overflow (or the slice
// cannot know it does not), so none may be PROVED.
func TestSlice(t *testing.T) {
	s := z3(t)
	small := contract(map[string]ptxhazard.Interval{"p1": {Lo: 0, Hi: 1 << 17}}, ptxhazard.Interval{}, ptxhazard.Interval{})
	for _, tt := range []struct {
		name string
		src  string
		k    *ptxhazard.Contract
		want Verdict
	}{
		{"counted", counted, small, Proved},
		// 10240*(n-2) passes 2^31-1 first at n = 209718.
		{"counted/edge", counted, contract(map[string]ptxhazard.Interval{"p1": {Lo: 0, Hi: 209717}}, ptxhazard.Interval{}, ptxhazard.Interval{}), Proved},
		{"counted/over", counted, contract(map[string]ptxhazard.Interval{"p1": {Lo: 0, Hi: 209718}}, ptxhazard.Interval{}, ptxhazard.Interval{}), Unknown},
		{"counted/default", counted, nil, Unknown},
		{"odd", odd, small, Unknown},
		{"twice", twice, small, Unknown},
		{"bypass", bypass, small, Unknown},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := &Checker{Solver: s, Contract: func(string) *ptxhazard.Contract { return tt.k }}
			krs, err := c.Check(context.Background(), []byte(header+tt.src), nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(krs) != 1 || len(krs[0].Sites) != 1 {
				t.Fatalf("got %+v, want one kernel with one site", krs)
			}
			r := krs[0].Sites[0]
			if r.Site.Verdict != ptxhazard.Unranged || r.Method != "slice" {
				t.Fatalf("site %v by %q, want an unranged site decided by the slice", r.Site.Verdict, r.Method)
			}
			if r.Verdict != tt.want {
				t.Errorf("verdict %v (%s), want %v", r.Verdict, r.Reason, tt.want)
			}
		})
	}
}
