package ptxaddr

import (
	"strings"
	"testing"
)

// The fixtures follow FlashAttention issue 3138, written from its
// description: the combine kernel copies 16 bytes at
// out_partial + stride * 4, and a sliced view passes the host checks with
// a stride that is not a multiple of 4.
func TestStride(t *testing.T) {
	const header = `.visible .entry combine(.param .u64 out_partial, .param .u64 stride, .param .u32 mn) {
.reg .b32 %r<8>;
.reg .b64 %rd<12>;
ld.param.u64 %rd0, [out_partial];
ld.param.u64 %rd1, [stride];
ld.param.u32 %r0, [mn];
cvta.to.global.u64 %rd2, %rd0;
mov.u32 %r1, %tid.x;
cvt.u64.u32 %rd3, %r1;
`
	for _, tt := range []struct {
		name string
		body string
		want string // bytes of alignment in the finding, or "" for none
	}{
		{"3138", "mul.lo.s64 %rd4, %rd1, %rd3;\nshl.b64 %rd5, %rd4, 2;\nadd.s64 %rd6, %rd2, %rd5;\ncp.async.cg.shared.global [%r2], [%rd6], 16;", "4"},
		{"518", "mul.lo.s32 %r3, %r1, %r0;\nmul.wide.u32 %rd4, %r3, 4;\nadd.s64 %rd6, %rd2, %rd4;\nld.global.nc.v4.u32 {%r4,%r5,%r6,%r7}, [%rd6];", "4"},
		{"half-stride", "mul.lo.s64 %rd4, %rd1, %rd3;\nshl.b64 %rd5, %rd4, 1;\nadd.s64 %rd6, %rd2, %rd5;\nst.global.v4.f32 [%rd6], {%f0,%f1,%f2,%f3};", "2"},
		{"immediate", "ld.global.v4.u32 {%r4,%r5,%r6,%r7}, [%rd2+8];", "8"},
		{"tid-vector", "shl.b64 %rd5, %rd3, 4;\nadd.s64 %rd6, %rd2, %rd5;\nld.global.v4.u32 {%r4,%r5,%r6,%r7}, [%rd6];", ""},
		{"stride-of-vectors", "mul.lo.s64 %rd4, %rd1, %rd3;\nshl.b64 %rd5, %rd4, 4;\nadd.s64 %rd6, %rd2, %rd5;\nld.global.v4.u32 {%r4,%r5,%r6,%r7}, [%rd6+32];", ""},
		{"base", "ld.global.v4.u32 {%r4,%r5,%r6,%r7}, [%rd2];", ""},
		{"masked", "mul.lo.s64 %rd4, %rd1, %rd3;\nand.b64 %rd5, %rd4, -16;\nadd.s64 %rd6, %rd2, %rd5;\nld.global.v4.u32 {%r4,%r5,%r6,%r7}, [%rd6];", ""},
		{"scalar-load", "mul.lo.s64 %rd4, %rd1, %rd3;\nshl.b64 %rd5, %rd4, 2;\nadd.s64 %rd6, %rd2, %rd5;\nld.global.u32 %r4, [%rd6];", ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := header + tt.body + "\nret; }"
			got, err := CheckStride([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			var stride []Finding
			for _, f := range got {
				if strings.HasPrefix(f.Reason, StrideReason) {
					stride = append(stride, f)
				}
			}
			if tt.want == "" {
				if len(stride) != 0 {
					t.Fatalf("got %+v, want no stride findings", stride)
				}
				return
			}
			if len(stride) != 1 || !strings.HasSuffix(stride[0].Reason, "aligned to "+tt.want+" bytes") {
				t.Fatalf("got %+v, want one finding aligned to %s bytes", stride, tt.want)
			}
		})
	}
}
