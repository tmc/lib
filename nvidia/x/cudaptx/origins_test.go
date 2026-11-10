package cudaptx_test

import (
	"fmt"
	"log"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

// originsPTX wraps body in a kernel whose %rd3 and %rd4 hold parameters 0
// and 1 as global addresses, and %r1 the thread index.
func originsPTX(body string) string {
	return `.version 8.0
.target sm_89
.address_size 64
.visible .entry k(.param .u64 k_param_0, .param .u64 k_param_1)
{
	.reg .pred %p<4>;
	.reg .b32 %r<8>;
	.reg .f32 %f<8>;
	.reg .b64 %rd<16>;
	ld.param.u64 %rd1, [k_param_0];
	ld.param.u64 %rd2, [k_param_1];
	cvta.to.global.u64 %rd3, %rd1;
	cvta.to.global.u64 %rd4, %rd2;
	mov.u32 %r1, %tid.x;
	setp.eq.s32 %p1, %r1, 0;
` + body + `
	ret;
}`
}

// show prints an access as "inst param off+k*stride width reach rw".
func show(a cudaptx.Access) string {
	rw := ""
	if a.Read {
		rw += "r"
	}
	if a.Write {
		rw += "w"
	}
	return fmt.Sprintf("%s p%d %d+k*%d w%d %s %s", a.Space, a.Param, a.Offset, a.Stride, a.Width, a.Reached, rw)
}

func TestAddressOrigins(t *testing.T) {
	tests := []struct {
		name string
		body string
		want []string
	}{
		{"straight line", `
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd3+16];
	st.global.f32 [%rd4], %f1;`, []string{
			"global p0 16+k*0 w16 exact r",
			"global p1 0+k*0 w4 exact w",
		}},
		{"a register offset is assumed", `
	mul.wide.u32 %rd5, %r1, 16;
	add.s64 %rd6, %rd3, %rd5;
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
	mad.wide.u32 %rd7, %r1, 4, %rd4;
	st.global.f32 [%rd7+4], %f1;`, []string{
			"global p0 0+k*0 w16 assumed r",
			"global p1 4+k*0 w4 assumed w",
		}},
		{"two paths, two offsets", `
	@%p1 bra $L_a;
	add.s64 %rd6, %rd3, 8;
	bra.uni $L_b;
$L_a:
	add.s64 %rd6, %rd3, 32;
$L_b:
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];`, []string{
			"global p0 8+k*24 w16 exact r",
		}},
		{"a loop that steps the pointer", `
	mov.u64 %rd6, %rd3;
$L_loop:
	ld.global.v2.f32 {%f1, %f2}, [%rd6+4];
	add.s64 %rd6, %rd6, 24;
	@%p1 bra $L_loop;`, []string{
			"global p0 4+k*24 w8 exact r",
		}},
		{"paths that disagree on the parameter", `
	mov.u64 %rd6, %rd3;
	@%p1 bra $L_a;
	mov.u64 %rd6, %rd4;
$L_a:
	ld.global.f32 %f1, [%rd6];`, []string{
			"global p-1 0+k*0 w4 none r",
		}},
		{"a predicated definition may not happen", `
	mov.u64 %rd6, %rd3;
	@%p1 add.s64 %rd6, %rd3, 4;
	ld.global.f32 %f1, [%rd6];
	@%p1 mov.u64 %rd6, %rd4;
	ld.global.f32 %f2, [%rd6];`, []string{
			"global p0 0+k*4 w4 exact r",
			"global p-1 0+k*0 w4 none r",
		}},
		{"a pointer loaded from memory is not followed", `
	ld.global.u64 %rd6, [%rd3];
	ld.global.f32 %f1, [%rd6];`, []string{
			"global p0 0+k*0 w8 exact r",
			"global p-1 0+k*0 w4 none r",
		}},
		{"a vector destination ends a trace", `
	mov.u64 %rd6, %rd3;
	ld.global.v2.u64 {%rd6, %rd7}, [%rd4];
	ld.global.f32 %f1, [%rd6];`, []string{
			"global p1 0+k*0 w16 exact r",
			"global p-1 0+k*0 w4 none r",
		}},
		{"atomics, reductions and copies", `
	atom.global.add.f32 %f1, [%rd3], %f2;
	red.global.add.f32 [%rd4+8], %f1;
	cp.async.cg.shared.global [%r2], [%rd3+16], 16;
	cp.async.bulk.global.shared::cta.bulk_group [%rd4], [%r2], 256;
	ld.u32 %r3, [%rd3];`, []string{
			"global p0 0+k*0 w4 exact rw",
			"global p1 8+k*0 w4 exact w",
			"global p0 16+k*0 w16 exact r",
			"global p1 0+k*0 w16 exact w",
			"generic p0 0+k*0 w4 exact r",
		}},
		{"shared and local accesses are not reported", `
	ld.shared.f32 %f1, [%rd3];
	st.local.f32 [%rd4], %f1;`, nil},
		{"code after ret is not reached", `
	ret;
$L_dead:
	ld.global.f32 %f1, [%rd3];
	bra.uni $L_dead;`, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := cudaptx.ParseString(originsPTX(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			got, err := cudaptx.AddressOrigins(m.Kernel("k"))
			if err != nil {
				t.Fatal(err)
			}
			var s []string
			for _, a := range got {
				s = append(s, show(a))
			}
			if strings.Join(s, "\n") != strings.Join(tt.want, "\n") {
				t.Errorf("accesses:\n%s\nwant:\n%s", strings.Join(s, "\n"), strings.Join(tt.want, "\n"))
			}
		})
	}
}

func TestAddressOriginsRefusesIndirectBranch(t *testing.T) {
	m, err := cudaptx.ParseString(originsPTX(`
	.global .u32 tbl[1];
	brx.idx %r1, tbl;`))
	if err != nil {
		t.Skipf("parser refuses the listing: %v", err)
	}
	if _, err := cudaptx.AddressOrigins(m.Kernel("k")); err == nil {
		t.Error("indirect branch: err = nil, want an error")
	}
}

func TestAccessAlign(t *testing.T) {
	tests := []struct {
		a    cudaptx.Access
		want int
	}{
		{cudaptx.Access{Param: 0, Width: 16}, 16},
		{cudaptx.Access{Param: 0, Width: 16, Offset: 4}, 4},
		{cudaptx.Access{Param: 0, Width: 16, Offset: 32}, 16},
		{cudaptx.Access{Param: 0, Width: 16, Stride: 8}, 8},
		{cudaptx.Access{Param: 0, Width: 8, Offset: 4, Stride: 24}, 4},
		{cudaptx.Access{Param: 0, Width: 4, Offset: -8}, 4},
		{cudaptx.Access{Param: -1, Width: 16}, 0},
		{cudaptx.Access{Param: 0, Width: 0}, 0},
	}
	for _, tt := range tests {
		if got := tt.a.Align(); got != tt.want {
			t.Errorf("%+v.Align() = %d, want %d", tt.a, got, tt.want)
		}
	}
}

func ExampleAddressOrigins() {
	m, err := cudaptx.ParseString(originsPTX(`
	ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd3+8];`))
	if err != nil {
		log.Fatal(err)
	}
	accesses, err := cudaptx.AddressOrigins(m.Kernel("k"))
	if err != nil {
		log.Fatal(err)
	}
	for _, a := range accesses {
		fmt.Printf("param %d offset %d width %d: needs %d-byte alignment\n", a.Param, a.Offset, a.Width, a.Align())
	}
	// Output:
	// param 0 offset 8 width 16: needs 8-byte alignment
}
