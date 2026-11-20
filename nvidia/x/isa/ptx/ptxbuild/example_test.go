package ptxbuild_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxbuild"
)

// vectorAdd builds c[i] = a[i] + b[i] for i < n.
func vectorAdd() *ptxbuild.Module {
	m := ptxbuild.NewModule("8.8", "sm_121a")
	f := m.Entry("vadd")
	var bases [3]*ptxbuild.Ptr
	for i, name := range []string{"a", "b", "c"} {
		bases[i] = f.GlobalPtr(f.Param(ptxbuild.U64, name))
	}
	n := f.Reg(ptxbuild.U32)
	f.Inst("ld.param.u32", n, ptxbuild.Addr(f.Param(ptxbuild.U32, "n"), 0))

	i := f.GlobalThreadIndex()
	done := f.Label("done")
	p := f.Reg(ptxbuild.Pred)
	f.Inst("setp.ge.u32", p, i, n)
	f.If(p).Inst("bra.uni", done)

	off := f.Reg(ptxbuild.U64)
	f.Inst("mul.wide.u32", off, i, ptxbuild.Imm(4))
	var x [3]*ptxbuild.Ptr
	for k := range x {
		x[k] = f.Index(bases[k], off)
	}
	a, b, c := f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32)
	f.Inst("ld.global.f32", a, x[0].Addr(0))
	f.Inst("ld.global.f32", b, x[1].Addr(0))
	f.Inst("add.rn.f32", c, a, b)
	f.Inst("st.global.f32", x[2].Addr(0), c)
	f.Mark(done)
	f.Inst("ret")
	return m
}

func Example() {
	mod, err := vectorAdd().Module()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Print(mod)
	// Output:
	// .version 8.8
	// .target sm_121a
	// .address_size 64
	//
	// .visible .entry vadd(
	// 	.param .u64 a,
	// 	.param .u64 b,
	// 	.param .u64 c,
	// 	.param .u32 n
	// )
	// {
	// 	.reg .f32 %f<4>;
	// 	.reg .pred %p<2>;
	// 	.reg .b32 %r<6>;
	// 	.reg .b64 %rd<11>;
	// 	ld.param.u64 %rd1, [a];
	// 	cvta.to.global.u64 %rd2, %rd1;
	// 	ld.param.u64 %rd3, [b];
	// 	cvta.to.global.u64 %rd4, %rd3;
	// 	ld.param.u64 %rd5, [c];
	// 	cvta.to.global.u64 %rd6, %rd5;
	// 	ld.param.u32 %r1, [n];
	// 	mov.u32 %r2, %ctaid.x;
	// 	mov.u32 %r3, %ntid.x;
	// 	mov.u32 %r4, %tid.x;
	// 	mad.lo.s32 %r5, %r2, %r3, %r4;
	// 	setp.ge.u32 %p1, %r5, %r1;
	// 	@%p1 bra.uni done;
	// 	mul.wide.u32 %rd7, %r5, 4;
	// 	add.s64 %rd8, %rd2, %rd7;
	// 	add.s64 %rd9, %rd4, %rd7;
	// 	add.s64 %rd10, %rd6, %rd7;
	// 	ld.global.f32 %f1, [%rd8];
	// 	ld.global.f32 %f2, [%rd9];
	// 	add.rn.f32 %f3, %f1, %f2;
	// 	st.global.f32 [%rd10], %f3;
	// done:
	// 	ret;
	// }
}

// Module reports each invalid instruction with the operand at fault.
func ExampleModule_Module() {
	m := ptxbuild.NewModule("8.8", "sm_121a")
	f := m.Entry("bad")
	x, y := f.Reg(ptxbuild.F32), f.Reg(ptxbuild.U64)
	f.Inst("add.f32", x, x, y)
	f.Inst("add.f33", x, x, x)
	f.Inst("ret")
	_, err := m.Module()
	fmt.Println(err)
	// Output:
	// ptxbuild: bad: instruction 1 (add.f32 %f1, %f1, %rd1;): operand 3: %rd1 is a 64-bit register, add.f32 wants 32 bits
	// bad: instruction 2 (add.f33 %f1, %f1, %f1;): add has no qualifier .f33
}
