package ptxpass

import (
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxbuild"
)

func arch() string {
	if a := os.Getenv("PTXPASS_ARCH"); a != "" {
		return a
	}
	return "sm_121a"
}

// vectorAdd builds c[i] = a[i] + b[i] for i < n. With dead, it also
// computes values nothing stores, which DeadRegs must delete: it returns
// how many instructions those are.
func vectorAdd(t *testing.T, dead bool) (*ptxast.Module, int) {
	t.Helper()
	m := ptxbuild.NewModule("8.8", arch())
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
	f.If(p).Inst("bra", done)
	planted := 0
	if dead {
		x, y, z := f.Reg(ptxbuild.U32), f.Reg(ptxbuild.U32), f.Reg(ptxbuild.F32)
		f.Inst("mul.lo.s32", x, i, ptxbuild.Imm(7))
		f.Inst("add.s32", y, x, n)
		f.Inst("cvt.rn.f32.u32", z, y)
		planted = 3
	}
	off := f.Reg(ptxbuild.U64)
	f.Inst("mul.wide.u32", off, i, ptxbuild.Imm(4))
	var x [3]*ptxbuild.Ptr
	for k := range x {
		x[k] = f.Index(bases[k], off)
	}
	a, b, c := f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32), f.Reg(ptxbuild.F32)
	f.Inst("ld.global.f32", a, x[0].Addr(0))
	f.Inst("ld.global.f32", b, x[1].Addr(0))
	if dead {
		w := f.Reg(ptxbuild.F32)
		f.Inst("mul.rn.f32", w, a, b)
		planted++
	}
	f.Inst("add.rn.f32", c, a, b)
	f.Inst("st.global.f32", x[2].Addr(0), c)
	f.Mark(done)
	f.Inst("ret")
	mod, err := m.Module()
	if err != nil {
		t.Fatal(err)
	}
	return mod, planted
}

type variant struct {
	name string
	mod  *ptxast.Module
}

// variants returns the vector-add kernel as built, with planted dead
// code removed by DeadRegs, and with a timing probe.
func variants(t *testing.T) []variant {
	t.Helper()
	base, _ := vectorAdd(t, false)
	dead, planted := vectorAdd(t, true)
	if n := RemoveDeadRegs(dead.Func("vadd")); n != planted {
		t.Fatalf("DeadRegs deleted %d instructions, planted %d", n, planted)
	}
	probed, _ := vectorAdd(t, false)
	if _, err := Run(probed, TimingProbe{}); err != nil {
		t.Fatal(err)
	}
	return []variant{{"base", base}, {"deadregs", dead}, {"timingprobe", probed}}
}

// TestVectorAddVariants checks the rewrites of the ptxbuild vector add
// that the physical test launches, and with PTXPASS_PTXAS assembles
// them.
func TestVectorAddVariants(t *testing.T) {
	vs := variants(t)
	if got, want := instrs(vs[1].mod.Func("vadd")), instrs(vs[0].mod.Func("vadd")); !slices.Equal(got, want) {
		t.Fatalf("after DeadRegs:\n%q\nwant\n%q", got, want)
	}
	ptxas := os.Getenv("PTXPASS_PTXAS")
	if ptxas == "" {
		return
	}
	dir := t.TempDir()
	for _, v := range vs {
		if err := assemble(ptxas, dir, []byte(v.mod.String()), arch()); err != nil {
			t.Errorf("%s: %v", v.name, err)
		}
	}
}

// instrs returns the opcodes of f's instructions.
func instrs(f *ptxast.Func) []string {
	var ops []string
	for _, in := range ptxast.Instrs(f.Body) {
		ops = append(ops, in.Opcode())
	}
	return ops
}
