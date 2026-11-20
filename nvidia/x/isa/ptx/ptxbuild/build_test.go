package ptxbuild

import (
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func TestModuleErrors(t *testing.T) {
	tests := []struct {
		name   string
		target string
		build  func(f *Func)
		want   string
	}{
		{"unknown mnemonic", "sm_121a", func(f *Func) {
			f.Inst("frobnicate.u32", f.Reg(U32))
		}, "instruction 1 (frobnicate.u32 %r1;): unknown instruction frobnicate"},
		{"unknown qualifier", "sm_121a", func(f *Func) {
			r := f.Reg(U32)
			f.Inst("ld.globl.u32", r, Addr(f.Param(U64, "p"), 0))
		}, "ld has no qualifier .globl"},
		{"undeclared register", "sm_121a", func(f *Func) {
			f.Inst("mov.u32", f.Reg(U32), &ptxast.Reg{Name: "%r9"})
		}, "operand 2: register %r9 is not declared"},
		{"unknown address symbol", "sm_121a", func(f *Func) {
			f.Inst("ld.param.u32", f.Reg(U32), Addr(&ptxast.Sym{Name: "nope"}, 0))
		}, "operand 2: [nope] names no parameter or variable"},
		{"branch to undeclared label", "sm_121a", func(f *Func) {
			f.Inst("bra", &ptxast.Sym{Name: "L"})
		}, "operand 1: branch target L is not a label"},
		{"label never placed", "sm_121a", func(f *Func) {
			f.Inst("bra", f.Label("L"))
		}, "label L never placed with Mark"},
		{"label placed twice", "sm_121a", func(f *Func) {
			l := f.Label("L")
			f.Mark(l)
			f.Mark(l)
		}, "label L placed twice"},
		{"guard not a predicate", "sm_121a", func(f *Func) {
			f.If(f.Reg(U32)).Inst("ret")
		}, "guard %r1 is .b32, not .pred"},
		{"operand count", "sm_121a", func(f *Func) {
			r := f.Reg(S32)
			f.Inst("add.s32", r, r)
		}, "add.s32 wants 3 operands, has 2"},
		{"float register in integer add", "sm_121a", func(f *Func) {
			r, x := f.Reg(U32), f.Reg(F32)
			f.Inst("add.u32", r, r, x)
		}, "operand 3: %f1 is .f32, add.u32 wants .u32"},
		{"shift amount width", "sm_121a", func(f *Func) {
			r, s := f.Reg(B64), f.Reg(B64)
			f.Inst("shl.b64", r, r, s)
		}, "operand 3: %rd2 is a 64-bit register, shl.b64 wants 32 bits"},
		{"setp destination", "sm_121a", func(f *Func) {
			r := f.Reg(U32)
			f.Inst("setp.lt.u32", r, r, r)
		}, "operand 1: %r1 is .b32, want .pred"},
		{"cvt source width", "sm_121a", func(f *Func) {
			x, r := f.Reg(F32), f.Reg(U64)
			f.Inst("cvt.rn.f32.s32", x, r)
		}, "operand 2: %rd1 is a 64-bit register, cvt.rn.f32.s32 wants 32 bits"},
		{"instruction newer than target", "sm_80", func(f *Func) {
			f.Inst("griddepcontrol.wait")
		}, "requires sm_90"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := NewModule("8.8", tt.target)
			f := m.Entry("k")
			tt.build(f)
			f.Inst("ret")
			_, err := m.Module()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error %v, want %q", err, tt.want)
			}
			if !strings.HasPrefix(err.Error(), "ptxbuild: ") {
				t.Errorf("error %q lacks the package prefix", err)
			}
		})
	}
}

func TestVersionAudit(t *testing.T) {
	m := NewModule("7.0", "sm_90")
	f := m.Entry("k")
	f.Inst("griddepcontrol.wait")
	f.Inst("ret")
	if _, err := m.Module(); err == nil || !strings.Contains(err.Error(), "griddepcontrol") {
		t.Fatalf("error %v, want a version audit failure", err)
	}
}

// TestCall builds a device function and a kernel that calls it, and
// checks that both parsers read the result back.
func TestCall(t *testing.T) {
	m := NewModule("8.8", "sm_121a")
	sq := m.Func("square")
	out := sq.Return(F32, "y")
	in := sq.Param(F32, "x")
	x, y := sq.Reg(F32), sq.Reg(F32)
	sq.Inst("ld.param.f32", x, Addr(in, 0))
	sq.Inst("mul.rn.f32", y, x, x)
	sq.Inst("st.param.f32", Addr(out, 0), y)
	sq.Inst("ret")

	k := m.Entry("k")
	p := k.GlobalPtr(k.Param(U64, "p"))
	a, b := k.Reg(F32), k.Reg(F32)
	k.Inst("ld.global.f32", a, p.Addr(0))
	k.Call(sq, []*ptxast.Reg{b}, a)
	k.Inst("st.global.f32", p.Addr(0), b)
	k.Inst("ret")

	mod, err := m.Module()
	if err != nil {
		t.Fatal(err)
	}
	text := mod.String()
	for _, want := range []string{
		".visible .func (\n\t.param .f32 y\n) square(",
		"\t\t.param .f32 param1_0;\n\t\tst.param.f32 [param1_0], %f1;",
		"call.uni (retval1_0), square, (param1_0);",
		"ld.param.f32 %f2, [retval1_0];",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %q in\n%s", want, text)
		}
	}
	re, err := ptxast.ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	if re.String() != text {
		t.Errorf("reparse prints differently:\n%s", re)
	}
	old, err := ptx.ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, k := range old.Kernels {
		names = append(names, k.Name)
	}
	if !reflect.DeepEqual(names, []string{"square", "k"}) {
		t.Errorf("ptx.Parse kernels %q", names)
	}
}

func TestCallArity(t *testing.T) {
	m := NewModule("8.8", "sm_121a")
	g := m.Func("g")
	g.Param(U32, "x")
	g.Inst("ret")
	k := m.Entry("k")
	k.Call(g, nil)
	k.Inst("ret")
	if _, err := m.Module(); err == nil || !strings.Contains(err.Error(), "call g: 0 arguments, g has 1 parameters") {
		t.Fatalf("error %v", err)
	}
}

func TestImmediates(t *testing.T) {
	tests := []struct {
		got  *ptxast.Imm
		want string
	}{
		{Imm(-3), "-3"},
		{Float32(1), "0f3F800000"},
		{Float32(-0.5), "0fBF000000"},
		{Float64(1), "0d3FF0000000000000"},
	}
	for _, tt := range tests {
		if tt.got.Text != tt.want {
			t.Errorf("got %s, want %s", tt.got.Text, tt.want)
		}
	}
}
