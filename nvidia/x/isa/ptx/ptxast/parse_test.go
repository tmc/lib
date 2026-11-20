package ptxast

import (
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestParseInstr(t *testing.T) {
	tests := []struct {
		src  string
		want *Instr
	}{
		{"ret;", &Instr{Mnemonic: "ret"}},
		{"@!%p1 bra.uni $L__BB0_2;", &Instr{
			Guard:    &Guard{Neg: true, Pred: "%p1"},
			Mnemonic: "bra", Mods: []string{"uni"},
			Args: []Operand{&Sym{Name: "$L__BB0_2"}},
		}},
		{"ld.global.v4.f32 {%f1, %f2, _, %f4}, [%rd1+-16];", &Instr{
			Mnemonic: "ld", Mods: []string{"global", "v4", "f32"},
			Args: []Operand{
				&Vec{Elems: []Operand{&Reg{"%f1"}, &Reg{"%f2"}, &Sym{Name: "_"}, &Reg{"%f4"}}},
				&Addr{Base: &Reg{"%rd1"}, Offset: -16},
			},
		}},
		{"setp.lt.and.s32 %p1|%p2, %r1, -7, !%p3;", &Instr{
			Mnemonic: "setp", Mods: []string{"lt", "and", "s32"},
			Args: []Operand{
				&Pair{A: &Reg{"%p1"}, B: &Reg{"%p2"}},
				&Reg{"%r1"}, &Imm{"-7"}, &Not{X: &Reg{"%p3"}},
			},
		}},
		{"mov.u64 %rd1, smem+0x10;", &Instr{
			Mnemonic: "mov", Mods: []string{"u64"},
			Args: []Operand{&Reg{"%rd1"}, &Sym{Name: "smem", Offset: 16}},
		}},
		{"mov.u32 %r1, %tid.x;", &Instr{
			Mnemonic: "mov", Mods: []string{"u32"},
			Args: []Operand{&Reg{"%r1"}, &Reg{"%tid.x"}},
		}},
		{"call.uni (retval0), vprintf, (param0, param1);", &Instr{
			Mnemonic: "call", Mods: []string{"uni"},
			Args: []Operand{
				&List{Elems: []Operand{&Sym{Name: "retval0"}}},
				&Sym{Name: "vprintf"},
				&List{Elems: []Operand{&Sym{Name: "param0"}, &Sym{Name: "param1"}}},
			},
		}},
		{"cp.async.bulk.tensor.2d.shared::cluster.global [%r1], [%rd1, {%r2, %r3}], [%r4];", &Instr{
			Mnemonic: "cp", Mods: []string{"async", "bulk", "tensor", "2d", "shared::cluster", "global"},
			Args: []Operand{
				&Addr{Base: &Reg{"%r1"}},
				&CoordAddr{Ref: &Reg{"%rd1"}, Coords: []Operand{&Reg{"%r2"}, &Reg{"%r3"}}},
				&Addr{Base: &Reg{"%r4"}},
			},
		}},
		{"mov.f32 %f1, 0f3F800000;", &Instr{
			Mnemonic: "mov", Mods: []string{"f32"},
			Args: []Operand{&Reg{"%f1"}, &Imm{"0f3F800000"}},
		}},
		{"add.s32 %r1, %r2, (1+2);", &Instr{
			Mnemonic: "add", Mods: []string{"s32"},
			Args: []Operand{&Reg{"%r1"}, &Reg{"%r2"}, &RawOperand{"(1+2)"}},
		}},
	}
	for _, tt := range tests {
		m, err := ParseString(".entry k()\n{\n" + tt.src + "\n}\n")
		if err != nil {
			t.Errorf("%s: %v", tt.src, err)
			continue
		}
		f := m.Func("k")
		got := Instrs(f.Body)
		if len(got) != 1 {
			t.Errorf("%s: got %d instructions", tt.src, len(got))
			continue
		}
		clearLines(got[0])
		if !reflect.DeepEqual(got[0], tt.want) {
			t.Errorf("%s:\ngot  %#v\nwant %#v", tt.src, got[0], tt.want)
		}
		if s := got[0].String(); squash(s) != squash(tt.src) && !strings.Contains(tt.src, "0x10") {
			t.Errorf("%s: prints as %s", tt.src, s)
		}
	}
}

func TestParseDecls(t *testing.T) {
	const src = `.version 9.5
.target sm_121a, debug
.address_size 64
.file 1 "/src/k.cu", 1700000000, 1234
.extern .shared .align 16 .b8 smem[];
.global .align 4 .u32 table[2][3] = {1, 2, 3, 4, 5, 6};
.visible .func (.param .b32 ret) f(.param .b32 x)
.noreturn
;
.visible .entry k(
	.param .u64 .ptr .global .align 16 out,
	.param .align 8 .b8 s[24]
)
.maxntid 128, 1, 1
.minnctapersm 2
{
	.reg .pred %p<3>;
	.reg .b32 %r1, %r2;
	.reg .v4 .f32 %v;
	.loc 1 7 3
$L0:
	{
	.reg .b32 inner;
	}
	ret;
}
`
	m, err := ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	clearLines(m)
	want := []Decl{
		&Version{Major: 9, Minor: 5},
		&Target{Names: []string{"sm_121a", "debug"}},
		&AddressSize{Bits: 64},
		&File{Index: 1, Name: "/src/k.cu", Rest: "1700000000, 1234"},
		&Var{Linkage: []string{"extern"}, Space: "shared", Align: 16, Type: "b8", Declared: []Declarator{{Name: "smem", Dims: []int{-1}}}},
		&Var{Space: "global", Align: 4, Type: "u32", Declared: []Declarator{{Name: "table", Dims: []int{2, 3}, Init: "{1, 2, 3, 4, 5, 6}"}}},
		&Func{
			Linkage: []string{"visible"},
			Returns: []*Var{{Space: "param", Type: "b32", Declared: []Declarator{{Name: "ret"}}}},
			Name:    "f",
			Params:  []*Var{{Space: "param", Type: "b32", Declared: []Declarator{{Name: "x"}}}},
			Attrs:   []*Directive{{Name: ".noreturn"}},
		},
		&Func{
			Linkage: []string{"visible"},
			Entry:   true,
			Name:    "k",
			Params: []*Var{
				{Space: "param", Type: "u64", Ptr: &Ptr{Space: "global", Align: 16}, Declared: []Declarator{{Name: "out"}}},
				{Space: "param", Align: 8, Type: "b8", Declared: []Declarator{{Name: "s", Dims: []int{24}}}},
			},
			Attrs: []*Directive{{Name: ".maxntid", Args: "128, 1, 1"}, {Name: ".minnctapersm", Args: "2"}},
			Body: &Block{Stmts: []Stmt{
				&Var{Space: "reg", Type: "pred", Declared: []Declarator{{Name: "%p", Count: 3}}},
				&Var{Space: "reg", Type: "b32", Declared: []Declarator{{Name: "%r1"}, {Name: "%r2"}}},
				&Var{Space: "reg", Vector: 4, Type: "f32", Declared: []Declarator{{Name: "%v"}}},
				&Directive{Name: ".loc", Args: "1 7 3"},
				&Label{Name: "$L0"},
				&Block{Stmts: []Stmt{
					&Var{Space: "reg", Type: "b32", Declared: []Declarator{{Name: "inner"}}},
				}},
				&Instr{Mnemonic: "ret"},
			}},
		},
	}
	if len(m.Decls) != len(want) {
		t.Fatalf("got %d decls, want %d", len(m.Decls), len(want))
	}
	for i := range want {
		if !reflect.DeepEqual(m.Decls[i], want[i]) {
			t.Errorf("decl %d:\ngot  %#v\nwant %#v", i, m.Decls[i], want[i])
		}
	}
	if m.Version() != "9.5" || m.Target() != "sm_121a" {
		t.Errorf("Version, Target = %q, %q", m.Version(), m.Target())
	}
	checkRoundTrip(t, src)
}

func TestParseErrors(t *testing.T) {
	tests := []struct{ src, want string }{
		{".entry k() {", "unterminated block"},
		{".entry k() { add.s32 %r1 %r2; }", "want , or ;"},
		{".version x", "malformed .version"},
		{"add.s32 %r1, %r2, %r3;", "unexpected"},
		{`.file 1 "x`, "unterminated string"},
		{".entry k() { /* x", "unterminated block comment"},
	}
	for _, tt := range tests {
		_, err := ParseString(tt.src)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%q: error %v, want %q", tt.src, err, tt.want)
		}
	}
}

func TestIntermediateSource(t *testing.T) {
	const src = `.version 9.4
.target sm_121
.address_size 64
.nv_intermediate_source_section {
    .code_block {
        .source_begin
            // a brace that never closes: {
            fn tile(x) { if x > 0 /* and a block comment opener "quote
        .source_end
    }
}
.visible .entry after()
{
	ret;
}
`
	m, err := ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	if m.Func("after") == nil {
		t.Fatal("kernel after the section is missing")
	}
	if raw, ok := m.Decls[3].(*Raw); !ok || !strings.Contains(raw.Text, "fn tile(x)") {
		t.Fatalf("section not kept verbatim: %#v", m.Decls[3])
	}
	checkRoundTrip(t, src)
}

func TestImm(t *testing.T) {
	tests := []struct {
		text string
		i    int64
		iok  bool
		u    uint64
		uok  bool
	}{
		{"42", 42, true, 42, true},
		{"-7", -7, true, 0, false},
		{"0x10", 16, true, 16, true},
		{"0b101", 5, true, 5, true},
		{"017", 15, true, 15, true},
		{"4U", 4, true, 4, true},
		{"0xffffffffffffffff", -1, true, 1<<64 - 1, true},
		{"0f3F800000", 0, false, 0, false},
		{".5", 0, false, 0, false},
	}
	for _, tt := range tests {
		x := &Imm{Text: tt.text}
		if i, ok := x.Int(); i != tt.i || ok != tt.iok {
			t.Errorf("Imm(%s).Int() = %d, %v; want %d, %v", tt.text, i, ok, tt.i, tt.iok)
		}
		if u, ok := x.Uint(); u != tt.u || ok != tt.uok {
			t.Errorf("Imm(%s).Uint() = %d, %v; want %d, %v", tt.text, u, ok, tt.u, tt.uok)
		}
	}
}

func TestDotFloat(t *testing.T) {
	m, err := ParseString(".entry k() { mov.f32 %f1, .5; }")
	if err != nil {
		t.Fatal(err)
	}
	in := Instrs(m.Func("k").Body)[0]
	if x, ok := in.Args[1].(*Imm); !ok || x.Text != ".5" {
		t.Fatalf("operand %#v, want Imm .5", in.Args[1])
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

func TestPrintError(t *testing.T) {
	m, err := ParseString(".version 9.5\n.target sm_121a\n")
	if err != nil {
		t.Fatal(err)
	}
	if err := Print(failWriter{}, m); err == nil || err.Error() != "disk full" {
		t.Fatalf("Print error %v, want disk full", err)
	}
}
