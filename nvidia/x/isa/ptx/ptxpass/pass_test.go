package ptxpass

import (
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func parseFunc(t *testing.T, body string) (*ptxast.Module, *ptxast.Func) {
	t.Helper()
	m, err := ptxast.ParseString(".version 8.8\n.target sm_121a\n.address_size 64\n.visible .entry k(.param .u64 p)\n{\n" + body + "\n}\n")
	if err != nil {
		t.Fatal(err)
	}
	return m, m.Func("k")
}

func TestAccess(t *testing.T) {
	tests := []struct {
		src        string
		defs, uses []string
		exact      bool
	}{
		{"add.s32 %r1, %r2, 4;", []string{"%r1"}, []string{"%r2"}, true},
		{"add.s32 %r1, %r1, %r1;", []string{"%r1"}, []string{"%r1", "%r1"}, true},
		{"@%p1 mov.u32 %r1, %tid.x;", []string{"%r1"}, []string{"%p1"}, false},
		{"ld.global.v2.f32 {%f1, _}, [%rd1+8];", []string{"%f1"}, []string{"%rd1"}, true},
		{"st.global.f32 [%rd1], %f1;", nil, []string{"%rd1", "%f1"}, true},
		{"setp.lt.and.s32 %p1|%p2, %r1, %r2, !%p3;", []string{"%p1", "%p2"}, []string{"%r1", "%r2", "%p3"}, true},
		{"add.cc.u32 %r1, %r2, %r3;", []string{"%r1"}, []string{"%r1", "%r2", "%r3"}, false},
		{"wgmma.fence.sync.aligned;", nil, nil, false},
		{"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1, %f2}, {%r1}, {%r2}, {%f3, %f4};", []string{"%f1", "%f2"}, []string{"%f1", "%f2", "%r1", "%r2", "%f3", "%f4"}, false},
		{"add.s32 %r1, %r2, (%r3+1);", []string{"%r1"}, []string{"%r3", "%r1", "%r2"}, false},
	}
	for _, tt := range tests {
		_, f := parseFunc(t, tt.src)
		in := ptxast.Instrs(f.Body)[0]
		defs, uses, exact := Access(in)
		if !reflect.DeepEqual(defs, tt.defs) || !reflect.DeepEqual(uses, tt.uses) || exact != tt.exact {
			t.Errorf("%s: Access = %q, %q, %v; want %q, %q, %v", tt.src, defs, uses, exact, tt.defs, tt.uses, tt.exact)
		}
	}
}

const loop = `
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	mov.u32 %r1, 0;
	mov.u32 %r2, 0;
$L_loop:
	add.s32 %r2, %r2, %r1;
	add.s32 %r1, %r1, 1;
	setp.lt.u32 %p1, %r1, 10;
	@%p1 bra $L_loop;
	@!%p1 ret;
	st.global.u32 [%rd1], %r2;
	ret;
`

func TestCFG(t *testing.T) {
	_, f := parseFunc(t, loop)
	g := NewCFG(f)
	type shape struct {
		labels []string
		n      int
		succs  []int
	}
	var got []shape
	for _, b := range g.Blocks {
		s := shape{labels: b.Labels, n: len(b.Instrs)}
		for _, x := range b.Succs {
			s.succs = append(s.succs, x.Index)
		}
		got = append(got, s)
	}
	want := []shape{
		{nil, 2, []int{1}},
		{[]string{"$L_loop"}, 4, []int{1, 2}},
		{nil, 1, []int{3}},
		{nil, 2, nil},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("blocks %+v, want %+v", got, want)
	}
	lv := NewLiveness(g)
	if in := keys(lv.In[1]); !slices.Equal(in, []string{"%r1", "%r2", "%rd1"}) {
		t.Errorf("live into the loop: %q", in)
	}
	if in := keys(lv.In[0]); !slices.Equal(in, []string{"%rd1"}) {
		t.Errorf("live at entry: %q", in)
	}
}

// Inline assembly repeats label names in each "{ }" scope. A branch
// must go to the label in its own scope, or the code between the scopes
// becomes unreachable.
func TestCFGScopedLabels(t *testing.T) {
	const body = `.reg .pred %p;
.reg .u32 %r<3>;
{
again:
setp.ne.u32 %p, %r1, 0;
@%p bra done;
bra again;
done:
}
add.u32 %r1, %r1, 2;
{
again:
setp.ne.u32 %p, %r1, 0;
@%p bra done;
bra again;
done:
}
bra out;
{
out:
add.u32 %r2, %r1, 2;
bra done;
}
out:
done:
ret;`
	_, f := parseFunc(t, body)
	g := NewCFG(f)
	var got [][]int
	for _, b := range g.Blocks {
		var succs []int
		for _, s := range b.Succs {
			succs = append(succs, s.Index)
		}
		got = append(got, succs)
	}
	// Blocks 0-2 are the first scope's again, bra again and done; 3-5
	// the second's; 6 is the inner out, which "bra out" cannot see, and
	// 7 the outer out and done, which the inner done labels hide and
	// which block 6 reaches from its nested scope.
	want := [][]int{{2, 1}, {0}, {3}, {5, 4}, {3}, {7}, {7}, nil}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("successors %v, want %v", got, want)
	}
}

func keys(s Set) []string {
	var ks []string
	for k := range s {
		ks = append(ks, k)
	}
	slices.Sort(ks)
	return ks
}

func TestNewDefUse(t *testing.T) {
	_, f := parseFunc(t, loop)
	du := NewDefUse(f)
	if n := len(du.Defs["%r1"]); n != 2 {
		t.Errorf("%%r1 has %d defs, want 2", n)
	}
	if n := len(du.Uses["%r2"]); n != 2 {
		t.Errorf("%%r2 has %d uses, want 2", n)
	}
	if n := len(du.Uses["%p1"]); n != 2 {
		t.Errorf("%%p1 has %d uses, want 2", n)
	}
}

func TestRemoveDeadRegs(t *testing.T) {
	tests := []struct {
		name string
		body string
		gone []string // opcodes of the deleted instructions, in order
	}{
		{"dead chain", `
	mov.u32 %r1, %tid.x;
	add.s32 %r2, %r1, 1;
	mul.lo.s32 %r3, %r2, 2;
	ret;`, []string{"mov.u32", "add.s32", "mul.lo.s32"}},
		{"loop-carried value kept", loop, nil},
		{"dead loop counter copy", loop + "\n", nil},
		{"guarded def does not kill", `
	mov.u32 %r1, 5;
	@%p1 mov.u32 %r1, 0;
	st.global.u32 [%rd1], %r1;
	ret;`, nil},
		{"overwritten value", `
	mov.u32 %r1, 5;
	mov.u32 %r1, 6;
	st.global.u32 [%rd1], %r1;
	ret;`, []string{"mov.u32"}},
		{"loads, atomics and .cc kept", `
	ld.global.u32 %r1, [%rd1];
	atom.global.add.u32 %r2, [%rd1], 1;
	add.cc.u32 %r3, %r4, %r5;
	ret;`, nil},
		{"read in raw operand", `
	mov.u32 %r1, 5;
	add.s32 %r2, %r3, (%r1+1);
	st.global.u32 [%rd1], %r2;
	ret;`, nil},
		{"shadowed register", `
	mov.u32 %r1, 5;
	{
	.reg .b32 %r1;
	mov.u32 %r1, 6;
	}
	ret;`, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := "\t.reg .b32 %r<6>;\n\t.reg .b64 %rd<2>;\n\t.reg .pred %p<2>;" + tt.body
			_, f := parseFunc(t, body)
			before := ptxast.Instrs(f.Body)
			n := RemoveDeadRegs(f)
			after := ptxast.Instrs(f.Body)
			var gone []string
			for _, in := range before {
				if !slices.Contains(after, in) {
					gone = append(gone, in.Opcode())
				}
			}
			if n != len(gone) || !reflect.DeepEqual(gone, tt.gone) {
				t.Errorf("deleted %d: %q, want %q", n, gone, tt.gone)
			}
		})
	}
}

func TestTimingProbe(t *testing.T) {
	m, _ := parseFunc(t, `
	.reg .pred %p<2>;
	@%p1 ret;
	{
	exit;
	}
$L_end:
	ret;`)
	changed, err := Run(m, TimingProbe{})
	if err != nil || !slices.Equal(changed, []string{"timingprobe"}) {
		t.Fatalf("Run = %q, %v", changed, err)
	}
	const want = `.visible .global .align 8 .u64 __ptxprobe_k[2];

.visible .entry k(
	.param .u64 p
)
{
	.reg .b64 %ptxprobe<3>;
	mov.u64 %ptxprobe0, %globaltimer;
	.reg .pred %p<2>;
	@%p1 mov.u64 %ptxprobe1, %globaltimer;
	@%p1 sub.u64 %ptxprobe2, %ptxprobe1, %ptxprobe0;
	@%p1 red.global.add.u64 [__ptxprobe_k], %ptxprobe2;
	@%p1 red.global.add.u64 [__ptxprobe_k+8], 1;
	@%p1 ret;
	{
		mov.u64 %ptxprobe1, %globaltimer;
		sub.u64 %ptxprobe2, %ptxprobe1, %ptxprobe0;
		red.global.add.u64 [__ptxprobe_k], %ptxprobe2;
		red.global.add.u64 [__ptxprobe_k+8], 1;
		exit;
	}
$L_end:
	mov.u64 %ptxprobe1, %globaltimer;
	sub.u64 %ptxprobe2, %ptxprobe1, %ptxprobe0;
	red.global.add.u64 [__ptxprobe_k], %ptxprobe2;
	red.global.add.u64 [__ptxprobe_k+8], 1;
	ret;
}
`
	if got := m.String(); !strings.HasSuffix(got, want) {
		t.Errorf("got\n%s\nwant suffix\n%s", got, want)
	}
	if _, err := Run(m, TimingProbe{}); err == nil || !strings.Contains(err.Error(), "already declares %ptxprobe") {
		t.Errorf("second probe: %v", err)
	}
	if _, err := Run(m, TimingProbe{Funcs: []string{"nope"}}); err == nil || !strings.Contains(err.Error(), "timingprobe: no function nope") {
		t.Errorf("missing function: %v", err)
	}
}

func TestDeadRegsKeepsReturnRegs(t *testing.T) {
	// The function returns at an explicit ret, at a guarded ret, and by
	// falling off its end.
	for _, end := range []string{"ret;", "@%p ret;", ""} {
		m, err := ptxast.ParseString(`.version 8.8
.target sm_121a
.address_size 64
.func (.reg .b32 %out) f(.reg .b32 %x, .reg .pred %p)
{
	.reg .b32 %r<2>;
	add.s32 %out, %x, 1;
	mul.lo.s32 %r1, %x, 3;
	` + end + `
}
`)
		if err != nil {
			t.Fatal(err)
		}
		f := m.Func("f")
		if n := RemoveDeadRegs(f); n != 1 {
			t.Fatalf("end %q: deleted %d instructions, want 1 (the mul)", end, n)
		}
		if ins := ptxast.Instrs(f.Body); ins[0].Opcode() != "add.s32" {
			t.Fatalf("end %q: add writing the return register was deleted: %v", end, ins)
		}
	}
}
