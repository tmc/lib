package equiv

import (
	"go/parser"
	"go/token"
	"os"
	"strconv"
	"strings"
	"testing"
)

func TestFold(t *testing.T) {
	b := NewBuilder()
	x := b.Var("x", BVSort(32))
	tests := []struct {
		name string
		got  *Term
		want *Term
	}{
		{"add consts", b.Add(b.BV(0xffffffff, 32), b.BV(2, 32)), b.BV(1, 32)},
		{"add zero", b.Add(x, b.BV(0, 32)), x},
		{"mul one", b.Mul(b.BV(1, 32), x), x},
		{"shl past width", b.Shl(b.BV(1, 32), b.BV(32, 32)), b.BV(0, 32)},
		{"ashr past width", b.AShr(b.BV(0x80000000, 32), b.BV(40, 32)), b.BV(0xffffffff, 32)},
		{"udiv by zero", b.UDiv(b.BV(7, 32), b.BV(0, 32)), b.BV(0xffffffff, 32)},
		{"urem by zero", b.URem(b.BV(7, 32), b.BV(0, 32)), b.BV(7, 32)},
		{"sign extend", b.SignExt(b.BV(0x80, 8), 16), b.BV(0xff80, 16)},
		{"extract of extend", b.Extract(b.ZeroExt(x, 64), 31, 0), x},
		{"slt", b.Slt(b.BV(0xffffffff, 32), b.BV(0, 32)), b.Bool(true)},
		{"ult", b.Ult(b.BV(0xffffffff, 32), b.BV(0, 32)), b.Bool(false)},
		{"interned", b.Add(x, b.BV(3, 32)), b.Add(x, b.BV(3, 32))},
		{"from to bits", b.FromBits(b.ToBits(b.FromBits(x))), b.FromBits(x)},
		{"fadd commutes", b.FAdd(RNE, b.FromBits(b.Var("y", BVSort(32))), b.FromBits(x)), b.FAdd(RNE, b.FromBits(x), b.FromBits(b.Var("y", BVSort(32))))},
	}
	for _, tt := range tests {
		if tt.got != tt.want {
			t.Errorf("%s: got %s, want %s", tt.name, expr2(tt.got), expr2(tt.want))
		}
	}
	// A constant is held in 64 bits, so above 64 bits negation and
	// complement are left to the solver.
	for _, w := range []*Term{b.Neg(b.BV(1, 66)), b.BVNot(b.BV(0, 66))} {
		if _, ok := w.Const(); ok {
			t.Errorf("folded %s to a 66-bit constant", expr2(w))
		}
	}
}

func expr2(t *Term) string {
	if t.op == OpConst || t.op == OpVar {
		return ref(t)
	}
	return expr(t)
}

func TestScript(t *testing.T) {
	b := NewBuilder()
	x := b.Var("cand.x", BVSort(32))
	f := b.FAdd(RNE, b.FromBits(x), b.FromBits(b.BV(0x3f800000, 32)))
	q := &Query{Assert: []*Term{b.Not(b.Eq(b.ToBits(f), x))}, Values: []*Term{x}}
	s := q.script()
	for _, want := range []string{
		"(declare-const |cand.x| (_ BitVec 32))",
		"((_ to_fp 8 24) #x3f800000)",
		"(fp.add RNE",
		"(fp.isNaN",
		"#x7fffffff",
		"(check-sat)",
		"(get-value (|cand.x|))",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("script lacks %q:\n%s", want, s)
		}
	}
}

func TestParseResult(t *testing.T) {
	tests := []struct {
		name  string
		out   string
		n     int
		want  Status
		vals  []uint64
		error bool
	}{
		{"unsat", "unsat\n", 1, Unsat, nil, false},
		{"unsat with model error", "unsat\n(error \"line 9 column 10: model is not available\")\n", 1, Unsat, nil, false},
		{"sat", "sat\n((|n| #x00000005)\n (t12 #b1)\n (t13 (_ bv7 40)) (t14 true))\n", 4, Sat, []uint64{5, 1, 7, 1}, false},
		{"timeout", "timeout\n", 0, Unknown, nil, false},
		{"unknown", "unknown\n", 0, Unknown, nil, false},
		{"error", "(error \"bad\")\n", 0, Unknown, nil, false},
		{"empty", "", 0, Unknown, nil, false},
		{"short model", "sat\n((|n| #x00000005))\n", 2, Unknown, nil, true},
	}
	for _, tt := range tests {
		r, err := parseResult(tt.out, tt.n)
		if (err != nil) != tt.error {
			t.Errorf("%s: err = %v", tt.name, err)
			continue
		}
		if err != nil {
			continue
		}
		if r.Status != tt.want {
			t.Errorf("%s: status %v, want %v", tt.name, r.Status, tt.want)
		}
		if len(tt.vals) > 0 && len(r.Values) != len(tt.vals) {
			t.Errorf("%s: values %v, want %v", tt.name, r.Values, tt.vals)
		}
		for i := range tt.vals {
			if i < len(r.Values) && r.Values[i] != tt.vals[i] {
				t.Errorf("%s: value %d = %d, want %d", tt.name, i, r.Values[i], tt.vals[i])
			}
		}
	}
}

// The core is vendor-neutral and imports only the standard library.
func TestStdlibOnly(t *testing.T) {
	ents, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	for _, e := range ents {
		if !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, e.Name(), nil, parser.ImportsOnly)
		if err != nil {
			t.Fatal(err)
		}
		for _, imp := range f.Imports {
			p, _ := strconv.Unquote(imp.Path.Value)
			if strings.Contains(strings.Split(p, "/")[0], ".") {
				t.Errorf("%s imports non-stdlib package %q", e.Name(), p)
			}
		}
	}
}
