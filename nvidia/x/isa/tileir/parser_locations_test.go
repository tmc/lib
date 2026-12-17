package tileir

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// In cuda-tile's test/Bytecode/debug_info.mlir the function location
// follows its closing brace. Each di_loc points to a file location and
// a subprogram. The file spelling in the location is the wire identity.
const scopedText = `cuda_tile.module @kernels {
  cuda_tile.entry @k() {
    %x = cuda_tile.constant {value = 42} : tile<i32> loc(#op)
    cuda_tile.return loc(#unknown)
  } loc(#fn)
} loc(#unknown)
#file = #cuda_tile.di_file<"k.go" in "/tmp">
#unit = #cuda_tile.di_compile_unit<file = #file>
#sp = #cuda_tile.di_subprogram<
  file = #file, line = 8, name = "source", linkageName = "k",
  compileUnit = #unit, scopeLine = 8>
#unknown = loc(unknown)
#fn = #cuda_tile.di_loc<#start in #sp>
#op = #cuda_tile.di_loc<loc("k.go":10:5) in #sp>
#start = loc("k.go":8:3)
`

func TestTextScopedLocations(t *testing.T) {
	m, err := ParseString(scopedText)
	if err != nil {
		t.Fatal(err)
	}
	fnLoc := Location{File: "k.go", Line: 8, Column: 3, Scope: "source"}
	opLoc := Location{File: "k.go", Line: 10, Column: 5, Scope: "source"}
	for range 2 {
		fn := m.Functions[0]
		if fn.Loc != fnLoc || fn.LocRef != "fn" || fn.Operations[0].Loc != opLoc || m.Locations["op"] != opLoc {
			t.Fatalf("function %q: %#v, op %#v, aliases %#v", fn.LocRef, fn.Loc, fn.Operations[0].Loc, m.Locations)
		}
		if fn.Operations[1].Loc != (Location{}) {
			t.Fatalf("unknown return location = %#v", fn.Operations[1].Loc)
		}
		before := m.String()
		code, err := m.EncodeBytecode()
		if err != nil {
			t.Fatal(err)
		}
		bm, err := DecodeBytecodeBytes(code)
		if err != nil {
			t.Fatal(err)
		}
		if bm.Functions[0].Loc != fnLoc || bm.Functions[0].Operations[0].Loc.Line != 10 || bm.Functions[0].Operations[1].Loc != (Location{}) {
			t.Fatalf("decoded function = %+v", bm.Functions[0])
		}
		if m.String() != before {
			t.Fatal("encoding changed the source module")
		}
		m, err = ParseString(before)
		if err != nil {
			t.Fatalf("reparse: %v\n%s", err, before)
		}
	}
}

func TestTextDirectLocations(t *testing.T) {
	m, err := ParseString(regionTexts["reduce in for"])
	if err != nil {
		t.Fatal(err)
	}
	fn := m.Functions[0]
	fn.Loc = Location{File: "kernel.go", Line: 5, Column: 3, Scope: "source"}
	for i, op := range fn.AllOperations() {
		if i%3 != 1 {
			op.Loc = Location{File: "kernel.go", Line: 100 + i, Column: i}
		}
	}
	text := m.String()
	printed, err := ParseString(text)
	if err != nil {
		t.Fatalf("parse: %v\n%s", err, text)
	}
	if printed.Functions[0].Loc != fn.Loc {
		t.Fatalf("function location = %#v, want %#v\n%s", printed.Functions[0].Loc, fn.Loc, text)
	}
	got, want := printed.AllOperations(), m.AllOperations()
	if len(got) != len(want) {
		t.Fatalf("%d operations, want %d\n%s", len(got), len(want), text)
	}
	for i, op := range got {
		if op.Loc != want[i].Loc {
			t.Errorf("op %d %s: got %#v want %#v", i, op.OpCode, op.Loc, want[i].Loc)
		}
	}
	for _, v := range ASTBytecodeVersions() {
		a, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		b, err := printed.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a, b) {
			t.Errorf("%v: text round trip changed bytecode", v)
		}
	}
}

func TestTextInlineLocations(t *testing.T) {
	for _, src := range []string{
		`entry @k() loc("k.go":8) { cuda_tile.return loc("k.go":9:5) }`,
		`entry @k() { cuda_tile.return loc("k.go":9:5) } loc("k.go":8)`,
		"entry @k() {\n  cuda_tile.return loc(\"k.go\":9:5)\n} loc(\"k.go\":8)",
	} {
		m, err := ParseString(src)
		if err != nil {
			t.Errorf("%s: %v", src, err)
			continue
		}
		fn := m.Functions[0]
		op := fn.Operations[0]
		if fn.Loc != (Location{File: "k.go", Line: 8}) || op.Loc != (Location{File: "k.go", Line: 9, Column: 5}) {
			t.Errorf("%s: got %#v and %#v", src, fn.Loc, op.Loc)
		}
		op.Loc.Line = 13
		if got := op.String(); got != `cuda_tile.return loc("k.go":13:5)` {
			t.Errorf("edited operation = %s", got)
		}
		op.Loc = Location{}
		if got := op.String(); got != "cuda_tile.return" {
			t.Errorf("cleared operation = %s", got)
		}
	}
}

func TestTextInvalidLocationReference(t *testing.T) {
	m, err := ParseString(scopedText)
	if err != nil {
		t.Fatal(err)
	}
	m.Functions[0].Operations[0].Loc.Line++
	if _, err = m.EncodeBytecode(); !errors.Is(err, ErrUnsupportedASTEncoding) {
		t.Errorf("stale op alias: %v", err)
	}
	for _, src := range []string{
		strings.Replace(scopedText, `linkageName = "k"`, `linkageName = "other"`, 1),
		strings.Replace(scopedText, `loc(#op)`, `loc(#missing)`, 1),
		strings.Replace(scopedText, `loc(#fn)`, `loc(#missing)`, 1),
		strings.Replace(scopedText, `#start = loc("k.go":8:3)`, `#start = loc(#start)`, 1),
	} {
		m, err := ParseString(src)
		if err == nil {
			_, err = m.EncodeBytecode()
			if !errors.Is(err, ErrUnsupportedASTEncoding) {
				t.Errorf("invalid reference accepted: %v\n%s", err, src)
			}
		}
	}
}

func TestTextUnknownNoDebug(t *testing.T) {
	const plain = "cuda_tile.module @m {\n  cuda_tile.entry @k() {\n    cuda_tile.return\n  }\n}\n"
	m, err := ParseString(plain)
	if err != nil {
		t.Fatal(err)
	}
	if got := m.String(); got != plain {
		t.Fatalf("unannotated text changed:\n%s", got)
	}
	want, err := m.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{
		`entry @k() { cuda_tile.return loc(unknown) } loc(unknown)`,
		`entry @k() { cuda_tile.return loc(#u) } loc(#u)
#u = loc(unknown)`,
	} {
		m, err := ParseString(text)
		if err != nil {
			t.Fatal(err)
		}
		got, err := m.EncodeBytecode()
		if err != nil || !bytes.Equal(got, want) {
			t.Errorf("unknown coordinates changed bytecode, err %v", err)
		}
	}
}

func TestTextLocationPunctuation(t *testing.T) {
	// The quote, brace and parentheses are part of the path.
	const file = "src/}) loc(\"x\").go"
	m := &Module{Name: "m", Functions: []*Function{{Name: "k", Entry: true, Loc: Location{File: file, Line: 4},
		Operations: []*Operation{{OpCode: "cuda_tile.return", Loc: Location{File: file, Line: 5}}}}}}
	src := m.String()
	r, err := ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	fn := r.Functions[0]
	if fn.Loc != m.Functions[0].Loc || len(fn.Operations) != 1 || fn.Operations[0].Loc != m.Functions[0].Operations[0].Loc {
		t.Fatalf("source punctuation changed parsed function %+v\n%s", fn, src)
	}
}

func TestTextScopedAliasesDoNotCollide(t *testing.T) {
	text := strings.ReplaceAll(scopedText, "#op", "#tileir0_sub")
	text = strings.Replace(text, `line = 8, name`, `line = 8, // declaration
 name`, 1)
	text = strings.Replace(text, `#file = #cuda_tile.di_file<"k.go" in "/tmp">`, `#file = #cuda_tile.di_file<"k.go" in "/tmp"> // debug file`, 1)
	m, err := ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if m.Locations["tileir0_sub"] != (Location{File: "k.go", Line: 10, Column: 5, Scope: "source"}) {
			t.Fatalf("lost scoped alias: %#v", m.Locations)
		}
		m, err = ParseString(m.String())
		if err != nil {
			t.Fatal(err)
		}
	}
}
