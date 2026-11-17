package kernel

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

func TestLayout(t *testing.T) {
	src, err := os.ReadFile("testdata/all.devlayout")
	if err != nil {
		t.Fatal(err)
	}
	spec, err := ParseLayout("all.devlayout", src)
	if err != nil {
		t.Fatal(err)
	}
	type at struct {
		name      string
		off, size int64
	}
	tests := []struct {
		name        string
		size, align int64
		fields      []at
	}{
		{"Inner", 16, 8, []at{{"a", 0, 1}, {"b", 8, 8}}},
		{"Outer", 80, 8, []at{
			{"flag", 0, 1}, {"shrt", 2, 2}, {"in", 8, 16}, {"ptrs", 24, 24},
			{"grid", 48, 12}, {"pad", 60, 4}, {"next", 64, 8}, {"last", 72, 8},
		}},
		{"Tail", 16, 8, []at{{"x", 0, 8}, {"y", 8, 4}}},
		{"Arr", 40, 8, []at{{"a", 0, 4}, {"r", 8, 32}}},
	}
	if len(spec.Structs) != len(tests) {
		t.Fatalf("got %d structs, want %d", len(spec.Structs), len(tests))
	}
	for i, tt := range tests {
		r := spec.Structs[i]
		if r.GoName != tt.name || r.Size != tt.size || r.Align != tt.align {
			t.Errorf("struct %d = %s size %d align %d, want %s size %d align %d",
				i, r.GoName, r.Size, r.Align, tt.name, tt.size, tt.align)
		}
		if len(r.Fields) != len(tt.fields) {
			t.Errorf("%s: %d fields, want %d", r.GoName, len(r.Fields), len(tt.fields))
			continue
		}
		for j, w := range tt.fields {
			f := r.Fields[j]
			if f.CName != w.name || f.Offset != w.off || f.Type.Size != w.size {
				t.Errorf("%s field %d = %s at %d size %d, want %s at %d size %d",
					r.GoName, j, f.CName, f.Offset, f.Type.Size, w.name, w.off, w.size)
			}
		}
	}
}

func TestParseErrors(t *testing.T) {
	tests := []struct {
		name, src, want string
	}{
		{"empty", "", "no structs"},
		{"header", "struct A {\n}\n", `want "struct GoName c_name {"`},
		{"nofields", "struct A a {\n}\n", "has no fields"},
		{"open", "struct A a {\nX x int32\n", "not closed"},
		{"field", "struct A a {\nX int32\n}\n", `want "GoName c_name type"`},
		{"type", "struct A a {\nX x int\n}\n", `unknown type "int"`},
		{"forward", "struct A a {\nX x B\n}\nstruct B b {\nY y int32\n}\n", `unknown type "B"`},
		{"self", "struct A a {\nX x A\n}\n", `unknown type "A"`},
		{"arraylen", "struct A a {\nX x [0]int32\n}\n", "bad array length"},
		{"arraysyntax", "struct A a {\nX x [2int32\n}\n", "bad array type"},
		{"goname", "struct A a {\n1X x int32\n}\n", "bad Go name"},
		{"cname", "struct A a {\nX x-y int32\n}\n", "bad C name"},
		{"ckeyword", "struct A a {\nX short int32\n}\n", "bad C name"},
		{"cstructkeyword", "struct A class {\nX x int32\n}\n", "bad C name"},
		{"cblank", "struct A a {\nX _ int32\n}\n", "bad C name"},
		{"gofield", "struct A a {\nX x int32\nX y int32\n}\n", "field X declared twice"},
		{"cfield", "struct A a {\nX x int32\nY x int32\n}\n", "C field x declared twice"},
		{"gostruct", "struct A a {\nX x int32\n}\nstruct A b {\nX x int32\n}\n", "struct A declared twice"},
		{"cstruct", "struct A a {\nX x int32\n}\nstruct B a {\nX x int32\n}\n", "C struct a declared twice"},
		{"danglingdoc", "struct A a {\nX x int32\n// what\n}\n", "documents nothing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ParseLayout("t.devlayout", []byte(tt.src))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Parse = %v, want error containing %q", err, tt.want)
			}
		})
	}
}

func TestBlankPadding(t *testing.T) {
	spec, err := ParseLayout("t.devlayout", []byte("struct A a {\n_ p0 int32\n_ p1 int32\nX x int64\n}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if got := spec.Structs[0].Fields[2].Offset; got != 8 {
		t.Errorf("offset of x = %d, want 8", got)
	}
}

// TestGolden checks the generated Go and CUDA against testdata. Run with
// -update to rewrite them.
func TestGolden(t *testing.T) {
	src, err := os.ReadFile("testdata/all.devlayout")
	if err != nil {
		t.Fatal(err)
	}
	spec, err := ParseLayout("all.devlayout", src)
	if err != nil {
		t.Fatal(err)
	}
	gosrc, err := spec.GoSource("p", "allHeader")
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range []struct {
		file string
		got  []byte
	}{
		{"testdata/all.go.golden", gosrc},
		{"testdata/all.h.golden", []byte(spec.Header())},
		{"testdata/all.check.golden", []byte(spec.CheckSource())},
	} {
		if *update {
			if err := os.WriteFile(g.file, g.got, 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		want, err := os.ReadFile(g.file)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(g.got, want) {
			t.Errorf("%s differs:\n%s", g.file, g.got)
		}
	}
}

func TestCompare(t *testing.T) {
	spec, err := ParseLayout("t.devlayout", []byte("struct A a {\nX x int32\nY y int64\n}\n"))
	if err != nil {
		t.Fatal(err)
	}
	want := []int64{16, 8, 0, 4, 8, 8}
	for i, c := range spec.Checks() {
		if c.Want != want[i] {
			t.Errorf("check %d %s = %d, want %d", i, c.Name, c.Want, want[i])
		}
	}
	if err := spec.Compare(want); err != nil {
		t.Errorf("Compare(spec values) = %v", err)
	}
	bad := []int64{16, 8, 0, 4, 4, 8}
	err = spec.Compare(bad)
	if err == nil || !strings.Contains(err.Error(), "offsetof(a, y) = 4 on device, spec says 8") {
		t.Errorf("Compare(moved field) = %v", err)
	}
	if err := spec.Compare(want[:5]); err == nil {
		t.Errorf("Compare(short) = nil")
	}
}
