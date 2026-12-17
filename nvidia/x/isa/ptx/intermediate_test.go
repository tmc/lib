package ptx_test

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

const scalePTX = `.version 9.4
.target sm_121
.address_size 64
.file 1 "scale.go"
.file 2 "scale.tileir"
.visible .entry scale() {
  .reg .f32 %f<2>;
  .loc 1 32 4
  .loc_intermediate 2 2 3
  add.f32 %f1, %f0, %f0;
  ret;
}
.nv_intermediate_source_section {
  .code_block {
    .ir_name: "TileIR"
    .sourceFileName: 2
    .source_begin
  %x = cuda_tile.load_ptr_tko %in
  %y = cuda_tile.addf %x, %x
  cuda_tile.store_ptr_tko %out, %y
    .source_end
  }
}
`

func ExampleIntermediateSource() {
	m, err := ptx.ParseString(scalePTX)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, src := range m.IntermediateSources {
		fmt.Println(src.IRName, m.Files[src.FileIndex], len(src.Lines))
	}
	// Output: TileIR scale.tileir 3
}

func ExampleModule_IntermediateLine() {
	m, err := ptx.ParseString(scalePTX)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, inst := range m.Kernel("scale").Instructions {
		if line, ok := m.IntermediateLine(inst.IntermediateLoc); ok {
			fmt.Println(inst.Loc, inst.IntermediateLoc, line)
		}
	}
	// Output: scale.go:32:4 scale.tileir:2:3   %y = cuda_tile.addf %x, %x
}

func TestIntermediateSourceRoundTrip(t *testing.T) {
	ast, err := ptxast.ParseString(scalePTX)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{scalePTX, ast.String(), strings.ReplaceAll(scalePTX, "\n", "\r\n")} {
		m, err := ptx.ParseString(text)
		if err != nil {
			t.Fatal(err)
		}
		want := []ptx.IntermediateSource{{IRName: "TileIR", FileIndex: 2, Lines: []string{
			"  %x = cuda_tile.load_ptr_tko %in",
			"  %y = cuda_tile.addf %x, %x",
			"  cuda_tile.store_ptr_tko %out, %y",
		}}}
		if !reflect.DeepEqual(m.IntermediateSources, want) {
			t.Fatalf("sources = %#v, want %#v", m.IntermediateSources, want)
		}
		insts := m.Kernel("scale").Instructions
		if got, ok := m.IntermediateLine(insts[0].IntermediateLoc); !ok || got != want[0].Lines[1] {
			t.Errorf("add intermediate line = (%q, %v)", got, ok)
		}
		if insts[0].Loc != insts[1].Loc || insts[0].Loc.File != "scale.go" || insts[0].Loc.Line != 32 {
			t.Errorf("primary .loc changed: %+v", insts)
		}
		for _, loc := range []ptx.Location{
			insts[1].IntermediateLoc,
			{FileIndex: 2, Line: 2},
			{FileIndex: 2, Line: 0, Intermediate: true},
			{FileIndex: 2, Line: 4, Intermediate: true},
			{FileIndex: 2, File: "other.ir", Line: 1, Intermediate: true},
			{FileIndex: 3, File: "scale.tileir", Line: 1, Intermediate: true},
		} {
			if line, ok := m.IntermediateLine(loc); ok {
				t.Errorf("unexpected line %q for %+v", line, loc)
			}
		}
	}
}

func TestIntermediateSourceOrder(t *testing.T) {
	const src = `.file 7 "same.ir"
.file 2 "same.ir"
.file 4 "other.ir"
.nv_intermediate_source_section
{
  .code_block {
    .ir_name : "TileIR"
    .sourceFileName:7
    .source_begin

  /* raw { // "
    .source_end
  }
  .code_block { .ir_name:"TileIR" .sourceFileName:2
    .source_begin
second
    .source_end
  }
}
.nv_intermediate_source_section {
  .code_block {
    .ir_name: "TileIR"
    .sourceFileName: 4
    .source_begin
third
    .source_end
  }
}
`
	m, err := ptx.ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	want := []ptx.IntermediateSource{
		{IRName: "TileIR", FileIndex: 7, Lines: []string{"", "  /* raw { // \""}},
		{IRName: "TileIR", FileIndex: 2, Lines: []string{"second"}},
		{IRName: "TileIR", FileIndex: 4, Lines: []string{"third"}},
	}
	if !reflect.DeepEqual(m.IntermediateSources, want) {
		t.Fatalf("sources = %#v, want %#v", m.IntermediateSources, want)
	}
	for _, source := range want {
		for i, line := range source.Lines {
			loc := ptx.Location{FileIndex: source.FileIndex, Line: i + 1, Intermediate: true}
			if got, ok := m.IntermediateLine(loc); !ok || got != line {
				t.Errorf("%v = (%q, %v), want (%q, true)", loc, got, ok, line)
			}
		}
	}
}

func TestIntermediateCompilerSpelling(t *testing.T) {
	// CUDA 13.4 and 13.5 emit "tile ir" in .nv_debug_ptx_txt. That
	// section preserves code blocks even when it omits the file table.
	text := strings.Replace(scalePTX, `"TileIR"`, `"tile ir"`, 1)
	for _, declared := range []bool{true, false} {
		if !declared {
			text = strings.Replace(text, `.file 2 "scale.tileir"`, "", 1)
		}
		m, err := ptx.ParseString(text)
		if err != nil {
			t.Fatal(err)
		}
		if len(m.IntermediateSources) != 1 || m.IntermediateSources[0].IRName != "tile ir" {
			t.Fatalf("declared=%t: sources = %+v", declared, m.IntermediateSources)
		}
		loc := m.Kernel("scale").Instructions[0].IntermediateLoc
		if line, ok := m.IntermediateLine(loc); ok != declared || ok && line != "  %y = cuda_tile.addf %x, %x" {
			t.Errorf("declared=%t: line = (%q, %v)", declared, line, ok)
		}
	}
}

func TestIntermediateSourceUnresolved(t *testing.T) {
	_, block, _ := strings.Cut(scalePTX, ".nv_intermediate_source_section")
	for _, tc := range []struct{ name, old, new string }{
		{"no file", `.file 2 "scale.tileir"`, ""},
		{"missing name", `.ir_name: "TileIR"`, ""},
		{"other language", `"TileIR"`, `"Other"`},
		{"bad file", ".sourceFileName: 2", ".sourceFileName: x"},
		{"bad index", ".sourceFileName: 2", ".sourceFileName: +2"},
		{"ambiguous", block, block + ".nv_intermediate_source_section" + block},
		{"redefined file", block, block + ".file 2 \"other.ir\"\n"},
		{"bad column", ".loc_intermediate 2 2 3", ".loc_intermediate 2 2 -1"},
		{"missing column", ".loc_intermediate 2 2 3", ".loc_intermediate 2 2"},
		{"extra fields", ".loc_intermediate 2 2 3", ".loc_intermediate 2 2 3, inlined_at 1 3 4"},
		{"two locations", ".loc_intermediate 2 2 3", ".loc_intermediate 2 1 3\n  .loc_intermediate 2 2 3"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := ptx.ParseString(strings.Replace(scalePTX, tc.old, tc.new, 1))
			if err != nil {
				t.Fatal(err)
			}
			inst := m.Kernel("scale").Instructions[0]
			if line, ok := m.IntermediateLine(inst.IntermediateLoc); ok {
				t.Errorf("unexpected mapping to %q", line)
			}
			if inst.Loc.Line != 32 || inst.Loc.File != "scale.go" {
				t.Errorf("primary location = %v", inst.Loc)
			}
		})
	}
}
