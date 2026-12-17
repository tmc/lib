package tileir

import (
	"bytes"
	"errors"
	"math"
	"slices"
	"testing"
)

// debugFixture spells out the attribute IDs used by cuda-tile's nested
// callsite examples in test/coverage_test/Bytecode. The last operation
// in k is an inlined call in helper.go, inside a lexical block.
func debugFixture(t *testing.T, minor uint8, edit func(*debugTable)) []byte {
	t.Helper()
	m := &Module{Functions: []*Function{{
		Name: "k", Entry: true, Loc: Location{File: "src/k.go", Line: 3, Column: 1},
		Operations: []*Operation{{OpCode: "cuda_tile.return"}},
	}}}
	bm, err := m.ToBytecodeVersion(BytecodeVersion{Major: 13, Minor: minor})
	if err != nil {
		t.Fatal(err)
	}
	// The encoder registered k.go, src, k, src/k.go in that order.
	bm.Strings = append(bm.Strings, "helper.go", "/include", "inline", "helper")
	d := bm.debug
	d.attrs = append(d.attrs,
		[]byte{2, 4, 5},             // 5 file helper.go in /include
		[]byte{5, 5, 8, 6, 7, 2, 8}, // 6 subprogram inline, linkage helper
		[]byte{3, 6, 5, 9, 2},       // 7 lexical block within helper
		[]byte{4, 7, 4, 10, 3},      // 8 helper.go:10:3
		[]byte{3, 3, 1, 11, 4},      // 9 lexical block within k
		[]byte{4, 9, 3, 12, 5},      // 10 src/k.go:12:5
		[]byte{4, 3, 3, 13, 6},      // 11 src/k.go:13:6
		[]byte{6, 8, 10},            // 12 helper at k
		[]byte{6, 12, 11},           // 13 (helper at k) at k
	)
	if minor >= 5 {
		d.attrs[5] = append(d.attrs[5], 1) // declaration
	}
	d.funcs[0][1] = 13
	if edit != nil {
		edit(d)
	}
	code, err := EncodeBytecode(bm)
	if err != nil {
		t.Fatal(err)
	}
	return code
}

func TestDebugInline(t *testing.T) {
	for _, minor := range []uint8{4, 5} {
		for _, right := range []bool{false, true} {
			code := debugFixture(t, minor, func(d *debugTable) {
				if right {
					d.attrs[11] = []byte{6, 10, 11}
					d.attrs[12] = []byte{6, 8, 12}
				}
			})
			bm, err := DecodeBytecodeBytes(code)
			if err != nil {
				t.Fatal(err)
			}
			fn := bm.Functions[0]
			op := fn.Operations[0]
			want := Location{File: "/include/helper.go", Line: 10, Column: 3, Scope: "inline"}
			if op.Loc != want {
				t.Errorf("13.%d: callee = %+v, want %+v, AST error %v", minor, op.Loc, want, bm.ASTDecodeError)
			}
			frames := []Location{
				want,
				{File: "src/k.go", Line: 12, Column: 5, Scope: "k"},
				{File: "src/k.go", Line: 13, Column: 6, Scope: "k"},
			}
			got := fn.SourceLocations(op)
			if !slices.Equal(got, frames) {
				t.Fatalf("13.%d: stack = %v, want %v", minor, got, frames)
			}
			got[1] = Location{}
			if !slices.Equal(fn.SourceLocations(op), frames) {
				t.Error("returned frames alias the decoded module")
			}
			if !errors.Is(bm.ASTDecodeError, ErrUnsupportedASTEncoding) || bm.ToModule() != nil {
				t.Error("inline call would be lost by AST conversion")
			}
			raw, err := EncodeBytecode(bm)
			if err != nil || !bytes.Equal(raw, code) {
				t.Errorf("13.%d: failed to preserve raw debug data: %v", minor, err)
			}
		}
	}
}

func TestDebugVersionChange(t *testing.T) {
	m := &Module{Functions: []*Function{{
		Name: "k", Entry: true, Loc: Location{File: "k.go", Line: 1},
		Operations: []*Operation{{OpCode: "cuda_tile.return"}},
	}}}
	for _, tc := range []struct{ from, to uint8 }{{4, 5}, {5, 4}} {
		bm, err := m.ToBytecodeVersion(BytecodeVersion{Major: 13, Minor: tc.from})
		if err != nil {
			t.Fatal(err)
		}
		raw, err := DecodeBytecodeBytes(debugFixture(t, tc.from, nil))
		if err != nil {
			t.Fatal(err)
		}
		for _, data := range []*BytecodeModule{bm, raw} {
			data.Version.Minor = tc.to
			if _, err := EncodeBytecode(data); !errors.Is(err, ErrUnsupportedASTEncoding) {
				t.Errorf("13.%d debug section written as 13.%d: %v", tc.from, tc.to, err)
			}
		}
	}
}

func TestDebugOffsets(t *testing.T) {
	// A single index references the one attribute. The index list
	// and attribute start at offset zero in their respective tables.
	d := debugTable{funcs: [][]uint64{{1}}, attrs: [][]byte{{debugUnknown}}}
	for _, tc := range []struct {
		name string
		at   int
	}{
		{"index list", 4},
		{"attribute", 28},
	} {
		payload := d.encode()
		payload[tc.at] = 1
		if err := parseDebugSection(payload, &BytecodeModule{}); err == nil {
			t.Errorf("accepted invalid %s offset", tc.name)
		}
	}
}

func TestDebugDeclaration(t *testing.T) {
	code := debugFixture(t, 5, func(d *debugTable) {
		d.attrs[2][7] = 1
		d.funcs[0][1] = 11 // plain location, no lexical blocks or calls
	})
	bm, err := DecodeBytecodeBytes(code)
	if err != nil {
		t.Fatal(err)
	}
	if !errors.Is(bm.ASTDecodeError, ErrUnsupportedASTEncoding) || bm.ToModule() != nil {
		t.Error("declaration flag would be lost by AST conversion")
	}
	if fn := bm.Functions[0]; fn.Loc.Line != 3 || fn.Operations[0].Loc.Line != 13 {
		t.Error("missing source lines for declaration")
	}
	if raw, err := EncodeBytecode(bm); err != nil || !bytes.Equal(raw, code) {
		t.Errorf("failed to preserve declaration: %v", err)
	}

	code = debugFixture(t, 4, func(d *debugTable) {
		d.attrs[2] = append(d.attrs[2], 1)
	})
	if _, err := DecodeBytecodeBytes(code); err == nil {
		t.Error("accepted declaration flag before 13.5")
	}
}

func TestDebugUnknownFrame(t *testing.T) {
	code := debugFixture(t, 4, func(d *debugTable) {
		d.attrs[11][2] = 0 // unknown intermediate caller
	})
	bm, err := DecodeBytecodeBytes(code)
	if err != nil {
		t.Fatal(err)
	}
	fn := bm.Functions[0]
	stack := fn.SourceLocations(fn.Operations[0])
	if len(stack) != 3 || stack[0].Line != 10 || stack[1] != (Location{}) || stack[2].Line != 13 {
		t.Fatalf("unknown caller lost: %v", stack)
	}
}

func TestDebugLexicalBlock(t *testing.T) {
	code := debugFixture(t, 4, func(d *debugTable) { d.funcs[0][1] = 10 })
	bm, err := DecodeBytecodeBytes(code)
	if err != nil {
		t.Fatal(err)
	}
	if loc := bm.Functions[0].Operations[0].Loc; loc.File != "src/k.go" || loc.Line != 12 || loc.Column != 5 {
		t.Errorf("lexical block location = %v", loc)
	}
	if !errors.Is(bm.ASTDecodeError, ErrUnsupportedASTEncoding) || bm.ToModule() != nil {
		t.Error("lexical scope would be lost by AST conversion")
	}
	raw, err := EncodeBytecode(bm)
	if err != nil || !bytes.Equal(raw, code) {
		t.Errorf("failed to preserve lexical block: %v", err)
	}
}

func TestDebugMalformed(t *testing.T) {
	for _, tc := range []struct {
		name string
		edit func(*debugTable)
	}{
		{"file name", func(d *debugTable) { d.attrs[0][1] = 99 }},
		{"directory", func(d *debugTable) { d.attrs[0][2] = 99 }},
		{"unit file", func(d *debugTable) { d.attrs[1][1] = 99 }},
		{"unit refers to subprogram", func(d *debugTable) { d.attrs[1][1] = 3 }},
		{"lexical cycle", func(d *debugTable) { d.attrs[6][1] = 7 }},
		{"caller cycle", func(d *debugTable) { d.attrs[11][2] = 13 }},
		{"callee cycle", func(d *debugTable) { d.attrs[11][1] = 12 }},
		{"caller index", func(d *debugTable) { d.attrs[12][2] = 99 }},
		{"callee index", func(d *debugTable) { d.attrs[12][1] = 99 }},
		{"caller in wrong scope", func(d *debugTable) { d.attrs[12][2] = 8 }},
		{"lexical block in wrong scope", func(d *debugTable) { d.funcs[0][1] = 8 }},
		{"function call site", func(d *debugTable) { d.funcs[0][0] = 13 }},
		{"function lexical scope", func(d *debugTable) { d.funcs[0][0] = 10 }},
		{"unknown flags", func(d *debugTable) { d.attrs[5][7] = 2 }},
		{"missing flags", func(d *debugTable) { d.attrs[5] = d.attrs[5][:7] }},
		{"lexical file index", func(d *debugTable) { d.attrs[6][2] = 99 }},
		{"line overflow", func(d *debugTable) {
			d.attrs[7] = append(appendVarInt(d.attrs[7][:3], math.MaxUint32+1), 3)
		}},
		{"shared call tree", func(d *debugTable) {
			id := uint64(11)
			for i := 0; i < 32; i++ {
				id = d.attr(debugCallSite, id, id)
			}
			d.funcs[0][1] = id
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := DecodeBytecodeBytes(debugFixture(t, 5, tc.edit)); err == nil {
				t.Fatal("accepted malformed debug section")
			}
		})
	}
}

func TestDebugCoordinateRange(t *testing.T) {
	if math.MaxInt <= math.MaxInt32 {
		t.Skip("32-bit int")
	}
	maxLine := uint64(math.MaxUint32)
	for _, n := range []int{int(maxLine), int(maxLine + 1)} {
		m := &Module{Functions: []*Function{{
			Name: "k", Entry: true, Loc: Location{File: "k.go", Line: n},
			Operations: []*Operation{{OpCode: "cuda_tile.return"}},
		}}}
		code, err := m.EncodeBytecode()
		if n > int(maxLine) {
			if !errors.Is(err, ErrUnsupportedASTEncoding) {
				t.Errorf("overflowing source line: %v", err)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		bm, err := DecodeBytecodeBytes(code)
		if err != nil || bm.Functions[0].Loc.Line != n {
			t.Errorf("line %d did not round trip: %v", n, err)
		}
	}
}

func TestDebugOperationScope(t *testing.T) {
	m := &Module{Functions: []*Function{{
		Name: "k", Entry: true, Loc: Location{File: "k.go", Line: 1, Scope: "kernel"},
		Operations: []*Operation{{OpCode: "cuda_tile.return", Loc: Location{File: "k.go", Line: 2, Scope: "other"}}},
	}}}
	if _, err := m.EncodeBytecode(); !errors.Is(err, ErrUnsupportedASTEncoding) {
		t.Fatalf("silently dropped a different operation scope: %v", err)
	}
}

func TestDebugBareSourcePath(t *testing.T) {
	for _, v := range ASTBytecodeVersions() {
		want := Location{File: "k.go", Line: 9, Column: 2}
		m := &Module{Functions: []*Function{{
			Name: "k", Entry: true, Loc: Location{File: "src/k.go", Line: 3, Scope: "kernel"},
			Operations: []*Operation{{OpCode: "cuda_tile.return", Loc: want}},
		}}}
		code, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		bm, err := DecodeBytecodeBytes(code)
		if err != nil {
			t.Fatal(err)
		}
		fn := bm.Functions[0]
		if got := fn.Operations[0].Loc; got != want {
			t.Errorf("%s: decoded operation location = %#v, want %#v", v, got, want)
		}
		if b, err := bm.ToModule().EncodeBytecodeVersion(v); err != nil || !bytes.Equal(code, b) {
			t.Errorf("%s: source path changed during AST round trip: %v", v, err)
		}
	}
}

func TestDebugFileDirectory(t *testing.T) {
	// The NVIDIA debug_complex.mlir example puts the directory only
	// in the subprogram's DIFile. Both di_loc filenames are bare.
	code := debugFixture(t, 5, func(d *debugTable) {
		d.attrs[3][2] = 0  // k.go
		d.attrs[10][2] = 0 // k.go
		d.funcs[0][1] = 11
	})
	bm, err := DecodeBytecodeBytes(code)
	if err != nil {
		t.Fatal(err)
	}
	fn := bm.Functions[0]
	op := fn.Operations[0]
	if fn.Loc.File != "src/k.go" || op.Loc.File != "src/k.go" {
		t.Errorf("directory lost in function %v or operation %v", fn.Loc, op.Loc)
	}
	if !errors.Is(bm.ASTDecodeError, ErrUnsupportedASTEncoding) || bm.ToModule() != nil {
		t.Error("separate file directory would be lost by AST conversion")
	}
	if raw, err := EncodeBytecode(bm); err != nil || !bytes.Equal(raw, code) {
		t.Errorf("failed to preserve original filenames: %v", err)
	}
}
