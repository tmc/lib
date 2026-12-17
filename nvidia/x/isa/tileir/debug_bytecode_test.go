package tileir_test

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// locModule returns a module of one kernel that loads four elements,
// adds them to themselves in a loop of two iterations and a reduction,
// and stores them. With locs, the function is at k.go:10:1 and operation
// i, counting an operation before those of its region, at k.go:(20+i):3,
// except every fourth, which has no location.
func locModule(locs bool) *tileir.Module {
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	lanes := []int64{4}
	f32 := tileir.NewTile(lanes, tileir.Float32)
	var b tilebuild.Builder
	tok := b.MakeToken()
	elems := b.Iota(4)
	x, tok := b.Load(b.OffsetPtr("%x", elems, lanes), tok, lanes)
	sum := b.For(8, 4, []string{x}, []tileir.Type{f32}, func(iv string, carried []string) []string {
		return []string{b.BinaryF("addf", carried[0], x, f32)}
	})
	b.ReduceF32(sum[0], "addf", "0.0 : f32")
	b.Store(b.OffsetPtr("%z", elems, lanes), sum[0], tok)
	b.Return()
	fn := &tileir.Function{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%z", ptr), tilebuild.Param("%x", ptr)},
		Operations: b.Ops(),
	}
	if locs {
		fn.Loc = tileir.Location{File: "example.com/m/k.go", Line: 10, Column: 1}
		for i, op := range fn.AllOperations() {
			if i%4 != 3 {
				op.Loc = tileir.Location{File: "example.com/m/k.go", Line: 20 + i, Column: 3}
			}
		}
	}
	return &tileir.Module{Name: "k_module", Functions: []*tileir.Function{fn}}
}

func section(t *testing.T, code []byte, id byte) bool {
	t.Helper()
	// Sections follow the 12-byte header: an identifier whose high bit
	// says an alignment follows the length, then the payload.
	for off := 12; off < len(code); {
		b := code[off]
		off++
		if b&0x7f == 0 {
			return false
		}
		length, n := debugUvarint(code[off:])
		off += n
		if b&0x80 != 0 {
			align, n := debugUvarint(code[off:])
			off += n
			for off%int(align) != 0 {
				off++
			}
		}
		if b&0x7f == id {
			return true
		}
		off += int(length)
	}
	t.Fatal("bytecode has no end marker")
	return false
}

func debugUvarint(b []byte) (uint64, int) {
	var v uint64
	for i, c := range b {
		v |= uint64(c&0x7f) << (7 * i)
		if c&0x80 == 0 {
			return v, i + 1
		}
	}
	return 0, 0
}

// TestDebugSectionRoundTrip encodes a module with locations and decodes
// it: the function and every operation, those in regions and the
// terminators of regions included, have the location they were given;
// the function body is the one encoded without locations; and the
// decoded module encodes to the same bytes.
func TestDebugSectionRoundTrip(t *testing.T) {
	for _, v := range tileir.ASTBytecodeVersions() {
		t.Run(v.String(), func(t *testing.T) {
			plain, err := locModule(false).EncodeBytecodeVersion(v)
			if err != nil {
				t.Fatal(err)
			}
			if section(t, plain, tileir.SectionDebug) {
				t.Fatal("module with no locations has a debug section")
			}
			src := locModule(true)
			code, err := src.EncodeBytecodeVersion(v)
			if err != nil {
				t.Fatal(err)
			}
			if !section(t, code, tileir.SectionDebug) {
				t.Fatal("module with locations has no debug section")
			}
			pm, err := tileir.DecodeBytecodeBytes(plain)
			if err != nil {
				t.Fatal(err)
			}
			bm, err := tileir.DecodeBytecodeBytes(code)
			if err != nil {
				t.Fatal(err)
			}
			if bm.ASTDecodeError != nil || bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("decode: %v, %v", bm.ASTDecodeError, bm.Functions[0].BodyDecodeError)
			}
			fn := bm.Functions[0]
			if !bytes.Equal(fn.BodyBytes, pm.Functions[0].BodyBytes) {
				t.Error("locations changed the function body")
			}
			if fn.LocIndex != 1 || pm.Functions[0].LocIndex != 0 {
				t.Errorf("location indices %d and %d, want 1 and 0", fn.LocIndex, pm.Functions[0].LocIndex)
			}
			if fn.Loc != src.Functions[0].Loc {
				t.Errorf("function location %v, want %v", fn.Loc, src.Functions[0].Loc)
			}
			mod := bm.ToModule()
			want, got := src.Functions[0].AllOperations(), mod.Functions[0].AllOperations()
			if len(got) != len(want) {
				t.Fatalf("%d operations, want %d", len(got), len(want))
			}
			located, regions := 0, 0
			for i := range want {
				if got[i].OpCode != want[i].OpCode || got[i].Loc != want[i].Loc {
					t.Errorf("operation %d: %s at %v, want %s at %v", i, got[i].OpCode, got[i].Loc, want[i].OpCode, want[i].Loc)
				}
				if got[i].Loc.Line != 0 {
					located++
				}
				regions += len(got[i].Regions)
			}
			if located < len(want)/2 || regions != 2 {
				t.Errorf("%d of %d operations have a location and %d have regions; the test needs most and 2", located, len(want), regions)
			}
			again, err := mod.EncodeBytecodeVersion(v)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(again, code) {
				t.Error("the decoded module encodes to other bytes")
			}
			raw, err := tileir.EncodeBytecode(bm)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(raw, code) {
				t.Error("the decoded bytecode module encodes to other bytes")
			}
		})
	}
}

// TestDebugSectionLayout checks the debug section of the smallest
// module against the layout of cuda-tile's writer
// (lib/Bytecode/Writer/BytecodeWriter.cpp:746-761 and 939-1005), written
// out by hand. NVIDIA's tileirdisasm -g and tileiras --lineinfo read the
// sections this package writes in the device tests of
// github.com/tmc/cutile-go/cuda.
func TestDebugSectionLayout(t *testing.T) {
	m := &tileir.Module{Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Loc:        tileir.Location{File: "d/k.go", Line: 3, Column: 1},
		Operations: []*tileir.Operation{{OpCode: "cuda_tile.return", Loc: tileir.Location{File: "d/k.go", Line: 4, Column: 2}}},
	}}}
	// Strings: 0 "k.go", 1 "d", 2 "k", 3 "d/k.go".
	attrs := [][]byte{
		{2, 0, 1},          // 1: di_file k.go in d
		{1, 1},             // 2: di_compile_unit of file 1
		{5, 1, 3, 2, 2, 2}, // 3: di_subprogram: file 1, line 3, name k, linkage name k, unit 2
		{4, 3, 3, 3, 1},    // 4: di_loc in 3: d/k.go:3:1
		{4, 3, 3, 4, 2},    // 5: di_loc in 3: d/k.go:4:2
	}
	for _, v := range tileir.ASTBytecodeVersions() {
		a := bytes.Clone(attrs[2])
		a = append(a, 3) // scope line
		if v.Minor >= 5 {
			a = append(a, 0) // flags, from 13.5
		}
		want := []byte{
			1, 0xcb, 0xcb, 0xcb, // one function with locations; padding to 4
			0, 0, 0, 0, // its list starts at index 0
			2, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, 0xcb, // two indices; padding to 8
			4, 0, 0, 0, 0, 0, 0, 0, // the function: attribute 4
			5, 0, 0, 0, 0, 0, 0, 0, // its one operation: attribute 5
			5, 0xcb, 0xcb, 0xcb, // five attributes; padding to 4
		}
		off := 0
		for i, enc := range attrs {
			if i == 2 {
				enc = a
			}
			want = append(want, byte(off), 0, 0, 0)
			off += len(enc)
		}
		for i, enc := range attrs {
			if i == 2 {
				enc = a
			}
			want = append(want, enc...)
		}
		code, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		// The section header: identifier 3 with the alignment bit, the
		// length, the alignment 8, and padding to it.
		head := []byte{0x83, byte(len(want)), 8}
		i := bytes.Index(code, head)
		if i < 0 {
			t.Fatalf("%s: no debug section header % x in % x", v, head, code)
		}
		i += len(head)
		for i%8 != 0 {
			i++
		}
		if got := code[i:min(i+len(want), len(code))]; !bytes.Equal(got, want) {
			t.Errorf("%s: debug section\n got % x\nwant % x", v, got, want)
		}
	}
}

// TestDebugSectionRefused checks the locations the encoder refuses and
// the debug sections the decoder does.
func TestDebugSectionRefused(t *testing.T) {
	encode := []struct {
		name string
		edit func(fn *tileir.Function)
		want string
	}{
		{"operation without function", func(fn *tileir.Function) { fn.Loc = tileir.Location{} }, "its function has none"},
		{"function without line", func(fn *tileir.Function) { fn.Loc.Line = 0 }, "no file or line"},
		{"function without file", func(fn *tileir.Function) { fn.Loc.File = "" }, "no file or line"},
		{"operation without line", func(fn *tileir.Function) { fn.Operations[0].Loc.Line = 0 }, "no file or line"},
		{"location reference", func(fn *tileir.Function) { fn.Operations[0].LocRef = "#loc1" }, "location reference"},
	}
	for _, tt := range encode {
		m := locModule(true)
		tt.edit(m.Functions[0])
		_, err := m.EncodeBytecode()
		if !errors.Is(err, tileir.ErrUnsupportedASTEncoding) || !strings.Contains(fmt.Sprint(err), tt.want) {
			t.Errorf("encode, %s: error %v, want one matching ErrUnsupportedASTEncoding with %q", tt.name, err, tt.want)
		}
	}

	code, err := locModule(true).EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	plain, err := locModule(false).EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	// The function record is name, signature, flags, location index: the
	// index is the fourth byte of the function section's payload after
	// the function count.
	at := func(code []byte) int {
		i := bytes.Index(code, []byte{0x82})
		_, n := debugUvarint(code[i+1:])
		i += 1 + n + 1
		for i%8 != 0 {
			i++
		}
		return i + 4
	}
	if code[at(code)] != 1 || plain[at(plain)] != 0 {
		t.Fatalf("location index not found: %d and %d", code[at(code)], plain[at(plain)])
	}
	set := func(code []byte, i int, b byte) []byte {
		c := bytes.Clone(code)
		c[i] = b
		return c
	}
	// The debug section's payload: a count and the start of the one
	// list in 8 bytes, the number of indices padded to 8 more, and then
	// the indices, 8 bytes each.
	debug := bytes.Index(code, []byte{0x83})
	_, n := debugUvarint(code[debug+1:])
	debug += 1 + n + 1
	for debug%8 != 0 {
		debug++
	}
	decode := []struct {
		name string
		code []byte
		want string
	}{
		{"index past the lists", set(code, at(code), 2), "location index 2 out of range"},
		{"index and no section", set(plain, at(plain), 1), "no debug section"},
		{"attribute index past the table", set(code, debug+24, 99), "debug attribute index 99 out of range"},
		{"function attribute is a file", set(code, debug+16, 1), "tag 2 where 4 is expected"},
		{"more indices than the section holds", set(code, debug+8, 0x7f), "exceeds section"},
		{"bad padding", set(code, debug+1, 0), "padding"},
	}
	for _, tt := range decode {
		bm, err := tileir.DecodeBytecodeBytes(tt.code)
		if err == nil && bm.ASTDecodeError != nil {
			err = bm.ASTDecodeError // outside the shape the decoder reads
		}
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("decode, %s: error %v, want one with %q", tt.name, err, tt.want)
		}
	}
	// A function that drops its index decodes as one with no locations:
	// the section is then only unused.
	bm, err := tileir.DecodeBytecodeBytes(set(code, at(code), 0))
	if err != nil || bm.Functions[0].Loc != (tileir.Location{}) {
		t.Errorf("decode with the index cleared: %v, location %v", err, bm.Functions[0].Loc)
	}
}

func ExampleFunction_location() {
	m := &tileir.Module{Functions: []*tileir.Function{{
		Name:  "k",
		Entry: true,
		Loc:   tileir.Location{File: "example.com/m/k.go", Line: 3, Column: 1},
		Operations: []*tileir.Operation{
			{OpCode: "cuda_tile.return", Loc: tileir.Location{File: "example.com/m/k.go", Line: 5, Column: 1}},
		},
	}}}
	code, err := m.EncodeBytecode()
	if err != nil {
		fmt.Println(err)
		return
	}
	bm, err := tileir.DecodeBytecodeBytes(code)
	if err != nil {
		fmt.Println(err)
		return
	}
	fn := bm.Functions[0]
	fmt.Println(fn.Name, "at", fn.Loc)
	fmt.Println(fn.Operations[0].OpCode, "at", fn.Operations[0].Loc)
	// Output:
	// k at example.com/m/k.go:3:1
	// cuda_tile.return at example.com/m/k.go:5:1
}

func ExampleBytecodeFunction_SourceLocations() {
	m := &tileir.Module{Functions: []*tileir.Function{{
		Name: "k", Entry: true, Loc: tileir.Location{File: "k.go", Line: 3},
		Operations: []*tileir.Operation{{OpCode: "cuda_tile.return", Loc: tileir.Location{File: "k.go", Line: 5}}},
	}}}
	bm, err := m.ToBytecode()
	if err != nil {
		fmt.Println(err)
		return
	}
	fn := bm.Functions[0]
	for _, loc := range fn.SourceLocations(fn.Operations[0]) {
		fmt.Println(loc)
	}
	// Output:
	// k.go:5
}
