package tilebuild_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

var v132 = tileir.BytecodeVersion{Major: 13, Minor: 2}

// globalModule returns a kernel that loads element 2 of the global @g,
// f32 [1.5, -2, 3, 0.25], and stores it through %p.
func globalModule() *tileir.Module {
	var bits []uint64
	for _, f := range []float32{1.5, -2, 3, 0.25} {
		bits = append(bits, uint64(math.Float32bits(f)))
	}
	var b tilebuild.Builder
	tok := b.MakeToken()
	g := b.GetGlobal(tileir.Float32, "g")
	at := b.OffsetPtrOf(tileir.Float32, g, b.ConstI64("i", 2, nil), nil)
	x, tok := b.LoadOf(tileir.Float32, at, tok, nil)
	b.Store("%p", x, tok)
	b.Return()
	return &tileir.Module{
		Name:    "m",
		Globals: []*tileir.Global{tilebuild.Global("g", tileir.Float32, bits)},
		Functions: []*tileir.Function{{
			Name:       "k",
			Entry:      true,
			Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(tileir.Float32)))},
			Operations: b.Ops(),
		}},
	}
}

// section returns the payload of the section id of code, a bytecode
// file, read as the vendor's reader does: an id byte whose high bit says
// an alignment follows the length, then the payload after padding.
func section(t *testing.T, code []byte, id byte) []byte {
	t.Helper()
	off := 12 // magic and version
	for off < len(code) && code[off] != 0 {
		sec := code[off]
		off++
		n, k := binary.Uvarint(code[off:])
		off += k
		if sec&0x80 != 0 {
			align, k := binary.Uvarint(code[off:])
			off += k
			for off%int(align) != 0 {
				off++
			}
		}
		if sec&0x7f == id {
			return code[off : off+int(n)]
		}
		off += int(n)
	}
	t.Fatalf("no section %d", id)
	return nil
}

// TestGlobalBody checks the global section and get_global against what
// the vendor's encoder writes. A global is its name, type and constant
// indexes and alignment, then at 13.3 and after its symbol visibility
// and constant flag (BytecodeWriter.cpp:1774-1850); get_global is the
// opcode 0x2c, the result type and the index of the name in the string
// table (BytecodeReader.cpp:1939-1950). A global is constant, which a
// file before 13.3 cannot hold.
func TestGlobalBody(t *testing.T) {
	m := globalModule()
	if _, err := m.EncodeBytecodeVersion(v132); err == nil || !strings.Contains(err.Error(), "requires bytecode version 13.3") {
		t.Errorf("encode at 13.2: %v", err)
	}
	for _, v := range []tileir.BytecodeVersion{v133, v134, v135} {
		bm, err := m.ToBytecodeVersion(v)
		if err != nil {
			t.Fatalf("%s: %v\n%s", v, err, m)
		}
		name := slices.Index(bm.Strings, "g")
		tile := slices.IndexFunc(bm.Types, func(t tileir.Type) bool { return t.String() == "!cuda_tile.tile<4xf32>" })
		ptr := slices.IndexFunc(bm.Types, func(t tileir.Type) bool { return t.String() == "!cuda_tile.tile<!cuda_tile.ptr<f32>>" })
		if name < 0 || tile < 0 || ptr < 0 {
			t.Fatalf("%s: string %d, types %d and %d", v, name, tile, ptr)
		}
		if c := bm.Constants[bm.Globals[0].ConstantIndex]; !bytes.Equal(c, []byte{16, 0, 0, 0xc0, 0x3f, 0, 0, 0, 0xc0, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x3e}) {
			t.Errorf("%s: constant % x", v, c)
		}
		if body, want := bm.Functions[0].BodyBytes, []byte{0x2c, byte(ptr), byte(name)}; !bytes.Contains(body, want) {
			t.Errorf("%s: body % x does not hold the frame % x", v, body, want)
		}
		code, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatal(err)
		}
		// Public, constant.
		want := []byte{1, byte(name), byte(tile), byte(bm.Globals[0].ConstantIndex), 4, 0, 1}
		if got := section(t, code, 0x06); !bytes.Equal(got, want) {
			t.Errorf("%s: global section % x, want % x", v, got, want)
		}
		dec, err := tileir.DecodeBytecodeBytes(code)
		if err != nil || dec.ASTDecodeError != nil || dec.Functions[0].BodyDecodeError != nil {
			t.Fatalf("%s: decode: %v, %v", v, err, dec.ASTDecodeError)
		}
		back := dec.ToModule()
		if got, want := back.Globals[0].String(), m.Globals[0].String(); got != want {
			t.Errorf("%s: decoded global\n%s, want\n%s", v, got, want)
		}
		if op := back.Functions[0].Operations[1]; op.OpCode != "cuda_tile.get_global" || op.Attributes != "{name = @g}" {
			t.Errorf("%s: decoded %s %s", v, op.OpCode, op.Attributes)
		}
		again, err := back.EncodeBytecodeVersion(v)
		if err != nil || !bytes.Equal(code, again) {
			t.Errorf("%s: decoded module does not encode to the same bytes: %v", v, err)
		}
	}
	text := m.String()
	if want := "  cuda_tile.global @g {alignment = 4, constant, value = dense<\"0x0000c03f000000c0000040400000803e\">} : !cuda_tile.tile<4xf32>\n"; !strings.Contains(text, want) {
		t.Errorf("printed module:\n%s", text)
	}
	parsed, err := tileir.ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	a, errA := m.EncodeBytecode()
	p, errP := parsed.EncodeBytecode()
	if errA != nil || errP != nil || !bytes.Equal(a, p) {
		t.Errorf("printed module parses to a different encoding: %v, %v", errA, errP)
	}
}

// TestGlobalFlags checks the visibility and constant flag of a global,
// which a file before 13.3 cannot hold.
func TestGlobalFlags(t *testing.T) {
	for _, tt := range []struct {
		constant, private bool
		want              []byte // the end of the global section
	}{
		{true, false, []byte{4, 0, 1}},
		{true, true, []byte{4, 1, 1}},
	} {
		m := globalModule()
		m.Globals[0].Constant = tt.constant
		m.Globals[0].Private = tt.private
		code, err := m.EncodeBytecodeVersion(v133)
		if err != nil {
			t.Fatal(err)
		}
		if got := section(t, code, 0x06); !bytes.HasSuffix(got, tt.want) {
			t.Errorf("%s: global section % x, want it to end in % x", m.Globals[0], got, tt.want)
		}
		dec, err := tileir.DecodeBytecodeBytes(code)
		if err != nil {
			t.Fatal(err)
		}
		for _, g := range []*tileir.Global{dec.ToModule().Globals[0], mustParse(t, m.String()).Globals[0]} {
			if g.Constant != tt.constant || g.Private != tt.private {
				t.Errorf("decoded or parsed %s, want %s", g, m.Globals[0])
			}
		}
		if _, err := m.EncodeBytecodeVersion(v132); err == nil || !strings.Contains(err.Error(), "requires bytecode version 13.3") {
			t.Errorf("%s: encode at 13.2: %v", m.Globals[0], err)
		}
	}
}

func mustParse(t *testing.T, text string) *tileir.Module {
	t.Helper()
	m, err := tileir.ParseString(text)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestGlobalRefused checks that the encoder refuses a global or a
// get_global that the vendor's verifier would.
func TestGlobalRefused(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(m *tileir.Module)
		want   string
	}{
		{"mutable", func(m *tileir.Module) { m.Globals[0].Constant = false }, "global @g is mutable; only a constant global is supported"},
		{"no such global", func(m *tileir.Module) { m.Functions[0].Operations[1].Attributes = "{name = @h}" }, "get_global @h names no global"},
		{"not a symbol", func(m *tileir.Module) { m.Functions[0].Operations[1].Attributes = `{name = "g"}` }, "is not a symbol"},
		{"wrong pointee", func(m *tileir.Module) {
			m.Globals[0] = tilebuild.Global("g", tileir.Int32, []uint64{1, 2, 3, 4})
		}, "returns a pointer to f32, not to i32"},
		{"not a power of two", func(m *tileir.Module) {
			m.Globals[0].TypeVal = tileir.NewTile([]int64{3}, tileir.Float32)
			m.Globals[0].Type = ""
			m.Globals[0].Value = `dense<"0x0000c03f000000c000004040">`
		}, "the dimension of a tile is a power of two"},
		{"rank two", func(m *tileir.Module) {
			m.Globals[0].TypeVal = tileir.NewTile([]int64{2, 2}, tileir.Float32)
			m.Globals[0].Type = ""
		}, "not a rank-one tile"},
		{"name of the kernel", func(m *tileir.Module) { m.Globals[0].Name = "k" }, "duplicate"},
		{"alignment", func(m *tileir.Module) { m.Globals[0].Alignment = 6 }, "alignment 6 is not a power of two"},
		{"short value", func(m *tileir.Module) { m.Globals[0].Value = `dense<"0x0000c03f000000c0">` }, "constant"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := globalModule()
			tt.change(m)
			if _, err := m.EncodeBytecodeVersion(v134); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("encode: %v, want an error with %q", err, tt.want)
			}
		})
	}
}

// TestGlobalPadded checks that Global rounds its elements up to a power
// of two with zeros.
func TestGlobalPadded(t *testing.T) {
	g := tilebuild.Global("g", tileir.Int16, []uint64{1, 2, 0xffff})
	if g.Type != "!cuda_tile.tile<4xi16>" || g.Value != `dense<"0x01000200ffff0000">` || g.Alignment != 2 || !g.Constant {
		t.Errorf("Global = %s", g)
	}
}

// TestGlobalFloat8 checks that Global writes one byte per 8-bit float
// element with alignment 1, and that an unsupported 4-bit global is
// rejected by bytecode encoding.
func TestGlobalFloat8(t *testing.T) {
	for _, tc := range []struct {
		name string
		elem tileir.Type
		ty   string
	}{
		{"e4m3", tileir.Float8E4M3, "!cuda_tile.tile<4xf8E4M3FN>"},
		{"e5m2", tileir.Float8E5M2, "!cuda_tile.tile<4xf8E5M2>"},
		{"e8m0", tileir.Float8E8M0, "!cuda_tile.tile<4xf8E8M0FNU>"},
	} {
		g := tilebuild.Global(tc.name, tc.elem, []uint64{0x38, 0x7e, 0xff})
		if g.Type != tc.ty || g.Value != `dense<"0x387eff00">` || g.Alignment != 1 || !g.Constant {
			t.Errorf("Global(%s) = %s (align %d, const %v)", tc.name, g, g.Alignment, g.Constant)
		}
	}
	m := &tileir.Module{
		Globals: []*tileir.Global{tilebuild.Global("f4", tileir.Float4E2M1, []uint64{0x07, 0x0f})},
	}
	if _, err := m.EncodeBytecodeVersion(v134); err == nil {
		t.Error("EncodeBytecodeVersion accepted global of f4E2M1FN, want error")
	}
}

// TestGlobalTarget checks that CheckTarget reports a constant or private
// global at the get_global that uses it, as a feature of 13.3.
func TestGlobalTarget(t *testing.T) {
	m := globalModule()
	err := m.CheckTarget(tileir.Target{Version: v132})
	if err == nil || !strings.Contains(err.Error(), "k: attribute cuda_tile.global constant needs Tile IR 13.3; the target is Tile IR 13.2") {
		t.Errorf("CheckTarget at 13.2: %v", err)
	}
	m.Globals[0].Private = true
	if err := m.CheckTarget(tileir.Target{Version: v132}); err == nil || !strings.Contains(err.Error(), "symbol_visibility needs Tile IR 13.3") {
		t.Errorf("CheckTarget of a private global at 13.2: %v", err)
	}
	if err := m.CheckTarget(tileir.Target{Version: v133}); err != nil {
		t.Errorf("CheckTarget at 13.3: %v", err)
	}
}

// TestGlobalRoundTrip encodes a module of several globals, padded and
// of a power of two of elements, public and private, at every version
// that holds a constant global; decodes it and compares each global
// field by field with the one built; and encodes the decoded module to
// the same bytes. Before 13.3 a global cannot be constant, and the
// encoder writes no mutable one: TestParseGlobalSection reads the
// section of 13.2.
func TestGlobalRoundTrip(t *testing.T) {
	m := globalModule()
	b := tilebuild.Global("b", tileir.Int16, []uint64{1, 2, 0xffff}) // padded to 4
	b.Private = true
	c := tilebuild.Global("c", tileir.Int64, []uint64{1 << 40}) // one element
	d := tilebuild.Global("d", tileir.Float8E4M3, []uint64{0x38, 0x7e, 0xff})
	m.Globals = append(m.Globals, b, c, d)
	for _, v := range []tileir.BytecodeVersion{v133, v134, v135} {
		code, err := m.EncodeBytecodeVersion(v)
		if err != nil {
			t.Fatalf("%s: %v", v, err)
		}
		dec, err := tileir.DecodeBytecodeBytes(code)
		if err != nil || dec.ASTDecodeError != nil {
			t.Fatalf("%s: decode: %v, %v", v, err, dec.ASTDecodeError)
		}
		if len(dec.Globals) != len(m.Globals) {
			t.Fatalf("%s: decoded %d globals, want %d", v, len(dec.Globals), len(m.Globals))
		}
		for i, g := range dec.Globals {
			want := m.Globals[i]
			if g.SymbolName != want.Name || g.Type.String() != want.Type || g.Value != want.Value ||
				int64(g.Alignment) != want.Alignment || g.Constant != want.Constant || g.Private != want.Private {
				t.Errorf("%s: decoded global %d: %s %s %s align %d constant %v private %v; want %s", v, i,
					g.SymbolName, g.Type, g.Value, g.Alignment, g.Constant, g.Private, want)
			}
		}
		back := dec.ToModule()
		for i, g := range back.Globals {
			if g.String() != m.Globals[i].String() {
				t.Errorf("%s: module global %d\n%s, want\n%s", v, i, g, m.Globals[i])
			}
		}
		again, err := back.EncodeBytecodeVersion(v)
		if err != nil || !bytes.Equal(code, again) {
			t.Errorf("%s: decoded module does not encode to the same bytes: %v", v, err)
		}
	}
	if _, err := m.EncodeBytecodeVersion(v132); err == nil {
		t.Errorf("encode at 13.2 succeeded")
	}
}

// TestQuotedGlobal checks that quotes are part of the text syntax only.
// A reference to @"g" and one to @g name the same symbol.
func TestQuotedGlobal(t *testing.T) {
	for _, tt := range []struct{ decl, ref, name, printed string }{
		{`@"a b"`, `@"a b"`, "a b", `@"a b"`},
		{`@"a,b"`, `@"a,b"`, "a,b", `@"a,b"`},
		{`@"g"`, "@g", "g", "@g"},
		{"@g", `@"g"`, "g", "@g"},
	} {
		t.Run(tt.decl, func(t *testing.T) {
			text := strings.Replace(globalModule().String(), "global @g", "global "+tt.decl, 1)
			text = strings.Replace(text, "name = @g", "name = "+tt.ref, 1)
			m, err := tileir.ParseString(text)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.CheckTarget(tileir.Target{Version: v132}); err == nil || !strings.Contains(err.Error(), "constant needs Tile IR 13.3") {
				t.Errorf("CheckTarget at 13.2: %v", err)
			}
			code, err := m.EncodeBytecodeVersion(v133)
			if err != nil {
				t.Fatal(err)
			}
			dec, err := tileir.DecodeBytecodeBytes(code)
			if err != nil {
				t.Fatal(err)
			}
			if got := dec.Globals[0].SymbolName; got != tt.name {
				t.Fatalf("encoded name %q, want %q", got, tt.name)
			}
			if dec.ASTDecodeError != nil {
				t.Fatal(dec.ASTDecodeError)
			}
			back := dec.ToModule().String()
			if !strings.Contains(back, "global "+tt.printed+" ") || !strings.Contains(back, "name = "+tt.printed+"}") {
				t.Fatalf("decoded module:\n%s", back)
			}
			parsed, err := tileir.ParseString(back)
			if err != nil {
				t.Fatal(err)
			}
			again, err := parsed.EncodeBytecodeVersion(v133)
			if err != nil || !bytes.Equal(code, again) {
				t.Fatalf("round trip changed encoding: %v", err)
			}
		})
	}
}

func TestInvalidGlobalSymbol(t *testing.T) {
	for _, ref := range []string{`@""`, `@"g`, `@"g"junk`, `@a b`} {
		m := globalModule()
		m.Functions[0].Operations[1].Attributes = "{name = " + ref + "}"
		if _, err := m.EncodeBytecodeVersion(v133); err == nil {
			t.Errorf("encoded reference %s", ref)
		}
	}
	m := globalModule()
	g := *m.Globals[0]
	g.Name = `"g"`
	m.Globals = append(m.Globals, &g)
	if _, err := m.EncodeBytecodeVersion(v133); err == nil || !strings.Contains(err.Error(), "duplicate global") {
		t.Errorf("duplicate: %v", err)
	}
}
