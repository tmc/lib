package tilebuild_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// utilityModule returns a kernel that loads a tile of i32 through four
// pointers, passes the pointers, the tile and the token to emit, and
// stores the tile through the token that emit returns.
func utilityModule(emit func(b *tilebuild.Builder, x, tok string) string) *tileir.Module {
	var b tilebuild.Builder
	tok := b.MakeToken()
	p := b.OffsetPtrOf(tileir.Int32, "%p", b.Iota(4), lanes)
	x, tok := b.LoadOf(tileir.Int32, p, tok, lanes)
	tok = emit(&b, x, tok)
	b.Store(p, x, tok)
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "k",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(tileir.Int32)))},
		Operations: b.Ops(),
	}}}
}

// TestUtilityBody checks the bytes of assert, assume and print_tko
// against frames worked out from the vendor's encoder: the opcode (5,
// 6, 85), for assume the result type, for print the count of result
// types, the type of the token and a flags byte, the attributes (the
// message and the format as indices of the string table, the predicate
// as the tag 8 of div_by, the divisor and a flags byte of 0), and the
// operands, which for print are the count of the arguments, the
// arguments and the token.
func TestUtilityBody(t *testing.T) {
	m := utilityModule(func(b *tilebuild.Builder, x, tok string) string {
		cond := b.CmpI("equal", x, x, true, lanes)
		b.Assert(cond, "x is x")
		a := b.AssumeDivBy(x, 8, tileir.NewTile(lanes, tileir.Int32))
		return b.Print("a=%d\n", []string{a}, tok)
	})
	for _, v := range []tileir.BytecodeVersion{{Major: 13, Minor: 2}, {Major: 13, Minor: 3}, v134, v135} {
		bm, err := m.ToBytecodeVersion(v)
		if err != nil {
			t.Fatalf("%s: %v", v, err)
		}
		body := bm.Functions[0].BodyBytes
		// The strings are the function's name, the message and the
		// format: 0, 1 and 2. Types 4 and 9 are the token and tile<4xi32>.
		// Values: %p 0, the first token 1, the iota 2, the reshape 3, the
		// broadcast 4, the pointers 5, the tile 6, its token 7, the
		// comparison 8, the assumed tile 9, the print's token 10.
		for _, want := range [][]byte{
			{5, 1, 8},
			{6, 9, 8, 8, 0, 6},
			{85, 1, 4, 1, 2, 1, 9, 7},
		} {
			if !bytes.Contains(body, want) {
				t.Errorf("%s: body % x lacks the frame % x", v, body, want)
			}
		}
	}
}

// TestUtilityDecode encodes the three operations and requires the
// decoder to give back the attributes that were written.
func TestUtilityDecode(t *testing.T) {
	const message = "a, \"b\" \\"
	m := utilityModule(func(b *tilebuild.Builder, x, tok string) string {
		cond := b.CmpI("equal", x, x, true, lanes)
		b.Assert(cond, message)
		a := b.AssumeDivBy(x, 1<<62, tileir.NewTile(lanes, tileir.Int32))
		return b.Print("%d %% {%5.2d}\n", []string{a, a}, tok)
	})
	data, err := m.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	bm, err := tileir.DecodeBytecodeBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := bm.Functions[0].BodyDecodeError; err != nil {
		t.Fatal(err)
	}
	attrs := make(map[string]string)
	for _, op := range bm.Functions[0].Operations {
		switch op.OpCode {
		case "cuda_tile.assert", "cuda_tile.assume", "cuda_tile.print_tko":
			attrs[op.OpCode] = op.Attributes
		}
	}
	want := map[string]string{
		"cuda_tile.assert":    `{message = "a, \"b\" \\"}`,
		"cuda_tile.assume":    `{predicate = div_by<4611686018427387904>}`,
		"cuda_tile.print_tko": `{str = "%d %% {%5.2d}\n"}`,
	}
	for op, w := range want {
		if attrs[op] != w {
			t.Errorf("%s attributes %s, want %s", op, attrs[op], w)
		}
	}
	again, err := bm.ToModule().EncodeBytecode()
	if err != nil || !bytes.Equal(data, again) {
		t.Errorf("bytecode does not survive a round trip: %v", err)
	}
}

// TestUtilityRefusals gives each rule of the three operations a module
// that breaks it.
func TestUtilityRefusals(t *testing.T) {
	i32 := tileir.NewTile(lanes, tileir.Int32)
	tests := []struct {
		name string
		emit func(b *tilebuild.Builder, x, tok string) string
		want string
	}{
		{"assert of i32", func(b *tilebuild.Builder, x, tok string) string {
			b.Assert(x, "m")
			return tok
		}, "tile of i1"},
		{"assume of i1", func(b *tilebuild.Builder, x, tok string) string {
			c := b.CmpI("equal", x, x, true, lanes)
			b.AssumeDivBy(c, 2, tileir.NewTile(lanes, tileir.Int1))
			return tok
		}, "integers or pointers"},
		{"assume of float", func(b *tilebuild.Builder, x, tok string) string {
			f := b.IToF(x, true, tileir.NewTile(lanes, tileir.Float32))
			b.AssumeDivBy(f, 2, tileir.NewTile(lanes, tileir.Float32))
			return tok
		}, "integers or pointers"},
		{"assume of 3", func(b *tilebuild.Builder, x, tok string) string {
			b.AssumeDivBy(x, 3, i32)
			return tok
		}, "power of 2"},
		{"assume of 0", func(b *tilebuild.Builder, x, tok string) string {
			b.AssumeDivBy(x, 0, i32)
			return tok
		}, "power of 2"},
		{"assume of 2^63", func(b *tilebuild.Builder, x, tok string) string {
			b.AssumeDivBy(x, 1<<63, i32)
			return tok
		}, "power of 2"},
		{"assume changes the type", func(b *tilebuild.Builder, x, tok string) string {
			b.AssumeDivBy(x, 2, tileir.NewTile(lanes, tileir.Int64))
			return tok
		}, "result of its type"},
		{"print with too few arguments", func(b *tilebuild.Builder, x, tok string) string {
			return b.Print("%d %d", []string{x}, tok)
		}, "2 expressions for 1 arguments"},
		{"print with too many arguments", func(b *tilebuild.Builder, x, tok string) string {
			return b.Print("%d", []string{x, x}, tok)
		}, "1 expressions for 2 arguments"},
		{"print with an unterminated expression", func(b *tilebuild.Builder, x, tok string) string {
			return b.Print("%", nil, tok)
		}, "unterminated"},
		{"print of pointers", func(b *tilebuild.Builder, x, tok string) string {
			p := b.OffsetPtrOf(tileir.Int32, "%p", b.Iota(4), lanes)
			return b.Print("%p", []string{p}, tok)
		}, "integers and floats"},
		{"print without the token of the chain", func(b *tilebuild.Builder, x, tok string) string {
			b.Print("hi", nil, "")
			return tok
		}, "predecessor token"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := utilityModule(tt.emit).EncodeBytecode()
			if data != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("accepted or wrong error (want %q): %v", tt.want, err)
			}
		})
	}
}

func TestAssumePredicateText(t *testing.T) {
	var b tilebuild.Builder
	ty := tileir.NewTile([]int64{8}, tileir.Int32)
	lo, hi := int64(-3), int64(7)
	b.AssumeDivByEvery("%x", 4, 2, 0, ty)
	b.AssumeSameElements("%x", []int64{4}, ty)
	b.AssumeBounded("%x", &lo, &hi, ty)
	b.AssumeBounded("%x", nil, &hi, ty)
	b.AssumeBounded("%x", &lo, nil, ty)
	want := []string{
		"{predicate = div_by<4, every 2 along 0>}",
		"{predicate = same_elements<[4]>}",
		"{predicate = bounded<-3, 7>}",
		"{predicate = bounded<?, 7>}",
		"{predicate = bounded<-3, ?>}",
	}
	ops := b.Ops()
	if len(ops) != len(want) {
		t.Fatalf("%d operations, want %d", len(ops), len(want))
	}
	for i, op := range ops {
		if op.OpCode != "cuda_tile.assume" || op.Attributes != want[i] {
			t.Errorf("operation %d is %s %s, want assume %s", i, op.OpCode, op.Attributes, want[i])
		}
	}
}
