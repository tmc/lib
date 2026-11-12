package tilebuild_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

var (
	lanes = []int64{4}
	f32x4 = tileir.NewTile(lanes, tileir.Float32)
	i64x4 = tileir.NewTile(lanes, tileir.Int64)
	ptr   = tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
)

// TestOpTable checks that what each method emits is in the cuda-tile
// operation table and encodes to bytecode.
func TestOpTable(t *testing.T) {
	tests := []struct {
		name string
		want string                                           // opcode the body must contain
		emit func(b *tilebuild.Builder, x, tok string) string // returns the last token
	}{
		{"ConstF32", "constant", func(b *tilebuild.Builder, x, tok string) string { b.ConstF32("c", 1.5, lanes); return tok }},
		{"ConstF64", "constant", func(b *tilebuild.Builder, x, tok string) string { b.ConstF64("c", 2, lanes); return tok }},
		{"ConstI32", "constant", func(b *tilebuild.Builder, x, tok string) string { b.ConstI32("c", 3, lanes); return tok }},
		{"ConstI64", "constant", func(b *tilebuild.Builder, x, tok string) string { b.ConstI64("c", 4, lanes); return tok }},
		{"BinaryF", "subf", func(b *tilebuild.Builder, x, tok string) string { b.BinaryF("subf", x, x, f32x4); return tok }},
		{"BinaryI", "addi", func(b *tilebuild.Builder, x, tok string) string {
			i := b.Iota(4)
			b.BinaryI("addi", i, i, i64x4)
			return tok
		}},
		{"NegF", "negf", func(b *tilebuild.Builder, x, tok string) string { b.NegF(x, f32x4); return tok }},
		{"AbsF", "absf", func(b *tilebuild.Builder, x, tok string) string { b.AbsF(x, f32x4); return tok }},
		{"MaxF", "maxf", func(b *tilebuild.Builder, x, tok string) string { b.MaxF(x, x, f32x4); return tok }},
		{"MinF", "minf", func(b *tilebuild.Builder, x, tok string) string { b.MinF(x, x, f32x4); return tok }},
		{"CmpF", "cmpf", func(b *tilebuild.Builder, x, tok string) string { b.CmpF("less_than", x, x, lanes); return tok }},
		{"Select", "select", func(b *tilebuild.Builder, x, tok string) string {
			b.Select(b.CmpF("less_than", x, x, lanes), x, x, f32x4)
			return tok
		}},
		{"CombineF32", "maxf", func(b *tilebuild.Builder, x, tok string) string { b.CombineF32("maxf", x, x, f32x4); return tok }},
		{"ReduceF32", "reduce", func(b *tilebuild.Builder, x, tok string) string { b.ReduceF32(x, "addf", "0.0 : f32"); return tok }},
		{"For", "for", func(b *tilebuild.Builder, x, tok string) string {
			b.For(8, 4, []string{x}, []tileir.Type{f32x4}, func(iv string, carried []string) []string {
				return []string{b.BinaryF("addf", carried[0], x, f32x4)}
			})
			return tok
		}},
		{"ForRange", "for", func(b *tilebuild.Builder, x, tok string) string {
			i64 := tileir.NewTile(nil, tileir.Int64)
			lo, hi, step := b.ConstI64("lo", 1, nil), b.ConstI64("hi", 9, nil), b.ConstI64("step", 2, nil)
			b.ForRange(lo, hi, step, i64, true, []string{x}, []tileir.Type{f32x4}, func(iv string, carried []string) {
				b.Continue(b.BinaryF("addf", carried[0], x, f32x4))
			})
			return tok
		}},
		{"If", "if", func(b *tilebuild.Builder, x, tok string) string {
			cond := b.CmpI("less_than", b.ConstI64("a", 1, nil), b.ConstI64("b", 2, nil), true, nil)
			b.If(cond, []tileir.Type{f32x4}, func() {
				b.Yield(b.BinaryF("addf", x, x, f32x4))
			}, func() {
				b.Yield(x)
			})
			return tok
		}},
		{"Loop", "loop", func(b *tilebuild.Builder, x, tok string) string {
			i64 := tileir.NewTile(nil, tileir.Int64)
			zero, one, n := b.ConstI64("zero", 0, nil), b.ConstI64("one", 1, nil), b.ConstI64("n", 3, nil)
			b.Loop([]string{zero, x}, []tileir.Type{i64, f32x4}, func(carried []string) {
				done := b.CmpI("greater_than_or_equal", carried[0], n, true, nil)
				b.If(done, nil, func() { b.Break(carried...) }, func() { b.Yield() })
				b.Continue(b.BinaryI("addi", carried[0], one, i64), b.BinaryF("addf", carried[1], x, f32x4))
			})
			return tok
		}},
		{"Return", "if", func(b *tilebuild.Builder, x, tok string) string {
			cond := b.CmpI("less_than", b.ConstI64("a", 1, nil), b.ConstI64("b", 2, nil), true, nil)
			b.If(cond, nil, func() { b.Return() }, func() { b.Yield() })
			return tok
		}},
		{"Reshape", "reshape", func(b *tilebuild.Builder, x, tok string) string {
			b.Reshape(x, tileir.NewTile([]int64{2, 2}, tileir.Float32))
			return tok
		}},
		{"Broadcast", "broadcast", func(b *tilebuild.Builder, x, tok string) string {
			b.Broadcast(b.ConstF32("c", 1, []int64{1}), f32x4)
			return tok
		}},
		{"ExtendU64", "exti", func(b *tilebuild.Builder, x, tok string) string {
			b.ExtendU64(b.ConstI32("c", 1, lanes), lanes)
			return tok
		}},
		{"Store", "store_ptr_tko", func(b *tilebuild.Builder, x, tok string) string {
			return b.Store(b.OffsetPtr("%p", b.Iota(4), lanes), x, tok)
		}},
		{"LoadMasked", "load_ptr_tko", func(b *tilebuild.Builder, x, tok string) string {
			mask := b.CmpF("less_than", x, x, lanes)
			_, tok = b.LoadMasked(b.OffsetPtr("%p", b.Iota(4), lanes), mask, x, tok, lanes)
			return tok
		}},
		{"StoreMasked", "store_ptr_tko", func(b *tilebuild.Builder, x, tok string) string {
			mask := b.CmpF("less_than", x, x, lanes)
			return b.StoreMasked(b.OffsetPtr("%p", b.Iota(4), lanes), x, mask, tok)
		}},
		{"Exp", "exp", func(b *tilebuild.Builder, x, tok string) string { b.Exp(x, lanes); return tok }},
		{"Rsqrt", "rsqrt", func(b *tilebuild.Builder, x, tok string) string { b.Rsqrt(x, lanes); return tok }},
		{"Sigmoid", "divf", func(b *tilebuild.Builder, x, tok string) string { b.Sigmoid(x, lanes); return tok }},
		{"SiLU", "mulf", func(b *tilebuild.Builder, x, tok string) string { b.SiLU(x, lanes); return tok }},
		{"BlockID", "get_tile_block_id", func(b *tilebuild.Builder, x, tok string) string { b.BlockID(); return tok }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var b tilebuild.Builder
			tok := b.MakeToken()
			x, tok := b.Load(b.OffsetPtr("%p", b.Iota(4), lanes), tok, lanes)
			n := b.Len()
			tok = tt.emit(&b, x, tok)
			if b.Len() == n {
				t.Fatal("emitted nothing")
			}
			// The bytecode encoder requires a body to end in a store.
			b.Store(b.OffsetPtr("%p", b.Iota(4), lanes), x, tok)
			b.Return()
			mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
				Name:       "f",
				Entry:      true,
				Params:     []*tileir.Param{tilebuild.Param("%p", ptr)},
				Operations: b.Ops(),
			}}}
			if !strings.Contains(mod.String(), "cuda_tile."+tt.want+" ") {
				t.Errorf("no %s operation in:\n%s", tt.want, mod)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v\n%s", err, mod)
			}
			if _, shapeErrs := mod.Verify(); len(shapeErrs) != 0 {
				t.Errorf("shape errors: %v", shapeErrs)
			}
			bc, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatalf("EncodeBytecode: %v", err)
			}
			if !tileir.IsTileIRBytecode(bc) {
				t.Error("encoding is not Tile IR bytecode")
			}
		})
	}
}

func TestNames(t *testing.T) {
	var b tilebuild.Builder
	seen := make(map[string]bool)
	for range 100 {
		n := b.Name("v")
		if !strings.HasPrefix(n, "%v_") || seen[n] {
			t.Fatalf("Name returned %q; want a new %%v_ name", n)
		}
		seen[n] = true
	}
	if b.Len() != 0 || len(b.Ops()) != 0 {
		t.Errorf("Name emitted operations")
	}
}

// TestLoc checks that an operation has the location the builder had when
// it was emitted, in a region as outside one.
func TestLoc(t *testing.T) {
	at := func(line int) tileir.Location { return tileir.Location{File: "k.go", Line: line, Column: 1} }
	var b tilebuild.Builder
	x := b.ConstF32("c", 1, []int64{4}) // no location
	b.Loc = at(2)
	y := b.BinaryF("addf", x, x, f32x4)
	b.For(8, 4, []string{y}, []tileir.Type{f32x4}, func(iv string, carried []string) []string {
		b.Loc = at(3)
		return []string{b.BinaryF("addf", carried[0], x, f32x4)}
	})
	b.Loc = tileir.Location{}
	b.Return()
	var got []string
	for _, op := range (&tileir.Function{Operations: b.Ops()}).AllOperations() {
		got = append(got, fmt.Sprintf("%s@%d", strings.TrimPrefix(op.OpCode, "cuda_tile."), op.Loc.Line))
	}
	// The loop's bounds are emitted before its body is built and the
	// loop itself after, so they have the locations of those moments.
	want := "constant@0 addf@2 constant@2 constant@2 constant@2 for@3 addf@3 continue@3 return@0"
	if s := strings.Join(got, " "); s != want {
		t.Errorf("locations %s, want %s", s, want)
	}
}
