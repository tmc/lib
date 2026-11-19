package tilebuild_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestTypedOpTable checks that what each method of typed.go emits, for
// a tile loaded through a pointer to elem, is in the cuda-tile operation
// table, passes the shape verifier and encodes to bytecode.
func TestTypedOpTable(t *testing.T) {
	tile := func(e tileir.Type) *tileir.TileType { return tileir.NewTile(lanes, e) }
	tests := []struct {
		name string
		elem tileir.Type
		want string // opcode, and attributes if any, the body must contain
		emit func(b *tilebuild.Builder, x string)
	}{
		{"Const/i8", tileir.Int8, "cuda_tile.constant ", func(b *tilebuild.Builder, x string) { b.Const("c", tileir.Int8, 0x80, lanes) }},
		{"Const/i1", tileir.Int1, "cuda_tile.constant ", func(b *tilebuild.Builder, x string) { b.Const("c", tileir.Int1, 1, lanes) }},
		{"Const/f8e4m3", tileir.Float8E4M3, `dense<"0x38">`, func(b *tilebuild.Builder, x string) { b.Const("c", tileir.Float8E4M3, 0x38, lanes) }},
		{"Const/f8e5m2", tileir.Float8E5M2, `dense<"0x3c">`, func(b *tilebuild.Builder, x string) { b.Const("c", tileir.Float8E5M2, 0x3c, lanes) }},
		{"Const/f8e8m0", tileir.Float8E8M0, `dense<"0x7f">`, func(b *tilebuild.Builder, x string) { b.Const("c", tileir.Float8E8M0, 0x7f, lanes) }},
		{"Const/f16", tileir.Float16, "cuda_tile.constant ", func(b *tilebuild.Builder, x string) { b.Const("c", tileir.Float16, 0x3c00, lanes) }},
		{"Const/f64", tileir.Float64, "cuda_tile.constant ", func(b *tilebuild.Builder, x string) { b.Const("c", tileir.Float64, 0x3ff0000000000000, lanes) }},
		{"WrapI/addi", tileir.Int16, "cuda_tile.addi %", func(b *tilebuild.Builder, x string) { b.WrapI("addi", x, x, tile(tileir.Int16)) }},
		{"WrapI/subi", tileir.Int64, "cuda_tile.subi %", func(b *tilebuild.Builder, x string) { b.WrapI("subi", x, x, tile(tileir.Int64)) }},
		{"WrapI/muli", tileir.Int8, "overflow = none", func(b *tilebuild.Builder, x string) { b.WrapI("muli", x, x, tile(tileir.Int8)) }},
		{"MulHiI", tileir.Int32, "cuda_tile.mulhii %", func(b *tilebuild.Builder, x string) { b.MulHiI(x, x, tile(tileir.Int32)) }},
		{"DivI/signed", tileir.Int32, "cuda_tile.divi %", func(b *tilebuild.Builder, x string) { b.DivI(x, x, true, tile(tileir.Int32)) }},
		{"DivI/unsigned", tileir.Int32, "signedness = unsigned", func(b *tilebuild.Builder, x string) { b.DivI(x, x, false, tile(tileir.Int32)) }},
		{"DivI/rounding", tileir.Int32, "rounding = zero", func(b *tilebuild.Builder, x string) { b.DivI(x, x, true, tile(tileir.Int32)) }},
		{"MaxFNaN", tileir.Float32, "propagate_nan", func(b *tilebuild.Builder, x string) { b.MaxFNaN(x, x, tile(tileir.Float32)) }},
		{"MinFNaN", tileir.Float64, "propagate_nan", func(b *tilebuild.Builder, x string) { b.MinFNaN(x, x, tile(tileir.Float64)) }},
		{"MaxI", tileir.Int8, "cuda_tile.maxi %", func(b *tilebuild.Builder, x string) { b.MaxI(x, x, true, tile(tileir.Int8)) }},
		{"MinI", tileir.Int8, "cuda_tile.mini %", func(b *tilebuild.Builder, x string) { b.MinI(x, x, false, tile(tileir.Int8)) }},
		{"NegI", tileir.Int16, "cuda_tile.negi %", func(b *tilebuild.Builder, x string) { b.NegI(x, tile(tileir.Int16)) }},
		{"AbsI", tileir.Int64, "cuda_tile.absi %", func(b *tilebuild.Builder, x string) { b.AbsI(x, tile(tileir.Int64)) }},
		{"CmpI", tileir.Int32, "cuda_tile.cmpi ", func(b *tilebuild.Builder, x string) { b.CmpI("not_equal", x, x, false, lanes) }},
		{"CmpFUnordered", tileir.Float64, "cuda_tile.cmpf ", func(b *tilebuild.Builder, x string) { b.CmpFUnordered("not_equal", x, x, lanes) }},
		{"CmpF", tileir.BFloat16, "comparison_ordering = ordered", func(b *tilebuild.Builder, x string) { b.CmpF("less_than", x, x, lanes) }},
		{"Select", tileir.Float16, "cuda_tile.select %", func(b *tilebuild.Builder, x string) {
			b.Select(b.CmpF("less_than", x, x, lanes), x, x, tile(tileir.Float16))
		}},
		{"Select/bool", tileir.Int1, "cuda_tile.select %", func(b *tilebuild.Builder, x string) { b.Select(x, x, x, tile(tileir.Int1)) }},
		{"BitI/andi", tileir.Int8, "cuda_tile.andi %", func(b *tilebuild.Builder, x string) { b.BitI("andi", x, x, tile(tileir.Int8)) }},
		{"BitI/ori", tileir.Int64, "cuda_tile.ori %", func(b *tilebuild.Builder, x string) { b.BitI("ori", x, x, tile(tileir.Int64)) }},
		{"BitI/xori bool", tileir.Int1, "cuda_tile.xori %", func(b *tilebuild.Builder, x string) { b.BitI("xori", x, x, tile(tileir.Int1)) }},
		{"ShlI", tileir.Int16, "cuda_tile.shli %", func(b *tilebuild.Builder, x string) { b.ShlI(x, x, tile(tileir.Int16)) }},
		{"ShlI/overflow", tileir.Int16, "overflow = none", func(b *tilebuild.Builder, x string) { b.ShlI(x, x, tile(tileir.Int16)) }},
		{"ShrI/signed", tileir.Int32, "signedness = signed", func(b *tilebuild.Builder, x string) { b.ShrI(x, x, true, tile(tileir.Int32)) }},
		{"ShrI/unsigned", tileir.Int8, "signedness = unsigned", func(b *tilebuild.Builder, x string) { b.ShrI(x, x, false, tile(tileir.Int8)) }},
		{"FToF/widen", tileir.Float16, "cuda_tile.ftof %", func(b *tilebuild.Builder, x string) { b.FToF(x, tile(tileir.Float64)) }},
		{"FToF/narrow", tileir.Float32, "cuda_tile.ftof %", func(b *tilebuild.Builder, x string) { b.FToF(x, tile(tileir.BFloat16)) }},
		{"FToI", tileir.Float32, "cuda_tile.ftoi %", func(b *tilebuild.Builder, x string) { b.FToI(x, true, tile(tileir.Int8)) }},
		{"FToI/saturating", tileir.BFloat16, "saturating", func(b *tilebuild.Builder, x string) { b.FToI(x, false, tile(tileir.Int64)) }},
		{"IToF", tileir.Int64, "cuda_tile.itof %", func(b *tilebuild.Builder, x string) { b.IToF(x, true, tile(tileir.Float16)) }},
		{"IToF/bool", tileir.Int1, "cuda_tile.itof %", func(b *tilebuild.Builder, x string) { b.IToF(x, false, tile(tileir.Float32)) }},
		{"ExtI", tileir.Int8, "signedness = signed", func(b *tilebuild.Builder, x string) { b.ExtI(x, true, tile(tileir.Int32)) }},
		{"ExtI/bool", tileir.Int1, "cuda_tile.exti %", func(b *tilebuild.Builder, x string) { b.ExtI(x, false, tile(tileir.Int8)) }},
		{"TruncI", tileir.Int64, "cuda_tile.trunci %", func(b *tilebuild.Builder, x string) { b.TruncI(x, tile(tileir.Int16)) }},
		{"Bitcast", tileir.Float16, "cuda_tile.bitcast %", func(b *tilebuild.Builder, x string) { b.Bitcast(x, tile(tileir.Int16)) }},
		{"Pack", tileir.Float16, "cuda_tile.pack %", func(b *tilebuild.Builder, x string) { b.Pack(x, tileir.NewTile([]int64{8}, tileir.Int8)) }},
		{"Unpack", tileir.Int8, "cuda_tile.unpack %", func(b *tilebuild.Builder, x string) { b.Unpack(x, tileir.NewTile([]int64{2}, tileir.Int16)) }},
		{"ExpOf", tileir.Float16, "cuda_tile.exp %", func(b *tilebuild.Builder, x string) { b.ExpOf(x, tile(tileir.Float16)) }},
		{"RsqrtOf", tileir.Float64, "cuda_tile.rsqrt %", func(b *tilebuild.Builder, x string) { b.RsqrtOf(x, tile(tileir.Float64)) }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var b tilebuild.Builder
			tok := b.MakeToken()
			p := b.OffsetPtrOf(tt.elem, "%p", b.Iota(4), lanes)
			x, tok := b.LoadOf(tt.elem, p, tok, lanes)
			n := b.Len()
			tt.emit(&b, x)
			if b.Len() == n {
				t.Fatal("emitted nothing")
			}
			// The bytecode encoder requires a body to end in a store.
			b.Store(p, x, tok)
			b.Return()
			mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
				Name:       "f",
				Entry:      true,
				Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(tt.elem)))},
				Operations: b.Ops(),
			}}}
			if !strings.Contains(mod.String(), tt.want) {
				t.Errorf("no %q in:\n%s", tt.want, mod)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v\n%s", err, mod)
			}
			if _, shapeErrs := mod.Verify(); len(shapeErrs) != 0 {
				t.Errorf("shape errors: %v", shapeErrs)
			}
			bc, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatalf("EncodeBytecode: %v\n%s", err, mod)
			}
			bm, err := tileir.DecodeBytecodeBytes(bc)
			if err != nil {
				t.Fatalf("DecodeBytecodeBytes: %v", err)
			}
			if len(bm.Functions) != 1 || bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("decoded body: %d functions, %v", len(bm.Functions), bm.Functions[0].BodyDecodeError)
			}
			again, err := tileir.EncodeBytecode(bm)
			if err != nil {
				t.Fatalf("EncodeBytecode of the decoded module: %v", err)
			}
			if string(again) != string(bc) {
				t.Error("decoded module does not encode to the same bytecode")
			}
		})
	}
}
