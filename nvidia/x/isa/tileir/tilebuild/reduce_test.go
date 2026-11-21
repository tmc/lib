package tilebuild_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestAggregateOpTable checks that what Reduce, Scan and MmaF emit is in
// the cuda-tile operation table, passes the shape verifier and encodes
// to bytecode.
func TestAggregateOpTable(t *testing.T) {
	scalar := tileir.NewTile(nil, tileir.Float32)
	i32x4 := tileir.NewTile(lanes, tileir.Int32)
	tests := []struct {
		name string
		want string
		emit func(b *tilebuild.Builder, x string) string // returns a tile<4xf32>
	}{
		{"Reduce", "cuda_tile.reduce %", func(b *tilebuild.Builder, x string) string {
			r := b.Reduce([]string{x}, []*tileir.TileType{f32x4}, 0, []uint64{0}, func(lhs, rhs []string) []string {
				return []string{b.BinaryF("addf", lhs[0], rhs[0], scalar)}
			})
			return b.Broadcast(b.Reshape(r[0], tileir.NewTile([]int64{1}, tileir.Float32)), f32x4)
		}},
		{"Reduce/two operands", "identities = [-Inf : f32, 0 : i32]", func(b *tilebuild.Builder, x string) string {
			idx := b.TruncI(b.Iota(4), i32x4)
			r := b.Reduce([]string{x, idx}, []*tileir.TileType{f32x4, i32x4}, 0, []uint64{0xff800000, 0}, func(lhs, rhs []string) []string {
				gt := b.CmpF("greater_than", lhs[0], rhs[0], nil)
				return []string{b.Select(gt, lhs[0], rhs[0], scalar), b.Select(gt, lhs[1], rhs[1], tileir.NewTile(nil, tileir.Int32))}
			})
			return b.Broadcast(b.Reshape(r[0], tileir.NewTile([]int64{1}, tileir.Float32)), f32x4)
		}},
		{"Scan", "reverse = false", func(b *tilebuild.Builder, x string) string {
			return b.Scan(x, f32x4, 0, false, 0x3f800000, func(lhs, rhs string) string { return b.BinaryF("mulf", lhs, rhs, scalar) })
		}},
		{"Scan/reverse", "reverse = true", func(b *tilebuild.Builder, x string) string {
			return b.Scan(x, f32x4, 0, true, 0, func(lhs, rhs string) string { return b.BinaryF("addf", lhs, rhs, scalar) })
		}},
		{"MmaF", "cuda_tile.mmaf %", func(b *tilebuild.Builder, x string) string {
			sq := tileir.NewTile([]int64{2, 2}, tileir.Float32)
			m := b.Reshape(x, sq)
			return b.Reshape(b.MmaF(m, m, m, sq), f32x4)
		}},
		{"MmaFScaled", "cuda_tile.mmaf_scaled %", func(b *tilebuild.Builder, x string) string {
			one := tileir.NewTile([]int64{1, 1}, tileir.Float32)
			m0 := b.Broadcast(b.Reshape(b.ConstF32("z", 0, nil), one), tileir.NewTile([]int64{4, 32}, tileir.Float32))
			lhs := b.FToF(m0, tileir.NewTile([]int64{4, 32}, tileir.Float8E4M3))
			rhs := b.FToF(b.Broadcast(b.Reshape(b.ConstF32("z", 0, nil), one), tileir.NewTile([]int64{32, 4}, tileir.Float32)), tileir.NewTile([]int64{32, 4}, tileir.Float8E4M3))
			acc := b.Broadcast(b.Reshape(x, tileir.NewTile([]int64{4, 1}, tileir.Float32)), tileir.NewTile([]int64{4, 4}, tileir.Float32))
			u1 := b.Const("u", tileir.Int8, 127, nil)
			sa := b.Bitcast(b.Broadcast(b.Reshape(u1, tileir.NewTile([]int64{1, 1}, tileir.Int8)), tileir.NewTile([]int64{4, 1}, tileir.Int8)), tileir.NewTile([]int64{4, 1}, tileir.Float8E8M0))
			sb := b.Bitcast(b.Broadcast(b.Reshape(u1, tileir.NewTile([]int64{1, 1}, tileir.Int8)), tileir.NewTile([]int64{1, 4}, tileir.Int8)), tileir.NewTile([]int64{1, 4}, tileir.Float8E8M0))
			out := b.MmaFScaled(lhs, rhs, acc, sa, sb, tileir.NewTile([]int64{4, 4}, tileir.Float32))
			sub := b.Extract(out, []string{b.ConstI32("c0", 0, nil), b.ConstI32("c0", 0, nil)}, tileir.NewTile([]int64{1, 4}, tileir.Float32))
			return b.Reshape(sub, f32x4)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var b tilebuild.Builder
			tok := b.MakeToken()
			x, tok := b.Load(b.OffsetPtr("%p", b.Iota(4), lanes), tok, lanes)
			b.Store(b.OffsetPtr("%p", b.Iota(4), lanes), tt.emit(&b, x), tok)
			b.Return()
			mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
				Name:       "f",
				Entry:      true,
				Params:     []*tileir.Param{tilebuild.Param("%p", ptr)},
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
			if !tileir.IsTileIRBytecode(bc) {
				t.Error("encoding is not Tile IR bytecode")
			}
		})
	}
}
