package tilebuild_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TestShapeOpTable checks that what each shape method emits is in the
// cuda-tile operation table, has the text it documents, and encodes.
func TestShapeOpTable(t *testing.T) {
	f32 := func(shape ...int64) tileir.Type { return tileir.NewTile(shape, tileir.Float32) }
	index := func(b *tilebuild.Builder, idx ...int) []string {
		var out []string
		for _, i := range idx {
			out = append(out, b.ConstI32("i", i, nil))
		}
		return out
	}
	tests := []struct {
		name string
		want string                                      // text the body must contain
		emit func(b *tilebuild.Builder, x string) string // x is 2x4; returns a tile of 8 elements
	}{
		{"Permute", "cuda_tile.permute %reshape_7, {permutation = [1, 0]} : !cuda_tile.tile<4x2xf32>", func(b *tilebuild.Builder, x string) string {
			return b.Permute(x, []int{1, 0}, f32(4, 2))
		}},
		{"Cat", "cuda_tile.cat %extract_10, %extract_10, {dim = 1} : !cuda_tile.tile<2x4xf32>", func(b *tilebuild.Builder, x string) string {
			half := b.Extract(x, index(b, 0, 1), f32(2, 2))
			return b.Cat(half, half, 1, f32(2, 4))
		}},
		{"Extract", "cuda_tile.extract %reshape_7, %i_8, %i_9 : !cuda_tile.tile<1x4xf32>", func(b *tilebuild.Builder, x string) string {
			row := b.Extract(x, index(b, 1, 0), f32(1, 4))
			return b.Broadcast(row, f32(2, 4))
		}},
		{"Insert", "cuda_tile.insert %extract_10, %reshape_7, %i_11, %i_12 : !cuda_tile.tile<2x4xf32>", func(b *tilebuild.Builder, x string) string {
			row := b.Extract(x, index(b, 1, 0), f32(1, 4))
			return b.Insert(row, x, index(b, 0, 0), f32(2, 4))
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var b tilebuild.Builder
			tok := b.MakeToken()
			x, tok := b.Load(b.OffsetPtr("%p", b.Iota(8), []int64{8}), tok, []int64{8})
			y := tt.emit(&b, b.Reshape(x, f32(2, 4)))
			b.Store(b.OffsetPtr("%p", b.Iota(8), []int64{8}), b.Reshape(y, f32(8)), tok)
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
				t.Fatalf("EncodeBytecode: %v", err)
			}
			if !tileir.IsTileIRBytecode(bc) {
				t.Error("encoding is not Tile IR bytecode")
			}
		})
	}
}
