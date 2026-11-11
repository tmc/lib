package tilebuild_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// mathModule returns a one-function module that loads a tile x of elem
// through a pointer, emits what emit does and stores x back.
func mathModule(elem tileir.Type, emit func(b *tilebuild.Builder, x string)) (*tileir.Module, bool) {
	var b tilebuild.Builder
	tok := b.MakeToken()
	p := b.OffsetPtrOf(elem, "%p", b.Iota(4), lanes)
	x, tok := b.LoadOf(elem, p, tok, lanes)
	n := b.Len()
	emit(&b, x)
	emitted := b.Len() > n
	b.Store(p, x, tok)
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name:       "f",
		Entry:      true,
		Params:     []*tileir.Param{tilebuild.Param("%p", tileir.NewTile(nil, tileir.NewPointer(elem)))},
		Operations: b.Ops(),
	}}}, emitted
}

// TestMathOpTable checks that what each elementwise mathematical method
// emits, for every element type it takes, is in the cuda-tile operation
// table, passes the shape verifier, and encodes to bytecode that decodes
// to the same bytes.
func TestMathOpTable(t *testing.T) {
	type B = tilebuild.Builder
	floats := []tileir.Type{tileir.Float16, tileir.BFloat16, tileir.Float32, tileir.Float64}
	ints := []tileir.Type{tileir.Int8, tileir.Int16, tileir.Int32, tileir.Int64}
	tests := []struct {
		name  string
		elems []tileir.Type
		want  string // opcode, and attributes if any, the body must contain
		emit  func(b *B, x string, ty *tileir.TileType)
	}{
		{"FMA", floats, "cuda_tile.fma %", func(b *B, x string, ty *tileir.TileType) { b.FMA(x, x, x, ty) }},
		{"FMA/rounding", floats, "{rounding_mode = nearest_even}", func(b *B, x string, ty *tileir.TileType) { b.FMA(x, x, x, ty) }},
		{"RemF", floats, "cuda_tile.remf %", func(b *B, x string, ty *tileir.TileType) { b.RemF(x, x, ty) }},
		{"ModF", floats, "cuda_tile.remf %", func(b *B, x string, ty *tileir.TileType) { b.ModF(x, x, ty) }},
		{"ModF/select", floats, "cuda_tile.select %", func(b *B, x string, ty *tileir.TileType) { b.ModF(x, x, ty) }},
		{"PowF", floats, "cuda_tile.fpowf %", func(b *B, x string, ty *tileir.TileType) { b.PowF(x, x, ty) }},
		{"Atan2", floats, "cuda_tile.atan2 %", func(b *B, x string, ty *tileir.TileType) { b.Atan2(x, x, ty) }},
		{"PowI", floats, "cuda_tile.fpowi %", func(b *B, x string, ty *tileir.TileType) {
			b.PowI(x, b.ConstI32("n", 3, ty.Shape), ty)
		}},
		{"RemI/signed", ints, "{signedness = signed}", func(b *B, x string, ty *tileir.TileType) { b.RemI(x, x, true, ty) }},
		{"RemI/unsigned", ints, "{signedness = unsigned}", func(b *B, x string, ty *tileir.TileType) { b.RemI(x, x, false, ty) }},
		{"ModI/signed", ints, "cuda_tile.andi %", func(b *B, x string, ty *tileir.TileType) { b.ModI(x, x, true, ty) }},
		{"ModI/unsigned", ints, "cuda_tile.remi %", func(b *B, x string, ty *tileir.TileType) { b.ModI(x, x, false, ty) }},
		{"FloorDivI/signed", ints, "rounding = negative_inf", func(b *B, x string, ty *tileir.TileType) { b.FloorDivI(x, x, true, ty) }},
		{"FloorDivI/unsigned", ints, "{signedness = unsigned, rounding = zero}", func(b *B, x string, ty *tileir.TileType) { b.FloorDivI(x, x, false, ty) }},
		{"CeilDivI/signed", ints, "{signedness = signed, rounding = positive_inf}", func(b *B, x string, ty *tileir.TileType) { b.CeilDivI(x, x, true, ty) }},
		{"CeilDivI/unsigned", ints, "{signedness = unsigned, rounding = positive_inf}", func(b *B, x string, ty *tileir.TileType) { b.CeilDivI(x, x, false, ty) }},
	}
	for _, op := range []string{"exp2", "log", "log2", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh", "floor", "ceil"} {
		tests = append(tests, struct {
			name  string
			elems []tileir.Type
			want  string
			emit  func(b *B, x string, ty *tileir.TileType)
		}{"MathF/" + op, floats, "cuda_tile." + op + " %", func(b *B, x string, ty *tileir.TileType) { b.MathF(op, x, ty) }})
	}
	for _, tt := range tests {
		for _, elem := range tt.elems {
			t.Run(tt.name+"/"+elem.String(), func(t *testing.T) {
				ty := tileir.NewTile(lanes, elem)
				mod, emitted := mathModule(elem, func(b *B, x string) { tt.emit(b, x, ty) })
				if !emitted {
					t.Fatal("emitted nothing")
				}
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
}

// TestMathRefused checks that the encoder refuses the forms of the
// mathematical operations that are outside what it writes.
func TestMathRefused(t *testing.T) {
	type B = tilebuild.Builder
	f32 := tileir.NewTile(lanes, tileir.Float32)
	emit := func(op, attr string, ty tileir.Type, operands ...string) func(b *B, x string) {
		return func(b *B, x string) {
			for i, o := range operands {
				if o == "" {
					operands[i] = x
				}
			}
			b.Emit([]string{b.Name("r")}, op, operands, attr, ty)
		}
	}
	tests := []struct {
		name string
		elem tileir.Type
		emit func(b *B, x string)
		want string
	}{
		{"sqrt toward zero", tileir.Float32, emit("sqrt", "{rounding_mode = zero}", f32, ""), "nearest_even"},
		{"sqrt approx", tileir.Float32, emit("sqrt", "{rounding_mode = approx}", f32, ""), "nearest_even"},
		{"tanh approx", tileir.Float32, emit("tanh", "{rounding_mode = approx}", f32, ""), "rounding_mode = full"},
		{"fma toward zero", tileir.Float32, emit("fma", "{rounding_mode = zero}", f32, "", "", ""), "nearest_even"},
		{"exp2 flush_to_zero", tileir.Float32, emit("exp2", "{flush_to_zero}", f32, ""), "attributes"},
		{"sin of integers", tileir.Int32, emit("sin", "", tileir.NewTile(lanes, tileir.Int32), ""), "f16, bf16, f32 or f64"},
		{"fpowi with an i64 exponent", tileir.Float32, func(b *B, x string) { b.PowI(x, b.ConstI64("n", 2, lanes), f32) }, "i8, i16 or i32"},
		{"fpowi with a float exponent", tileir.Float32, func(b *B, x string) { b.PowI(x, x, f32) }, "i8, i16 or i32"},
		{"fpowi of another shape", tileir.Float32, func(b *B, x string) { b.PowI(x, b.ConstI32("n", 2, []int64{2}), f32) }, "shapes differ"},
		{"remf of integers", tileir.Int32, emit("remf", "", tileir.NewTile(lanes, tileir.Int32), "", ""), "integer type"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod, _ := mathModule(tt.elem, tt.emit)
			_, err := mod.EncodeBytecode()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("EncodeBytecode error %v, want one containing %q\n%s", err, tt.want, mod)
			}
		})
	}
}
