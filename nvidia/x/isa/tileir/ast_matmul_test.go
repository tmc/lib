package tileir

import (
	"errors"
	"strings"
	"testing"
)

func TestMmafScaled(t *testing.T) {
	tile := func(e Type, shape ...int64) Type { return NewTile(shape, e) }
	makeMod := func(ver BytecodeVersion, a, b, c, sa, sb, res Type, operands ...string) ([]byte, error) {
		params := []*Param{
			{Name: "%a", TypeVal: a, Type: a.String()},
			{Name: "%b", TypeVal: b, Type: b.String()},
			{Name: "%c", TypeVal: c, Type: c.String()},
			{Name: "%sa", TypeVal: sa, Type: sa.String()},
			{Name: "%sb", TypeVal: sb, Type: sb.String()},
		}
		if len(operands) == 0 {
			operands = []string{"%a", "%b", "%c", "%sa", "%sb"}
		}
		fn := &Function{
			Name:    "k",
			Returns: []string{res.String()},
			Params:  params,
			Operations: []*Operation{
				{OpCode: "cuda_tile.mmaf_scaled", Results: []string{"%r"}, Operands: operands, TypeVal: res, Type: res.String()},
				{OpCode: "cuda_tile.return", Operands: []string{"%r"}},
			},
		}
		return (&Module{Name: "m", Functions: []*Function{fn}}).EncodeBytecodeVersion(ver)
	}
	v133 := BytecodeVersion{Major: 13, Minor: 3}

	valid := []struct {
		name            string
		a, b, c, sa, sb Type
	}{
		{"f8E4M3FN + f8E8M0FNU V=32", tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8)},
		{"f8E5M2 + f8E8M0FNU V=32", tile(Float8E5M2, 16, 64), tile(Float8E5M2, 64, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 2), tile(Float8E8M0, 2, 8)},
		{"f4E2M1FN + f8E4M3FN V=16", tile(Float4E2M1, 16, 32), tile(Float4E2M1, 32, 8), tile(Float32, 16, 8), tile(Float8E4M3, 16, 2), tile(Float8E4M3, 2, 8)},
		{"f4E2M1FN + f8E8M0FNU V=16", tile(Float4E2M1, 16, 32), tile(Float4E2M1, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 2), tile(Float8E8M0, 2, 8)},
		{"f4E2M1FN + f8E8M0FNU V=32", tile(Float4E2M1, 16, 64), tile(Float4E2M1, 64, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 2), tile(Float8E8M0, 2, 8)},
		{"batched 3D f4E2M1FN + f8E4M3FN V=16", tile(Float4E2M1, 2, 16, 32), tile(Float4E2M1, 2, 32, 8), tile(Float32, 2, 16, 8), tile(Float8E4M3, 2, 16, 2), tile(Float8E4M3, 2, 2, 8)},
	}
	for _, tc := range valid {
		t.Run("valid/"+tc.name, func(t *testing.T) {
			data, err := makeMod(v133, tc.a, tc.b, tc.c, tc.sa, tc.sb, tc.c)
			if err != nil {
				t.Fatalf("EncodeBytecodeVersion(13.3): %v", err)
			}
			bm, err := DecodeBytecodeBytes(data)
			if err != nil || bm.Functions[0].BodyDecodeError != nil {
				t.Fatalf("decode: %v, %v", err, bm.Functions[0].BodyDecodeError)
			}
		})
	}

	invalid := []struct {
		name                 string
		ver                  BytecodeVersion
		a, b, c, sa, sb, res Type
		ops                  []string
		want                 string
	}{
		{"wrong bytecode version 13.2", BytecodeVersion{Major: 13, Minor: 2}, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), nil, "requires bytecode version 13.3"},
		{"arity 3 rejected", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), []string{"%a", "%b", "%c"}, "want 5 to 5"},
		{"arity 4 rejected", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), []string{"%a", "%b", "%c", "%sa"}, "want 5 to 5"},
		{"arity 6 rejected", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), []string{"%a", "%b", "%c", "%sa", "%sb", "%sa"}, "want 5 to 5"},
		{"non-f32 acc", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float16, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float16, 16, 8), nil, "must be f32"},
		{"mixed input types", v133, tile(Float8E4M3, 16, 32), tile(Float8E5M2, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), nil, "mmaf_scaled"},
		{"mixed scale types", v133, tile(Float4E2M1, 16, 32), tile(Float4E2M1, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 2), tile(Float8E4M3, 2, 8), tile(Float32, 16, 8), nil, "mmaf_scaled"},
		{"f16 input unsupported", v133, tile(Float16, 16, 32), tile(Float16, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"i8 input unsupported", v133, tile(Int8, 16, 32), tile(Int8, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f8E4M3FN with f8E4M3FN scale V=16 unsupported", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E4M3, 16, 2), tile(Float8E4M3, 2, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f8E4M3FN with f8E4M3FN scale V=32 unsupported", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E4M3, 16, 1), tile(Float8E4M3, 1, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f8E5M2 with f8E4M3FN scale V=16 unsupported", v133, tile(Float8E5M2, 16, 32), tile(Float8E5M2, 32, 8), tile(Float32, 16, 8), tile(Float8E4M3, 16, 2), tile(Float8E4M3, 2, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f8E5M2 with f8E4M3FN scale V=32 unsupported", v133, tile(Float8E5M2, 16, 32), tile(Float8E5M2, 32, 8), tile(Float32, 16, 8), tile(Float8E4M3, 16, 1), tile(Float8E4M3, 1, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f8E4M3FN V=16 unsupported", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 2), tile(Float8E8M0, 2, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f4E2M1FN with f8E4M3FN V=32 unsupported", v133, tile(Float4E2M1, 16, 32), tile(Float4E2M1, 32, 8), tile(Float32, 16, 8), tile(Float8E4M3, 16, 1), tile(Float8E4M3, 1, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f4E2M1FN with f8E8M0FNU V=64 unsupported", v133, tile(Float4E2M1, 16, 64), tile(Float4E2M1, 64, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"f4E2M1FN with f8E8M0FNU V=24 unsupported", v133, tile(Float4E2M1, 16, 48), tile(Float4E2M1, 48, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 2), tile(Float8E8M0, 2, 8), tile(Float32, 16, 8), nil, "unsupported combination"},
		{"non-divisible K and Ks", v133, tile(Float4E2M1, 16, 48), tile(Float4E2M1, 48, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 5), tile(Float8E8M0, 5, 8), tile(Float32, 16, 8), nil, "multiple of scale K"},
		{"scale M mismatch", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 8, 1), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), nil, "mmaf_scaled"},
		{"scale N mismatch", v133, tile(Float8E4M3, 16, 32), tile(Float8E4M3, 32, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 1), tile(Float8E8M0, 1, 4), tile(Float32, 16, 8), nil, "mmaf_scaled"},
		{"scale inner Ks mismatch", v133, tile(Float8E4M3, 16, 64), tile(Float8E4M3, 64, 8), tile(Float32, 16, 8), tile(Float8E8M0, 16, 2), tile(Float8E8M0, 1, 8), tile(Float32, 16, 8), nil, "mmaf_scaled"},
		{"batch mismatch", v133, tile(Float4E2M1, 2, 16, 32), tile(Float4E2M1, 2, 32, 8), tile(Float32, 2, 16, 8), tile(Float8E4M3, 3, 16, 2), tile(Float8E4M3, 2, 2, 8), tile(Float32, 2, 16, 8), nil, "batch extents differ"},
		{"nonpublic f8E5M3FNU scale refused", v133, tile(Float4E2M1, 16, 32), tile(Float4E2M1, 32, 8), tile(Float32, 16, 8), tile(Float8E5M3, 16, 2), tile(Float8E5M3, 2, 8), tile(Float32, 16, 8), nil, "f8E5M3FNU"},
	}
	for _, tc := range invalid {
		t.Run("invalid/"+tc.name, func(t *testing.T) {
			data, err := makeMod(tc.ver, tc.a, tc.b, tc.c, tc.sa, tc.sb, tc.res, tc.ops...)
			if data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
				t.Fatalf("encoded %x, err=%v; want ErrUnsupportedASTEncoding", data, err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q does not mention %q", err, tc.want)
			}
		})
	}

	// Direct checkMmafScaled arity guard: < 3, 3, 4, and > 5 operands must
	// return ErrUnsupportedASTEncoding without panicking on slice bounds.
	aTy := tile(Float8E4M3, 16, 32)
	bTy := tile(Float8E4M3, 32, 8)
	cTy := tile(Float32, 16, 8)
	saTy := tile(Float8E8M0, 16, 1)
	sbTy := tile(Float8E8M0, 1, 8)
	all5 := []Type{aTy, bTy, cTy, saTy, sbTy}
	if err := checkMmafScaled("mmaf_scaled", cTy, all5, nil); err != nil {
		t.Fatalf("direct checkMmafScaled valid 5 operands: %v", err)
	}
	for _, n := range []int{0, 1, 2, 3, 4, 6} {
		var ops []Type
		for i := range n {
			ops = append(ops, all5[i%len(all5)])
		}
		err := checkMmafScaled("mmaf_scaled", cTy, ops, nil)
		if !errors.Is(err, ErrUnsupportedASTEncoding) || !strings.Contains(err.Error(), "mmaf_scaled arity") {
			t.Fatalf("checkMmafScaled(%d operands) = %v, want ErrUnsupportedASTEncoding mentioning arity", n, err)
		}
	}
}
