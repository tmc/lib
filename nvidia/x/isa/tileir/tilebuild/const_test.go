package tilebuild

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// TestElemBytesMatchesConstantWidth checks elemBytes against tileir's
// constantWidth for every element TypeKind.
func TestElemBytesMatchesConstantWidth(t *testing.T) {
	cases := []struct {
		name string
		elem tileir.Type
		want int
	}{
		{"i1", tileir.Int1, 1},
		{"i4", tileir.Int4, 0},
		{"i8", tileir.Int8, 1},
		{"i16", tileir.Int16, 2},
		{"i32", tileir.Int32, 4},
		{"i64", tileir.Int64, 8},
		{"f4E2M1FN", tileir.Float4E2M1, 0},
		{"f8E4M3FN", tileir.Float8E4M3, 1},
		{"f8E5M2", tileir.Float8E5M2, 1},
		{"f8E8M0FNU", tileir.Float8E8M0, 1},
		{"f8E5M3FNU", tileir.Float8E5M3, 0},
		{"f16", tileir.Float16, 2},
		{"bf16", tileir.BFloat16, 2},
		{"tf32", tileir.TFloat32, 3},
		{"f32", tileir.Float32, 4},
		{"f64", tileir.Float64, 8},
		{"ptr", tileir.NewPointer(tileir.Float32), 0},
		{"token", tileir.Token, 0},
	}
	v134 := tileir.BytecodeVersion{Major: 13, Minor: 4}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := elemBytes(tc.elem); got != tc.want {
				t.Fatalf("elemBytes(%s) = %d, want %d", tc.name, got, tc.want)
			}
			// Cross-check against tileir's bytecode encoder for constant tiles.
			if tc.elem == tileir.Token || tc.elem.Kind() == tileir.KindPointer {
				return
			}
			var b Builder
			c := b.Const("c", tc.elem, 0, []int64{4})
			b.Emit(nil, "return", []string{c}, "", nil)
			ty := tileir.NewTile([]int64{4}, tc.elem)
			m := &tileir.Module{Functions: []*tileir.Function{{
				Name:       "k",
				Returns:    []string{ty.String()},
				Operations: b.Ops(),
			}}}
			_, err := m.EncodeBytecodeVersion(v134)
			if tc.want == 0 {
				if err == nil {
					t.Errorf("EncodeBytecodeVersion accepted constant of %s with elemBytes=0", tc.name)
				}
				return
			}
			if tc.elem == tileir.TFloat32 {
				// TFloat32 constants are 3 bytes in constantWidth; tileir AST encoder
				// verifies width=3 against dense hex of 6 chars.
				if err != nil {
					t.Errorf("EncodeBytecodeVersion(%s): %v", tc.name, err)
				}
				return
			}
			if err != nil {
				t.Errorf("EncodeBytecodeVersion(%s): %v", tc.name, err)
			}
		})
	}
}

// TestModFUnsupportedElemDoesNotPanic checks that Builder.ModF does not
// panic with a negative shift when given an element type with no
// byte-sized constant encoding.
func TestModFUnsupportedElemDoesNotPanic(t *testing.T) {
	var b Builder
	ty := tileir.NewTile([]int64{4}, tileir.Float4E2M1)
	if got := b.ModF("%a", "%b", ty); got == "" {
		t.Fatal("ModF returned empty result name")
	}
}
