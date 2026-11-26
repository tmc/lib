package lower

import (
	"errors"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestLowerTileIRRowPair(t *testing.T) {
	for _, width := range []int{2, 6, maxLanes, maxLanes + 2} {
		t.Run(strconv.Itoa(width), func(t *testing.T) {
			const rows = 2
			k := PlanKernel{Rows: rows, Row: &RowKernel{
				Name: "pair", D: width,
				Inputs:  []RowTensor{{Name: "x", Kind: RowData, DType: F32}},
				Outputs: []RowTensor{{Name: "out", Kind: RowData, DType: F32, Value: "y"}},
				Values: []RowValue{
					{Name: "vec", Args: []string{"x"}, Body: MustLambda("(add $0 1)")},
					{Name: "y", Args: []string{"~vec", "sgn", "col"}, Body: MustLambda("(add (mul $0 $1) $2)")},
				},
			}}
			mod, err := LowerTileIR(k)
			if err != nil {
				t.Fatal(err)
			}
			mod, err = tileir.ParseString(mod.String())
			if err != nil {
				t.Fatal(err)
			}
			grid, err := k.TileIRGrid()
			if err != nil {
				t.Fatal(err)
			}
			in, out := make([]float32, rows*width), make([]float32, rows*width+1)
			for i := range in {
				in[i] = float32(i + 4)
			}
			out[rows*width] = 99
			if err := EvalGrid(mod, grid, map[string][]float32{"x": in, "out": out}); err != nil {
				t.Fatal(err)
			}
			for row := range rows {
				for col := range width {
					want := float32(2*(col&1)-1)*(in[row*width+(col^1)]+1) + float32(col)
					if got := out[row*width+col]; got != want {
						t.Fatalf("row %d col %d = %v, want %v", row, col, got, want)
					}
				}
			}
			if out[rows*width] != 99 {
				t.Fatal("store beyond the final pair")
			}
		})
	}
}

func TestLowerTileIRRowPairRefusals(t *testing.T) {
	for _, tc := range []struct {
		name  string
		width int
		kind  RowKind
		arg   string
		value []RowValue
	}{
		{"odd width", 3, RowData, "~x", nil},
		{"scalar pair", 4, Scalar, "~x", nil},
		{"unknown pair", 4, RowData, "~unknown", nil},
		{"literal pair", 4, RowData, "~v", []RowValue{{Name: "v", Body: MustLambda("1")}}},
		{"scalar expression pair", 4, Scalar, "~v", []RowValue{{Name: "v", Args: []string{"x"}, Body: MustLambda("(add $0 1)")}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			k := RowKernel{
				Name: "pair", D: tc.width,
				Inputs:  []RowTensor{{Name: "x", Kind: tc.kind, DType: F32}},
				Outputs: []RowTensor{{Name: "out", Kind: RowData, DType: F32, Value: "y"}},
				Values:  append(tc.value, RowValue{Name: "y", Args: []string{tc.arg}, Body: Identity}),
			}
			_, err := LowerTileIR(PlanKernel{Row: &k})
			var ue *UnsupportedError
			if !errors.As(err, &ue) || ue.Field != "RowValue.Args" {
				t.Fatalf("expected refusal for pair argument, got %v", err)
			}
		})
	}
}

func TestLowerTileIRPairedReduction(t *testing.T) {
	const rows, offset = 2, 3
	for _, width := range []int{6, maxLanes + 2} {
		t.Run(strconv.Itoa(width), func(t *testing.T) {
			k := PlanKernel{Rows: rows, Row: &RowKernel{
				Name: "paired_sum", D: width,
				Inputs: []RowTensor{
					{Name: "x", Kind: RowData, DType: F32},
					{Name: "cv", Kind: ColVector, DType: F32, Offset: offset},
				},
				Outputs: []RowTensor{{Name: "out", Kind: RowData, DType: F32, Value: "total"}},
				Values: []RowValue{{
					Name: "total", Reduce: "sum", Args: []string{"~x", "sgn", "cv"},
					Body: MustLambda("(add (mul $0 $1) $2)"),
				}},
			}}
			mod, err := LowerTileIR(k)
			if err != nil {
				t.Fatal(err)
			}
			grid, err := k.TileIRGrid()
			if err != nil {
				t.Fatal(err)
			}
			in, cv, out := make([]float32, rows*width), make([]float32, width+offset), make([]float32, rows*width+1)
			for i := range in {
				in[i] = float32(i + 4)
			}
			for i := range cv {
				cv[i] = float32(i % 7)
			}
			out[rows*width] = 99
			if err := EvalGrid(mod, grid, map[string][]float32{"x": in, "cv": cv, "out": out}); err != nil {
				t.Fatal(err)
			}
			for row := range rows {
				var want float32
				for col := range width {
					want += float32(2*(col&1)-1)*in[row*width+(col^1)] + cv[offset+col]
				}
				for col := range width {
					if got := out[row*width+col]; got != want {
						t.Fatalf("row %d col %d = %v, want sum %v", row, col, got, want)
					}
				}
			}
			if out[rows*width] != 99 {
				t.Fatal("store beyond the final pair")
			}
		})
	}
}
