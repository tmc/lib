package lower

import (
	"errors"
	"fmt"
	"strings"
	"testing"
)

// Rows compute in f32. Until they support a single rounding from f64,
// even an identity row must not silently coerce an unsupported input.
func TestRowFP8Input(t *testing.T) {
	src, err := ParseDType("f64")
	if err != nil {
		// There is no f64 DType today. Exercise the unsupported path
		// without passing zero, which denotes the default f32.
		src = DType(255)
	}
	for _, dst := range []DType{E4M3, E5M2} {
		for _, d := range []int{8, maxLanes + 1} {
			t.Run(fmt.Sprintf("%s/%d", dst, d), func(t *testing.T) {
				k := RowKernel{
					Name: "cast", D: d,
					Inputs:  []RowTensor{{Name: "x", Kind: RowData, DType: src}},
					Outputs: []RowTensor{{Name: "out", Kind: RowData, DType: dst, Value: "x"}},
				}
				check := func(path string, err error) {
					t.Helper()
					if !errors.Is(err, ErrTileIRUnsupported) || !strings.Contains(err.Error(), "RowTensor.DType") {
						t.Errorf("%s: got %v, want unsupported row dtype", path, err)
					}
				}
				p := PlanKernel{Row: &k, Rows: 1}
				_, err := p.TileIRGrid()
				check("grid", err)
				_, err = LowerTileIR(p)
				check("plan", err)
				_, err = lowerRow(k)
				check("row", err)
				for _, dt := range []DType{0, F32, BF16, E4M3, E5M2} {
					k.Inputs[0].DType = dt
					if _, err := LowerTileIR(p); err != nil {
						t.Errorf("input %v: %v", dt, err)
					}
				}
			})
		}
	}
}
