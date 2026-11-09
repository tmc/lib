package tileir

import (
	"strings"
	"testing"
)

func TestCheckOpTable(t *testing.T) {
	f32 := NewTile([]int64{4}, Float32)
	op := func(code, attrs string) *Operation {
		return &Operation{OpCode: code, Results: []string{"%r"}, Operands: []string{"%a", "%a"}, Attributes: attrs, TypeVal: f32, Type: f32.String()}
	}
	tests := []struct {
		name string
		op   *Operation
		want string // substring of the error; empty means no error
	}{
		{"addf", op("cuda_tile.addf", "{rounding_mode = nearest_even}"), ""},
		{"reduce", op("cuda_tile.reduce", "{dim = 0}"), ""},
		{"reduce_sum", op("cuda_tile.reduce_sum", ""), `"cuda_tile.reduce_sum" is not in`},
		{"unprefixed", op("addf", ""), `"addf" is not in`},
		{"unknown attribute", op("cuda_tile.addf", "{axis = 0}"), `no attribute "axis"`},
		{"non-dictionary attribute", op("cuda_tile.constant", "<f32: 1.0>"), "attributes"},
		{"bad type", &Operation{OpCode: "cuda_tile.addf", Type: "tile<4xq7>"}, "type"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &Module{Functions: []*Function{{Name: "k", Operations: []*Operation{tt.op}}}}
			err := m.CheckOpTable()
			if tt.want == "" {
				if err != nil {
					t.Fatalf("CheckOpTable = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("CheckOpTable = %v, want error containing %q", err, tt.want)
			}
		})
	}
}
