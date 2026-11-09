package tileir

import (
	"errors"
	"testing"
)

// TestOpSpecRegions checks the region count of every operation that
// cuda-tile v13.5.0 Ops.td gives regions, and that no other operation has
// any. The counts are from the "let regions" lists at Ops.td:2136 (for),
// 2399 (entry), 2694-2696 (if), 3370 (loop), 3723 (module), 4392 (reduce)
// and 4674 (scan).
func TestOpSpecRegions(t *testing.T) {
	want := map[string]int{
		"cuda_tile.for":    1,
		"cuda_tile.entry":  1,
		"cuda_tile.if":     2,
		"cuda_tile.loop":   1,
		"cuda_tile.module": 1,
		"cuda_tile.reduce": 1,
		"cuda_tile.scan":   1,
	}
	for name, spec := range opSpecs {
		if spec.NumRegions != want[name] {
			t.Errorf("%s: NumRegions = %d, want %d", name, spec.NumRegions, want[name])
		}
	}
	for name := range want {
		if _, ok := opSpecs[name]; !ok {
			t.Errorf("%s is not in the table", name)
		}
	}
}

// TestEncoderRefusesIf checks that if, whose two regions the encoder
// cannot write, is refused as an operation with regions.
func TestEncoderRefusesIf(t *testing.T) {
	i1 := NewTile(nil, Int1)
	m := &Module{Name: "m", Functions: []*Function{{Name: "k", Entry: true, Operations: []*Operation{
		{OpCode: "cuda_tile.constant", Results: []string{"%c"}, Attributes: `{value = dense<"0x01">}`, Type: i1.String(), TypeVal: i1},
		{OpCode: "cuda_tile.if", Operands: []string{"%c"}},
		{OpCode: "cuda_tile.return"},
	}}}}
	_, err := m.EncodeBytecode()
	if !errors.Is(err, ErrRegions) {
		t.Fatalf("EncodeBytecode = %v, want ErrRegions", err)
	}
}
