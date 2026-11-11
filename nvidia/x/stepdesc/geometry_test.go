package stepdesc_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func TestPadRows(t *testing.T) {
	tests := []struct{ n, want int }{
		{0, 1}, {1, 1}, {2, 2}, {3, 4}, {9, 16}, {17, 24}, {25, 32}, {33, 48},
		{49, 64}, {65, 68}, {69, 72}, {73, 80}, {81, 96}, {96, 96}, {97, 128},
	}
	for _, tt := range tests {
		if got := stepdesc.PadRows(tt.n); got != tt.want {
			t.Errorf("PadRows(%d) = %d, want %d", tt.n, got, tt.want)
		}
	}
	if got, want := stepdesc.PadWidths(20), []int{1, 2, 4, 8, 16, 24}; !slices.Equal(got, want) {
		t.Errorf("PadWidths(20) = %v, want %v", got, want)
	}
}

func TestGeometryKey(t *testing.T) {
	tests := []stepdesc.Geometry{
		{},
		{Rows: 1, Outputs: 1, Singles: 1},
		{Rows: 64, Outputs: 2, Singles: 1, Tiles: true},
		{Rows: 64, Outputs: 2, Singles: 1, Tiles: true, SMs: 14},
		{Rows: stepdesc.MaxRows, Outputs: stepdesc.MaxOutputs, Singles: stepdesc.MaxRows, Tiles: true, SMs: 1<<15 - 1},
	}
	keys := make(map[uint64]stepdesc.Geometry)
	for _, g := range tests {
		k := g.Key()
		if got := stepdesc.GeometryOf(k); got != g {
			t.Errorf("GeometryOf(%+v.Key()) = %+v", g, got)
		}
		if prev, ok := keys[k]; ok {
			t.Errorf("%+v and %+v share key %#x", prev, g, k)
		}
		keys[k] = g
	}
	// Whole-device keys are the packing executors already check against.
	if got, want := (stepdesc.Geometry{Rows: 64, Outputs: 2, Singles: 1, Tiles: true}).Key(), uint64(64|2<<16|1<<32|1<<48); got != want {
		t.Errorf("Key = %#x, want %#x", got, want)
	}
}

func TestLayout(t *testing.T) {
	decode := func(n int) []stepdesc.Row {
		rows := make([]stepdesc.Row, n)
		for i := range rows {
			rows[i] = stepdesc.Row{Slot: int32(i), Pos: 100}
		}
		return rows
	}
	chunk := func(rows []stepdesc.Row, slot int32, n int) []stepdesc.Row {
		for i := range n {
			rows = append(rows, stepdesc.Row{Slot: slot, Pos: int32(i)})
		}
		return rows
	}
	tests := []struct {
		name    string
		rows    []stepdesc.Row
		outputs int
		tile    int
		want    stepdesc.Geometry
	}{
		{"empty", nil, 0, 16, stepdesc.Geometry{Rows: 1}},
		{"decode", decode(3), 3, 16, stepdesc.Geometry{Rows: 4, Outputs: 4, Singles: 4}},
		{"mixed", chunk(decode(3), 3, 9), 4, 16, stepdesc.Geometry{Rows: 16, Outputs: 4, Singles: 4, Tiles: true}},
		{"untiled", chunk(decode(3), 3, 9), 4, 0, stepdesc.Geometry{Rows: 16, Outputs: 4, Singles: 16}},
		{"tail single", chunk(nil, 0, 17), 1, 16, stepdesc.Geometry{Rows: 24, Outputs: 1, Singles: 1, Tiles: true}},
		{"short tile", chunk(nil, 0, 9), 1, 8, stepdesc.Geometry{Rows: 16, Outputs: 1, Singles: 1, Tiles: true}},
		{"no outputs", chunk(nil, 0, 4), 0, 16, stepdesc.Geometry{Rows: 4, Tiles: true}},
	}
	for _, tt := range tests {
		if got := stepdesc.Layout(tt.rows, tt.outputs, tt.tile); got != tt.want {
			t.Errorf("%s: Layout = %+v, want %+v", tt.name, got, tt.want)
		}
	}
}

func ExampleLayout() {
	// Two decode rows and a three-row prompt chunk in slot 2.
	rows := []stepdesc.Row{
		{Slot: 0, Pos: 40}, {Slot: 1, Pos: 7},
		{Slot: 2, Pos: 0}, {Slot: 2, Pos: 1}, {Slot: 2, Pos: 2},
	}
	g := stepdesc.Layout(rows, 3, 16)
	fmt.Printf("%+v %#x\n", g, g.Key())
	// Output:
	// {Rows:8 Outputs:4 Singles:2 Tiles:true SMs:0} 0x1000200040008
}
