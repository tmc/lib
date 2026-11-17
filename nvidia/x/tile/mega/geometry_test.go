package mega_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestPadRows(t *testing.T) {
	tests := []struct{ n, want int }{
		{0, 1}, {1, 1}, {2, 2}, {3, 4}, {9, 16}, {17, 24}, {25, 32}, {33, 48},
		{49, 64}, {65, 68}, {69, 72}, {73, 80}, {81, 96}, {96, 96}, {97, 128},
	}
	for _, tt := range tests {
		if got := mega.PadRows(tt.n); got != tt.want {
			t.Errorf("PadRows(%d) = %d, want %d", tt.n, got, tt.want)
		}
	}
	if got, want := mega.PadWidths(20), []int{1, 2, 4, 8, 16, 24}; !slices.Equal(got, want) {
		t.Errorf("PadWidths(20) = %v, want %v", got, want)
	}
}

func TestGeometryKey(t *testing.T) {
	tests := []mega.Geometry{
		{},
		{Rows: 1, Outputs: 1, Singles: 1},
		{Rows: 64, Outputs: 2, Singles: 1, Tiles: true},
		{Rows: 64, Outputs: 2, Singles: 1, Tiles: true, SMs: 14},
		{Rows: mega.MaxRows, Outputs: mega.MaxOutputs, Singles: mega.MaxRows, Tiles: true, SMs: 1<<15 - 1},
	}
	keys := make(map[uint64]mega.Geometry)
	for _, g := range tests {
		k := g.Key()
		if got := mega.GeometryOf(k); got != g {
			t.Errorf("GeometryOf(%+v.Key()) = %+v", g, got)
		}
		if prev, ok := keys[k]; ok {
			t.Errorf("%+v and %+v share key %#x", prev, g, k)
		}
		keys[k] = g
	}
	// Whole-device keys are the packing executors already check against.
	if got, want := (mega.Geometry{Rows: 64, Outputs: 2, Singles: 1, Tiles: true}).Key(), uint64(64|2<<16|1<<32|1<<48); got != want {
		t.Errorf("Key = %#x, want %#x", got, want)
	}
}

func TestLayout(t *testing.T) {
	decode := func(n int) []mega.Row {
		rows := make([]mega.Row, n)
		for i := range rows {
			rows[i] = mega.Row{Slot: int32(i), Pos: 100}
		}
		return rows
	}
	chunk := func(rows []mega.Row, slot int32, n int) []mega.Row {
		for i := range n {
			rows = append(rows, mega.Row{Slot: slot, Pos: int32(i)})
		}
		return rows
	}
	tests := []struct {
		name    string
		rows    []mega.Row
		outputs int
		tile    int
		want    mega.Geometry
	}{
		{"empty", nil, 0, 16, mega.Geometry{Rows: 1}},
		{"decode", decode(3), 3, 16, mega.Geometry{Rows: 4, Outputs: 4, Singles: 4}},
		{"mixed", chunk(decode(3), 3, 9), 4, 16, mega.Geometry{Rows: 16, Outputs: 4, Singles: 4, Tiles: true}},
		{"untiled", chunk(decode(3), 3, 9), 4, 0, mega.Geometry{Rows: 16, Outputs: 4, Singles: 16}},
		{"tail single", chunk(nil, 0, 17), 1, 16, mega.Geometry{Rows: 24, Outputs: 1, Singles: 1, Tiles: true}},
		{"short tile", chunk(nil, 0, 9), 1, 8, mega.Geometry{Rows: 16, Outputs: 1, Singles: 1, Tiles: true}},
		{"no outputs", chunk(nil, 0, 4), 0, 16, mega.Geometry{Rows: 4, Tiles: true}},
	}
	for _, tt := range tests {
		if got := mega.Layout(tt.rows, tt.outputs, tt.tile); got != tt.want {
			t.Errorf("%s: Layout = %+v, want %+v", tt.name, got, tt.want)
		}
	}
}

func ExampleLayout() {
	// Two decode rows and a three-row prompt chunk in slot 2.
	rows := []mega.Row{
		{Slot: 0, Pos: 40}, {Slot: 1, Pos: 7},
		{Slot: 2, Pos: 0}, {Slot: 2, Pos: 1}, {Slot: 2, Pos: 2},
	}
	g := mega.Layout(rows, 3, 16)
	fmt.Printf("%+v %#x\n", g, g.Key())
	// Output:
	// {Rows:8 Outputs:4 Singles:2 Tiles:true SMs:0} 0x1000200040008
}

func TestRuns(t *testing.T) {
	// Rows of slot s at positions p, written s:p.
	rows := []mega.Row{
		{Slot: 0, Pos: 40},                                      // decode
		{Slot: 1, Pos: 0}, {Slot: 1, Pos: 1}, {Slot: 1, Pos: 2}, // chunk
		{Slot: 1, Pos: 4},                    // gap: not the next position
		{Slot: 2, Pos: 5}, {Slot: 2, Pos: 6}, // chunk
		{Slot: 3, Pos: 7}, // next position, other slot
	}
	follows := func(i int) bool {
		return rows[i].Slot == rows[i-1].Slot && rows[i].Pos == rows[i-1].Pos+1
	}
	tests := []struct {
		tile int
		want [][2]int // start, n
	}{
		{16, [][2]int{{0, 1}, {1, 3}, {4, 1}, {5, 2}, {7, 1}}},
		{2, [][2]int{{0, 1}, {1, 2}, {3, 1}, {4, 1}, {5, 2}, {7, 1}}},
		{1, [][2]int{{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {6, 1}, {7, 1}}},
		{0, [][2]int{{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {6, 1}, {7, 1}}},
	}
	for _, tt := range tests {
		var got [][2]int
		mega.Runs(len(rows), tt.tile, follows, func(start, n int) { got = append(got, [2]int{start, n}) })
		if !slices.Equal(got, tt.want) {
			t.Errorf("Runs(tile %d) = %v, want %v", tt.tile, got, tt.want)
		}
	}
}

func TestPad(t *testing.T) {
	tests := []struct {
		rows, outputs, singles int
		tiles                  bool
		want                   mega.Geometry
	}{
		{0, 0, 0, false, mega.Geometry{Rows: 1}},
		{3, 3, 3, false, mega.Geometry{Rows: 4, Outputs: 4, Singles: 4}},
		{12, 4, 3, true, mega.Geometry{Rows: 16, Outputs: 4, Singles: 4, Tiles: true}},
		{17, 0, 0, true, mega.Geometry{Rows: 24, Tiles: true}},
	}
	for _, tt := range tests {
		if got := mega.Pad(tt.rows, tt.outputs, tt.singles, tt.tiles); got != tt.want {
			t.Errorf("Pad(%d, %d, %d, %v) = %+v, want %+v", tt.rows, tt.outputs, tt.singles, tt.tiles, got, tt.want)
		}
	}
}

func ExampleRuns() {
	// Two decode rows, then a three-row chunk of slot 2.
	rows := []mega.Row{
		{Slot: 0, Pos: 40}, {Slot: 1, Pos: 7},
		{Slot: 2, Pos: 0}, {Slot: 2, Pos: 1}, {Slot: 2, Pos: 2},
	}
	mega.Runs(len(rows), 16, func(i int) bool {
		return rows[i].Slot == rows[i-1].Slot && rows[i].Pos == rows[i-1].Pos+1
	}, func(start, n int) {
		fmt.Println(start, n)
	})
	// Output:
	// 0 1
	// 1 1
	// 2 3
}
