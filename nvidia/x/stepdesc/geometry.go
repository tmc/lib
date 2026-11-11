package stepdesc

// PadRows returns the row count a step of n rows is padded to. Steps are
// padded to a fixed set of widths so that a small set of captured graphs
// covers them; padding rows store and attend nothing.
func PadRows(n int) int {
	for _, w := range [...]int{1, 2, 4, 8, 16, 24, 32, 48, 64, 68, 72, 80} {
		if n <= w {
			return w
		}
	}
	return (n + 31) / 32 * 32
}

// PadWidths returns, in increasing order, every width [PadRows] returns
// for 1 to max rows.
func PadWidths(max int) []int {
	var ws []int
	for n := 1; n <= max; n++ {
		if w := PadRows(n); len(ws) == 0 || ws[len(ws)-1] != w {
			ws = append(ws, w)
		}
	}
	return ws
}

// A Geometry is the launch geometry of a step's captured graph: its padded
// rows, its padded output rows, its padded count of rows attended one at
// a time, whether it attends any rows a tile at a time, and the SMs of the
// partition it runs on. [Header.GraphKey] holds a Geometry's [Geometry.Key].
type Geometry struct {
	Rows    int
	Outputs int
	Singles int
	Tiles   bool
	// SMs is the SM count of the spatial partition the graph is captured
	// on, or 0 for the whole device.
	SMs int
}

// Key returns g packed into a graph key: Rows, Outputs and Singles in
// bits 0-15, 16-31 and 32-47, Tiles in bit 48 and SMs in bits 49-63.
// A Geometry whose counts are within [MaxRows] and whose SMs is below
// 1<<15 packs without loss; [GeometryOf] inverts it.
func (g Geometry) Key() uint64 {
	k := uint64(uint16(g.Rows)) | uint64(uint16(g.Outputs))<<16 | uint64(uint16(g.Singles))<<32
	if g.Tiles {
		k |= 1 << 48
	}
	return k | uint64(g.SMs&(1<<15-1))<<49
}

// GeometryOf returns the geometry packed into the graph key k.
func GeometryOf(k uint64) Geometry {
	return Geometry{
		Rows:    int(uint16(k)),
		Outputs: int(uint16(k >> 16)),
		Singles: int(uint16(k >> 32)),
		Tiles:   k&(1<<48) != 0,
		SMs:     int(k >> 49),
	}
}

// Layout returns the whole-device geometry of a step over rows that
// returns the next token of outputs of them. Runs of rows of one slot at
// consecutive positions, up to tile rows long, are attended a tile at a
// time and the other rows one at a time; a tile below 2 attends every row
// on its own. Each nonzero count is padded with [PadRows].
func Layout(rows []Row, outputs, tile int) Geometry {
	n, nt, ns := len(rows), 0, 0
	for i := 0; i < n; {
		j := i + 1
		for j < n && j-i < tile && rows[j].Slot == rows[i].Slot && rows[j].Pos == rows[j-1].Pos+1 {
			j++
		}
		if j-i > 1 {
			nt++
		} else {
			ns++
		}
		i = j
	}
	g := Geometry{Rows: PadRows(n), Tiles: nt > 0}
	if ns > 0 {
		g.Singles = PadRows(ns)
	}
	if outputs > 0 {
		g.Outputs = PadRows(outputs)
	}
	return g
}
