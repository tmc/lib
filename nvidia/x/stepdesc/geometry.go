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
// returns the next token of outputs of them. Rows are grouped as [Runs]
// groups them, with tiles of up to tile rows, and the counts are padded
// as [Pad] pads them. It is the one rule mapping a step's rows to its
// graph; executors lay out their steps with Runs and Pad to match it.
func Layout(rows []Row, outputs, tile int) Geometry {
	nt, ns := 0, 0
	Runs(len(rows), tile, func(i int) bool {
		return rows[i].Slot == rows[i-1].Slot && rows[i].Pos == rows[i-1].Pos+1
	}, func(_, n int) {
		if n > 1 {
			nt++
		} else {
			ns++
		}
	})
	return Pad(len(rows), outputs, ns, nt > 0)
}

// Runs calls f(start, n) for each group of a step's n rows that is
// attended as one unit, in order. A group is a tile of n > 1 rows, each
// at the position after the one before in the same sequence, up to tile
// rows long, or one row attended on its own (n == 1). follows(i) reports
// whether row i is at the position after row i-1, in the same sequence.
// A tile below 2 attends every row on its own.
func Runs(n, tile int, follows func(i int) bool, f func(start, n int)) {
	for i := 0; i < n; {
		j := i + 1
		for j < n && j-i < tile && follows(j) {
			j++
		}
		f(i, j-i)
		i = j
	}
}

// Pad returns the whole-device geometry of a step of rows rows, outputs
// of them returning a token, and singles of them attended on their own,
// which attends some rows a tile at a time if tiles is set. Each nonzero
// count is padded with [PadRows]; rows is always padded.
func Pad(rows, outputs, singles int, tiles bool) Geometry {
	g := Geometry{Rows: PadRows(rows), Tiles: tiles}
	if singles > 0 {
		g.Singles = PadRows(singles)
	}
	if outputs > 0 {
		g.Outputs = PadRows(outputs)
	}
	return g
}
