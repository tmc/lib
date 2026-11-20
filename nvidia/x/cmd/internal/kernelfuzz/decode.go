package kernelfuzz

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// Shape is a problem shape decoded from a fuzz tape, deliberately biased toward
// ragged sizes that are not multiples of Tile.
type Shape struct {
	Rows     int
	Cols     int
	Tile     int
	PerBlock int
}

// DecodeShape draws a Shape from t with Rows in [1, maxRows] and Cols in
// [1, maxCols]. A leading mode byte biases Cols toward ragged tile boundaries
// (1, tile-1, tile+1, 2*tile-3, tile) so off-by-one and tail-guard bugs are
// hit reliably.
func DecodeShape(t *fuzztape.Tape, maxRows, maxCols, tile int) Shape {
	if maxRows < 1 {
		maxRows = 1
	}
	if maxCols < 1 {
		maxCols = 1
	}
	if tile < 1 {
		tile = 16
	}
	rows := 1 + t.IntN(maxRows)
	var cols int
	switch t.Byte() % 8 {
	case 0:
		cols = min(tile, maxCols)
	case 1:
		cols = max(1, min(tile-1, maxCols))
	case 2:
		cols = min(tile+1, maxCols)
	case 3:
		cols = 1
	case 4:
		cols = max(1, min(2*tile-3, maxCols))
	case 5:
		cols = max(1, min(2*tile+1, maxCols))
	default:
		cols = 1 + t.IntN(maxCols)
	}
	perBlock := max(1, min(cols, tile))
	return Shape{
		Rows:     rows,
		Cols:     cols,
		Tile:     tile,
		PerBlock: perBlock,
	}
}

// ValueProfile selects which adversarial float32 injections DecodeFloat32s
// applies on top of nominal values.
type ValueProfile uint8

const (
	ValuesNominal ValueProfile = iota
	ValuesSpecial
	ValuesOutlierChannel
	ValuesMixed
)

// specialF32 holds canonical adversarial IEEE-754 single-precision values:
// quiet NaN, payload NaN, +Inf, -Inf, -0.0, +/- denormals, and SmallestNonzero.
var specialF32 = []float32{
	float32(math.NaN()),
	math.Float32frombits(0x7fc00042), // quiet NaN with payload
	float32(math.Inf(1)),
	float32(math.Inf(-1)),
	math.Float32frombits(0x80000000), // -0.0
	math.Float32frombits(0x00000001), // smallest positive subnormal
	math.Float32frombits(0x80000001), // smallest negative subnormal
	math.Float32frombits(0x00400000), // mid-range positive subnormal
	math.Float32frombits(0x80400000), // mid-range negative subnormal
}

// outlierScales are exact powers of two so outlier scaling is exact in fp32/bf16.
var outlierScales = []float32{16, 128, 1024}

// DecodeFloat32s decodes n float32 inputs organized into rows of width cols.
// Depending on a tape-selected ValueProfile, it injects special values (NaN,
// ±Inf, -0, denormals) and/or scales one channel/column across rows by
// {16, 128, 1024} * median(|x|).
func DecodeFloat32s(t *fuzztape.Tape, n, cols int, allowNonFinite bool) ([]float32, ValueProfile) {
	if n <= 0 {
		return nil, ValuesNominal
	}
	if cols <= 0 {
		cols = n
	}
	mode := ValueProfile(t.Byte() % 4)
	if !allowNonFinite && mode == ValuesSpecial {
		mode = ValuesOutlierChannel
	}
	out := make([]float32, n)
	// Draw compact nominal values in [-1.5, 1.5] with nonzero bias so reductions
	// have meaningful signal without consuming excessive tape bytes.
	baseSeed := t.Byte()
	for i := range n {
		// Mix one tape draw for the first 16 elements and deterministic stride
		// thereafter so the schedule sub-tape stays reachable in short inputs.
		var raw uint8
		if i < 16 {
			raw = t.Byte()
		} else {
			raw = uint8((int(baseSeed) + 37*i + 13) & 0xff)
		}
		// Map [0, 255] to [-1.5, 1.5] avoiding exact zero on byte 0 so an empty
		// tape produces a non-degenerate input vector.
		v := (float32(raw) - 127.0) / 85.0
		if v == 0 {
			v = 0.25
		}
		out[i] = v
	}

	if mode == ValuesOutlierChannel || mode == ValuesMixed {
		med := medianAbs(out)
		if med == 0 || math.IsNaN(float64(med)) || math.IsInf(float64(med), 0) {
			med = 1.0
		}
		ch := t.IntN(cols)
		scale := outlierScales[t.IntN(len(outlierScales))]
		sign := float32(1)
		if t.Bool() {
			sign = -1
		}
		val := sign * scale * med
		for idx := ch; idx < n; idx += cols {
			out[idx] = val
		}
	}

	if allowNonFinite && (mode == ValuesSpecial || mode == ValuesMixed) {
		count := 1 + t.IntN(min(4, n))
		for range count {
			pos := t.IntN(n)
			out[pos] = specialF32[t.IntN(len(specialF32))]
		}
	}
	return out, mode
}

func medianAbs(xs []float32) float32 {
	var vals []float32
	vals = make([]float32, 0, len(xs))
	for _, x := range xs {
		ax := float32(math.Abs(float64(x)))
		if !math.IsNaN(float64(ax)) && !math.IsInf(float64(ax), 0) && ax > 0 {
			vals = append(vals, ax)
		}
	}
	if len(vals) == 0 {
		return 0
	}
	slices.Sort(vals)
	return vals[len(vals)/2]
}

// LaunchConfig holds launch geometry and simulated device SM count decoded from
// the tape.
type LaunchConfig struct {
	Grid        hostemu.Dim3
	Block       hostemu.Dim3
	SMCount     int
	BlocksPerSM int
	SharedBytes int
}

// DefaultSMCounts pairs GB10 (48 SMs) with datacenter Blackwell/PRO (188 SMs).
var DefaultSMCounts = []int{48, 188}

// DecodeLaunch decodes Grid, Block, and SMCount from t.
func DecodeLaunch(t *fuzztape.Tape, gridOpts, blockOpts, smOpts []int) LaunchConfig {
	if len(gridOpts) == 0 {
		gridOpts = []int{4, 8}
	}
	if len(blockOpts) == 0 {
		blockOpts = []int{1, 2, 4}
	}
	if len(smOpts) == 0 {
		smOpts = DefaultSMCounts
	}
	gx := fuzztape.Pick(t, gridOpts)
	bx := fuzztape.Pick(t, blockOpts)
	sm := fuzztape.Pick(t, smOpts)
	return LaunchConfig{
		Grid:        hostemu.Dim3{X: gx, Y: 1, Z: 1},
		Block:       hostemu.Dim3{X: bx, Y: 1, Z: 1},
		SMCount:     sm,
		BlocksPerSM: 1,
	}
}

// Float32sToBytes encodes xs as little-endian IEEE-754 bytes.
func Float32sToBytes(xs []float32) []byte {
	b := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

// BytesToFloat32s decodes little-endian IEEE-754 float32 values from b.
func BytesToFloat32s(b []byte) []float32 {
	xs := make([]float32, len(b)/4)
	for i := range xs {
		xs[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return xs
}

// Uint32sToBytes encodes xs as little-endian uint32 bytes.
func Uint32sToBytes(xs []uint32) []byte {
	b := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(b[4*i:], x)
	}
	return b
}

// BytesToUint32s decodes little-endian uint32 values from b.
func BytesToUint32s(b []byte) []uint32 {
	xs := make([]uint32, len(b)/4)
	for i := range xs {
		xs[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return xs
}
