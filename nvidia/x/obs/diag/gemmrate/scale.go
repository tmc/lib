package gemmrate

import "fmt"

// A tileOrder is the order of the 512-byte tiles of a VEC16 scale buffer.
type tileOrder int

const (
	// kTilesFastest places the tiles of one 128-row block next to each
	// other, by k-block group: the order cuBLASLt documents.
	kTilesFastest tileOrder = iota
	// rowTilesFastest places the tiles of one group of 4 k-blocks next to
	// each other, by 128-row block. The gate tries it only to say which
	// order a failing device matched.
	rowTilesFastest
)

func (o tileOrder) String() string {
	switch o {
	case kTilesFastest:
		return "k-tiles-fastest"
	case rowTilesFastest:
		return "row-tiles-fastest"
	}
	return fmt.Sprintf("tileOrder(%d)", int(o))
}

// scaleOffset returns the byte offset of the scale of row r's k-block c
// in a VEC16 scale buffer of rows rows and cols k-blocks (16 elements of
// K each). The buffer is tiles of 128 rows by 4 k-blocks, 512 bytes each;
// within a tile the offset is (r%32)*16 + (r%128/32)*4 + c%4, as the
// cuBLASLt documentation gives for 1D block scaling factors.
func scaleOffset(r, c, rows, cols int, order tileOrder) int {
	inner := r%32*16 + r%128/32*4 + c%4
	rowTiles, colTiles := (rows+127)/128, (cols+3)/4
	tile := r/128*colTiles + c/4
	if order == rowTilesFastest {
		tile = c/4*rowTiles + r/128
	}
	return tile*512 + inner
}

// A scaleFunc returns the scale of row r's k-block c.
type scaleFunc func(r, c int) float32

func unitScale(r, c int) float32 { return 1 }

// encodeScales returns the VEC16 UE4M3 scale buffer of a rows by k
// operand whose scales s gives, laid out in order. Padding holds 1.0.
func encodeScales(rows, k int, s scaleFunc, order tileOrder) ([]byte, error) {
	buf := make([]byte, scaleBytes(rows, k))
	for i := range buf {
		buf[i] = ue4m3One
	}
	cols := (k + 15) / 16
	for r := range rows {
		for c := range cols {
			x := s(r, c)
			b, ok := e4m3[x]
			if !ok || x <= 0 {
				return nil, fmt.Errorf("scale %v of row %d block %d not a positive ue4m3 value", x, r, c)
			}
			buf[scaleOffset(r, c, rows, cols, order)] = b
		}
	}
	return buf, nil
}

// decodeScales returns the scales buf holds if read in order.
func decodeScales(buf []byte, rows, k int, order tileOrder) scaleFunc {
	cols := (k + 15) / 16
	return func(r, c int) float32 { return decodeE4M3(buf[scaleOffset(r, c, rows, cols, order)]) }
}

// gateInputs returns the A (k by m) and B (k by n) of the exact gate. Each
// row of op(A) holds all 16 E2M1 codes in elements 0-15, each column of B
// holds them in elements 16-31, and every other element is -1, 0 or 1.
// The values are exact in BF16, FP8 E4M3 and FP4 E2M1.
//
// Every product is a multiple of 0.5 (an E2M1 value times -1, 0 or 1). The
// magnitudes of the 16 codes sum to 36, so a dot product is at most
// 36 + 36 + (k-32) in magnitude: 104 for k = 64. A multiple of 0.5 below
// 128 needs at most 8 significant bits, so it is exact in BF16 output, and
// every partial sum is exact in FP32.
func gateInputs(m, n, k int) (a, b []float32) {
	a, b = pattern(k*m, 1, 1), pattern(k*n, 2, 1)
	for i := range m {
		for p := range 16 {
			a[p+i*k] = decodeE2M1(uint8((p + 3*i) % 16))
		}
	}
	for j := range n {
		for p := range 16 {
			b[16+p+j*k] = decodeE2M1(uint8((p + 5*j) % 16))
		}
	}
	return a, b
}

// scaleGateM, scaleGateN and scaleGateK are the shape of the NVFP4 scale
// layout gate: two 128-row tiles by two 4-block tiles of scales per
// operand, so that the order of the tiles matters.
const scaleGateM, scaleGateN, scaleGateK = 256, 256, 128

// scaleGateInputs returns the A (k by m) and B (k by n) of the scale gate.
// Row i of op(A) has one element ±1 in each k-block c, at offset
// (i+c)%16; column j of B has one at offset (j+2c)%16. The two meet in
// block c only if c ≡ i-j (mod 16), so with at most 16 blocks each element
// of D is 0 or one product ±sa*sb of two powers of two in [0.5, 4]:
// exact in FP32 and BF16, and naming exactly which two scales it read.
func scaleGateInputs(m, n, k int) (a, b []float32) {
	a, b = make([]float32, k*m), make([]float32, k*n)
	signs := pattern(k/16*(m+n), 3, 1)
	sign := func(i int) float32 {
		if signs[i] < 0 {
			return -1
		}
		return 1
	}
	for i := range m {
		for c := range k / 16 {
			a[c*16+(i+c)%16+i*k] = sign(i*(k/16) + c)
		}
	}
	for j := range n {
		for c := range k / 16 {
			b[c*16+(j+2*c)%16+j*k] = sign((m+j)*(k/16) + c)
		}
	}
	return a, b
}

// gateScale returns scales from {0.5, 1, 2, 4} that vary with row and
// k-block in a pattern fixed by seed and unrelated to the tile layout.
func gateScale(seed uint32) scaleFunc {
	vals := [4]float32{0.5, 1, 2, 4}
	return func(r, c int) float32 {
		h := (uint32(r)*2654435761 ^ uint32(c)*40503 ^ seed*2246822519) * 2246822519
		return vals[h>>30]
	}
}

// refGEMMScaled returns D = op(A)*B, M by N column-major, with A, B and
// the float64 accumulation of refRow, and with each element of
// row i of op(A) in k-block c multiplied by sa(i, c) and each element of
// column j of B in k-block c by sb(j, c).
func refGEMMScaled(a, b []float32, m, n, k int, sa, sb scaleFunc) []float32 {
	table := func(rows int, s scaleFunc) []float64 {
		t := make([]float64, rows*k)
		for r := range rows {
			for p := range k {
				t[p+r*k] = float64(s(r, p/16))
			}
		}
		return t
	}
	ta, tb := table(m, sa), table(n, sb)
	d := make([]float32, m*n)
	for i := range m {
		for j := range n {
			var sum float64
			for p := range k {
				sum += float64(a[p+i*k]) * ta[p+i*k] * float64(b[p+j*k]) * tb[p+j*k]
			}
			d[i+j*m] = float32(sum)
		}
	}
	return d
}
