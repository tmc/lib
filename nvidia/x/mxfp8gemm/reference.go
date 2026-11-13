package mxfp8gemm

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"runtime"
	"sync"
)

// Block is the number of E4M3 elements that share one E8M0 scale.
const Block = 32

// A Matrix is an MXFP8 matrix: Rows rows of Cols E4M3 elements, row-major,
// and one E8M0 scale for each Block consecutive elements of a row.
// Element b of a block with scale byte s has the value E4M3(b) × 2^(s−127).
type Matrix struct {
	Rows, Cols int
	Data       []byte // Rows×Cols E4M3 bytes
	Scales     []byte // Rows×Cols/Block E8M0 bytes
}

func (m Matrix) check(name string) error {
	if m.Rows < 0 || m.Cols <= 0 || m.Cols%Block != 0 {
		return fmt.Errorf("%s: %d×%d: columns must be a positive multiple of %d", name, m.Rows, m.Cols, Block)
	}
	if len(m.Data) != m.Rows*m.Cols || len(m.Scales) != m.Rows*m.Cols/Block {
		return fmt.Errorf("%s: %d×%d: have %d elements and %d scales, want %d and %d",
			name, m.Rows, m.Cols, len(m.Data), len(m.Scales), m.Rows*m.Cols, m.Rows*m.Cols/Block)
	}
	return nil
}

// checkGroups checks a grouped problem and returns its group count and
// the weight rows per group.
func checkGroups(x, w Matrix, offsets []int32) (groups, n int, err error) {
	if err := x.check("x"); err != nil {
		return 0, 0, err
	}
	if err := w.check("w"); err != nil {
		return 0, 0, err
	}
	if x.Cols != w.Cols {
		return 0, 0, fmt.Errorf("x has %d columns, w %d", x.Cols, w.Cols)
	}
	groups = len(offsets) - 1
	if groups < 1 || offsets[0] != 0 {
		return 0, 0, errors.New("offsets must start at 0 and name at least one group")
	}
	for g := range groups {
		if offsets[g+1] < offsets[g] {
			return 0, 0, fmt.Errorf("offsets[%d] = %d is less than offsets[%d] = %d", g+1, offsets[g+1], g, offsets[g])
		}
	}
	if int(offsets[groups]) > x.Rows {
		return 0, 0, fmt.Errorf("groups cover %d rows, x has %d", offsets[groups], x.Rows)
	}
	if w.Rows == 0 || w.Rows%groups != 0 {
		return 0, 0, fmt.Errorf("w has %d rows, not a positive multiple of %d groups", w.Rows, groups)
	}
	return groups, w.Rows / groups, nil
}

// products[a<<8|b] is the product of E4M3 bytes a and b in units of
// 2^-18, and nanProduct where either is NaN. Every E4M3 value is an
// integer below 16 times 2^e with -9 ≤ e ≤ 5, so a product is an integer
// below 2^36 in that unit.
var products = sync.OnceValue(func() *[1 << 16]int64 {
	var t [1 << 16]int64
	for a := range 256 {
		for b := range 256 {
			ma, ea, nanA := e4m3Parts(byte(a))
			mb, eb, nanB := e4m3Parts(byte(b))
			if nanA || nanB {
				t[a<<8|b] = nanProduct
				continue
			}
			t[a<<8|b] = ma * mb << (ea + eb + 18)
		}
	}
	return &t
})

// nanProduct marks a NaN product; real products are below 2^36.
const nanProduct = math.MinInt64

// e4m3Parts returns b's value as m × 2^e, and whether b is NaN.
func e4m3Parts(b byte) (m int64, e int, nan bool) {
	exp, man := int(b>>3&15), int64(b&7)
	if exp == 15 && man == 7 {
		return 0, 0, true
	}
	if exp == 0 {
		m, e = man, -9
	} else {
		m, e = 8+man, exp-10
	}
	if b&0x80 != 0 {
		m = -m
	}
	return m, e, false
}

// Dot returns the product of row r of x and row n of w as [Reference]
// defines it, value rounded once to float32, and the sum of the products'
// magnitudes, mag, which [Tolerance] takes.
func Dot(x, w Matrix, r, n int) (value float32, mag float64) {
	k := x.Cols
	xd, xs := x.Data[r*k:(r+1)*k], x.Scales[r*k/Block:(r+1)*k/Block]
	wd, ws := w.Data[n*k:(n+1)*k], w.Scales[n*k/Block:(n+1)*k/Block]
	p := products()

	// Each block's sum is exact in an int64: 32 products below 2^36.
	type block struct {
		sum int64
		exp int // the two scales' exponents plus 254
	}
	blocks := make([]block, 0, k/Block)
	minExp, maxExp := math.MaxInt, math.MinInt
	for b := range k / Block {
		var s, m int64
		for j := b * Block; j < (b+1)*Block; j++ {
			q := p[int(xd[j])<<8|int(wd[j])]
			if q == nanProduct {
				return float32(math.NaN()), math.NaN()
			}
			s += q
			m += max(q, -q)
		}
		if xs[b] == 0xff || ws[b] == 0xff {
			return float32(math.NaN()), math.NaN()
		}
		e := int(xs[b]) + int(ws[b])
		mag += math.Ldexp(float64(m), e-254-18)
		if s != 0 {
			blocks = append(blocks, block{s, e})
			minExp, maxExp = min(minExp, e), max(maxExp, e)
		}
	}
	if len(blocks) == 0 {
		return 0, mag
	}
	// The exact sum is Σ sum·2^(exp−272); add it in units of 2^(minExp−272).
	unit := minExp - 254 - 18
	if 41+maxExp-minExp+bits.Len(uint(len(blocks))) <= 62 {
		var acc int64
		for _, b := range blocks {
			acc += b.sum << (b.exp - minExp)
		}
		return round32(big.NewInt(acc), unit), mag
	}
	acc, t := new(big.Int), new(big.Int)
	for _, b := range blocks {
		acc.Add(acc, t.Lsh(t.SetInt64(b.sum), uint(b.exp-minExp)))
	}
	return round32(acc, unit), mag
}

// round32 returns m × 2^e rounded to the nearest float32, ties to even,
// with subnormals, and ±Inf beyond the largest finite value.
func round32(m *big.Int, e int) float32 {
	if m.IsInt64() {
		// Exact in a float64 well inside float32's range, which a
		// conversion rounds to nearest even, subnormals included.
		if v := m.Int64(); -1<<53 < v && v < 1<<53 && m.BitLen()+e < 127 {
			return float32(math.Ldexp(float64(v), e))
		}
	}
	f := new(big.Float).SetInt(m)
	v, _ := f.SetMantExp(f, e).Float32()
	return v
}

// A Result is the exact output of a grouped product: [Dot] for every row
// a group covers.
type Result struct {
	Rows, N, K int
	Value      []float32 // [Rows, N], the exact sum rounded once to float32
	Mag        []float64 // [Rows, N], the sum of the products' magnitudes
}

// Reference computes the grouped product of x and w exactly. With G =
// len(offsets)−1 groups and N = w.Rows/G, group g multiplies rows
// [offsets[g], offsets[g+1]) of x by rows [g·N, (g+1)·N) of w:
//
//	out[r, n] = Σ_k x[r, k] · w[g·N + n, k]
//
// The sum is exact and rounded once to float32, to nearest even, with
// subnormals and with ±Inf beyond float32's range. A NaN element (E4M3
// 0x7f or 0xff) or scale (E8M0 0xff) in a product makes its output NaN.
// Rows of x past offsets[G] are not computed.
func Reference(x, w Matrix, offsets []int32) (*Result, error) {
	groups, n, err := checkGroups(x, w, offsets)
	if err != nil {
		return nil, fmt.Errorf("mxfp8gemm reference: %w", err)
	}
	rows := int(offsets[groups])
	res := &Result{Rows: rows, N: n, K: x.Cols, Value: make([]float32, rows*n), Mag: make([]float64, rows*n)}
	var wg sync.WaitGroup
	next := make(chan int)
	for range runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			for g := range next {
				for r := int(offsets[g]); r < int(offsets[g+1]); r++ {
					for j := range n {
						res.Value[r*n+j], res.Mag[r*n+j] = Dot(x, w, r, g*n+j)
					}
				}
			}
		})
	}
	for g := range groups {
		next <- g
	}
	close(next)
	wg.Wait()
	return res, nil
}

// Tolerance returns the error an implementation's float32 output may have:
// k·2^-23·mag, for an output of k products whose magnitudes sum to mag.
// That is twice the worst case of forming each product exactly and adding
// them in float32 in any order; a tensor core that keeps more precision
// within a block is well inside it.
func Tolerance(k int, mag float64) float64 { return float64(k) * 0x1p-23 * mag }

// Compare returns the greatest error of got against r, as a fraction of
// its bound, and the index where it occurs; a result within every bound
// has worst ≤ 1. The bound of output i is tol = Tolerance(r.K, r.Mag[i]);
// if bf16 is set, got holds BF16 values rounded from a float32 within tol,
// and the bound adds that rounding, 2^-8·(max(|got|, |want|) + tol). A NaN
// in one of got and r.Value but not the other is an infinite error; NaN in
// both is none.
func (r *Result) Compare(got []float32, bf16 bool) (worst float64, at int) {
	if len(got) != len(r.Value) {
		return math.Inf(1), -1
	}
	for i, g := range got {
		want := r.Value[i]
		var e float64
		switch gn, wn := g != g, want != want; {
		case gn && wn:
			continue
		case gn || wn:
			e = math.Inf(1)
		default:
			tol := Tolerance(r.K, r.Mag[i])
			if bf16 {
				tol += 0x1p-8*(max(math.Abs(float64(g)), math.Abs(float64(want)))+tol) + 0x1p-134
			}
			d := math.Abs(float64(g) - float64(want))
			if math.IsInf(float64(g), 0) || math.IsInf(float64(want), 0) {
				if g == want {
					continue
				}
				d = math.Inf(1)
			}
			switch {
			case d == 0:
				continue
			case tol == 0:
				e = math.Inf(1)
			default:
				e = d / tol
			}
		}
		if e > worst {
			worst, at = e, i
		}
	}
	return worst, at
}
