package layout

import "math/bits"

// SameReductionTree reports whether a and b give the same grouping of
// operands in a binary reduction. Both must be F2-linear bijections from
// hardware indices to logical indices in [0, Size()), with equal sizes.
// Hardware bits are ordered from the earliest reduction level to the latest,
// starting with the least significant bit of the flattened index.
//
// Each entry in levels gives the number of bits in one level. A level with
// more than one bit must allow arbitrary permutations within that level,
// as in an unscaled MMA atom. With no levels, each bit is its own level.
// The comparison requires A⁻¹B to be block upper triangular with invertible
// diagonal blocks. It does not compare the arithmetic used at each level
// or the order of a sequential accumulation.
func SameReductionTree(a, b Layout, levels ...int) bool {
	size := a.size
	if size == 0 || b.size != size || size&(size-1) != 0 {
		return false
	}
	for _, l := range []Layout{a, b} {
		if l.kind != strideF2 && (l.kind != strideInt || checkF2Exact(l.leaves) != nil) {
			return false
		}
		for _, f := range l.leaves {
			if f.n&(f.n-1) != 0 {
				return false
			}
		}
	}

	n := bits.Len(uint(size)) - 1
	if len(levels) == 0 {
		levels = make([]int, n)
		for i := range levels {
			levels[i] = 1
		}
	}
	end := 0
	for _, width := range levels {
		if width <= 0 || width > n-end {
			return false
		}
		end += width
	}
	if end != n {
		return false
	}

	// Eliminate A's columns, keeping each pivot's coordinates in A's basis.
	pivots, coords := make([]int, n), make([]int, n)
	for i := range n {
		v := evalIndex(a.leaves, 1<<i)
		if v < 0 || v >= size {
			return false
		}
		c := 1 << i
		for v != 0 {
			j := bits.Len(uint(v)) - 1
			if pivots[j] == 0 {
				pivots[j], coords[j] = v, c
				break
			}
			v ^= pivots[j]
			c ^= coords[j]
		}
		if v == 0 {
			return false
		}
	}

	diagonal := make([]int, n)
	start := 0
	for _, width := range levels {
		end := start + width
		for i := start; i < end; i++ {
			v := evalIndex(b.leaves, 1<<i)
			if v < 0 || v >= size {
				return false
			}
			c := 0
			for v != 0 {
				j := bits.Len(uint(v)) - 1
				v ^= pivots[j]
				c ^= coords[j]
			}
			if c>>end != 0 {
				return false
			}
			// Drop contributions to earlier levels and check this block's rank.
			c &^= 1<<start - 1
			for c != 0 {
				j := bits.Len(uint(c)) - 1
				if diagonal[j] == 0 {
					diagonal[j] = c
					break
				}
				c ^= diagonal[j]
			}
			if c == 0 {
				return false
			}
		}
		start = end
	}
	return true
}
