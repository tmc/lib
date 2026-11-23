// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import "math"

// Shape checks on device entry points must not overflow: they compare
// caller-supplied counts with allocation lengths before any slicing or
// launch, so they bound sums and products instead of computing them
// unchecked.

// maxGridY is the largest y extent of a launch grid.
const maxGridY = 65535

// product returns the product of xs and whether every x is non-negative
// and the product fits in an int.
func product(xs ...int) (int, bool) {
	p := 1
	for _, x := range xs {
		if x < 0 || x != 0 && p > math.MaxInt/x {
			return 0, false
		}
		p *= x
	}
	return p, true
}

// sum returns the sum of xs and whether every x is non-negative and the
// sum fits in an int.
func sum(xs ...int) (int, bool) {
	s := 0
	for _, x := range xs {
		if x < 0 || s > math.MaxInt-x {
			return 0, false
		}
		s += x
	}
	return s, true
}

// is reports whether the product of xs is exactly n.
func is(n int, xs ...int) bool {
	p, ok := product(xs...)
	return ok && p == n
}

// within reports whether the product of xs is at most n.
func within(n int, xs ...int) bool {
	p, ok := product(xs...)
	return ok && p <= n
}

// u32 reports whether every x fits a kernel's uint32 operand.
func u32(xs ...int) bool {
	for _, x := range xs {
		if x < 0 || x > math.MaxUint32 {
			return false
		}
	}
	return true
}
