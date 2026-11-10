//go:build !tpu

package main

// A weightSpan is where one tensor's half-precision weights sit on the
// device: ptr is its address, elems its weights, and cap the weights from
// ptr to the end of the allocation it is a view of.
type weightSpan struct {
	ptr   uint64
	elems int
	cap   int
}

// adjacentSpans reports whether spans lie in order and without gaps in one
// allocation, and returns their total weights if so. The first span's cap
// must cover them all: two live allocations cannot overlap, so the others
// are then views of the same one, not separate allocations that merely sit
// next to it.
func adjacentSpans(spans []weightSpan) (int, bool) {
	if len(spans) == 0 {
		return 0, false
	}
	n := 0
	for _, s := range spans {
		if s.elems <= 0 || s.ptr != spans[0].ptr+2*uint64(n) {
			return 0, false
		}
		n += s.elems
	}
	if spans[0].cap < n {
		return 0, false
	}
	return n, true
}
