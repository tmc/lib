package cudalaunch

import (
	"cmp"
	"math"
	"slices"
	"sort"

	"github.com/tmc/lib/nvidia/driver"
)

// A Range is the device memory a kernel argument refers to: Bytes bytes
// from Ptr, in the allocation whose base address is Alloc. Bytes is 0 when
// the extent is unknown, which is taken to run to the end of the address
// space, and Alloc is 0 when the allocation is unknown.
type Range struct {
	Ptr   driver.DevicePtr
	Bytes uint64
	Alloc driver.DevicePtr
}

// end returns the address after r, or the end of the address space when
// r's extent is unknown.
func (r Range) end() uint64 {
	if r.Bytes == 0 || r.Bytes > math.MaxUint64-uint64(r.Ptr) {
		return math.MaxUint64
	}
	return uint64(r.Ptr) + r.Bytes
}

// Overlaps reports whether r and s may share a byte. Ranges in two
// different known allocations never do; otherwise the byte ranges decide.
func (r Range) Overlaps(s Range) bool {
	if r.Alloc != 0 && s.Alloc != 0 && r.Alloc != s.Alloc {
		return false
	}
	return uint64(r.Ptr) < s.end() && uint64(s.Ptr) < r.end()
}

// ArgRange returns the device memory that a kernel argument refers to, and
// whether it refers to any: arg must be a [driver.DevicePtr] or a
// [DevicePtrProvider], such as [github.com/tmc/lib/nvidia/x/cudamem.Slice].
// The extent comes from a SizeBytes() uintptr method and the allocation
// from an Allocation() (driver.DevicePtr, uint64) method, when arg has
// them. A null pointer and an empty [DeviceSlice], which Launch passes as
// null, refer to none.
func ArgRange(arg any) (Range, bool) {
	var r Range
	switch v := arg.(type) {
	case DevicePtrProvider:
		if s, ok := arg.(DeviceSlice); ok && s.Len() == 0 {
			return Range{}, false
		}
		r.Ptr = v.Ptr()
	case driver.DevicePtr:
		r.Ptr = v
	default:
		return Range{}, false
	}
	if r.Ptr == 0 {
		return Range{}, false
	}
	if s, ok := arg.(interface{ SizeBytes() uintptr }); ok {
		r.Bytes = uint64(s.SizeBytes())
	}
	if a, ok := arg.(interface {
		Allocation() (driver.DevicePtr, uint64)
	}); ok {
		r.Alloc, _ = a.Allocation()
	}
	return r, true
}

// Allocations records device allocations so that a raw [driver.DevicePtr]
// argument, which carries neither its allocation nor its extent, can be
// given both. The zero value records none.
type Allocations struct {
	spans []Range // sorted by Ptr, Alloc == Ptr
}

// Add records the allocation of bytes bytes at base. Adding an allocation
// that is already recorded does nothing.
func (a *Allocations) Add(base driver.DevicePtr, bytes uint64) {
	i, found := slices.BinarySearchFunc(a.spans, base, func(r Range, p driver.DevicePtr) int { return cmp.Compare(r.Ptr, p) })
	if found {
		return
	}
	a.spans = slices.Insert(a.spans, i, Range{Ptr: base, Bytes: bytes, Alloc: base})
}

// holding returns the recorded allocation that holds p.
func (a *Allocations) holding(p driver.DevicePtr) (Range, bool) {
	i := sort.Search(len(a.spans), func(i int) bool { return a.spans[i].Ptr > p })
	if i == 0 {
		return Range{}, false
	}
	s := a.spans[i-1]
	if uint64(p) >= s.end() {
		return Range{}, false
	}
	return s, true
}

// ArgRange is [ArgRange], with an unknown allocation taken from the
// recorded allocation that holds the argument's address, and an unknown
// extent ending where that allocation ends. A nil *Allocations records
// none.
func (a *Allocations) ArgRange(arg any) (Range, bool) {
	r, ok := ArgRange(arg)
	if !ok || a == nil {
		return r, ok
	}
	s, held := a.holding(r.Ptr)
	if !held || r.Alloc != 0 && r.Alloc != s.Alloc {
		return r, true
	}
	r.Alloc = s.Alloc
	if r.Bytes == 0 {
		r.Bytes = s.end() - uint64(r.Ptr)
	}
	return r, true
}
