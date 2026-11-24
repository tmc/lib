package vmmarena

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/driver"
)

// Range describes a contiguous device byte span [Base, Base+Size).
type Range struct {
	Name string
	Base driver.DevicePtr
	Size uint64
}

// AddressRangeProber abstracts cuMemGetAddressRange for host testing.
type AddressRangeProber interface {
	AddressRange(ptr driver.DevicePtr) (base driver.DevicePtr, size uint64, err error)
}

// DefaultAddressRangeProber returns an [AddressRangeProber] backed by
// driver.DevicePtr.MemGetAddressRange on Linux, or a prober returning
// [cuda.ErrUnsupported] on non-Linux hosts.
func DefaultAddressRangeProber() AddressRangeProber {
	return defaultAddressRangeProber()
}

// DiscoverAllocations returns sorted unique CUDA allocations covering ranges
// without merging adjacent cudaMalloc blocks. Adjacent allocations remain
// separate because RDMA registration caches (such as UCX rcache) can produce
// invalid remote keys across separate allocation handles.
//
// Returns an error if any range extends past the allocation containing its
// start address. Zero-size ranges are skipped.
func DiscoverAllocations(p AddressRangeProber, ranges []Range) ([]Range, error) {
	if p == nil {
		return nil, errors.New("vmmarena: AddressRangeProber must not be nil")
	}
	if len(ranges) == 0 {
		return nil, nil
	}

	seen := make(map[driver.DevicePtr]uint64)
	for _, r := range ranges {
		if r.Size == 0 {
			continue
		}
		if uint64(r.Base) > math.MaxUint64-r.Size {
			return nil, fmt.Errorf("vmmarena: range %q [0x%x, +%d) overflows uint64", r.Name, uint64(r.Base), r.Size)
		}
		rangeEnd := uint64(r.Base) + r.Size

		allocBase, allocSize, err := p.AddressRange(r.Base)
		if err != nil {
			return nil, fmt.Errorf("vmmarena: probe range %q at 0x%x: %w", r.Name, uint64(r.Base), err)
		}
		if uint64(allocBase) > math.MaxUint64-allocSize {
			return nil, fmt.Errorf("vmmarena: allocation [0x%x, +%d) overflows uint64", uint64(allocBase), allocSize)
		}
		allocEnd := uint64(allocBase) + allocSize

		if uint64(r.Base) < uint64(allocBase) || rangeEnd > allocEnd {
			return nil, fmt.Errorf("vmmarena: range %q at 0x%x (%d bytes) extends past allocation [0x%x, 0x%x)",
				r.Name, uint64(r.Base), r.Size, uint64(allocBase), allocEnd)
		}
		if prevSize, ok := seen[allocBase]; ok && prevSize != allocSize {
			return nil, fmt.Errorf("vmmarena: inconsistent allocation size at 0x%x: %d vs %d", uint64(allocBase), prevSize, allocSize)
		}
		seen[allocBase] = allocSize
	}

	out := make([]Range, 0, len(seen))
	for base, size := range seen {
		out = append(out, Range{
			Base: base,
			Size: size,
		})
	}
	slices.SortFunc(out, func(a, b Range) int {
		return cmp.Compare(a.Base, b.Base)
	})
	return out, nil
}
