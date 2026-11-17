package cuda_test

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// buffer is a device slice as cuda.Slice presents itself: an address,
// a length, a size and an allocation.
type buffer struct {
	ptr   driver.DevicePtr
	bytes uintptr
	alloc driver.DevicePtr
}

func (b buffer) Ptr() driver.DevicePtr { return b.ptr }
func (b buffer) Len() int              { return int(b.bytes) }
func (b buffer) SizeBytes() uintptr    { return b.bytes }
func (b buffer) Allocation() (driver.DevicePtr, uint64) {
	return b.alloc, 1 << 20
}

// pointer has an address and nothing else.
type pointer driver.DevicePtr

func (p pointer) Ptr() driver.DevicePtr { return driver.DevicePtr(p) }

func TestArgRange(t *testing.T) {
	for _, tt := range []struct {
		name string
		arg  any
		want cuda.Range
		ok   bool
	}{
		{"slice", buffer{0x1100, 64, 0x1000}, cuda.Range{Ptr: 0x1100, Bytes: 64, Alloc: 0x1000}, true},
		{"provider", pointer(0x1100), cuda.Range{Ptr: 0x1100}, true},
		{"device pointer", driver.DevicePtr(0x1100), cuda.Range{Ptr: 0x1100}, true},
		{"empty slice", buffer{0x1100, 0, 0x1000}, cuda.Range{}, false},
		{"null", driver.DevicePtr(0), cuda.Range{}, false},
		{"null provider", pointer(0), cuda.Range{}, false},
		{"scalar", int32(7), cuda.Range{}, false},
		{"uint64", uint64(0x1100), cuda.Range{}, false},
	} {
		got, ok := cuda.ArgRange(tt.arg)
		if got != tt.want || ok != tt.ok {
			t.Errorf("%s: ArgRange = %+v, %v, want %+v, %v", tt.name, got, ok, tt.want, tt.ok)
		}
	}
}

func TestRangeOverlaps(t *testing.T) {
	r := func(ptr, bytes, alloc uint64) cuda.Range {
		return cuda.Range{Ptr: driver.DevicePtr(ptr), Bytes: bytes, Alloc: driver.DevicePtr(alloc)}
	}
	for _, tt := range []struct {
		name string
		a, b cuda.Range
		want bool
	}{
		{"same", r(0x1000, 16, 0x1000), r(0x1000, 16, 0x1000), true},
		{"adjacent", r(0x1000, 16, 0x1000), r(0x1010, 16, 0x1000), false},
		{"one byte", r(0x1000, 17, 0x1000), r(0x1010, 16, 0x1000), true},
		{"contained", r(0x1000, 64, 0x1000), r(0x1010, 4, 0x1000), true},
		{"other allocation", r(0x1000, 64, 0x1000), r(0x1010, 4, 0x1010), false},
		{"one allocation unknown", r(0x1000, 64, 0x1000), r(0x1010, 4, 0), true},
		{"unknown extent below", r(0x1000, 0, 0), r(0x8000, 4, 0x8000), true},
		{"unknown extent above", r(0x8000, 0, 0), r(0x1000, 4, 0x1000), false},
		{"unknown extent at the end", r(0x1000, 0, 0), r(0x0fff, 1, 0), false},
		{"extent past the address space", r(1<<64-8, 16, 0), r(1<<64-4, 1, 0), true},
	} {
		if got := tt.a.Overlaps(tt.b); got != tt.want {
			t.Errorf("%s: %+v.Overlaps(%+v) = %v, want %v", tt.name, tt.a, tt.b, got, tt.want)
		}
		if got := tt.b.Overlaps(tt.a); got != tt.want {
			t.Errorf("%s: %+v.Overlaps(%+v) = %v, want %v", tt.name, tt.b, tt.a, got, tt.want)
		}
	}
}

func TestAllocationsArgRange(t *testing.T) {
	var a cuda.Allocations
	a.Add(0x3000, 0x100)
	a.Add(0x1000, 0x100)
	a.Add(0x1000, 0x100)
	for _, tt := range []struct {
		name string
		arg  any
		want cuda.Range
	}{
		{"base", driver.DevicePtr(0x1000), cuda.Range{Ptr: 0x1000, Bytes: 0x100, Alloc: 0x1000}},
		{"inside", driver.DevicePtr(0x10f0), cuda.Range{Ptr: 0x10f0, Bytes: 0x10, Alloc: 0x1000}},
		{"second", driver.DevicePtr(0x3080), cuda.Range{Ptr: 0x3080, Bytes: 0x80, Alloc: 0x3000}},
		{"past the end", driver.DevicePtr(0x1100), cuda.Range{Ptr: 0x1100}},
		{"below all", driver.DevicePtr(0x800), cuda.Range{Ptr: 0x800}},
		{"known extent kept", buffer{0x1010, 8, 0}, cuda.Range{Ptr: 0x1010, Bytes: 8, Alloc: 0x1000}},
		{"known allocation kept", buffer{0x1010, 8, 0x1008}, cuda.Range{Ptr: 0x1010, Bytes: 8, Alloc: 0x1008}},
	} {
		got, ok := a.ArgRange(tt.arg)
		if got != tt.want || !ok {
			t.Errorf("%s: ArgRange = %+v, %v, want %+v, true", tt.name, got, ok, tt.want)
		}
	}
	var none *cuda.Allocations
	if got, ok := none.ArgRange(driver.DevicePtr(0x1000)); got != (cuda.Range{Ptr: 0x1000}) || !ok {
		t.Errorf("nil Allocations: ArgRange = %+v, %v", got, ok)
	}
}

func ExampleAllocations_ArgRange() {
	var a cuda.Allocations
	a.Add(0x10000, 4096) // a buffer whose address is passed around raw
	in, _ := a.ArgRange(driver.DevicePtr(0x10000))
	out, _ := a.ArgRange(driver.DevicePtr(0x10800))
	fmt.Printf("in:  %d bytes at %#x in %#x\n", in.Bytes, in.Ptr, in.Alloc)
	fmt.Printf("out: %d bytes at %#x in %#x\n", out.Bytes, out.Ptr, out.Alloc)
	fmt.Println("overlap:", in.Overlaps(out))
	// Output:
	// in:  4096 bytes at 0x10000 in 0x10000
	// out: 2048 bytes at 0x10800 in 0x10000
	// overlap: true
}
