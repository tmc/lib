package cudamem

import (
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestSliceAllocation(t *testing.T) {
	run := func(fn func() error) error { return fn() }
	alloc := func(base driver.DevicePtr) func(uint) (driver.DevicePtr, error) {
		return func(uint) (driver.DevicePtr, error) { return base, nil }
	}
	a, err := allocateSlice[float32](&cuda.Device{}, nil, 64, run, alloc(0x1000))
	if err != nil {
		t.Fatal(err)
	}
	b, err := allocateSlice[float32](&cuda.Device{}, nil, 64, run, alloc(0x2000))
	if err != nil {
		t.Fatal(err)
	}
	u8, err := Reinterpret[uint8](a.Slice(8, 16))
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name  string
		base  driver.DevicePtr
		bytes uint64
		want  driver.DevicePtr
	}{
		{"a", fst(a.Allocation()), snd(a.Allocation()), 0x1000},
		{"a[8:16]", fst(a.Slice(8, 16).Allocation()), snd(a.Slice(8, 16).Allocation()), 0x1000},
		{"reinterpret", fst(u8.Allocation()), snd(u8.Allocation()), 0x1000},
		{"b", fst(b.Allocation()), snd(b.Allocation()), 0x2000},
	} {
		if tt.base != tt.want || tt.bytes != 256 {
			t.Errorf("%s: Allocation() = %#x, %d, want %#x, 256", tt.name, tt.base, tt.bytes, tt.want)
		}
	}
	if base, bytes := (Slice[float32]{}).Allocation(); base != 0 || bytes != 0 {
		t.Errorf("zero Slice: Allocation() = %#x, %d, want 0, 0", base, bytes)
	}
	if err := a.alloc.free(run, func(driver.DevicePtr) error { return nil }); err != nil {
		t.Fatal(err)
	}
	if base, bytes := a.Slice(8, 16).Allocation(); base != 0 || bytes != 0 {
		t.Errorf("freed: Allocation() = %#x, %d, want 0, 0", base, bytes)
	}
}

func TestArenaSliceAllocation(t *testing.T) {
	a := NewArena(nil)
	block := Slice[byte]{ptr: 0x4000, len: 1 << 12, cap: 1 << 12, elemSize: 1, alloc: &allocation{ptr: 0x4000, bytes: 1 << 12}}
	a.blocks = append(a.blocks, block)
	x, err := allocInBlock[float32](a, 16)
	if err != nil {
		t.Fatal(err)
	}
	y, err := allocInBlock[float32](a, 16)
	if err != nil {
		t.Fatal(err)
	}
	if x.Ptr() == y.Ptr() {
		t.Fatalf("arena slices share address %#x", x.Ptr())
	}
	for _, s := range []Slice[float32]{x, y} {
		if base, bytes := s.Allocation(); base != 0x4000 || bytes != 1<<12 {
			t.Errorf("arena slice at %#x: Allocation() = %#x, %d, want the block 0x4000, 4096", s.Ptr(), base, bytes)
		}
	}
}

func fst(p driver.DevicePtr, _ uint64) driver.DevicePtr { return p }
func snd(_ driver.DevicePtr, n uint64) uint64           { return n }
