package handoff

import (
	"fmt"
	"sync"
	"testing"

	"golang.org/x/sys/unix"
)

// FakeVMM is an in-memory VMM test double supporting fault injection, access
// flag recording, and strict handle/VA/mapping leak detection.
type FakeVMM struct {
	mu sync.Mutex

	UUIDs         map[int]string
	Granularities map[int]uint64

	// CollideVAs causes AddressReserve to reject or relocate these VAs.
	CollideVAs map[uint64]bool
	// ReturnDifferentVA, if true, simulates a CUDA driver that ignores the VA
	// hint and returns a different address instead of returning ErrVACollision.
	ReturnDifferentVA bool
	// RelocateBase is the next address returned when relocating or when hint==0.
	RelocateBase uint64

	FailImportAt    int // 1-based call index to fail ImportPOSIXFD
	FailMapAt       int // 1-based call index to fail Map
	FailSetAccessAt int // 1-based call index to fail SetAccess

	importCalls    int
	mapCalls       int
	setAccessCalls int
	nextHandle     uint64

	liveHandles  map[uint64]int        // handle -> imported fd
	reservedVAs  map[uint64]uint64     // va -> size
	mappedVAs    map[uint64]uint64     // va -> size
	accessByVA   map[uint64]SlabAccess // va -> last SetAccess
	devByVA      map[uint64]int        // va -> device ordinal
	totalImports int
	totalUnmaps  int
	totalFrees   int
}

func newFakeVMM() *FakeVMM {
	return &FakeVMM{
		UUIDs: map[int]string{
			0: "GPU-00000000-1111-2222-3333-444444444444",
			1: "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
		},
		Granularities: map[int]uint64{
			0: 2 << 20, // 2 MiB
			1: 2 << 20,
		},
		CollideVAs:   make(map[uint64]bool),
		RelocateBase: 0x7f00_0000_0000,
		nextHandle:   100,
		liveHandles:  make(map[uint64]int),
		reservedVAs:  make(map[uint64]uint64),
		mappedVAs:    make(map[uint64]uint64),
		accessByVA:   make(map[uint64]SlabAccess),
		devByVA:      make(map[uint64]int),
	}
}

func (f *FakeVMM) DeviceUUID(deviceOrdinal int) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	u, ok := f.UUIDs[deviceOrdinal]
	if !ok {
		return "", fmt.Errorf("unknown device %d", deviceOrdinal)
	}
	return u, nil
}

func (f *FakeVMM) Granularity(deviceOrdinal int) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	g, ok := f.Granularities[deviceOrdinal]
	if !ok {
		return 0, fmt.Errorf("unknown device %d", deviceOrdinal)
	}
	return g, nil
}

func (f *FakeVMM) ImportPOSIXFD(fd int) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.importCalls++
	if f.FailImportAt > 0 && f.importCalls == f.FailImportAt {
		return 0, fmt.Errorf("injected import failure")
	}
	// Verify fd is an actually open OS file descriptor.
	if _, err := unix.FcntlInt(uintptr(fd), unix.F_GETFD, 0); err != nil {
		return 0, fmt.Errorf("invalid posix fd %d: %w", fd, err)
	}
	f.nextHandle++
	h := f.nextHandle
	f.liveHandles[h] = fd
	f.totalImports++
	return h, nil
}

func (f *FakeVMM) AddressReserve(size, alignment, requestedBaseVA uint64) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if size == 0 {
		return 0, fmt.Errorf("zero size")
	}
	if requestedBaseVA != 0 {
		if f.CollideVAs[requestedBaseVA] || f.reservedVAs[requestedBaseVA] != 0 {
			if f.ReturnDifferentVA {
				va := f.allocRelocVA(size, alignment)
				f.reservedVAs[va] = size
				return va, nil
			}
			return 0, ErrVACollision
		}
		f.reservedVAs[requestedBaseVA] = size
		return requestedBaseVA, nil
	}
	va := f.allocRelocVA(size, alignment)
	f.reservedVAs[va] = size
	return va, nil
}

func (f *FakeVMM) allocRelocVA(size, alignment uint64) uint64 {
	if alignment == 0 {
		alignment = 2 << 20
	}
	va := f.RelocateBase
	if rem := va % alignment; rem != 0 {
		va += alignment - rem
	}
	for f.reservedVAs[va] != 0 || f.CollideVAs[va] {
		va += ((size + alignment - 1) / alignment) * alignment
	}
	f.RelocateBase = va + ((size+alignment-1)/alignment)*alignment
	return va
}

func (f *FakeVMM) Map(va, size, handle uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.mapCalls++
	if f.FailMapAt > 0 && f.mapCalls == f.FailMapAt {
		return fmt.Errorf("injected map failure")
	}
	if f.reservedVAs[va] != size {
		return fmt.Errorf("va %#x size %d not reserved", va, size)
	}
	if _, ok := f.liveHandles[handle]; !ok {
		return fmt.Errorf("handle %d not live", handle)
	}
	f.mappedVAs[va] = size
	return nil
}

func (f *FakeVMM) SetAccess(va, size uint64, deviceOrdinal int, access SlabAccess) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.setAccessCalls++
	if f.FailSetAccessAt > 0 && f.setAccessCalls == f.FailSetAccessAt {
		return fmt.Errorf("injected set-access failure")
	}
	if f.mappedVAs[va] != size {
		return fmt.Errorf("va %#x size %d not mapped", va, size)
	}
	f.accessByVA[va] = access
	f.devByVA[va] = deviceOrdinal
	return nil
}

func (f *FakeVMM) Unmap(va, size uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.mappedVAs[va] != size {
		return fmt.Errorf("unmap: va %#x size %d not mapped", va, size)
	}
	delete(f.mappedVAs, va)
	f.totalUnmaps++
	return nil
}

func (f *FakeVMM) AddressFree(va, size uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.reservedVAs[va] != size {
		return fmt.Errorf("address free: va %#x size %d not reserved", va, size)
	}
	if _, mapped := f.mappedVAs[va]; mapped {
		return fmt.Errorf("address free: va %#x still mapped", va)
	}
	delete(f.reservedVAs, va)
	f.totalFrees++
	return nil
}

func (f *FakeVMM) ReleaseHandle(handle uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.liveHandles[handle]; !ok {
		return fmt.Errorf("release: handle %d not live", handle)
	}
	delete(f.liveHandles, handle)
	return nil
}

func (f *FakeVMM) AccessFor(va uint64) (SlabAccess, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	a, ok := f.accessByVA[va]
	return a, ok
}

func (f *FakeVMM) AssertClean(t *testing.T) {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.liveHandles) != 0 {
		t.Errorf("leaked %d VMM handles: %v", len(f.liveHandles), f.liveHandles)
	}
	if len(f.mappedVAs) != 0 {
		t.Errorf("leaked %d VMM mappings: %v", len(f.mappedVAs), f.mappedVAs)
	}
	if len(f.reservedVAs) != 0 {
		t.Errorf("leaked %d VMM VA reservations: %v", len(f.reservedVAs), f.reservedVAs)
	}
}
