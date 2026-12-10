package cuda

import (
	"errors"
	"fmt"
	"reflect"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// Flags for page-locked host memory allocation via [driver.MemHostAlloc].
const (
	HostAllocPortable      uint32 = 0x01 // CU_MEMHOSTALLOC_PORTABLE
	HostAllocDeviceMap     uint32 = 0x02 // CU_MEMHOSTALLOC_DEVICEMAP
	HostAllocWriteCombined uint32 = 0x04 // CU_MEMHOSTALLOC_WRITECOMBINED
)

// Command kinds written into [MappedCommandSlot.Kind].
const (
	CommandKindPrompt     uint32 = 1
	CommandKindKeyEvent   uint32 = 2
	CommandKindHyperparam uint32 = 3
)

var (
	memHostAllocFn = func(pp *uintptr, bytesize uint, flags uint32) error {
		return driver.MemHostAlloc(pp, bytesize, flags)
	}
	memHostGetDevicePointerFn = func(p uintptr, flags uint32) (driver.DevicePtr, error) {
		return driver.MemHostGetDevicePointer(p, flags)
	}
	memFreeHostFn = func(p uintptr) error {
		return driver.MemFreeHost(p)
	}
)

// MappedAllocation holds page-locked host memory allocated with
// CU_MEMHOSTALLOC_DEVICEMAP and mapped into the GPU address space for zero-copy
// reads and writes by persistent kernels without DMA copies.
type MappedAllocation[T any] struct {
	state *mappedAllocationState[T]
}

type mappedAllocationState[T any] struct {
	mu        sync.Mutex
	hostPtr   uintptr
	devPtr    driver.DevicePtr
	length    int
	slice     []T
	simulated bool
	freed     bool
	dev       *Device // owner of the host allocation's context; nil for fakes
}

// AllocMapped allocates length elements of page-locked host memory with
// [HostAllocPortable]|[HostAllocDeviceMap] and maps the buffer into dev's
// address space via [driver.MemHostGetDevicePointer].
func AllocMapped[T any](dev *Device, length int) (MappedAllocation[T], error) {
	if dev == nil {
		return MappedAllocation[T]{}, errors.New("cudamem: nil allocation device")
	}
	if length <= 0 {
		return MappedAllocation[T]{}, fmt.Errorf("cudamem: mapped allocation length must be > 0, got %d", length)
	}
	var zero T
	elemSize := unsafe.Sizeof(zero)
	if elemSize == 0 {
		elemSize = 1
	}
	if uintptr(length) > uintptr(^uint(0))/elemSize {
		return MappedAllocation[T]{}, fmt.Errorf("cudamem: mapped allocation size overflows for %d elements", length)
	}
	totalBytes := uint(uintptr(length) * elemSize)

	var rawPtr uintptr
	var devPtr driver.DevicePtr
	err := dev.WithContext(func() error {
		if err := memHostAllocFn(&rawPtr, totalBytes, HostAllocPortable|HostAllocDeviceMap); err != nil {
			return fmt.Errorf("cuMemHostAlloc(%d bytes): %w", totalBytes, err)
		}
		var err error
		devPtr, err = memHostGetDevicePointerFn(rawPtr, 0)
		if err != nil {
			_ = memFreeHostFn(rawPtr)
			rawPtr = 0
			return fmt.Errorf("cuMemHostGetDevicePointer: %w", err)
		}
		return nil
	})
	if err != nil {
		return MappedAllocation[T]{}, fmt.Errorf("cudamem: alloc mapped %d elements (%d bytes): %w", length, totalBytes, err)
	}

	var slice []T
	header := (*reflect.SliceHeader)(unsafe.Pointer(&slice))
	header.Data = rawPtr
	header.Len = length
	header.Cap = length
	return MappedAllocation[T]{
		state: &mappedAllocationState[T]{
			hostPtr: rawPtr,
			devPtr:  devPtr,
			length:  length,
			slice:   slice,
			dev:     dev,
		},
	}, nil
}

// NewSimulatedMapped allocates a host-backed [MappedAllocation] for unit tests
// and simulated execution without requiring a live CUDA driver context.
func NewSimulatedMapped[T any](length int) (MappedAllocation[T], error) {
	if length <= 0 {
		return MappedAllocation[T]{}, fmt.Errorf("cudamem: mapped allocation length must be > 0, got %d", length)
	}
	slice := make([]T, length)
	rawPtr := uintptr(unsafe.Pointer(&slice[0]))
	return MappedAllocation[T]{
		state: &mappedAllocationState[T]{
			hostPtr:   rawPtr,
			devPtr:    driver.DevicePtr(rawPtr),
			length:    length,
			slice:     slice,
			simulated: true,
		},
	}, nil
}

// HostSlice returns the live CPU slice view of the mapped memory, or nil after
// [MappedAllocation.Free].
func (m MappedAllocation[T]) HostSlice() []T {
	if m.state == nil {
		return nil
	}
	m.state.mu.Lock()
	defer m.state.mu.Unlock()
	if m.state.freed {
		return nil
	}
	return m.state.slice
}

// HostPtr returns the raw host pointer address, or 0 after [MappedAllocation.Free].
func (m MappedAllocation[T]) HostPtr() uintptr {
	if m.state == nil {
		return 0
	}
	m.state.mu.Lock()
	defer m.state.mu.Unlock()
	if m.state.freed {
		return 0
	}
	return m.state.hostPtr
}

// DevicePtr returns the GPU-mapped device pointer, or 0 after [MappedAllocation.Free].
func (m MappedAllocation[T]) DevicePtr() driver.DevicePtr {
	if m.state == nil {
		return 0
	}
	m.state.mu.Lock()
	defer m.state.mu.Unlock()
	if m.state.freed {
		return 0
	}
	return m.state.devPtr
}

// Len returns the number of elements in the mapped allocation, or 0 after
// [MappedAllocation.Free].
func (m MappedAllocation[T]) Len() int {
	if m.state == nil {
		return 0
	}
	m.state.mu.Lock()
	defer m.state.mu.Unlock()
	if m.state.freed {
		return 0
	}
	return m.state.length
}

// Free idempotently releases the page-locked host allocation (or clears the
// simulated backing slice).
func (m MappedAllocation[T]) Close() error {
	if m.state == nil {
		return nil
	}
	m.state.mu.Lock()
	defer m.state.mu.Unlock()
	if m.state.freed {
		return nil
	}
	if !m.state.simulated && m.state.hostPtr != 0 {
		free := func() error { return memFreeHostFn(m.state.hostPtr) }
		var err error
		if m.state.dev != nil {
			err = m.state.dev.WithContext(free)
		} else {
			err = free()
		}
		if err != nil {
			return fmt.Errorf("cudamem: free mapped host memory: %w", err)
		}
	}
	m.state.hostPtr = 0
	m.state.devPtr = 0
	m.state.length = 0
	m.state.slice = nil
	m.state.freed = true
	return nil
}

// MappedCommandSlot is a 64-byte cacheline-aligned command slot for zero-copy
// host-to-GPU command injection into a persistent megakernel.
type MappedCommandSlot struct {
	Seq     uint32   // atomic sequence number (0 = empty, >0 = ready for GPU consumption)
	Kind    uint32   // 1 = user chat prompt override, 2 = simulation key event, 3 = hyperparam update
	Arg0    int32    // e.g. Doom keycode or step limit
	Arg1    int32    // e.g. pressed=1 / released=0
	Payload [48]byte // UTF-8 prompt prefix or inline command bytes
}

var _ [64]byte = [unsafe.Sizeof(MappedCommandSlot{})]byte{}

// MappedCommandRing wraps a power-of-two [MappedAllocation] of
// [MappedCommandSlot] entries for lock-free host-to-GPU command submission.
type MappedCommandRing struct {
	alloc    MappedAllocation[MappedCommandSlot]
	capMask  uint32
	writeSeq uint32
}

// NewMappedCommandRing creates a lock-free command ring over alloc. The
// allocation length must be a positive power of two.
func NewMappedCommandRing(alloc MappedAllocation[MappedCommandSlot]) (*MappedCommandRing, error) {
	slots := alloc.HostSlice()
	n := len(slots)
	if n <= 0 || (n&(n-1)) != 0 {
		return nil, fmt.Errorf("cudamem: command ring capacity must be a positive power of two, got %d", n)
	}
	return &MappedCommandRing{
		alloc:   alloc,
		capMask: uint32(n - 1),
	}, nil
}

// Allocation returns the underlying [MappedAllocation] backing the ring.
func (r *MappedCommandRing) Allocation() MappedAllocation[MappedCommandSlot] {
	if r == nil {
		return MappedAllocation[MappedCommandSlot]{}
	}
	return r.alloc
}

// EnqueuePrompt writes a chat prompt command (Kind=1) into the next ring slot
// and publishes its sequence number with release semantics via [atomic.StoreUint32].
func (r *MappedCommandRing) EnqueuePrompt(prompt string) (seq uint32, slotIdx int) {
	slots := r.alloc.HostSlice()
	if len(slots) == 0 {
		return 0, -1
	}
	seq = atomic.AddUint32(&r.writeSeq, 1)
	slotIdx = int((seq - 1) & r.capMask)
	slot := &slots[slotIdx]
	atomic.StoreUint32(&slot.Seq, 0)
	slot.Kind = CommandKindPrompt
	slot.Arg0 = int32(len(prompt))
	if slot.Arg0 > int32(len(slot.Payload)) {
		slot.Arg0 = int32(len(slot.Payload))
	}
	slot.Arg1 = 0
	slot.Payload = [48]byte{}
	copy(slot.Payload[:], prompt)
	atomic.StoreUint32(&slot.Seq, seq)
	return seq, slotIdx
}

// EnqueueKeyEvent writes a simulation key event (Kind=2) into the next ring
// slot and publishes its sequence number via [atomic.StoreUint32].
func (r *MappedCommandRing) EnqueueKeyEvent(keyCode int32, pressed bool) (seq uint32, slotIdx int) {
	slots := r.alloc.HostSlice()
	if len(slots) == 0 {
		return 0, -1
	}
	seq = atomic.AddUint32(&r.writeSeq, 1)
	slotIdx = int((seq - 1) & r.capMask)
	slot := &slots[slotIdx]
	atomic.StoreUint32(&slot.Seq, 0)
	slot.Kind = CommandKindKeyEvent
	slot.Arg0 = keyCode
	if pressed {
		slot.Arg1 = 1
	} else {
		slot.Arg1 = 0
	}
	slot.Payload = [48]byte{}
	atomic.StoreUint32(&slot.Seq, seq)
	return seq, slotIdx
}

// PollSlot atomically checks whether slotIdx holds a published command (Seq > 0)
// and returns a snapshot of the slot.
func (r *MappedCommandRing) PollSlot(slotIdx int) (MappedCommandSlot, bool) {
	if r == nil {
		return MappedCommandSlot{}, false
	}
	slots := r.alloc.HostSlice()
	if slotIdx < 0 || slotIdx >= len(slots) {
		return MappedCommandSlot{}, false
	}
	slot := &slots[slotIdx]
	seq := atomic.LoadUint32(&slot.Seq)
	if seq == 0 {
		return MappedCommandSlot{}, false
	}
	out := *slot
	out.Seq = seq
	return out, true
}
