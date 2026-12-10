package vmmarena

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
)

// DefaultReserveBytes is the default virtual address reservation size (16 TiB).
const DefaultReserveBytes uint64 = 16 << 40

// Backend abstracts CUDA VMM driver calls so [Arena] can be tested on hosts
// without a GPU.
type Backend interface {
	Granularity() (uint64, error)
	Reserve(totalBytes uint64) (driver.DevicePtr, error)
	Allocate(va driver.DevicePtr, size uint64) (handle uint64, err error)
	Deallocate(va driver.DevicePtr, size uint64, handle uint64) error
	ReleaseReserve(base driver.DevicePtr, totalBytes uint64) error
	ExportDMABuf(base driver.DevicePtr, size uint64) (fd int, err error)
}

// DefaultBackend returns a CUDA driver [Backend] for device with
// gpuDirectRDMACapable enabled and opportunistic CU_MEM_HANDLE_TYPE_FABRIC
// probing. It returns an error wrapping [cuda.ErrUnsupported] on non-Linux
// hosts or devices that do not support CUDA VMM.
func DefaultBackend(device int) (Backend, error) {
	return defaultBackend(device)
}

// setGPUDirectRDMACapable sets CUmemAllocationProp.allocFlags.gpuDirectRDMACapable = 1.
//
// In the CUDA driver ABI (CUmemAllocationProp_v1), allocFlags is an 8-byte
// struct where compressionType is byte 0 (uint8) and gpuDirectRDMACapable is
// byte 1 (uint8). driver.MemAllocationProp represents allocFlags as [4]uint16,
// so on little-endian platforms gpuDirectRDMACapable is the high byte of
// AllocFlags[0] (bit 8).
func setGPUDirectRDMACapable(prop *driver.MemAllocationProp) {
	prop.AllocFlags[0] |= 1 << 8
}

type liveAlloc struct {
	va      driver.DevicePtr
	size    uint64
	handle  uint64
	freeing bool
}

// Arena is a per-allocation-handle CUDA VMM bump allocator.
//
// The zero value is not usable; construct one with [New]. All methods are safe
// for concurrent use.
type Arena struct {
	mu          sync.Mutex
	cond        *sync.Cond
	backend     Backend
	base        driver.DevicePtr
	totalBytes  uint64
	granularity uint64
	usedBytes   uint64
	mappedBytes uint64
	allocs      map[driver.DevicePtr]liveAlloc
	inFlight    int
	closed      bool
}

// New reserves a virtual address range of at least totalBytes (rounded up to
// backend.Granularity()) and returns a new [Arena].
func New(totalBytes uint64, backend Backend) (*Arena, error) {
	if totalBytes == 0 {
		return nil, errors.New("vmmarena: totalBytes must be > 0")
	}
	if backend == nil {
		return nil, errors.New("vmmarena: backend must not be nil")
	}
	gran, err := backend.Granularity()
	if err != nil {
		return nil, fmt.Errorf("vmmarena: query granularity: %w", err)
	}
	if gran == 0 || gran&(gran-1) != 0 {
		return nil, fmt.Errorf("vmmarena: granularity must be a positive power of 2, got %d", gran)
	}
	rounded, err := roundUpPow2(totalBytes, gran)
	if err != nil {
		return nil, fmt.Errorf("vmmarena: round totalBytes %d: %w", totalBytes, err)
	}
	base, err := backend.Reserve(rounded)
	if err != nil {
		return nil, fmt.Errorf("vmmarena: reserve %d bytes: %w", rounded, err)
	}
	a := &Arena{
		backend:     backend,
		base:        base,
		totalBytes:  rounded,
		granularity: gran,
		allocs:      make(map[driver.DevicePtr]liveAlloc),
	}
	a.cond = sync.NewCond(&a.mu)
	return a, nil
}

// Base returns the base virtual address of the reserved arena.
func (a *Arena) Base() driver.DevicePtr {
	return a.base
}

// TotalBytes returns the total reserved virtual address space in bytes.
func (a *Arena) TotalBytes() uint64 {
	return a.totalBytes
}

// Granularity returns the backend allocation granularity in bytes.
func (a *Arena) Granularity() uint64 {
	return a.granularity
}

// Alloc allocates size bytes (rounded up to [Arena.Granularity]) from the
// bump pointer, backs it with a physical handle via [Backend.Allocate], and
// returns its virtual address.
func (a *Arena) Alloc(size uint64) (driver.DevicePtr, error) {
	if size == 0 {
		return 0, errors.New("vmmarena: alloc size must be > 0")
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.closed {
		return 0, errors.New("vmmarena: arena is closed")
	}
	rounded, err := roundUpPow2(size, a.granularity)
	if err != nil {
		return 0, fmt.Errorf("vmmarena: round alloc size %d: %w", size, err)
	}
	if rounded > a.totalBytes-a.usedBytes {
		return 0, fmt.Errorf("vmmarena: alloc %d bytes exceeds remaining capacity %d", rounded, a.totalBytes-a.usedBytes)
	}
	va := a.base + driver.DevicePtr(a.usedBytes)
	handle, err := a.backend.Allocate(va, rounded)
	if err != nil {
		return 0, fmt.Errorf("vmmarena: allocate %d bytes at 0x%x: %w", rounded, uint64(va), err)
	}
	a.allocs[va] = liveAlloc{
		va:     va,
		size:   rounded,
		handle: handle,
	}
	a.usedBytes += rounded
	a.mappedBytes += rounded
	return va, nil
}

// Free unmaps and releases the allocation at ptr. Unrecognized pointers are a
// no-op. Freeing decrements [Arena.MappedBytes] and [Arena.LiveAllocations]
// while leaving the high-water bump range [Arena.RegisteredRange] unchanged.
func (a *Arena) Free(ptr driver.DevicePtr) error {
	a.mu.Lock()
	var rec liveAlloc
	for {
		if a.closed {
			a.mu.Unlock()
			return errors.New("vmmarena: arena is closed")
		}
		var ok bool
		rec, ok = a.allocs[ptr]
		if !ok {
			a.mu.Unlock()
			return nil
		}
		if !rec.freeing {
			break
		}
		a.cond.Wait()
	}
	rec.freeing = true
	a.allocs[ptr] = rec
	a.inFlight++
	a.mu.Unlock()

	err := a.backend.Deallocate(rec.va, rec.size, rec.handle)

	a.mu.Lock()
	if err == nil {
		delete(a.allocs, ptr)
		a.mappedBytes -= rec.size
	} else {
		rec.freeing = false
		a.allocs[ptr] = rec
	}
	a.inFlight--
	a.cond.Broadcast()
	a.mu.Unlock()

	if err != nil {
		return fmt.Errorf("vmmarena: free 0x%x (%d bytes): %w", uint64(rec.va), rec.size, err)
	}
	return nil
}

// RegisteredRange returns the high-water virtual address range [base, base+used)
// covering all allocations made since [New], including holes left by [Arena.Free].
func (a *Arena) RegisteredRange() (base driver.DevicePtr, used uint64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.base, a.usedBytes
}

// LiveAllocations returns the number of currently mapped allocations.
func (a *Arena) LiveAllocations() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.allocs)
}

// MappedBytes returns the total bytes currently backed by live physical handles.
func (a *Arena) MappedBytes() uint64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.mappedBytes
}

// ExportDMABuf exports a dma_buf file descriptor covering [Arena.RegisteredRange].
//
// When allowMultiHandle is false, ExportDMABuf refuses if more than one live
// allocation exists, because cuda_ipc fabric handles only cover the first
// cuMemCreate handle in a virtual address range. Pass allowMultiHandle=true
// when exporting a multi-handle range as a single dmabuf/IB memory region.
func (a *Arena) ExportDMABuf(allowMultiHandle bool) (int, error) {
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return -1, errors.New("vmmarena: arena is closed")
	}
	if a.usedBytes == 0 {
		a.mu.Unlock()
		return -1, errors.New("vmmarena: cannot export dmabuf for empty arena")
	}
	live := len(a.allocs)
	if live == 0 {
		a.mu.Unlock()
		return -1, errors.New("vmmarena: cannot export dmabuf with no live allocations")
	}
	baseRec, baseMapped := a.allocs[a.base]
	if !baseMapped || baseRec.freeing {
		a.mu.Unlock()
		return -1, errors.New("vmmarena: cannot export dmabuf with unmapped hole at arena base")
	}
	if live > 1 && !allowMultiHandle {
		a.mu.Unlock()
		return -1, fmt.Errorf("vmmarena: refuse single-handle export with %d live allocations (set allowMultiHandle for dmabuf/IB)", live)
	}
	base := a.base
	used := a.usedBytes
	a.inFlight++
	a.mu.Unlock()

	fd, err := a.backend.ExportDMABuf(base, used)

	a.mu.Lock()
	a.inFlight--
	a.cond.Broadcast()
	a.mu.Unlock()

	if err != nil {
		return -1, fmt.Errorf("vmmarena: export dmabuf [0x%x, +%d): %w", uint64(base), used, err)
	}
	return fd, nil
}

// Close deallocates all remaining live allocations and releases the virtual
// address reservation. Close is nil-safe and idempotent.
func (a *Arena) Close() error {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil
	}
	a.closed = true
	for a.inFlight > 0 {
		a.cond.Wait()
	}
	drained := make([]liveAlloc, 0, len(a.allocs))
	for _, rec := range a.allocs {
		drained = append(drained, rec)
	}
	a.allocs = nil
	a.mappedBytes = 0
	a.mu.Unlock()

	var errs []error
	for _, rec := range drained {
		if err := a.backend.Deallocate(rec.va, rec.size, rec.handle); err != nil {
			errs = append(errs, fmt.Errorf("vmmarena: close deallocate 0x%x: %w", uint64(rec.va), err))
		}
	}
	if err := a.backend.ReleaseReserve(a.base, a.totalBytes); err != nil {
		errs = append(errs, fmt.Errorf("vmmarena: close release reserve 0x%x: %w", uint64(a.base), err))
	}
	if c, ok := a.backend.(interface{ Close() error }); ok {
		if err := c.Close(); err != nil {
			errs = append(errs, fmt.Errorf("vmmarena: close backend: %w", err))
		}
	}
	return errors.Join(errs...)
}

func roundUpPow2(n, align uint64) (uint64, error) {
	mask := align - 1
	if n > math.MaxUint64-mask {
		return 0, fmt.Errorf("overflow rounding %d to %d", n, align)
	}
	return (n + mask) &^ mask, nil
}
