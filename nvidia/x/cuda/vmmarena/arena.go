package vmmarena

import (
	"errors"
	"fmt"
	"io"
	"math"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// DefaultReserveBytes is the default virtual address reservation size (16 TiB).
const DefaultReserveBytes uint64 = 16 << 40

// Backend abstracts CUDA VMM driver calls so [Arena] can be tested on hosts
// without a GPU. Custom backends must support retries after a failed
// Deallocate, ReleaseReserve or optional Close. Wrappers must forward
// [io.Closer] when present and preserve errors from these operations so
// the arena can recover cleanup progress.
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
//
// Every non-nil backend implements [io.Closer]. Close it unless ownership
// passes to an arena in [New]. If DefaultBackend returns both a backend
// and an error, only Close is valid, to retry releasing the device.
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
	va       driver.DevicePtr
	size     uint64
	handle   uint64
	freeing  bool
	unmapped bool
	retry    func() error
}

// Arena is a per-allocation-handle CUDA VMM bump allocator.
//
// The zero value is not usable; construct one with [New]. All methods are safe
// for concurrent use.
type Arena struct {
	mu              sync.Mutex
	cond            *sync.Cond
	backend         Backend
	base            driver.DevicePtr
	totalBytes      uint64
	granularity     uint64
	usedBytes       uint64
	mappedBytes     uint64
	mappedAllocs    int
	uncertain       bool
	allocs          map[driver.DevicePtr]liveAlloc
	freeing         int
	exporting       int
	closed          bool
	closing         bool
	reserveReleased bool
}

// New reserves a virtual address range of at least totalBytes (rounded up to
// backend.Granularity()) and returns a new [Arena]. A non-nil arena takes
// ownership of backend. If cleanup of a failed reservation is incomplete,
// New returns an arena and an error. Call [Arena.Close] on every non-nil
// arena. If the arena is nil, the caller still owns backend.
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
		err = fmt.Errorf("vmmarena: reserve %d bytes: %w", rounded, err)
		var rollback *rollbackError
		if !errors.As(err, &rollback) {
			return nil, err
		}
		base = rollback.pending.va
	}
	a := &Arena{
		backend:     backend,
		base:        base,
		totalBytes:  rounded,
		granularity: gran,
		allocs:      make(map[driver.DevicePtr]liveAlloc),
		closed:      err != nil,
	}
	a.cond = sync.NewCond(&a.mu)
	if err == nil && uint64(base) > math.MaxUint64-rounded {
		err = fmt.Errorf("vmmarena: reservation [0x%x, +%d) overflows uint64", uint64(base), rounded)
		a.closed = true
		if closeErr := a.releaseReserve(); closeErr != nil {
			return a, errors.Join(err, closeErr)
		}
		return nil, err
	}
	return a, err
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
// returns its virtual address. A failed allocation whose rollback also
// fails closes the arena to new work. Call [Arena.Close] to finish cleanup.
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
		var rollback *rollbackError
		if errors.As(err, &rollback) {
			// Never reuse an address that may still be mapped.
			a.closed = true
			a.allocs[va] = rollback.pending
			if !rollback.pending.unmapped {
				a.mappedAllocs++
				a.mappedBytes += rounded
			}
		}
		return 0, fmt.Errorf("vmmarena: allocate %d bytes at 0x%x: %w", rounded, uint64(va), err)
	}
	a.allocs[va] = liveAlloc{
		va:     va,
		size:   rounded,
		handle: handle,
	}
	a.usedBytes += rounded
	a.mappedBytes += rounded
	a.mappedAllocs++
	return va, nil
}

// Free unmaps and releases the allocation at ptr. Unrecognized pointers are a
// no-op. Free returns [cuda.ErrInUse] while an export is in progress.
// Unmapping decrements [Arena.MappedBytes] and [Arena.LiveAllocations]
// while leaving [Arena.RegisteredRange] unchanged. If cleanup fails, call
// Free again or [Arena.Close] to retry the remaining work.
func (a *Arena) Free(ptr driver.DevicePtr) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	for {
		if a.closed {
			return errors.New("vmmarena: arena is closed")
		}
		rec, ok := a.allocs[ptr]
		if !ok {
			return nil
		}
		if a.exporting > 0 {
			return cuda.ErrInUse
		}
		if !rec.freeing {
			return a.deallocateLocked(rec)
		}
		a.cond.Wait()
	}
}

// deallocateLocked drops a.mu during the driver calls. The freeing flag
// protects this record until the result is published under a.mu.
func (a *Arena) deallocateLocked(rec liveAlloc) error {
	rec.freeing = true
	a.allocs[rec.va] = rec
	a.freeing++
	a.mu.Unlock()

	wasMapped := !rec.unmapped
	var err error
	if rec.retry != nil {
		err = rec.retry()
	} else {
		err = a.backend.Deallocate(rec.va, rec.size, rec.handle)
	}
	rec.unmapped, rec.retry = cleanupProgress(err)

	a.mu.Lock()
	// A backend error without progress may conceal a successful unmap.
	// This arena never fills holes, so even a successful retry cannot
	// make its entire high-water range exportable again.
	if !rec.unmapped {
		a.uncertain = true
	}
	if wasMapped && rec.unmapped {
		a.mappedBytes -= rec.size
		a.mappedAllocs--
	}
	if rec.unmapped && rec.retry == nil {
		delete(a.allocs, rec.va)
	} else {
		rec.freeing = false
		a.allocs[rec.va] = rec
	}
	a.freeing--
	a.cond.Broadcast()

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
	return a.mappedAllocs
}

// MappedBytes returns the total bytes currently backed by live physical handles.
func (a *Arena) MappedBytes() uint64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.mappedBytes
}

// ExportDMABuf exports a dma_buf file descriptor covering [Arena.RegisteredRange].
// It refuses ranges with holes and allocations being freed. While the backend
// exports the range, [Arena.Free] returns [cuda.ErrInUse].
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
	if a.freeing > 0 {
		a.mu.Unlock()
		return -1, fmt.Errorf("vmmarena: free in progress: %w", cuda.ErrInUse)
	}
	// Alloc appends disjoint, adjacent mappings. Free never reuses an
	// address. Thus any hole, including a freed tail, makes the mapped
	// byte count strictly smaller than the high-water mark.
	if a.uncertain || a.mappedBytes != a.usedBytes {
		a.mu.Unlock()
		return -1, errors.New("vmmarena: cannot verify fully mapped dmabuf range")
	}
	live := a.mappedAllocs
	if live > 1 && !allowMultiHandle {
		a.mu.Unlock()
		return -1, fmt.Errorf("vmmarena: refuse single-handle export with %d live allocations (set allowMultiHandle for dmabuf/IB)", live)
	}
	base := a.base
	used := a.usedBytes
	a.exporting++
	a.mu.Unlock()

	fd, err := a.backend.ExportDMABuf(base, used)

	a.mu.Lock()
	a.exporting--
	a.cond.Broadcast()
	a.mu.Unlock()

	if err != nil {
		return -1, fmt.Errorf("vmmarena: export dmabuf [0x%x, +%d): %w", uint64(base), used, err)
	}
	return fd, nil
}

// Close stops new operations, waits for ongoing frees and exports, then
// releases the allocations, reservation and backend in order. After an error,
// calling Close again retries unfinished work. Close is nil-safe and idempotent.
func (a *Arena) Close() error {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.closed = true
	for a.closing || a.freeing > 0 || a.exporting > 0 {
		a.cond.Wait()
	}
	if a.backend == nil {
		return nil
	}
	a.closing = true
	defer func() {
		a.closing = false
		a.cond.Broadcast()
	}()

	var errs []error
	for _, rec := range a.allocs {
		if err := a.deallocateLocked(rec); err != nil {
			errs = append(errs, err)
		}
	}
	if len(errs) != 0 {
		return errors.Join(errs...)
	}

	a.mu.Unlock()
	err := a.closeBackend()
	a.mu.Lock()
	if err == nil {
		a.backend = nil
	}
	return err
}

// releaseReserve can run during construction or exclusive teardown.
func (a *Arena) releaseReserve() error {
	if !a.reserveReleased {
		err := a.backend.ReleaseReserve(a.base, a.totalBytes)
		a.reserveReleased, _ = cleanupProgress(err)
		if err != nil {
			return fmt.Errorf("vmmarena: close release reserve 0x%x: %w", uint64(a.base), err)
		}
	}
	return nil
}

func (a *Arena) closeBackend() error {
	if err := a.releaseReserve(); err != nil {
		return err
	}
	if c, ok := a.backend.(io.Closer); ok {
		if err := c.Close(); err != nil {
			return fmt.Errorf("vmmarena: close backend: %w", err)
		}
	}
	return nil
}

func roundUpPow2(n, align uint64) (uint64, error) {
	mask := align - 1
	if n > math.MaxUint64-mask {
		return 0, fmt.Errorf("overflow rounding %d to %d", n, align)
	}
	return (n + mask) &^ mask, nil
}
