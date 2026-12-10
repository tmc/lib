package vmmarena

import (
	"errors"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type fakeAllocCall struct {
	va     driver.DevicePtr
	size   uint64
	handle uint64
}

type fakeBackend struct {
	mu           sync.Mutex
	granularity  uint64
	granErr      error
	reserveBase  driver.DevicePtr
	reserveErr   error
	allocErrAt   int // 1-indexed call number to fail; 0 disables
	allocCalls   int
	deallocErr   error
	deallocHook  func()
	releaseErr   error
	exportFD     int
	exportErr    error
	exportHook   func()
	closeCalls   int
	closeErr     error
	nextHandle   uint64
	reservedSize uint64
	allocs       []fakeAllocCall
	deallocs     []fakeAllocCall
	released     []struct {
		base driver.DevicePtr
		size uint64
	}
	exports []struct {
		base driver.DevicePtr
		size uint64
	}
}

func newFakeBackend(granularity uint64) *fakeBackend {
	return &fakeBackend{
		granularity: granularity,
		reserveBase: 0x1_0000_0000,
		exportFD:    42,
		nextHandle:  100,
	}
}

func (f *fakeBackend) Granularity() (uint64, error) {
	if f.granErr != nil {
		return 0, f.granErr
	}
	return f.granularity, nil
}

func (f *fakeBackend) Reserve(totalBytes uint64) (driver.DevicePtr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.reserveErr != nil {
		return 0, f.reserveErr
	}
	f.reservedSize = totalBytes
	return f.reserveBase, nil
}

func (f *fakeBackend) Allocate(va driver.DevicePtr, size uint64) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.allocCalls++
	if f.allocErrAt > 0 && f.allocCalls == f.allocErrAt {
		return 0, errors.New("injected allocate failure")
	}
	f.nextHandle++
	h := f.nextHandle
	f.allocs = append(f.allocs, fakeAllocCall{va: va, size: size, handle: h})
	return h, nil
}

func (f *fakeBackend) Deallocate(va driver.DevicePtr, size uint64, handle uint64) error {
	f.mu.Lock()
	hook := f.deallocHook
	f.mu.Unlock()
	if hook != nil {
		hook()
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.deallocs = append(f.deallocs, fakeAllocCall{va: va, size: size, handle: handle})
	return f.deallocErr
}

func (f *fakeBackend) ReleaseReserve(base driver.DevicePtr, totalBytes uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.released = append(f.released, struct {
		base driver.DevicePtr
		size uint64
	}{base: base, size: totalBytes})
	return f.releaseErr
}

func (f *fakeBackend) ExportDMABuf(base driver.DevicePtr, size uint64) (int, error) {
	f.mu.Lock()
	hook := f.exportHook
	f.mu.Unlock()
	if hook != nil {
		hook()
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.exports = append(f.exports, struct {
		base driver.DevicePtr
		size uint64
	}{base: base, size: size})
	if f.exportErr != nil {
		return -1, f.exportErr
	}
	return f.exportFD, nil
}

func (f *fakeBackend) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closeCalls++
	return f.closeErr
}

func TestArenaLifecycleAndHoles(t *testing.T) {
	const gran = 2 << 20 // 2 MiB
	fb := newFakeBackend(gran)

	arena, err := New(5<<20, fb)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if arena.TotalBytes() != 6<<20 {
		t.Fatalf("TotalBytes = %d, want %d", arena.TotalBytes(), uint64(6<<20))
	}
	if arena.Base() != fb.reserveBase {
		t.Fatalf("Base = 0x%x, want 0x%x", uint64(arena.Base()), uint64(fb.reserveBase))
	}
	if arena.Granularity() != gran {
		t.Fatalf("Granularity = %d, want %d", arena.Granularity(), uint64(gran))
	}

	p1, err := arena.Alloc(1 << 20) // rounds to 2 MiB
	if err != nil {
		t.Fatalf("Alloc 1: %v", err)
	}
	p2, err := arena.Alloc(2 << 20) // 2 MiB
	if err != nil {
		t.Fatalf("Alloc 2: %v", err)
	}
	if p1 != fb.reserveBase || p2 != fb.reserveBase+gran {
		t.Fatalf("ptrs = (0x%x, 0x%x), want (0x%x, 0x%x)", uint64(p1), uint64(p2), uint64(fb.reserveBase), uint64(fb.reserveBase+gran))
	}

	// Free p1 leaves a hole: mapped drops to 2 MiB, live drops to 1,
	// but high-water RegisteredRange MUST remain 4 MiB.
	if err := arena.Free(p1); err != nil {
		t.Fatalf("Free(p1): %v", err)
	}
	base, used := arena.RegisteredRange()
	if base != fb.reserveBase || used != 4<<20 {
		t.Fatalf("RegisteredRange after Free = (0x%x, %d), want (0x%x, %d)", uint64(base), used, uint64(fb.reserveBase), uint64(4<<20))
	}
	if arena.MappedBytes() != 2<<20 {
		t.Fatalf("MappedBytes after Free = %d, want %d", arena.MappedBytes(), uint64(2<<20))
	}
	if arena.LiveAllocations() != 1 {
		t.Fatalf("LiveAllocations after Free = %d, want 1", arena.LiveAllocations())
	}

	// Freeing an unknown pointer is a no-op.
	if err := arena.Free(0xdeadbeef); err != nil {
		t.Fatalf("Free(unknown): %v", err)
	}
	if arena.LiveAllocations() != 1 {
		t.Fatalf("LiveAllocations after unknown free = %d, want 1", arena.LiveAllocations())
	}

	// Close drains remaining live allocation and releases VA reserve, idempotently.
	if err := arena.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := arena.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if len(fb.deallocs) != 2 {
		t.Fatalf("dealloc calls = %d, want 2", len(fb.deallocs))
	}
	if len(fb.released) != 1 || fb.released[0].size != 6<<20 {
		t.Fatalf("release calls = %+v, want 1 call of size %d", fb.released, uint64(6<<20))
	}
	if _, err := arena.Alloc(gran); err == nil {
		t.Fatal("Alloc after Close succeeded, want error")
	}
}

func TestArenaExportDMABufGuard(t *testing.T) {
	const gran = 2 << 20
	fb := newFakeBackend(gran)

	arena, err := New(8<<20, fb)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer func() { _ = arena.Close() }()

	if _, err := arena.ExportDMABuf(false); err == nil {
		t.Fatal("ExportDMABuf on empty arena succeeded, want error")
	}

	if _, err := arena.Alloc(gran); err != nil {
		t.Fatalf("Alloc 1: %v", err)
	}
	fd, err := arena.ExportDMABuf(false)
	if err != nil || fd != fb.exportFD {
		t.Fatalf("ExportDMABuf(single, false) = (%d, %v), want (%d, nil)", fd, err, fb.exportFD)
	}

	if _, err := arena.Alloc(gran); err != nil {
		t.Fatalf("Alloc 2: %v", err)
	}
	if _, err := arena.ExportDMABuf(false); err == nil {
		t.Fatal("ExportDMABuf(live=2, allowMultiHandle=false) succeeded, want refusal")
	}
	fd, err = arena.ExportDMABuf(true)
	if err != nil || fd != fb.exportFD {
		t.Fatalf("ExportDMABuf(live=2, allowMultiHandle=true) = (%d, %v), want (%d, nil)", fd, err, fb.exportFD)
	}
	last := fb.exports[len(fb.exports)-1]
	if last.base != fb.reserveBase || last.size != 4<<20 {
		t.Fatalf("exported range = (0x%x, %d), want (0x%x, %d)", uint64(last.base), last.size, uint64(fb.reserveBase), uint64(4<<20))
	}
}

func TestArenaRollbackAndErrors(t *testing.T) {
	if _, err := New(0, newFakeBackend(2<<20)); err == nil {
		t.Fatal("New(0) succeeded, want error")
	}
	if _, err := New(2<<20, nil); err == nil {
		t.Fatal("New(nil backend) succeeded, want error")
	}
	if _, err := New(2<<20, newFakeBackend(3<<20)); err == nil {
		t.Fatal("New(non-power-of-2 granularity) succeeded, want error")
	}

	fb := newFakeBackend(2 << 20)
	fb.allocErrAt = 2
	arena, err := New(4<<20, fb)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer func() { _ = arena.Close() }()

	if _, err := arena.Alloc(0); err == nil {
		t.Fatal("Alloc(0) succeeded, want error")
	}
	if _, err := arena.Alloc(2 << 20); err != nil {
		t.Fatalf("Alloc 1: %v", err)
	}
	if _, err := arena.Alloc(2 << 20); err == nil {
		t.Fatal("Alloc 2 with injected failure succeeded, want error")
	}
	// Bump pointer must not advance on failed backend allocation.
	_, used := arena.RegisteredRange()
	if used != 2<<20 {
		t.Fatalf("used after failed Alloc = %d, want %d", used, uint64(2<<20))
	}
	// Capacity overflow check.
	fb.allocErrAt = 0
	if _, err := arena.Alloc(4 << 20); err == nil {
		t.Fatal("Alloc exceeding reserved capacity succeeded, want error")
	}
}

func TestMemAllocationPropRDMAFlagABI(t *testing.T) {
	var prop driver.MemAllocationProp
	setGPUDirectRDMACapable(&prop)

	raw := unsafe.Slice((*byte)(unsafe.Pointer(&prop.AllocFlags[0])), unsafe.Sizeof(prop.AllocFlags))
	if len(raw) != 8 {
		t.Fatalf("AllocFlags byte size = %d, want 8", len(raw))
	}
	// Byte 0 is compressionType (must remain 0); byte 1 is gpuDirectRDMACapable (must be 1).
	if raw[0] != 0 {
		t.Fatalf("AllocFlags byte 0 (compressionType) = %d, want 0", raw[0])
	}
	if raw[1] != 1 {
		t.Fatalf("AllocFlags byte 1 (gpuDirectRDMACapable) = %d, want 1", raw[1])
	}
	for i := 2; i < len(raw); i++ {
		if raw[i] != 0 {
			t.Fatalf("AllocFlags byte %d = %d, want 0", i, raw[i])
		}
	}
}

func TestDefaultBackendNonLinuxUnsupported(t *testing.T) {
	if runtime.GOOS == "linux" {
		t.Skip("non-Linux refusal check only applies off Linux")
	}
	if _, err := DefaultBackend(0); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("DefaultBackend(0) err = %v, want cuda.ErrUnsupported", err)
	}
	if _, _, err := DefaultAddressRangeProber().AddressRange(0x1000); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("DefaultAddressRangeProber err = %v, want cuda.ErrUnsupported", err)
	}
}

type fakeRangeProber struct {
	allocs []Range
}

func (p fakeRangeProber) AddressRange(ptr driver.DevicePtr) (driver.DevicePtr, uint64, error) {
	for _, a := range p.allocs {
		if ptr >= a.Base && uint64(ptr) < uint64(a.Base)+a.Size {
			return a.Base, a.Size, nil
		}
	}
	return 0, 0, errors.New("address not found")
}

func TestDiscoverAllocations(t *testing.T) {
	// Two adjacent cudaMalloc blocks: [0x1000, 0x2000) and [0x2000, 0x3000).
	// They MUST NOT be merged.
	prober := fakeRangeProber{
		allocs: []Range{
			{Base: 0x1000, Size: 0x1000},
			{Base: 0x2000, Size: 0x1000},
		},
	}
	inputs := []Range{
		{Name: "layer1.w", Base: 0x2200, Size: 0x400},
		{Name: "layer0.b", Base: 0x1800, Size: 0x200},
		{Name: "layer0.w", Base: 0x1000, Size: 0x400},
		{Name: "empty", Base: 0, Size: 0},
	}
	got, err := DiscoverAllocations(prober, inputs)
	if err != nil {
		t.Fatalf("DiscoverAllocations: %v", err)
	}
	want := []Range{
		{Base: 0x1000, Size: 0x1000},
		{Base: 0x2000, Size: 0x1000},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("DiscoverAllocations = %+v, want %+v (adjacent blocks must stay separate)", got, want)
	}
}

func TestDiscoverAllocationsSpanningGuard(t *testing.T) {
	prober := fakeRangeProber{
		allocs: []Range{
			{Base: 0x1000, Size: 0x1000},
			{Base: 0x2000, Size: 0x1000},
		},
	}
	// Tensor starts inside block 1 and extends 1 byte into block 2.
	_, err := DiscoverAllocations(prober, []Range{
		{Name: "spanning.weight", Base: 0x1800, Size: 0x801},
	})
	if err == nil {
		t.Fatal("DiscoverAllocations accepted spanning tensor, want error")
	}
}

func TestCoalesceRegions(t *testing.T) {
	tests := []struct {
		name          string
		regions       []Range
		blocks        []SegmentBlock
		want          []Range
		wantCoalesced bool
	}{
		{
			name: "same non-expandable segment merges adjacent blocks",
			regions: []Range{
				{Base: 0x1000, Size: 0x200},
				{Base: 0x1400, Size: 0x300},
			},
			blocks: []SegmentBlock{
				{SegmentBase: 0x1000, Base: 0x1000, Size: 0x400, Expandable: false},
				{SegmentBase: 0x1000, Base: 0x1400, Size: 0x400, Expandable: false},
			},
			want: []Range{
				{Base: 0x1000, Size: 0x800},
			},
			wantCoalesced: true,
		},
		{
			name: "different segments do not merge even when adjacent",
			regions: []Range{
				{Base: 0x1000, Size: 0x400},
				{Base: 0x1400, Size: 0x400},
			},
			blocks: []SegmentBlock{
				{SegmentBase: 0x1000, Base: 0x1000, Size: 0x400, Expandable: false},
				{SegmentBase: 0x1400, Base: 0x1400, Size: 0x400, Expandable: false},
			},
			want: []Range{
				{Base: 0x1000, Size: 0x400},
				{Base: 0x1400, Size: 0x400},
			},
			wantCoalesced: true,
		},
		{
			name: "expandable segments are ignored",
			regions: []Range{
				{Base: 0x1000, Size: 0x200},
				{Base: 0x1400, Size: 0x200},
			},
			blocks: []SegmentBlock{
				{SegmentBase: 0x1000, Base: 0x1000, Size: 0x400, Expandable: true},
				{SegmentBase: 0x1000, Base: 0x1400, Size: 0x400, Expandable: true},
			},
			want: []Range{
				{Base: 0x1000, Size: 0x200},
				{Base: 0x1400, Size: 0x200},
			},
			wantCoalesced: true,
		},
		{
			name: "unrecognized range overlapping expanded block falls back to original",
			regions: []Range{
				{Base: 0x1000, Size: 0x100}, // expands to [0x1000, 0x1400)
				{Base: 0x1300, Size: 0x200}, // extends past 0x1400, not covered by block -> overlaps!
			},
			blocks: []SegmentBlock{
				{SegmentBase: 0x1000, Base: 0x1000, Size: 0x400, Expandable: false},
			},
			want: []Range{
				{Base: 0x1000, Size: 0x100},
				{Base: 0x1300, Size: 0x200},
			},
			wantCoalesced: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, coalesced := CoalesceRegions(tc.regions, tc.blocks)
			if coalesced != tc.wantCoalesced {
				t.Fatalf("coalesced = %v, want %v", coalesced, tc.wantCoalesced)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("CoalesceRegions = %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestArenaFreeFailureRetainsAlloc(t *testing.T) {
	const gran = 2 << 20
	fb := newFakeBackend(gran)
	arena, err := New(4<<20, fb)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	p1, err := arena.Alloc(gran)
	if err != nil {
		t.Fatalf("Alloc: %v", err)
	}

	fb.deallocErr = errors.New("transient unmap failure")
	if err := arena.Free(p1); err == nil {
		t.Fatal("Free succeeded with injected error, want error")
	}
	if arena.LiveAllocations() != 1 {
		t.Fatalf("LiveAllocations after failed Free = %d, want 1", arena.LiveAllocations())
	}
	if arena.MappedBytes() != gran {
		t.Fatalf("MappedBytes after failed Free = %d, want %d", arena.MappedBytes(), uint64(gran))
	}

	// Retry succeeds once error clears, and Close still closes the backend.
	fb.deallocErr = nil
	if err := arena.Free(p1); err != nil {
		t.Fatalf("retry Free: %v", err)
	}
	if arena.LiveAllocations() != 0 || arena.MappedBytes() != 0 {
		t.Fatalf("after retry Free: live=%d mapped=%d, want 0, 0", arena.LiveAllocations(), arena.MappedBytes())
	}
	if err := arena.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if fb.closeCalls != 1 {
		t.Fatalf("backend Close calls = %d, want 1", fb.closeCalls)
	}
}

func TestArenaExportDMABufRefusesBaseHole(t *testing.T) {
	const gran = 2 << 20
	fb := newFakeBackend(gran)
	arena, err := New(8<<20, fb)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer func() { _ = arena.Close() }()

	p1, err := arena.Alloc(gran)
	if err != nil {
		t.Fatalf("Alloc 1: %v", err)
	}
	p2, err := arena.Alloc(gran)
	if err != nil {
		t.Fatalf("Alloc 2: %v", err)
	}

	// Freeing p1 leaves an unmapped hole at a.base while p2 is still live.
	if err := arena.Free(p1); err != nil {
		t.Fatalf("Free(p1): %v", err)
	}
	if _, err := arena.ExportDMABuf(false); err == nil {
		t.Fatal("ExportDMABuf(false) succeeded with unmapped hole at base, want error")
	}
	if _, err := arena.ExportDMABuf(true); err == nil {
		t.Fatal("ExportDMABuf(true) succeeded with unmapped hole at base, want error")
	}

	// Freeing p2 leaves zero live allocations.
	if err := arena.Free(p2); err != nil {
		t.Fatalf("Free(p2): %v", err)
	}
	if _, err := arena.ExportDMABuf(true); err == nil {
		t.Fatal("ExportDMABuf succeeded with no live allocations, want error")
	}
}

func TestArenaCloseWaitsForInFlightOps(t *testing.T) {
	const gran = 2 << 20
	t.Run("Deallocate", func(t *testing.T) {
		fb := newFakeBackend(gran)
		started := make(chan struct{})
		release := make(chan struct{})
		fb.deallocHook = func() {
			close(started)
			<-release
		}
		arena, err := New(4<<20, fb)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		p1, err := arena.Alloc(gran)
		if err != nil {
			t.Fatalf("Alloc: %v", err)
		}

		freeDone := make(chan error, 1)
		go func() { freeDone <- arena.Free(p1) }()
		<-started

		closeDone := make(chan error, 1)
		go func() { closeDone <- arena.Close() }()

		select {
		case err := <-closeDone:
			t.Fatalf("Close returned before in-flight Deallocate finished: %v", err)
		case <-time.After(20 * time.Millisecond):
		}

		close(release)
		if err := <-freeDone; err != nil {
			t.Fatalf("Free: %v", err)
		}
		if err := <-closeDone; err != nil {
			t.Fatalf("Close: %v", err)
		}
		if len(fb.deallocs) != 1 {
			t.Fatalf("dealloc calls = %d, want 1", len(fb.deallocs))
		}
		if len(fb.released) != 1 {
			t.Fatalf("release calls = %d, want 1", len(fb.released))
		}
	})

	t.Run("ExportDMABuf", func(t *testing.T) {
		fb := newFakeBackend(gran)
		started := make(chan struct{})
		release := make(chan struct{})
		fb.exportHook = func() {
			close(started)
			<-release
		}
		arena, err := New(4<<20, fb)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if _, err := arena.Alloc(gran); err != nil {
			t.Fatalf("Alloc: %v", err)
		}

		exportDone := make(chan error, 1)
		go func() {
			_, err := arena.ExportDMABuf(false)
			exportDone <- err
		}()
		<-started

		closeDone := make(chan error, 1)
		go func() { closeDone <- arena.Close() }()

		select {
		case err := <-closeDone:
			t.Fatalf("Close returned before in-flight ExportDMABuf finished: %v", err)
		case <-time.After(20 * time.Millisecond):
		}

		close(release)
		if err := <-exportDone; err != nil {
			t.Fatalf("ExportDMABuf: %v", err)
		}
		if err := <-closeDone; err != nil {
			t.Fatalf("Close: %v", err)
		}
		if len(fb.released) != 1 {
			t.Fatalf("release calls = %d, want 1", len(fb.released))
		}
	})
}

func TestArenaCloseNil(t *testing.T) {
	var nilArena *Arena
	for range 2 {
		if err := nilArena.Close(); err != nil {
			t.Fatalf("nilArena.Close() = %v, want nil", err)
		}
	}
}
