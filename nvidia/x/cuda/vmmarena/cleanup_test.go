package vmmarena

import (
	"errors"
	"fmt"
	"io"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// Run the CUDA teardown code with injectable driver calls on any host.
type cleanupBackend struct {
	*fakeBackend
	cudaCleanup
}

func (b *cleanupBackend) Deallocate(va driver.DevicePtr, size uint64, handle uint64) error {
	if err := b.cudaCleanup.Deallocate(va, size, handle); err != nil {
		return fmt.Errorf("wrapped deallocate: %w", err)
	}
	return nil
}

func (b *cleanupBackend) ReleaseReserve(base driver.DevicePtr, size uint64) error {
	if err := b.cudaCleanup.ReleaseReserve(base, size); err != nil {
		return fmt.Errorf("wrapped release: %w", err)
	}
	return nil
}

func TestCUDACloseRetry(t *testing.T) {
	for _, tt := range []struct {
		fail   string
		first  []string
		retry  []string
		mapped int
	}{
		{"context", nil, []string{"unmap", "release", "reserve"}, 1},
		{"unmap", []string{"unmap"}, []string{"unmap", "release", "reserve"}, 1},
		{"release", []string{"unmap", "release"}, []string{"release", "reserve"}, 0},
		{"restore after release", []string{"unmap", "release"}, []string{"reserve"}, 0},
		{"reserve", []string{"unmap", "release", "reserve"}, []string{"reserve"}, 0},
		{"restore after reserve", []string{"unmap", "release", "reserve"}, nil, 0},
	} {
		t.Run(tt.fail, func(t *testing.T) {
			fb := newFakeBackend(4096)
			b := &cleanupBackend{fakeBackend: fb}
			// Hide every private method as a public Backend decorator would.
			wrapped := struct {
				Backend
				io.Closer
			}{b, b}
			a, ptrs := newTestArena(t, wrapped, 1)
			injected := errors.New(tt.fail)
			fail := tt.fail
			var calls []string
			call := func(stage string) error {
				calls = append(calls, stage)
				if fail == stage {
					return injected
				}
				return nil
			}
			b.cudaCleanup = cudaCleanup{
				withContext: func(fn func() error) error {
					if fail == "context" {
						return injected
					}
					if err := fn(); err != nil {
						return err
					}
					if fail == "restore after "+calls[len(calls)-1] {
						return injected
					}
					return nil
				},
				unmap: func(p driver.DevicePtr, size uint) error {
					if p != ptrs[0] || size != 4096 {
						t.Fatalf("unmap(%#x, %d)", p, size)
					}
					return call("unmap")
				},
				release: func(handle uint64) error {
					if handle != fb.allocs[0].handle {
						t.Fatalf("release(%d)", handle)
					}
					return call("release")
				},
				free: func(p driver.DevicePtr, size uint) error {
					if p != fb.reserveBase || size != 4096 {
						t.Fatalf("free(%#x, %d)", p, size)
					}
					return call("reserve")
				},
			}
			if err := a.Close(); !errors.Is(err, injected) {
				t.Fatalf("Close = %v, want %v", err, injected)
			}
			if !slices.Equal(calls, tt.first) || fb.closeCalls != 0 {
				t.Fatalf("first calls = %v, closes = %d, want %v and no close", calls, fb.closeCalls, tt.first)
			}
			if a.LiveAllocations() != tt.mapped || a.MappedBytes() != uint64(tt.mapped)*4096 {
				t.Fatalf("after failure: mapped %d allocations, %d bytes", a.LiveAllocations(), a.MappedBytes())
			}
			calls = nil
			fail = ""
			if err := a.Close(); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(calls, tt.retry) || fb.closeCalls != 1 {
				t.Fatalf("retry calls = %v, closes = %d, want %v and one close", calls, fb.closeCalls, tt.retry)
			}
		})
	}
}

func TestCUDAFreeAfterUnmap(t *testing.T) {
	fb := newFakeBackend(4096)
	b := &cleanupBackend{fakeBackend: fb}
	a, ptrs := newTestArena(t, struct{ Backend }{b}, 2)
	injected := errors.New("release handle")
	unmaps, releases := 0, 0
	b.cudaCleanup = cudaCleanup{
		withContext: func(fn func() error) error { return fn() },
		unmap: func(driver.DevicePtr, uint) error {
			unmaps++
			return nil
		},
		release: func(h uint64) error {
			releases++
			if releases == 1 {
				return injected
			}
			return nil
		},
		free: func(driver.DevicePtr, uint) error { return nil },
	}
	if err := a.Free(ptrs[1]); !errors.Is(err, injected) {
		t.Fatalf("Free = %v, want %v", err, injected)
	}
	if a.MappedBytes() != 4096 || a.LiveAllocations() != 1 {
		t.Fatalf("after unmap: mapped %d allocations, %d bytes", a.LiveAllocations(), a.MappedBytes())
	}
	if _, err := a.ExportDMABuf(true); err == nil || len(fb.exports) != 0 {
		t.Fatalf("export after unmap = %v, exports %v", err, fb.exports)
	}
	if err := a.Free(ptrs[1]); err != nil {
		t.Fatal(err)
	}
	if unmaps != 1 || releases != 2 || a.MappedBytes() != 4096 || a.LiveAllocations() != 1 {
		t.Fatalf("after retry: unmaps %d, releases %d, mapped %d allocations, %d bytes", unmaps, releases, a.LiveAllocations(), a.MappedBytes())
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if unmaps != 2 || releases != 3 {
		t.Fatalf("after close: unmaps %d, releases %d", unmaps, releases)
	}
}

func TestCUDAReserveRollback(t *testing.T) {
	fb := newFakeBackend(4096)
	b := &cleanupBackend{fakeBackend: fb}
	b.withContext = func(fn func() error) error { return fn() }
	b.free = func(base driver.DevicePtr, size uint) error {
		return fb.ReleaseReserve(base, uint64(size))
	}
	restore := errors.New("restore")
	fb.releaseErr = errors.New("address free")
	fb.reserveErr = b.rollbackReserve(fb.reserveBase, 4096, restore)
	a, err := New(4096, b)
	if a == nil || !errors.Is(err, restore) || !errors.Is(err, fb.releaseErr) {
		t.Fatalf("New = %v, %v, want cleanup owner and both failures", a, err)
	}
	if _, err := a.Alloc(4096); err == nil {
		t.Fatal("Alloc succeeded on cleanup-only arena")
	}
	fb.releaseErr = nil
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if len(fb.released) != 2 || fb.released[0] != fb.released[1] || fb.closeCalls != 1 {
		t.Fatalf("reservation releases = %v, closes = %d", fb.released, fb.closeCalls)
	}
}

type rollbackBackend struct {
	*cleanupBackend
	cause    error
	unmapped bool
}

func (b *rollbackBackend) Allocate(va driver.DevicePtr, size uint64) (uint64, error) {
	r := liveAlloc{va: va, size: size, handle: 101, unmapped: b.unmapped}
	return 0, b.rollbackAllocation(r, b.cause)
}

func TestCUDAAllocationRollback(t *testing.T) {
	for _, tt := range []struct {
		name      string
		unmapped  bool
		failUnmap bool
		unmaps    int
		releases  int
	}{
		{"map failure", true, false, 0, 2},
		{"set access failure", false, true, 2, 1},
		{"restore failure", false, false, 1, 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fb := newFakeBackend(4096)
			b := &rollbackBackend{&cleanupBackend{fakeBackend: fb}, errors.New(tt.name), tt.unmapped}
			injected := errors.New("rollback")
			unmaps, releases := 0, 0
			b.withContext = func(fn func() error) error { return fn() }
			b.unmap = func(driver.DevicePtr, uint) error {
				unmaps++
				if tt.failUnmap && unmaps == 1 {
					return injected
				}
				return nil
			}
			b.release = func(uint64) error {
				releases++
				if !tt.failUnmap && releases == 1 {
					return injected
				}
				return nil
			}
			b.free = func(driver.DevicePtr, uint) error { return nil }
			a, err := New(4096, b)
			if err != nil {
				t.Fatal(err)
			}
			p, err := a.Alloc(4096)
			if p != 0 || !errors.Is(err, b.cause) || !errors.Is(err, injected) {
				t.Fatalf("Alloc = %#x, %v, want no pointer and both failures", p, err)
			}
			if _, err := a.Alloc(4096); err == nil || errors.Is(err, b.cause) {
				t.Errorf("reused address awaiting cleanup: %v", err)
			}
			if err := a.Close(); err != nil {
				t.Fatal(err)
			}
			if unmaps != tt.unmaps || releases != tt.releases || a.MappedBytes() != 0 || a.LiveAllocations() != 0 {
				t.Errorf("after rollback and close: unmaps %d, releases %d, mapped %d allocations, %d bytes", unmaps, releases, a.LiveAllocations(), a.MappedBytes())
			}
		})
	}
}
