package vmmarena

import (
	"errors"
	"math"
	"sync"
	"testing"
	"testing/synctest"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func newTestArena(t *testing.T, b Backend, n int) (*Arena, []driver.DevicePtr) {
	t.Helper()
	const gran = 4096
	a, err := New(uint64(n)*gran, b)
	if err != nil {
		t.Fatal(errors.Join(err, a.Close()))
	}
	ptrs := make([]driver.DevicePtr, n)
	for i := range ptrs {
		ptrs[i], err = a.Alloc(gran)
		if err != nil {
			t.Fatal(err)
		}
	}
	return a, ptrs
}

func TestRejectWrappingReservation(t *testing.T) {
	fb := newFakeBackend(4096)
	fb.reserveBase = math.MaxUint64 - 4095
	fb.releaseErr = errors.New("address free")
	a, err := New(4097, fb)
	if a == nil || !errors.Is(err, fb.releaseErr) {
		t.Fatalf("New = %v, %v, want cleanup owner and release error", a, err)
	}
	if _, err := a.Alloc(1); err == nil || fb.allocCalls != 0 {
		t.Fatal("wrapping allocation reached backend")
	}
	if _, err := a.ExportDMABuf(true); err == nil || len(fb.exports) != 0 {
		t.Fatal("wrapping export reached backend")
	}
	fb.releaseErr = nil
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if len(fb.released) != 2 || fb.released[0] != fb.released[1] || fb.closeCalls != 1 {
		t.Fatalf("releases = %v, backend closes = %d", fb.released, fb.closeCalls)
	}
	if got := fb.released[1]; got.base != fb.reserveBase || got.size != 8192 {
		t.Fatalf("released wrong reservation: %+v", got)
	}
}

func TestNewLeavesBackendWithCaller(t *testing.T) {
	for _, tt := range []struct {
		name         string
		fail         func(*fakeBackend)
		wantReleases int
	}{
		{"granularity", func(b *fakeBackend) { b.granErr = errors.New("query") }, 0},
		{"reserve", func(b *fakeBackend) { b.reserveErr = errors.New("reserve") }, 0},
		{"overflow", func(b *fakeBackend) { b.reserveBase = math.MaxUint64 - 4095 }, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			b := newFakeBackend(4096)
			tt.fail(b)
			a, err := New(8192, b)
			if a != nil || err == nil {
				t.Fatalf("New = %v, %v, want nil arena and error", a, err)
			}
			if len(b.released) != tt.wantReleases || b.closeCalls != 0 {
				t.Fatalf("releases = %v, backend closes = %d", b.released, b.closeCalls)
			}
			if err := b.Close(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestExportRequiresFullMapping(t *testing.T) {
	for _, tt := range []struct {
		name string
		hole int
	}{
		{"intact", -1},
		{"base", 0},
		{"middle", 1},
		{"tail", 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fb := newFakeBackend(4096)
			a, ptrs := newTestArena(t, fb, 3)
			defer a.Close()
			if tt.hole >= 0 {
				if err := a.Free(ptrs[tt.hole]); err != nil {
					t.Fatal(err)
				}
			}
			fd, err := a.ExportDMABuf(true)
			if tt.hole >= 0 {
				if err == nil || fd != -1 || len(fb.exports) != 0 {
					t.Fatalf("export with hole = %d, %v, backend calls %v", fd, err, fb.exports)
				}
				return
			}
			if err != nil || fd != fb.exportFD || len(fb.exports) != 1 || fb.exports[0].size != 3*4096 {
				t.Fatalf("export intact = %d, %v, backend calls %v", fd, err, fb.exports)
			}
		})
	}
}

func TestExportDuringFree(t *testing.T) {
	fb := newFakeBackend(4096)
	a, ptrs := newTestArena(t, fb, 2)
	started, resume := make(chan struct{}), make(chan struct{})
	fb.deallocHook = func() {
		close(started)
		<-resume
	}
	done := make(chan error)
	go func() { done <- a.Free(ptrs[1]) }()
	<-started
	fd, err := a.ExportDMABuf(true)
	close(resume)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	fb.deallocHook = nil
	defer a.Close()
	if err == nil || fd != -1 || len(fb.exports) != 0 {
		t.Fatalf("export while freeing tail = %d, %v, backend calls %v", fd, err, fb.exports)
	}
}

func TestFailedFreeBlocksExport(t *testing.T) {
	fb := newFakeBackend(4096)
	a, ptrs := newTestArena(t, fb, 2)
	// An opaque error cannot tell the arena whether unmap completed.
	fb.deallocErr = errors.New("partial cleanup")
	if err := a.Free(ptrs[1]); !errors.Is(err, fb.deallocErr) {
		t.Fatalf("Free = %v, want %v", err, fb.deallocErr)
	}
	if fd, err := a.ExportDMABuf(true); err == nil || fd != -1 || len(fb.exports) != 0 {
		t.Fatalf("export with unknown mapping = %d, %v, backend calls %v", fd, err, fb.exports)
	}
	fb.deallocErr = nil
	if err := a.Free(ptrs[1]); err != nil {
		t.Fatal(err)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestFreeDuringExport(t *testing.T) {
	fb := newFakeBackend(4096)
	a, ptrs := newTestArena(t, fb, 2)
	defer a.Close()
	started, resume := make(chan struct{}), make(chan struct{})
	fb.exportHook = func() {
		started <- struct{}{}
		<-resume
	}
	done := make(chan error)
	for range 2 {
		go func() {
			_, err := a.ExportDMABuf(true)
			done <- err
		}()
		<-started
	}
	for _, ptr := range ptrs {
		if err := a.Free(ptr); !errors.Is(err, cuda.ErrInUse) {
			t.Errorf("Free during export = %v, want ErrInUse", err)
		}
		if len(fb.deallocs) != 0 {
			t.Errorf("deallocated while exporting: %v", fb.deallocs)
		}
		resume <- struct{}{}
		if err := <-done; err != nil {
			t.Error(err)
		}
	}
	if err := a.Free(ptrs[1]); err != nil {
		t.Fatalf("Free after exports: %v", err)
	}
}

func TestArenaCloseRetry(t *testing.T) {
	for _, tt := range []struct {
		name         string
		fail         func(*fakeBackend, error)
		first, total [3]int
	}{
		{"allocation", func(b *fakeBackend, err error) { b.deallocErr = err }, [3]int{1, 0, 0}, [3]int{2, 1, 1}},
		{"reservation", func(b *fakeBackend, err error) { b.releaseErr = err }, [3]int{1, 1, 0}, [3]int{1, 2, 1}},
		{"backend", func(b *fakeBackend, err error) { b.closeErr = err }, [3]int{1, 1, 1}, [3]int{1, 1, 2}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fb := newFakeBackend(4096)
			a, ptrs := newTestArena(t, fb, 1)
			injected := errors.New(tt.name)
			tt.fail(fb, injected)
			calls := func() [3]int { return [3]int{len(fb.deallocs), len(fb.released), fb.closeCalls} }
			if err := a.Close(); !errors.Is(err, injected) {
				t.Fatalf("Close = %v, want %v", err, injected)
			}
			if got := calls(); got != tt.first {
				t.Errorf("after failure counts = %v, want %v", got, tt.first)
			}
			if _, err := a.Alloc(1); err == nil {
				t.Error("Alloc after failed close succeeded")
			}
			if err := a.Free(ptrs[0]); err == nil {
				t.Error("Free after failed close succeeded")
			}
			if _, err := a.ExportDMABuf(true); err == nil {
				t.Error("export after failed close succeeded")
			}
			tt.fail(fb, nil)
			for range 2 {
				if err := a.Close(); err != nil {
					t.Fatalf("Close retry: %v", err)
				}
			}
			if got := calls(); got != tt.total {
				t.Errorf("after retry counts = %v, want %v", got, tt.total)
			}
		})
	}
}

func TestCloseSerializesTeardown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		fb := newFakeBackend(4096)
		a, _ := newTestArena(t, fb, 1)
		started, resume := make(chan struct{}), make(chan struct{})
		fb.deallocHook = func() {
			close(started)
			<-resume
		}
		var wg sync.WaitGroup
		closed := make(chan error, 2)
		for i := range 2 {
			wg.Go(func() { closed <- a.Close() })
			if i == 0 {
				<-started
			}
		}
		synctest.Wait()
		if len(closed) != 0 {
			t.Errorf("Close returned before teardown finished")
		}
		close(resume)
		wg.Wait()
		for range 2 {
			if err := <-closed; err != nil {
				t.Error(err)
			}
		}
		if len(fb.deallocs) != 1 || len(fb.released) != 1 || fb.closeCalls != 1 {
			t.Fatalf("calls = %d, %d, %d, want one each", len(fb.deallocs), len(fb.released), fb.closeCalls)
		}
	})
}
