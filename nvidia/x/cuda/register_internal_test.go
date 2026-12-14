package cuda

import (
	"errors"
	"io"
	"runtime"
	"sync"
	"testing"
	"unsafe"
	"weak"

	"github.com/tmc/lib/nvidia/driver"
)

func TestRegisterHost(t *testing.T) {
	failure := errors.New("injected failure")
	host := make([]byte, 4096)
	hostPtr := uintptr(unsafe.Pointer(&host[0]))
	direct := func(fn func() error) error { return fn() }
	for _, tt := range []struct {
		name          string
		host          []byte
		flags         uint32
		registerErr   error
		pointerErr    error
		nullPointer   bool
		wantErr       bool
		wantRegister  int
		wantUnregistr int
	}{
		{name: "success", host: host, flags: HostRegisterDeviceMap | HostRegisterReadOnly, wantRegister: 1},
		{name: "no devicemap", host: host, flags: HostRegisterReadOnly, wantErr: true},
		{name: "empty", host: nil, flags: HostRegisterDeviceMap, wantErr: true},
		{name: "register fails", host: host, flags: HostRegisterDeviceMap, registerErr: failure, wantErr: true, wantRegister: 1},
		{name: "pointer fails", host: host, flags: HostRegisterDeviceMap, pointerErr: failure, wantErr: true, wantRegister: 1, wantUnregistr: 1},
		{name: "null pointer", host: host, flags: HostRegisterDeviceMap, nullPointer: true, wantErr: true, wantRegister: 1, wantUnregistr: 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var registered, unregistered int
			s, err := registerHost(&Device{}, tt.host, tt.flags, direct,
				func(p uintptr, n uint, flags uint32) error {
					registered++
					if p != hostPtr || n != uint(len(host)) || flags != tt.flags {
						t.Errorf("register(%#x, %d, %#x), want (%#x, %d, %#x)", p, n, flags, hostPtr, len(host), tt.flags)
					}
					return tt.registerErr
				},
				func(p uintptr, flags uint32) (driver.DevicePtr, error) {
					if tt.pointerErr != nil || tt.nullPointer {
						return 0, tt.pointerErr
					}
					return 0x7000_0000, nil
				},
				func(p uintptr) error {
					unregistered++
					if p != hostPtr {
						t.Errorf("unregister(%#x), want %#x", p, hostPtr)
					}
					return nil
				})
			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v, want error %t", err, tt.wantErr)
			}
			if registered != tt.wantRegister || unregistered != tt.wantUnregistr {
				t.Fatalf("register/unregister calls = %d/%d, want %d/%d", registered, unregistered, tt.wantRegister, tt.wantUnregistr)
			}
			if err != nil {
				if s.alloc != nil {
					t.Fatal("failed registration returned an owned slice")
				}
				return
			}
			if s.Ptr() != 0x7000_0000 || s.Len() != len(host) {
				t.Fatalf("slice = %v/%d, want 0x70000000/%d", s.Ptr(), s.Len(), len(host))
			}
			// Close must unregister the host range, never cuMemFree the
			// device alias of memory cudamem did not allocate.
			if err := s.alloc.free(direct, s.alloc.releaseFunc()); err != nil {
				t.Fatal(err)
			}
			if unregistered != 1 {
				t.Fatalf("free unregistered %d times, want 1", unregistered)
			}
			if s.Ptr() != 0 {
				t.Fatal("freed registration still reports a pointer")
			}
		})
	}
}

func TestRegisterHostRollback(t *testing.T) {
	lookupErr := errors.New("lookup failed")
	restoreErr := errors.New("restore failed")
	rollbackErr := errors.New("unregister failed")
	for _, tt := range []struct {
		name     string
		lookup   error
		restore  error
		rollback error
		wantRuns int
	}{
		{"lookup", lookupErr, nil, nil, 1},
		{"lookup and rollback", lookupErr, nil, rollbackErr, 1},
		{"lookup and rollback and restore", lookupErr, restoreErr, rollbackErr, 1},
		{"restore", nil, restoreErr, nil, 2},
		{"restore and rollback", nil, restoreErr, rollbackErr, 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var runs, attempts, releases int
			var inContext bool
			restore, rollback := tt.restore, tt.rollback
			run := func(fn func() error) error {
				runs++
				inContext = true
				err := fn()
				inContext = false
				return errors.Join(err, restore)
			}
			host := make([]byte, 4096)
			w := weak.Make(&host[0])
			p := uintptr(unsafe.Pointer(&host[0]))
			s, err := registerHost(&Device{}, host, HostRegisterDeviceMap, run,
				func(uintptr, uint, uint32) error { return nil },
				func(uintptr, uint32) (driver.DevicePtr, error) { return 0x7000_0000, tt.lookup },
				func(got uintptr) error {
					if !inContext || got != p {
						t.Fatalf("unregister(%#x) in context %t, want %#x in context", got, inContext, p)
					}
					attempts++
					if rollback == nil {
						releases++
					}
					return rollback
				})
			if s.alloc != nil || err == nil || runs != tt.wantRuns || attempts != 1 {
				t.Fatalf("registerHost = %v, %v with %d context calls and %d unregister attempts", s, err, runs, attempts)
			}
			for _, want := range []error{tt.lookup, tt.restore, tt.rollback} {
				if want != nil && !errors.Is(err, want) {
					t.Fatalf("error %v does not wrap %v", err, want)
				}
			}
			var cleanup io.Closer
			if errors.As(err, &cleanup) != (tt.rollback != nil) {
				t.Fatalf("cleanup owner = %v after rollback error %v", cleanup, tt.rollback)
			}
			if cleanup != nil {
				restore = nil
				if err := cleanup.Close(); !errors.Is(err, rollbackErr) {
					t.Fatalf("failed retry = %v, want %v", err, rollbackErr)
				}
				runtime.GC()
				if w.Value() == nil {
					t.Fatal("failed cleanup dropped the registered host range")
				}
				// The driver releases the range even though run reports
				// another context restoration failure.
				rollback, restore = nil, restoreErr
				if err := cleanup.Close(); !errors.Is(err, restoreErr) {
					t.Fatalf("retry = %v, want %v", err, restoreErr)
				}
				if err := cleanup.Close(); err != nil {
					t.Fatalf("Close after successful unregister: %v", err)
				}
				if attempts != 3 {
					t.Fatalf("unregister attempts = %d, want 3", attempts)
				}
				runtime.GC()
				runtime.GC()
				if w.Value() != nil {
					t.Fatal("cleanup owner retained host after unregister")
				}
				runtime.KeepAlive(cleanup)
			}
			if releases != 1 {
				t.Fatalf("successful unregisters = %d, want 1", releases)
			}
		})
	}
}

func TestRegisterHostRetryContext(t *testing.T) {
	restoreErr := errors.New("restore failed")
	bindErr := errors.New("bind failed")
	var runs, releases int
	run := func(fn func() error) error {
		runs++
		switch runs {
		case 1:
			return errors.Join(fn(), restoreErr)
		case 2:
			return bindErr // cannot reenter the registration context
		}
		return fn()
	}
	_, err := registerHost(&Device{}, make([]byte, 4096), HostRegisterDeviceMap, run,
		func(uintptr, uint, uint32) error { return nil },
		func(uintptr, uint32) (driver.DevicePtr, error) { return 0x7000_0000, nil },
		func(uintptr) error { releases++; return nil },
	)
	var cleanup io.Closer
	if !errors.Is(err, restoreErr) || !errors.Is(err, bindErr) || !errors.As(err, &cleanup) || releases != 0 {
		t.Fatalf("registerHost error = %v, releases = %d, want both errors and pending cleanup", err, releases)
	}
	// Both the error recipient and the mapping owner may retry Close.
	var wg sync.WaitGroup
	for range 2 {
		wg.Go(func() {
			if err := cleanup.Close(); err != nil {
				t.Errorf("retry Close: %v", err)
			}
		})
	}
	wg.Wait()
	if runs != 3 || releases != 1 {
		t.Fatalf("context calls = %d, releases = %d, want 3 and 1", runs, releases)
	}
}

func TestRegisterHostRetainsBackingSlice(t *testing.T) {
	direct := func(fn func() error) error { return fn() }
	register := func() (Slice[byte], weak.Pointer[byte]) {
		host := make([]byte, 4096)
		w := weak.Make(&host[0])
		s, err := registerHost(&Device{}, host, HostRegisterDeviceMap, direct,
			func(uintptr, uint, uint32) error { return nil },
			func(uintptr, uint32) (driver.DevicePtr, error) { return 0x7000_0000, nil },
			func(uintptr) error { return nil },
		)
		if err != nil {
			t.Fatalf("registerHost: %v", err)
		}
		return s, w
	}

	s, w := register()
	runtime.GC()
	runtime.GC()
	if w.Value() == nil {
		t.Fatal("backing host slice was garbage-collected while registered")
	}

	if err := s.alloc.free(direct, s.alloc.releaseFunc()); err != nil {
		t.Fatalf("free: %v", err)
	}
	runtime.GC()
	runtime.GC()
	if w.Value() != nil {
		t.Fatal("backing host slice remained retained after unregister/free")
	}
	runtime.KeepAlive(s)
}
