package cuda

import (
	"errors"
	"runtime"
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
		wantErr       bool
		wantRegister  int
		wantUnregistr int
	}{
		{name: "success", host: host, flags: HostRegisterDeviceMap | HostRegisterReadOnly, wantRegister: 1},
		{name: "no devicemap", host: host, flags: HostRegisterReadOnly, wantErr: true},
		{name: "empty", host: nil, flags: HostRegisterDeviceMap, wantErr: true},
		{name: "register fails", host: host, flags: HostRegisterDeviceMap, registerErr: failure, wantErr: true, wantRegister: 1},
		{name: "pointer fails", host: host, flags: HostRegisterDeviceMap, pointerErr: failure, wantErr: true, wantRegister: 1, wantUnregistr: 1},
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
					if tt.pointerErr != nil {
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
			// Free must unregister the host range, never cuMemFree the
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
