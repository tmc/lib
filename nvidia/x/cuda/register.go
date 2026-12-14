package cuda

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// Flags for host-memory registration via [driver.MemHostRegister].
const (
	HostRegisterPortable  uint32 = 0x01 // CU_MEMHOSTREGISTER_PORTABLE
	HostRegisterDeviceMap uint32 = 0x02 // CU_MEMHOSTREGISTER_DEVICEMAP
	HostRegisterReadOnly  uint32 = 0x08 // CU_MEMHOSTREGISTER_READ_ONLY
)

// RegisterHost registers host with cuMemHostRegister and returns the device
// view of it from cuMemHostGetDevicePointer. flags must include
// [HostRegisterDeviceMap].
//
// Close on any alias of the returned slice unregisters the range and leaves
// host mapped. No device memory is allocated, so no [Tracker] is charged.
// host must be outside the Go heap, typically a file mapping from syscall.Mmap.
//
// If registration fails and the driver still has the range registered, the
// error contains an [io.Closer] obtainable with [errors.As]. Call its Close
// to retry unregistering the range. In either case, keep dev open and host
// mapped until Close succeeds.
func RegisterHost(dev *Device, host []byte, flags uint32) (Slice[byte], error) {
	if dev == nil {
		return Slice[byte]{}, errors.New("cudamem: nil registration device")
	}
	return registerHost(dev, host, flags, dev.WithContext,
		driver.MemHostRegister, driver.MemHostGetDevicePointer, driver.MemHostUnregister)
}

func registerHost(dev *Device, host []byte, flags uint32,
	run func(func() error) error,
	register func(uintptr, uint, uint32) error,
	devicePointer func(uintptr, uint32) (driver.DevicePtr, error),
	unregister func(uintptr) error,
) (Slice[byte], error) {
	if len(host) == 0 {
		return Slice[byte]{}, errors.New("cudamem: register empty host range")
	}
	if flags&HostRegisterDeviceMap == 0 {
		return Slice[byte]{}, fmt.Errorf("cudamem: register flags 0x%x lack DEVICEMAP", flags)
	}
	p := uintptr(unsafe.Pointer(unsafe.SliceData(host)))
	n := len(host)
	var retained []byte
	release := func() error {
		err := unregister(p)
		runtime.KeepAlive(retained)
		if err != nil {
			return fmt.Errorf("cuMemHostUnregister: %w", err)
		}
		// Commit the release before run can report a restore error.
		retained = nil
		return nil
	}
	var ptr driver.DevicePtr
	err := run(func() error {
		if err := register(p, uint(n), flags); err != nil {
			return fmt.Errorf("cuMemHostRegister(%d bytes, flags 0x%x): %w", n, flags, err)
		}
		retained = host
		dp, err := devicePointer(p, 0)
		if err == nil && dp == 0 {
			err = errors.New("null device pointer")
		}
		if err != nil {
			return errors.Join(fmt.Errorf("cuMemHostGetDevicePointer: %w", err), release())
		}
		ptr = dp
		return nil
	})
	runtime.KeepAlive(host)
	if err != nil {
		if ptr != 0 {
			// Lookup succeeded but restoring the caller's context failed.
			// Reenter the registration context to undo the registration.
			err = errors.Join(err, run(release))
		}
		err = fmt.Errorf("cudamem: register host: %w", err)
		if retained != nil {
			err = &registrationError{err: err, cleanup: func() error {
				if retained == nil {
					return nil
				}
				return run(release)
			}}
		}
		return Slice[byte]{}, err
	}
	return Slice[byte]{ptr: ptr, len: n, cap: n, elemSize: 1,
		alloc: &allocation{ptr: ptr, bytes: uint64(n), device: dev,
			release: func(driver.DevicePtr) error { return release() }}}, nil
}

// registrationError owns a registration that could not be rolled back.
// It can exist even when the driver never returned a device pointer.
type registrationError struct {
	err     error
	mu      sync.Mutex
	cleanup func() error
}

func (e *registrationError) Error() string { return e.err.Error() }
func (e *registrationError) Unwrap() error { return e.err }
func (e *registrationError) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.cleanup()
}
